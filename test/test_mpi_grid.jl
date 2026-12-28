using Test
using MPI
using HaloArrays

# Cell geometry on a distributed HaloArray: every rank fills its interior from
# the global index and one synchronize completes the ghosts (exchange across
# ranks and periodic edges, FunctionBC on physical edges) — so the local
# storages must equal the corresponding window of the serial geometry built
# with the same periodicity.

@testset "MPI cell geometry" begin
    comm = MPI.COMM_WORLD
    nr   = MPI.Comm_size(comm)
    @test nr > 1

    owned = (6, 5)
    GX, GY = owned[1] * nr, owned[2]
    axes2 = (EdgeAxis(cell_edges((0, 0.5, 2), (GX ÷ 2, GX - GX ÷ 2))), UniformAxis(-1, 1))

    for periodic in (false, true)
        topo = CartesianTopology(comm, (nr, 1); periodic=(periodic, false))
        bc   = ((periodic ? Periodic() : Reflecting(), periodic ? Periodic() : Reflecting()),
                (Repeating(), Repeating()))
        u = HaloArray(Float64, owned, 1, topo; boundary_condition=bc)
        g = cell_geometry(u, axes2; system=Cylindrical())
        @test propertynames(g) == (:r, :z, :hr, :hz)
        @test g.r isa HaloArray

        ref = cell_geometry(LocalHaloArray(Float64, (GX, GY), 1; boundary_condition=bc), axes2;
                            system=Cylindrical())
        rs  = field_storages(ref)
        gs  = field_storages(g)
        origin = interior_to_global_index(u, (1, 1))
        noncorner = (I for I in CartesianIndices(gs.r)
            if count(d -> !(1 < I[d] <= size(gs.r, d) - 1), 1:2) <= 1)   # corners are never filled
        for I in noncorner
            J = CartesianIndex(origin .+ Tuple(I) .- 1)   # ref storage index (same halo width)
            @test gs.r[I] == rs.r[J]
            @test gs.z[I] == rs.z[J]
            @test gs.hr[I] == rs.hr[J]
            @test gs.hz[I] == rs.hz[J]
        end
        # the global volume is the sum of the ranks' interior volumes
        V = sum(cell_volume(g, I) for I in CartesianIndices(interior_range(u)))
        @test MPI.Allreduce(V, +, comm) ≈ 2^2 / 2 * 2
        # the same as one block loop over the array and its geometry: global, no block number
        fill!(u, 1.0)
        @test mapreduce_block((s, gb) -> sum(I -> s[I] * cell_volume(gb, I), interior_cells(s)), +, u, g) ≈ 2^2 / 2 * 2
        # the geometry's boundary condition mirrors the topology's periodicity
        if periodic
            @test g.r.boundary_condition[1] == (Periodic(), Periodic())
        else
            @test g.r.boundary_condition[1][1] isa FunctionBC
        end
    end
end

# The global index a kernel sees must be the same however the domain is split:
# every rank maps each of its launch indices to the global cell that
# interior_to_global_index gives, with the global checkerboard colour.
@testset "MPI global_cell_index" begin
    comm = MPI.COMM_WORLD
    nr   = MPI.Comm_size(comm)
    owned = (3, 4)                        # odd extent: ranks differ in parity offset
    topo = CartesianTopology(comm, (nr, 1); periodic=(true, true))
    u = HaloArray(Float64, owned, 2, topo; boundary_condition=:periodic)
    h = halo_width(u)
    cr = CellRanges(u)
    for color in 0:1
        w = interior_cell_window(u, color)
        @test w === interior_cell_window(cr, parent(u), color)
        @test all(CartesianIndices(size(w))) do J
            is_cell_inbounds(w, J) || return true
            I = cell_index(w, J)
            g = interior_to_global_index(u, Tuple(I) .- h)
            (I in interior_cells(cr)) && global_cell_index(w, Tuple(J)) == g && global_cell_index(w, J) == g &&
                cell_coordinates(w, Tuple(J)) == Tuple(I) && mod(sum(g), 2) == color
        end
        # the colour is every owned cell of that global parity, once
        @test count(J -> is_cell_inbounds(w, J), CartesianIndices(size(w))) == sum(length, interior_cells(cr, color))
    end
    # the site number is that of the whole domain, whatever the decomposition
    sites, wfull = LinearIndices(size(u)), interior_cell_window(u; index_type=UInt32)
    @test all(J -> global_cell_linear_index(wfull, J, size(u)) == sites[global_cell_index(wfull, J)...] ==
                   sites[interior_to_global_index(u, Tuple(cell_index(wfull, J)) .- h)...], CartesianIndices(size(wfull)))
    full = interior_cell_window(u)
    mine = [global_cell_index(full, Tuple(J)) for J in CartesianIndices(size(full))]
    everyone = MPI.Allreduce(length(mine), +, comm)
    @test everyone == prod(size(u))
    @test all(g -> all(1 .<= g .<= size(u)), mine)

    # The index type of a window must hold the global index of the block,
    # not only its storage: 100 cells per rank fit in an Int8 as storage
    # (102 entries), the global index of the last cell only on the first rank.
    long = HaloArray(Float64, (100,), 1, CartesianTopology(comm, (nr,); periodic=(true,)); boundary_condition=:periodic)
    last_cell = interior_to_global_index(long, (100,))
    if last_cell[1] <= typemax(Int8)
        @test global_cell_index(interior_cell_window(long; index_type=Int8), (100,)) == last_cell
    else
        @test_throws ArgumentError interior_cell_window(long; index_type=Int8)
        @test_throws ArgumentError interior_cell_window(long, 0; index_type=Int8)
    end
    @test global_cell_index(interior_cell_window(long; index_type=Int), (100,)) == last_cell
end
