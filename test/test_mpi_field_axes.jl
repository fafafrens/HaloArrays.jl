using Test
using MPI
using HaloArrays
using LinearAlgebra
using StaticArrays
using Adapt

# Field axes on a HaloArray. The topology, the per-rank size and the halo
# widths are those of the grid; every rank holds all components of its cells.
# The reference is the LocalHaloArray of the whole domain, built on every rank.

@testset "field axes (HaloArray)" begin
    comm = MPI.COMM_WORLD
    function stencil!(du, u)
        foreach_block(du, u) do d, s
            e1, e2 = unit_vector(s, 1), unit_vector(s, 2)
            @inbounds for I in interior_cells(s)
                siteview(d, I) .= sitevector(s, I + e1) .- sitevector(s, I - e1) .+ 2 .* sitevector(s, I + e2) .- sitevector(s, I - e2)
            end
        end
        return du
    end
    f(I) = Float64(sum(I[d] * 10^(d - 1) for d in eachindex(I)))
    for (lead, trail) in (((3,), ()), ((), (3,)), ((2,), (3,)), ((2, 2), ())), bc in (:periodic, ((Reflecting(), Repeating()), (Extrapolation(2), Antireflecting())))
        kw = (; leading_axes=lead, trailing_axes=trail)
        per = bc === :periodic
        topo = CartesianTopology(comm, (0, 0); periodic=(per, per))
        pd = topo.dims
        u = HaloArray(Float64, (8, 12) .÷ pd, (2, 1), topo; kw..., boundary_condition=bc)
        loc = LocalHaloArray(Float64, (8, 12), (2, 1); kw..., boundary_condition=bc)
        @test size(u) == size(loc) && field_axes(u) === (lead, trail) && halo_width(u) === (2, 1)
        fill_from_global_indices!(f, u); fill_from_global_indices!(f, loc)
        synchronize_halo!(u); synchronize_halo!(loc)
        du, dl = stencil!(similar(u), u), stencil!(similar(loc), loc)
        @test field_axes(du) === (lead, trail)
        @test sum(u) ≈ sum(loc) && norm(du) ≈ norm(dl) && dot(u, du) ≈ dot(loc, dl)
        w = similar(u); w .= u .+ 2 .* du
        G = gather_haloarray(w)
        is_root(u) && @test G == gather_haloarray(loc) .+ 2 .* gather_haloarray(dl)
        r(u) = (synchronize_halo!(u); nothing); k(d, u) = (stencil!(d, u); nothing); r(u); k(du, u)
        @test (@allocated r(u)) == 0 && (@allocated k(du, u)) == 0
        # one entry by its global index, on the rank that owns it; the topology of the array is per storage dimension
        @test ndims(u.topology) == ndims(u) && u.topology.cart_comm === topo.cart_comm
        A = Adapt.adapt(Array, u); @test field_axes(A) === (lead, trail) && parent(A) == parent(u)
        # the geometry is that of the grid, on the grid topology the array was built on
        g = cell_geometry(u, (UniformAxis(0.0, 2.0), EdgeAxis(collect(range(0.0, 3.0; length=13)))))
        @test field_axes(g.x) === ((), ()) && g.x.topology.dims === topo.dims && size(g.x) == (8, 12)
        ones_like = similar(u); fill!(ones_like, 1.0)
        volume = mapreduce_block((s, gb) -> sum(I -> cell_volume(gb, I) * sum(sitevector(s, I)), interior_cells(s)), +, ones_like, g)
        @test volume ≈ 6.0 * prod(lead) * prod(trail)
        gl = cell_geometry(loc, (UniformAxis(0.0, 2.0), EdgeAxis(collect(range(0.0, 3.0; length=13)))))
        Gy = gather_haloarray(g.y); is_root(u) && @test Gy == gather_haloarray(gl.y)
        # a linear window: the same stencil through the linear index of the cell
        dw = similar(u)
        foreach_block(dw, u) do d, s
            w = interior_cell_window(s); st = cell_strides(w)
            @inbounds for J in CartesianIndices(size(w))
                i = cell_linear_index(w, J)
                siteview(d, i) .= sitevector(s, i + st[1]) .- sitevector(s, i - st[1]) .+ 2 .* sitevector(s, i + st[2]) .- sitevector(s, i - st[2])
            end
        end
        @test interior_view(dw) == interior_view(du)
    end

    # A collection of arrays with field axes: each field its own components, one grid.
    @testset "a collection of arrays with field axes" begin
        topo = CartesianTopology(comm, (0, 0); periodic=(true, true))
        topo_loc = CartesianTopology(MPI.COMM_SELF, (1, 1); periodic=(true, true))
        build(topology, size) = MultiHaloArray((;
            c=HaloArray(Float64, size, 1, topology; leading_axes=3, boundary_condition=:periodic),
            w=HaloArray(Float64, size, 1, topology; trailing_axes=2, boundary_condition=:periodic),
            q=HaloArray(Float64, size, 1, topology; boundary_condition=:periodic)))
        u = build(topo, (6, 4)); loc = build(topo_loc, (6, 4) .* topo.dims)
        for x in (u, loc)
            foreach(a -> fill_from_global_indices!(f, a), eachfield(x))
            synchronize_halo!(x)
        end
        @test size(u) == size(loc) == (3 + 2 + 1, ((6, 4) .* topo.dims)...)
        # filled as a collection: the index is that of the grid, on every rank
        fu, fl = zero(u), zero(loc)
        per_cell(I) = (SVector(I[1], I[2], I[1] * I[2]), I[1] - I[2], 7)
        fill_from_global_indices!(per_cell, fu); fill_from_global_indices!(per_cell, fl)
        Gf = gather_haloarray(fu)
        is_root(u) && @test all(k -> Gf[k] == interior_view(fl[k]), 1:3)
        @test sum(fu) ≈ sum(fl)
        @test field_axes(u) == (c=((3,), ()), w=((), (2,)), q=((), ()))
        @test sum(u) ≈ sum(loc) && norm(u) ≈ norm(loc) && dot(u, u) ≈ dot(loc, loc)
        function kernel!(out, state)
            foreach_block(out, state) do d, s
                e1, e2 = unit_vector(s, 1), unit_vector(s, 2)
                @inbounds for I in interior_cells(s)
                    siteview(d.c, I) .= sitevector(s.c, I + e1) .- sitevector(s.c, I - e2)
                    siteview(d.w, I) .= s.q[I + e2] .* sitevector(s.w, I - e1)
                    d.q[I] = sum(sitevector(s.c, I)) + sum(sitevector(s.w, I))
                end
            end
            return out
        end
        du = kernel!(zero(u), u); dl = kernel!(zero(loc), loc)
        @test sum(du) ≈ sum(dl) && norm(du) ≈ norm(dl)
        G = gather_haloarray(du)
        is_root(u) && @test all(k -> G[k] == interior_view(dl[k]), 1:3)
        profile = mapreduce_slices((s, I) -> sum(sitevector(s.c, I)) * s.q[I], +, u; dims=2)
        @test profile ≈ mapreduce_slices((s, I) -> sum(sitevector(s.c, I)) * s.q[I], +, loc; dims=2)
        path = joinpath(mktempdir(), "collection")          # one directory for the ranks of this run
        path = MPI.bcast(path, comm)
        save_blocks(path, du); back = zero(du); load_blocks!(back, path)
        @test back == du
    end

    @testset "what is refused" begin
        topo = CartesianTopology(comm, (0, 0); periodic=(true, true))
        @test_throws ArgumentError HaloArray(Float64, (4, 4), 1, topo; leading_axes=0)
        @test_throws DimensionMismatch HaloArray(zeros(3, 6, 6), 1, topo, :periodic; leading_axes=2)
        u = HaloArray(zeros(3, 6, 6), 1, topo, :periodic; leading_axes=3)
        @test field_axes(u) === ((3,), ()) && interior_size(u) == (3, 4, 4)
        @test occursin("field axes: leading (3,), trailing ()", sprint(show, u))
    end
end

# One condition per component on the physical faces; the other faces are
# exchanged. The reference is the LocalHaloArray of the whole domain.
@testset "PerComponent on a HaloArray" begin
    comm = MPI.COMM_WORLD
    wall = PerComponent(Repeating(), Antireflecting(), Extrapolation(1))
    side = PerComponent(Reflecting(), Repeating(), Antireflecting())
    f(I) = Float64(sum(I[d] * 10^(d - 1) for d in eachindex(I)))
    function stencil!(du, u)
        foreach_block(du, u) do d, s
            e1, e2 = unit_vector(s, 1), unit_vector(s, 2)
            @inbounds for I in interior_cells(s)
                siteview(d, I) .= sitevector(s, I + e1) .- 2 .* sitevector(s, I - e1) .+ 3 .* sitevector(s, I + e2) .- sitevector(s, I - e2)
            end
        end
        return du
    end
    for kw in ((; leading_axes=(3,)), (; trailing_axes=(3,))), bc in (((wall, side), (side, wall)), ((wall, wall), (:periodic, :periodic)))
        topo = CartesianTopology(comm, (0, 0); periodic=(false, bc[2][1] === :periodic))
        u = HaloArray(Float64, (8, 12) .÷ topo.dims, (2, 1), topo; kw..., boundary_condition=bc)
        loc = LocalHaloArray(Float64, (8, 12), (2, 1); kw..., boundary_condition=bc)
        fill_from_global_indices!(f, u); fill_from_global_indices!(f, loc)
        synchronize_halo!(u); synchronize_halo!(loc)
        G = gather_haloarray(stencil!(similar(u), u))
        is_root(u) && @test G == gather_haloarray(stencil!(similar(loc), loc))
        r(u) = (synchronize_halo!(u); nothing); r(u)
        @test (@allocated r(u)) == 0
    end
    topo = CartesianTopology(comm, (0, 0); periodic=(false, false))
    @test_throws ArgumentError HaloArray(Float64, (4, 4), 1, topo; leading_axes=(2,), boundary_condition=wall)
end

# A coupled condition names a direction of the grid: with leading field axes
# the faces at the edge of the domain are filled along every grid direction,
# the faces shared with another rank keep the neighbour's cells.
struct _AxesSwapBC <: AbstractCoupledBoundaryCondition end
function HaloArrays.apply_coupled_bc!(::_AxesSwapBC, state, s::Side, d::Dim)
    a, b = eachfield(state)
    ghost_view(a, s, d) .= edge_view(b, s, d)
    ghost_view(b, s, d) .= edge_view(a, s, d)
    return nothing
end
@testset "a coupled condition on fields with field axes" begin
    comm = MPI.COMM_WORLD
    function grid_ghosts(x, g, side)          # the ghost layers of grid direction g, owned cells elsewhere
        lead, w, p = length(field_axes(x)[1]), halo_width(x), parent(x)
        view(p, ntuple(ndims(p)) do k
            1 <= k - lead <= length(w) || return Colon()
            n, h = size(p, k), w[k - lead]
            k - lead == g ? (side == 1 ? (1:h) : (n-h+1:n)) : (h+1:n-h)
        end...)
    end
    for kw in ((; leading_axes=(3,)), (; leading_axes=(2, 3)), (; trailing_axes=(3,)), (; leading_axes=(2,), trailing_axes=(3,)))
        topo = CartesianTopology(comm, (0, 0); periodic=(false, false))
        make() = HaloArray(Float64, (4, 6), (2, 1), topo; kw..., boundary_condition=:noboundary)
        a, b = make(), make()
        fill!(a, 1.0); fill!(b, 2.0)
        state = MultiHaloArray((; a, b))
        synchronize_halo!(state)
        apply_coupled_bc!(_AxesSwapBC(), state)
        for g in 1:2, side in 1:2
            edge = topo.cart_coords[g] == (side == 1 ? 0 : topo.dims[g] - 1)
            @test is_physical_boundary(state, Side(side), Dim(g)) == edge
            @test all(==(edge ? 2.0 : 1.0), grid_ghosts(a, g, side))
            @test all(==(edge ? 1.0 : 2.0), grid_ghosts(b, g, side))
        end
    end
end
