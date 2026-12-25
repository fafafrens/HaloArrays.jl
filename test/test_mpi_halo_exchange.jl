using Test
using MPI
using HaloArrays
using StaticArrays

const EXCHANGE_IMPLEMENTATIONS = (
    blocking=halo_exchange!,
    split=(ha -> begin
        start_halo_exchange!(ha)
        finish_halo_exchange!(ha)
    end),
)

function _fill_rank_pattern!(ha, rank)
    interior = interior_view(ha)
    for i in eachindex(interior)
        interior[i] = 100 * rank + i
    end
    return ha
end

function _check_periodic_1d_halo_exchange!(exchange!)
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    nranks = MPI.Comm_size(comm)

    @test nranks > 1

    topology = CartesianTopology(comm, (0,); periodic=(true,))
    halo_width_cells = 2
    local_cells = 5
    ha = HaloArray(
        Int,
        (local_cells,),
        halo_width_cells,
        topology;
        boundary_condition=((Periodic(), Periodic()),),
    )

    _fill_rank_pattern!(ha, rank)
    MPI.Barrier(comm)
    exchange!(ha)
    MPI.Barrier(comm)

    left_rank = topology.neighbors[1][1]
    right_rank = topology.neighbors[1][2]
    @test left_rank != MPI.PROC_NULL
    @test right_rank != MPI.PROC_NULL

    left_halo = collect(parent(ha)[1:halo_width_cells])
    right_halo = collect(parent(ha)[(halo_width_cells + local_cells + 1):(2 * halo_width_cells + local_cells)])
    interior = collect(interior_view(ha))

    expected_left = [100 * left_rank + local_cells - halo_width_cells + i for i in 1:halo_width_cells]
    expected_right = [100 * right_rank + i for i in 1:halo_width_cells]
    expected_interior = [100 * rank + i for i in 1:local_cells]

    @test left_halo == expected_left
    @test right_halo == expected_right
    @test interior == expected_interior

    return nothing
end

# Same 1-D periodic exchange but with an SVector cell type, to confirm a
# multi-component (array-of-structs) field survives the MPI send/recv path.
function _check_periodic_1d_svector_halo_exchange!(exchange!)
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    nranks = MPI.Comm_size(comm)

    @test nranks > 1

    topology = CartesianTopology(comm, (0,); periodic=(true,))
    halo_width_cells = 2
    local_cells = 5
    ha = HaloArray(
        SVector{2,Int},
        (local_cells,),
        halo_width_cells,
        topology;
        boundary_condition=((Periodic(), Periodic()),),
    )

    interior = interior_view(ha)
    for i in eachindex(interior)
        interior[i] = SVector(100 * rank + i, -(100 * rank + i))
    end
    MPI.Barrier(comm)
    exchange!(ha)
    MPI.Barrier(comm)

    left_rank = topology.neighbors[1][1]
    right_rank = topology.neighbors[1][2]

    left_halo = collect(parent(ha)[1:halo_width_cells])
    right_halo = collect(parent(ha)[(halo_width_cells + local_cells + 1):(2 * halo_width_cells + local_cells)])

    cell(v) = SVector(v, -v)
    expected_left = [cell(100 * left_rank + local_cells - halo_width_cells + i) for i in 1:halo_width_cells]
    expected_right = [cell(100 * right_rank + i) for i in 1:halo_width_cells]
    expected_interior = [cell(100 * rank + i) for i in 1:local_cells]

    @test left_halo == expected_left
    @test right_halo == expected_right
    @test collect(interior_view(ha)) == expected_interior

    return nothing
end

function _fill_2d_rank_pattern!(ha, rank)
    nx, ny = interior_size(ha)
    interior = interior_view(ha)
    for i in 1:nx, j in 1:ny
        interior[i, j] = 1000 * rank + 100 * i + j
    end
    return ha
end

function _check_periodic_2d_halo_exchange!(exchange!)
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    nranks = MPI.Comm_size(comm)

    @test nranks > 1

    topology = CartesianTopology(comm, (0, 0); periodic=(true, true))
    halo_width_cells = 1
    owned_dims = (4, 3)
    ha = HaloArray(
        Int,
        owned_dims,
        halo_width_cells,
        topology;
        boundary_condition=((Periodic(), Periodic()), (Periodic(), Periodic())),
    )

    _fill_2d_rank_pattern!(ha, rank)
    MPI.Barrier(comm)
    exchange!(ha)
    MPI.Barrier(comm)

    nx, ny = owned_dims
    left_rank = topology.neighbors[1][1]
    right_rank = topology.neighbors[1][2]
    down_rank = topology.neighbors[2][1]
    up_rank = topology.neighbors[2][2]

    @test collect(parent(ha)[1, 2:(ny + 1)]) == [1000 * left_rank + 100 * nx + j for j in 1:ny]
    @test collect(parent(ha)[nx + 2, 2:(ny + 1)]) == [1000 * right_rank + 100 + j for j in 1:ny]
    @test collect(parent(ha)[2:(nx + 1), 1]) == [1000 * down_rank + 100 * i + ny for i in 1:nx]
    @test collect(parent(ha)[2:(nx + 1), ny + 2]) == [1000 * up_rank + 100 * i + 1 for i in 1:nx]
    @test collect(interior_view(ha)) == [1000 * rank + 100 * i + j for i in 1:nx, j in 1:ny]

    return nothing
end

function _fill_3d_rank_pattern!(ha, rank)
    nx, ny, nz = interior_size(ha)
    interior = interior_view(ha)
    for i in 1:nx, j in 1:ny, k in 1:nz
        interior[i, j, k] = 100_000 * rank + 10_000 * i + 100 * j + k
    end
    return ha
end

function _value_3d(rank, i, j, k)
    return 100_000 * rank + 10_000 * i + 100 * j + k
end

function _check_periodic_3d_halo_exchange!(exchange!)
    comm = MPI.COMM_WORLD
    nranks = MPI.Comm_size(comm)

    @test nranks > 1

    topology = CartesianTopology(comm, (0, 0, 0); periodic=(true, true, true))
    halo_width_cells = 1
    owned_dims = (3, 2, 2)
    ha = HaloArray(
        Int,
        owned_dims,
        halo_width_cells,
        topology;
        boundary_condition=ntuple(_ -> (Periodic(), Periodic()), 3),
    )

    _fill_3d_rank_pattern!(ha, MPI.Comm_rank(comm))
    MPI.Barrier(comm)
    exchange!(ha)
    MPI.Barrier(comm)

    nx, ny, nz = owned_dims
    left_rank = topology.neighbors[1][1]
    right_rank = topology.neighbors[1][2]
    down_rank = topology.neighbors[2][1]
    up_rank = topology.neighbors[2][2]
    back_rank = topology.neighbors[3][1]
    front_rank = topology.neighbors[3][2]

    @test collect(parent(ha)[1, 2:(ny + 1), 2:(nz + 1)]) ==
        [_value_3d(left_rank, nx, j, k) for j in 1:ny, k in 1:nz]
    @test collect(parent(ha)[nx + 2, 2:(ny + 1), 2:(nz + 1)]) ==
        [_value_3d(right_rank, 1, j, k) for j in 1:ny, k in 1:nz]
    @test collect(parent(ha)[2:(nx + 1), 1, 2:(nz + 1)]) ==
        [_value_3d(down_rank, i, ny, k) for i in 1:nx, k in 1:nz]
    @test collect(parent(ha)[2:(nx + 1), ny + 2, 2:(nz + 1)]) ==
        [_value_3d(up_rank, i, 1, k) for i in 1:nx, k in 1:nz]
    @test collect(parent(ha)[2:(nx + 1), 2:(ny + 1), 1]) ==
        [_value_3d(back_rank, i, j, nz) for i in 1:nx, j in 1:ny]
    @test collect(parent(ha)[2:(nx + 1), 2:(ny + 1), nz + 2]) ==
        [_value_3d(front_rank, i, j, 1) for i in 1:nx, j in 1:ny]

    return nothing
end

function _check_exchange_implementations_agree()
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    topology = CartesianTopology(comm, (0, 0); periodic=(true, true))
    base = HaloArray(
        Int,
        (5, 4),
        1,
        topology;
        boundary_condition=((Periodic(), Periodic()), (Periodic(), Periodic())),
    )

    _fill_2d_rank_pattern!(base, rank)

    exchanged = map(values(EXCHANGE_IMPLEMENTATIONS)) do exchange!
        ha = copy(base)
        MPI.Barrier(comm)
        exchange!(ha)
        MPI.Barrier(comm)
        return ha
    end

    reference = collect(parent(first(exchanged)))
    for ha in exchanged
        @test collect(parent(ha)) == reference
    end

    return nothing
end

function _check_nonperiodic_1d_synchronize_halo_boundary_conditions()
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    nranks = MPI.Comm_size(comm)

    @test nranks > 1

    topology = CartesianTopology(comm, (0,); periodic=(false,))
    halo_width_cells = 2
    local_cells = 5
    ha = HaloArray(
        Int,
        (local_cells,),
        halo_width_cells,
        topology;
        boundary_condition=((Reflecting(), Antireflecting()),),
    )

    _fill_rank_pattern!(ha, rank)
    MPI.Barrier(comm)
    synchronize_halo!(ha)
    MPI.Barrier(comm)

    left_rank = topology.neighbors[1][1]
    right_rank = topology.neighbors[1][2]

    expected_left = if left_rank == MPI.PROC_NULL
        [100 * rank + 2, 100 * rank + 1]
    else
        [100 * left_rank + local_cells - halo_width_cells + i for i in 1:halo_width_cells]
    end
    expected_right = if right_rank == MPI.PROC_NULL
        [-(100 * rank + local_cells), -(100 * rank + local_cells - 1)]
    else
        [100 * right_rank + i for i in 1:halo_width_cells]
    end

    @test collect(parent(ha)[1:halo_width_cells]) == expected_left
    @test collect(parent(ha)[(halo_width_cells + local_cells + 1):(2 * halo_width_cells + local_cells)]) ==
        expected_right
    @test collect(interior_view(ha)) == [100 * rank + i for i in 1:local_cells]

    return nothing
end

function _check_multihaloarray_public_split_exchange_with_boundaries()
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    nranks = MPI.Comm_size(comm)

    @test nranks > 1

    topology = CartesianTopology(comm, (0,); periodic=(false,))
    local_cells = 4
    u = HaloArray(
        Int,
        (local_cells,),
        1,
        topology;
        boundary_condition=((Repeating(), Reflecting()),),
    )
    v = HaloArray(
        Int,
        (local_cells,),
        1,
        topology;
        boundary_condition=((Antireflecting(), Repeating()),),
    )
    fields = MultiHaloArray((; u, v))

    for i in 1:local_cells
        interior_view(u)[i] = 100 * rank + i
        interior_view(v)[i] = 1000 * rank + 10 * i
    end

    MPI.Barrier(comm)
    @test start_halo_exchange!(fields) === fields
    @test finish_halo_exchange!(fields) === fields
    boundary_condition!(fields)
    MPI.Barrier(comm)

    left_rank = topology.neighbors[1][1]
    right_rank = topology.neighbors[1][2]

    expected_u_left = left_rank == MPI.PROC_NULL ? 100 * rank + 1 : 100 * left_rank + local_cells
    expected_u_right = right_rank == MPI.PROC_NULL ? 100 * rank + local_cells : 100 * right_rank + 1
    expected_v_left = left_rank == MPI.PROC_NULL ? -(1000 * rank + 10) : 1000 * left_rank + 10 * local_cells
    expected_v_right = right_rank == MPI.PROC_NULL ? 1000 * rank + 10 * local_cells : 1000 * right_rank + 10

    @test parent(u)[1] == expected_u_left
    @test parent(u)[end] == expected_u_right
    @test parent(v)[1] == expected_v_left
    @test parent(v)[end] == expected_v_right
    @test collect(interior_view(u)) == [100 * rank + i for i in 1:local_cells]
    @test collect(interior_view(v)) == [1000 * rank + 10 * i for i in 1:local_cells]

    return nothing
end

function _check_haloarray_broadcast()
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)

    topology = CartesianTopology(comm, (0,); periodic=(true,))
    a = HaloArray(Float64, (4,), 1, topology; boundary_condition=((Periodic(), Periodic()),))
    b = similar(a)

    a_interior = interior_view(a)
    b_interior = interior_view(b)
    for i in eachindex(a_interior)
        a_interior[i] = rank + i
        b_interior[i] = 10 * rank + 2 * i
    end

    c = 2 .* a .+ b .+ 1
    @test c isa HaloArray
    @test collect(interior_view(c)) == [2 * (rank + i) + (10 * rank + 2 * i) + 1 for i in 1:4]

    c .= a .- b
    @test collect(interior_view(c)) == [(rank + i) - (10 * rank + 2 * i) for i in 1:4]

    MPI.Barrier(comm)
    halo_exchange!(c)
    MPI.Barrier(comm)

    left_rank = topology.neighbors[1][1]
    right_rank = topology.neighbors[1][2]
    @test parent(c)[1] == (left_rank + 4) - (10 * left_rank + 2 * 4)
    @test parent(c)[end] == (right_rank + 1) - (10 * right_rank + 2)

    return nothing
end

function _check_multihaloarray_broadcast()
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)

    topology = CartesianTopology(comm, (0,); periodic=(true,))
    u = HaloArray(Float64, (4,), 1, topology; boundary_condition=((Periodic(), Periodic()),))
    v = HaloArray(Float64, (4,), 1, topology; boundary_condition=((Periodic(), Periodic()),))

    u_interior = interior_view(u)
    v_interior = interior_view(v)
    for i in eachindex(u_interior)
        u_interior[i] = rank + i
        v_interior[i] = 100 * rank + 10 * i
    end

    fields = MultiHaloArray((; u, v))
    shifted = fields .+ 3
    @test shifted isa MultiHaloArray
    @test collect(interior_view(shifted.arrays.u)) == [rank + i + 3 for i in 1:4]
    @test collect(interior_view(shifted.arrays.v)) == [100 * rank + 10 * i + 3 for i in 1:4]

    dest = similar(fields)
    dest .= 2 .* fields
    @test collect(interior_view(dest.arrays.u)) == [2 * (rank + i) for i in 1:4]
    @test collect(interior_view(dest.arrays.v)) == [2 * (100 * rank + 10 * i) for i in 1:4]

    return nothing
end

function _check_nested_multihaloarray_broadcast()
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)

    topology = CartesianTopology(comm, (0,); periodic=(true,))
    rho = HaloArray(Float64, (4,), 1, topology; boundary_condition=((Periodic(), Periodic()),))
    q_arrays = [HaloArray(Float64, (4,), 1, topology; boundary_condition=((Periodic(), Periodic()),))
                for _ in 1:2]

    for i in eachindex(interior_view(rho))
        interior_view(rho)[i] = rank + i
    end

    for c in eachindex(q_arrays)
        interior = interior_view(q_arrays[c])
        for i in eachindex(interior)
            interior[i] = 100 * c + rank + i
        end
    end

    # a leaf beside a collection gets one axis over its 3 leaves
    q() = MultiHaloArray((; q1=q_arrays[1], q2=q_arrays[2]))
    mixed = MultiHaloArray((; rho, q=q()))
    @test size(mixed) == (3, size(rho, 1))
    rs = mixed .+ 1
    @test collect(interior_view(rs.arrays.q[2])) == [200 + rank + i + 1 for i in 1:4]
    fields = MultiHaloArray((; p=MultiHaloArray((; p1=rho, p2=copy(rho))), q=q()))
    @test size(fields) == (4, size(rho, 1))          # one field axis, also for equal field counts
    @test fields[3] === fields.q.q1
    shifted = fields .+ 4
    @test shifted isa MultiHaloArray
    @test shifted.arrays.q isa MultiHaloArray && propertynames(shifted.q) == (:q1, :q2)
    @test collect(interior_view(shifted.arrays.p[1])) == [rank + i + 4 for i in 1:4]
    @test collect(interior_view(shifted.arrays.q[1])) == [100 + rank + i + 4 for i in 1:4]
    @test collect(interior_view(shifted.arrays.q[2])) == [200 + rank + i + 4 for i in 1:4]

    dest = similar(fields)
    dest .= fields .+ shifted

    left_rank = topology.neighbors[1][1]
    right_rank = topology.neighbors[1][2]

    MPI.Barrier(comm)
    halo_exchange!(dest)
    MPI.Barrier(comm)

    @test parent(dest.arrays.p[1])[1] == 2 * (left_rank + 4) + 4
    @test parent(dest.arrays.p[1])[end] == 2 * (right_rank + 1) + 4
    for c in 1:2
        @test parent(dest.arrays.q[c])[1] == 2 * (100 * c + left_rank + 4) + 4
        @test parent(dest.arrays.q[c])[end] == 2 * (100 * c + right_rank + 1) + 4
    end
    # the gathered nested collection is nested like the collection
    g = gather_haloarray(fields)
    if is_root(fields)
        @test size(g.p.p2) == (size(rho, 1),) && size(g.q.q1) == (size(rho, 1),)
    end

    return nothing
end

function _check_haloarray_scalar_indexing()
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    nranks = MPI.Comm_size(comm)

    @test nranks > 1

    topology = CartesianTopology(comm, (0,); periodic=(true,))
    local_cells = 4
    ha = HaloArray(Int, (local_cells,), 1, topology; boundary_condition=:periodic)
    _fill_rank_pattern!(ha, rank)

    coord = topology.cart_coords[1]
    owned_global = coord * local_cells + 2
    remote_coord = mod(coord + 1, topology.dims[1])
    remote_global = remote_coord * local_cells + 1

    @test ha[owned_global] == 100 * rank + 2
    setindex!(ha, -rank - 1, owned_global)
    @test interior_view(ha)[2] == -rank - 1
    @test_throws ArgumentError ha[remote_global]
    @test_throws BoundsError ha[0]

    return nothing
end

@testset "MPI halo exchange across ranks" begin
    for (name, exchange!) in pairs(EXCHANGE_IMPLEMENTATIONS)
        @testset "1D $name" begin
            _check_periodic_1d_halo_exchange!(exchange!)
        end
        @testset "2D $name" begin
            _check_periodic_2d_halo_exchange!(exchange!)
        end
        @testset "3D $name" begin
            _check_periodic_3d_halo_exchange!(exchange!)
        end
    end
    _check_exchange_implementations_agree()
end

@testset "MPI halo exchange — SVector eltype (1D periodic)" begin
    # Every implementation, including the unsafe (raw-pointer, no-copy) buffer
    # paths: an SVector cell is isbits, so its contiguous byte layout survives
    # them all.
    for (name, exchange!) in pairs(EXCHANGE_IMPLEMENTATIONS)
        @testset "$name" begin
            _check_periodic_1d_svector_halo_exchange!(exchange!)
        end
    end
end

@testset "MPI synchronize_halo! with physical boundaries" begin
    _check_nonperiodic_1d_synchronize_halo_boundary_conditions()
    _check_multihaloarray_public_split_exchange_with_boundaries()
end

@testset "MPI broadcast over halo arrays" begin
    _check_haloarray_broadcast()
    _check_multihaloarray_broadcast()
    _check_nested_multihaloarray_broadcast()
end

@testset "MPI HaloArray scalar indexing" begin
    _check_haloarray_scalar_indexing()
end

@testset "MPI fill_from_global_indices! — correct global offsets per rank" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)

    topology = CartesianTopology(comm, (0,); periodic=(false,))
    ha = HaloArray(Int, (4,), 1, topology; boundary_condition=:repeating)

    # Each cell should receive its 1-based global index
    fill_from_global_indices!(ha) do I
        I[1]
    end

    global_start = interior_to_global_index(ha, (1,))[1]
    global_end   = interior_to_global_index(ha, (interior_size(ha, 1),))[1]
    @test collect(interior_view(ha)) == collect(global_start:global_end)
end

@testset "MPI eachindex — the global indices this rank owns" begin
    comm = MPI.COMM_WORLD
    for dims in ((0, 1), (1, 0))
        topology = CartesianTopology(comm, dims; periodic=(true, true))
        ha = HaloArray(Float64, (4, 3), 1, topology; boundary_condition=:periodic)
        fill_from_global_indices!(I -> 10I[1] + I[2], ha)
        ei = eachindex(ha)
        @test size(ei) == interior_size(ha)
        # every owned index is addressable, and the loop sees exactly this rank's cells
        @test sum(ha[I] for I in ei) == sum(interior_view(ha))
        @test first(ei) == CartesianIndex(interior_to_global_index(ha, (1, 1)))
        # the ranks' blocks tile the global shape without overlap
        n_total = MPI.Allreduce(length(ei), +, comm)
        @test n_total == length(ha)
        lo = MPI.Allreduce(first(ei)[dims[1] == 0 ? 1 : 2], min, comm)
        hi = MPI.Allreduce(last(ei)[dims[1] == 0 ? 1 : 2], max, comm)
        @test (lo, hi) == (1, size(ha, dims[1] == 0 ? 1 : 2))
    end
end

@testset "posting over an in-flight split exchange is an error" begin
    comm = MPI.COMM_WORLD
    topology = CartesianTopology(comm, (0,); periodic=(true,))
    ha = HaloArray(Float64, (4,), 1, topology; boundary_condition=((Periodic(), Periodic()),))
    rank = MPI.Comm_rank(comm)
    interior_view(ha) .= rank + 1
    start_halo_exchange!(ha)
    interior_view(ha) .= -1.0                # an edge update the in-flight sends must not see
    @test_throws ArgumentError halo_exchange!(ha)
    @test_throws ArgumentError start_halo_exchange!(ha)
    finish_halo_exchange!(ha)
    left  = mod(rank - 1, MPI.Comm_size(comm)) + 1
    right = mod(rank + 1, MPI.Comm_size(comm)) + 1
    @test parent(ha)[1] == left && parent(ha)[end] == right   # ghosts carry the packed values
    @test halo_exchange!(ha) === ha          # slots are free again
    start_halo_exchange!(ha); finish_halo_exchange!(ha)
end

@testset "finishing an exchange that was not started is an error" begin
    comm = MPI.COMM_WORLD
    topology = CartesianTopology(comm, (0,); periodic=(true,))
    ha = HaloArray(Float64, (4,), 1, topology; boundary_condition=((Periodic(), Periodic()),))
    interior_view(ha) .= 1.0
    halo_exchange!(ha)
    interior_view(ha) .= 2.0
    @test_throws ArgumentError finish_halo_exchange!(ha)     # it used to unpack the buffers of the exchange before
    @test parent(ha)[1] == 1.0 && parent(ha)[end] == 1.0     # ghosts untouched
    start_halo_exchange!(ha); finish_halo_exchange!(ha)
    @test parent(ha)[1] == 2.0 && parent(ha)[end] == 2.0
    @test_throws ArgumentError finish_halo_exchange!(ha)     # finished: nothing in progress
end

# The coupled-condition driver fills the faces at the edge of the domain and
# leaves alone the faces shared with another rank and the periodic ones.
struct _MPISwapBC <: AbstractCoupledBoundaryCondition end
function HaloArrays.apply_coupled_bc!(::_MPISwapBC, state, s::Side, d::Dim)
    a, b = eachfield(state)
    ghost_view(a, s, d) .= edge_view(b, s, d)
    ghost_view(b, s, d) .= edge_view(a, s, d)
    return nothing
end

@testset "a coupled condition fills the domain edges only" begin
    comm = MPI.COMM_WORLD
    topology = CartesianTopology(comm, (0, 1); periodic=(false, true))     # the ranks are cut along x
    nx, ny = 4, 3
    state = MultiHaloArray(HaloArray, Float64, (nx, ny), 1, topology; fields=(:a, :b),
                           boundary_condition=((:noboundary, :noboundary), (:periodic, :periodic)))
    fill_from_global_indices!(I -> (Float64(I[1] + 10I[2]), 100.0 + I[1] + 10I[2]), state)
    synchronize_halo!(state)
    a, b = eachfield(state)
    a_before = copy(parent(a))
    apply_coupled_bc!(_MPISwapBC(), state)

    rows = 2:ny+1
    first_rank = topology.cart_coords[1] == 0
    last_rank = topology.cart_coords[1] == topology.dims[1] - 1
    @test is_physical_boundary(state, Side(1), Dim(1)) == first_rank
    @test is_physical_boundary(state, Side(2), Dim(1)) == last_rank
    @test !is_physical_boundary(state, Side(1), Dim(2)) && !is_physical_boundary(state, Side(2), Dim(2))
    # low and high x: swapped from the other field at the edge of the domain, the neighbour's cells elsewhere
    @test parent(a)[1, rows] == (first_rank ? parent(b)[2, rows] : a_before[1, rows])
    @test parent(a)[nx + 2, rows] == (last_rank ? parent(b)[nx + 1, rows] : a_before[nx + 2, rows])
    first_rank || @test parent(a)[1, rows] == parent(a)[2, rows] .- 1       # the cells of the rank below
    # the periodic ghosts and the interior are untouched
    @test parent(a)[2:nx+1, :] == a_before[2:nx+1, :]
end
