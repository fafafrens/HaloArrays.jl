using Test
using MPI
using HaloArrays
using StaticArrays: SVector, SMatrix
using LinearAlgebra: dot, norm

function _periodic_bc(::Val{N}) where {N}
    return ntuple(_ -> (Periodic(), Periodic()), Val(N))
end

@testset "MPI reductions" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    nranks = MPI.Comm_size(comm)
    @test nranks > 1

    topology = CartesianTopology(comm, (0,); periodic=(true,))
    ha = HaloArray(Float64, (4,), 1, topology; boundary_condition=_periodic_bc(Val(1)))

    ha_interior = interior_view(ha)
    for i in eachindex(ha_interior)
        ha_interior[i] = rank + i / 10
    end

    local_sum = sum(interior_view(ha))
    @test mapreduce(identity, +, ha) ≈ MPI.Allreduce(local_sum, MPI.SUM, topology.cart_comm)
    @test reduce(+, ha) ≈ MPI.Allreduce(local_sum, MPI.SUM, topology.cart_comm)
    @test sum(ha) ≈ mapreduce(identity, +, ha)
    @test sum(abs2, ha) ≈ mapreduce(abs2, +, ha)
    # init= is seeded once globally, not once per rank (would over-count by
    # (nranks-1)*init across the Allreduce).
    @test mapreduce(identity, +, ha; init=1000.0) ≈ 1000.0 + mapreduce(identity, +, ha)
    @test sum(ha; init=1000.0) ≈ 1000.0 + sum(ha)
    @test maximum(ha) ≈ mapreduce(identity, max, ha)
    @test minimum(ha) ≈ mapreduce(identity, min, ha)

    # dot is a global reduction (Allreduce), consistent with norm
    wv = similar(ha)
    interior_view(wv) .= 2.0
    local_dot = sum(interior_view(ha) .* interior_view(wv))
    @test dot(ha, wv) ≈ MPI.Allreduce(local_dot, MPI.SUM, topology.cart_comm)
    @test dot(ha, ha) ≈ norm(ha)^2
    @test any(x -> x < 0, ha) == false
    @test all(x -> x >= 0, ha) == true

    u = copy(ha)
    v = similar(ha)
    v_interior = interior_view(v)
    for i in eachindex(v_interior)
        v_interior[i] = 10 * rank + i
    end
    fields = MultiHaloArray((; u, v))

    local_field_sum = sum(interior_view(u)) + sum(interior_view(v))
    @test mapreduce(identity, +, fields) ≈ MPI.Allreduce(local_field_sum, MPI.SUM, topology.cart_comm)
    @test all(x -> x >= 0, fields)
    @test any(x -> x == 1, fields)

    @test sum(fields) ≈ mapreduce(identity, +, fields)
    @test maximum(fields) ≈ mapreduce(identity, max, fields)
    @test minimum(fields) ≈ mapreduce(identity, min, fields)
end

@testset "MPI sum/mapreduce of SVector cells (static-array result)" begin
    # MPI.jl sends an AbstractArray value down its strided-buffer path, which
    # an SVector cannot serve; the library reduces static cells in an isbits
    # wrapper instead. norm/dot never hit this (their results are scalars).
    comm = MPI.COMM_WORLD
    nranks = MPI.Comm_size(comm)
    topology = CartesianTopology(comm, (0,); periodic=(true,))
    hv = HaloArray(SVector{3,Float64}, (4,), 1, topology; boundary_condition=_periodic_bc(Val(1)))
    fill!(hv, SVector(1.0, 2.0, 3.0))
    total = 4nranks .* SVector(1.0, 2.0, 3.0)
    @test sum(hv) == total
    @test mapreduce(identity, +, hv) == total
    @test mapreduce(x -> 2x, +, hv) == 2 .* total
    @test mapfoldl(identity, +, hv) == total
    @test sum(hv; init=SVector(1.0, 1.0, 1.0)) == total .+ 1
    hm = HaloArray(SMatrix{2,2,Float64,4}, (4,), 1, topology; boundary_condition=_periodic_bc(Val(1)))
    fill!(hm, SMatrix{2,2}(1.0, 2.0, 3.0, 4.0))
    @test sum(hm) == 4nranks .* SMatrix{2,2}(1.0, 2.0, 3.0, 4.0)
    @test norm(hv) ≈ sqrt(4nranks * 14)
end

@testset "MPI norm/dot on SVector cells (global scalar reduction)" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    topology = CartesianTopology(comm, (0,); periodic=(true,))
    V = SVector{3,Float64}
    ha = HaloArray(V, (4,), 1, topology; boundary_condition=_periodic_bc(Val(1)))

    hi = interior_view(ha)
    for i in eachindex(hi)
        hi[i] = SVector(rank + i / 10, 2.0, -1.0)
    end

    # each cell folds to a scalar; dot/norm Allreduce across ranks. Compare to
    # the hand-rolled global reduction of the per-rank local contributions.
    local_dot = sum(x -> dot(x, x), hi)
    @test dot(ha, ha) ≈ MPI.Allreduce(local_dot, MPI.SUM, topology.cart_comm)
    @test dot(ha, ha) isa Float64
    @test norm(ha) ≈ sqrt(dot(ha, ha))
    @test norm(ha) isa Float64
end

@testset "MPI: reductions along dimensions are refused, a profile comes from gather" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    topology = CartesianTopology(comm, (0, 0); periodic=(true, true))
    local_dims = (2, 3)

    ha = HaloArray(Int, local_dims, 1, topology; boundary_condition=_periodic_bc(Val(2)))
    fill_from_global_indices!(I -> 10 * I[1] + I[2], ha)
    fields = MultiHaloArray((; u=ha, v=copy(ha)))

    for x in (ha, fields)
        @test_throws ArgumentError sum(x; dims=1)
        @test_throws ArgumentError maximum(x; dims=2)
        @test_throws ArgumentError mapreduce(identity, +, x; dims=(1,))
        @test_throws ArgumentError mapfoldl(identity, +, x; dims=1)
    end

    # the replacement: gather (collective), reduce the Array on the root
    A = gather_haloarray(ha)
    total = sum(ha)                      # collective: every rank calls it
    if is_root(ha)
        nx, ny = size(ha)
        @test vec(sum(A; dims=1)) == [sum(10i + j for i in 1:nx) for j in 1:ny]
        @test sum(A) == total
    else
        @test A === nothing
    end
end

@testset "MPI: mapreduce_block is global" begin
    comm = MPI.COMM_WORLD
    topology = CartesianTopology(comm, (0, 0); periodic=(true, true))
    u = HaloArray(Float64, (4, 6), 1, topology; boundary_condition=:periodic)
    fill_from_global_indices!(I -> 10.0 * I[1] + I[2], u)
    A = gather_haloarray(u)                                    # collective
    total, peak, profile, nx = MPI.bcast(
        A === nothing ? nothing : (sum(A), maximum(A), vec(sum(A; dims=2)), size(A, 1)), comm)

    sum_and_max(b) = (s = 0.0; m = -Inf; for I in interior_cells(b); s += b[I]; m = max(m, b[I]); end; (s, m))
    combine(a, b) = (a[1] + b[1], max(a[2], b[2]))

    # every rank gets the value of the whole domain
    @test mapreduce_block(b -> sum_and_max(b)[1], +, u) ≈ total
    @test mapreduce_block(b -> sum_and_max(b)[2], max, u) == peak
    # a tuple with its own combining function, named or anonymous
    @test collect(mapreduce_block(sum_and_max, combine, u)) ≈ [total, peak]
    @test collect(mapreduce_block(sum_and_max, (a, b) -> (a[1] + b[1], max(a[2], b[2])), u)) ≈ [total, peak]
    @test mapreduce_block(b -> (; s=sum_and_max(b)[1]), (a, b) -> (; s=a.s + b.s), u).s ≈ total
    # a static vector and an array of partial results, with `+`
    @test mapreduce_block(b -> SVector(sum_and_max(b)[1], 1.0), +, u) ≈ SVector(total, MPI.Comm_size(comm))
    by_row = mapreduce_block(+, u) do b
        p = zeros(nx)
        for I in interior_cells(b)
            p[global_index(b, I)[1]] += b[I]
        end
        p
    end
    @test by_row ≈ profile
    # all the fields of a cell, on a collection
    fields = MultiHaloArray((; a=u, b=copy(u)))
    @test mapreduce_block(s -> sum(sum(sitevector(s, I)) for I in interior_cells(s)), +, fields) ≈ 2total
    # two arrays in one kernel
    @test mapreduce_block((a, b) -> sum(a[I] * b[I] for I in interior_cells(a)), +, u, u) ≈ dot(u, u)

    # the cell-wise reduction takes the same route for a function MPI has no operator for
    @test collect(mapreduce(x -> (x, x), combine, u)) ≈ [total, peak]
    # both routes across ranks agree, whichever this architecture uses
    x = (1.0 + MPI.Comm_rank(comm), 2.0)
    n = MPI.Comm_size(comm)
    @test collect(HaloArrays._allreduce(Val(false), x, combine, comm; iscommutative=true)) ≈ [n * (n + 1) / 2, 2.0]
    @test HaloArrays._allreduce(Val(false), x[1], +, comm; iscommutative=true) ≈
          HaloArrays._allreduce(Val(true), x[1], +, comm; iscommutative=true)
end

@testset "colored cells follow global parity across rank seams" begin
    comm = MPI.COMM_WORLD
    # Odd local extent (3): a storage-local color anchor would mislabel the
    # cells adjacent to each rank seam (the local checkerboard would repeat
    # instead of continuing). CellRanges carries the rank's global origin, so
    # colors follow the GLOBAL parity mod(sum(global_index), 2) everywhere.
    topology = CartesianTopology(comm, (0,); periodic=(false,))
    ha = HaloArray(Int, (3,), 1, topology; boundary_condition=:repeating)
    hw = halo_width(ha)
    cr = CellRanges(ha)

    owned = 0
    for color in (0, 1), sub in interior_cells(cr, color), I in sub
        g = interior_to_global_index(ha, Tuple(I) .- hw)
        @test mod(sum(g), 2) == color
        owned += 1
    end
    @test owned == 3   # every owned cell is assigned exactly one color
end

@testset "collective == (all ranks agree)" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)

    topology = CartesianTopology(comm, (0,); periodic=(true,))
    u = HaloArray(Float64, (4,), 1, topology; boundary_condition=_periodic_bc(Val(1)))
    v = HaloArray(Float64, (4,), 1, topology; boundary_condition=_periodic_bc(Val(1)))
    fill_from_global_indices!(I -> Float64(I[1]^2), u)
    fill_from_global_indices!(I -> Float64(I[1]^2), v)

    @test u == v                       # identical → true everywhere

    # ghosts must not affect equality (u synced, v stale)
    synchronize_halo!(u)
    @test u == v

    # perturb ONE interior cell on ONE rank: the generic iterate-based ==
    # would return true on every other rank; the collective == must return
    # false on ALL ranks, and agree.
    if rank == 0
        interior_view(v)[2] = -99.0
    end
    eq = (u == v)
    @test eq == false
    agreement = MPI.Allgather(eq, comm)
    @test all(==(false), agreement)
end

@testset "an array as the result of a block reduction, with an own operator" begin
    comm = MPI.COMM_WORLD
    topology = CartesianTopology(comm, (0,); periodic=(true,))
    ha = HaloArray(Float64, (4,), 1, topology; boundary_condition=_periodic_bc(Val(1)))
    fill_from_global_indices!(I -> Float64(I[1]), ha)
    n = size(ha, 1)
    # [largest smallest; cells 0] of each block, combined entry by entry
    extremes(b) = [maximum(interior_view(b)) -minimum(interior_view(b)); Float64(length(interior_view(b))) 0.0]
    result = mapreduce_block(extremes, (a, b) -> max.(a, b), ha)
    @test result == [Float64(n) -1.0; 4.0 0.0]
    @test mapreduce_block(extremes, +, ha)[2, 1] == n
end
