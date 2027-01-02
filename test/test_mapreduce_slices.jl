using Test
using HaloArrays
using StaticArrays

# `mapreduce_slices`: a reduction that keeps some directions of the grid. The
# reference is the same reduction of the gathered array.

_cellvalue(s, I) = s[I]
_slices_into!(out, u, d) = (mapreduce_slices!(out, _cellvalue, +, u; dims=d); nothing)

@testset "mapreduce_slices" begin
    @testset "one block and chunks ($chunks)" for chunks in (1, 4)
        u = LocalHaloArray(Float64, (12, 10, 8), 1; boundary_condition=:periodic, chunks, thread_backend=SerialBackend())
        fill_from_global_indices!(I -> I[1] + 10.0 * I[2] + 100.0 * I[3], u)
        A = gather_haloarray(u)
        for d in 1:3                                                    # one kept direction: a profile
            @test mapreduce_slices(_cellvalue, +, u; dims=d) ≈ vec(sum(A; dims=Tuple(setdiff(1:3, d))))
        end
        @test mapreduce_slices(_cellvalue, +, u; dims=(1, 2)) ≈ dropdims(sum(A; dims=3); dims=3)       # a plane
        @test mapreduce_slices(_cellvalue, +, u; dims=(3, 1)) ≈ permutedims(dropdims(sum(A; dims=2); dims=2))
        @test mapreduce_slices(_cellvalue, +, u; dims=(1, 2, 3)) == A                                   # nothing removed
        @test mapreduce_slices(_cellvalue, max, u; dims=1, init=-Inf) == vec(maximum(A; dims=(2, 3)))
        @test mapreduce_slices(_cellvalue, min, u; dims=3, init=Inf) == vec(minimum(A; dims=(1, 2)))

        # several observables per slice, and a neighbour
        p = mapreduce_slices((s, I) -> SVector(s[I], s[I]^2), +, u; dims=1)
        @test p isa Vector{SVector{2,Float64}}
        @test p ≈ [SVector(sum(A[i, :, :]), sum(abs2, A[i, :, :])) for i in 1:12]
        synchronize_halo!(u)
        nb = mapreduce_slices(+, u; dims=1) do s, I
            s[I] * s[I + unit_vector(s, 2)]
        end
        @test nb ≈ [sum(A[i, :, :] .* circshift(A[i, :, :], (-1, 0))) for i in 1:12]
        # the position: a weight of the global transverse coordinate
        w = mapreduce_slices((s, I) -> s[I] * global_index(s, I)[2], +, u; dims=1)
        @test w ≈ [sum(A[i, y, z] * y for y in 1:10, z in 1:8) for i in 1:12]

        # a predicate counts: the values accumulate in the type `op` gives them
        count = mapreduce_slices((s, I) -> s[I] > 500, +, u; dims=3)
        @test count isa Vector{Int} && count == [sum(>(500), A[:, :, k]) for k in 1:8]
        @test mapreduce_slices((s, I) -> Int8(1), +, u; dims=1) == fill(Int8(80), 12)
        @test eltype(mapreduce_slices((s, I) -> round(Int, s[I]), max, u; dims=1, init=-Inf)) == Float64

        # in place, in a wider type than the cells
        out = zeros(BigFloat, 12)
        @test mapreduce_slices!(out, _cellvalue, +, u; dims=1) === out
        @test out == vec(sum(big.(A); dims=(2, 3)))

        @test_throws ArgumentError mapreduce_slices(_cellvalue, max, u; dims=1)          # no neutral element without init
        @test_throws ArgumentError mapreduce_slices(_cellvalue, +, u; dims=4)
        @test_throws ArgumentError mapreduce_slices(_cellvalue, +, u; dims=(1, 1))
        @test_throws DimensionMismatch mapreduce_slices!(zeros(3), _cellvalue, +, u; dims=1)
        @test_throws ArgumentError mapreduce_slices((s, I) -> I[1] > 2 ? 1 : 1.0, +, u; dims=1)   # not inferred
    end

    @testset "no allocation in place" begin
        u = LocalHaloArray(Float64, (12, 10, 8), 1; boundary_condition=:periodic)
        c = LocalHaloArray(Float64, (12, 10, 8), 1; boundary_condition=:periodic, chunks=4, thread_backend=SerialBackend())
        fill!(u, 1.0); fill!(c, 1.0)
        out1, out3 = zeros(12), zeros(8)
        _slices_into!(out1, u, 1); _slices_into!(out3, u, 3); _slices_into!(out3, c, 3)
        @test @allocated(_slices_into!(out1, u, 1)) == 0
        @test @allocated(_slices_into!(out3, u, 3)) == 0
        @test @allocated(_slices_into!(out3, c, 3)) == 0                # chunks own their slices of the last dimension
        @test out1 == fill(80.0, 12) && out3 == fill(120.0, 8)
    end

    @testset "collections, several arrays, field axes" begin
        s2 = MultiHaloArray(LocalHaloArray, Float32, (16, 12), 1; fields=(:a, :b), boundary_condition=:periodic)
        fill_from_global_indices!(I -> (I[1], 2 * I[2]), s2)
        q = mapreduce_slices((s, I) -> sitevector(s, I), +, s2; dims=1)
        @test q == [SVector{2,Float32}(12 * i, 2 * sum(1:12)) for i in 1:16]
        @test mapreduce_slices((s, I) -> s.a[I] * s.b[I], +, s2; dims=2) == [2f0 * j * sum(1:16) for j in 1:12]

        a = LocalHaloArray(Float64, (6, 5), 1; boundary_condition=:periodic)
        b = LocalHaloArray(Float64, (6, 5), 2; boundary_condition=:periodic)
        fill_from_global_indices!(I -> I[1], a)
        fill_from_global_indices!(I -> I[2], b)
        @test mapreduce_slices((x, y, I) -> x[I] * y[I], +, a, similar(a) .= 2; dims=1) == [10.0 * i for i in 1:6]
        @test_throws DimensionMismatch mapreduce_slices((x, y, I) -> x[I] * y[I], +, a, b; dims=1)    # different halo widths

        f = LocalHaloArray(Float64, (6, 5), 1; leading_axes=(3,), boundary_condition=:periodic)
        fill_from_global_indices!(I -> I[1] + 10 * I[2], f)                # I = (component, x, y)
        t = mapreduce_slices((s, I) -> sitevector(s, I), +, f; dims=2)     # dims counts grid dimensions
        @test t == [SVector{3}(ntuple(m -> 6.0 * m + 10 * sum(1:6), 3)) for _ in 1:5]
    end

    # `mapreduce_local_slices!`: the cells of this rank into a plain array of
    # numbers, the components of a value first. On one rank the slices are those
    # of the whole domain, so `mapreduce_slices` is the reference.
    @testset "mapreduce_local_slices! (chunks = $chunks, $(nameof(typeof(backend))))" for (chunks, backend) in
            ((1, SerialBackend()), (3, SerialBackend()), (3, ThreadsBackend()), (8, ThreadsBackend()))
        u = LocalHaloArray(Float64, (12, 10, 8), 1; boundary_condition=:periodic, chunks, thread_backend=backend)
        fill_from_global_indices!(I -> I[1] + 10.0 * I[2] + 100.0 * I[3] + 0.5, u)
        synchronize_halo!(u)
        obs(s, I) = (v = s[I]; SVector(v, v * v, v * s[I + unit_vector(s, 2)]))
        for dims in (1, 2, 3, (1, 2), (3, 1), (2, 3), (1, 2, 3), ())
            kept = map(d -> size(u, d), Tuple(dims))
            out = fill(NaN, 3, kept...)                                   # overwritten
            @test mapreduce_local_slices!(out, obs, +, u; dims) === out
            @test reinterpret(reshape, SVector{3,Float64}, out) ≈ mapreduce_slices(obs, +, u; dims)
            one = fill(NaN, kept...)                                      # a number adds no dimension
            @test mapreduce_local_slices!(one, _cellvalue, +, u; dims) ≈ mapreduce_slices(_cellvalue, +, u; dims)
            @test mapreduce_local_slices!(one, _cellvalue, max, u; dims, init=-Inf) == mapreduce_slices(_cellvalue, max, u; dims, init=-Inf)
        end
        tensor = zeros(2, 2, 12)                                          # a static matrix keeps its shape
        mapreduce_local_slices!(tensor, (s, I) -> SMatrix{2,2}(1.0, 2.0, 3.0, s[I]), +, u; dims=1)
        @test tensor[:, :, 4] ≈ [80.0 240.0; 160.0 sum(interior_view(u)[4, :, :])]
    end

    @testset "mapreduce_local_slices!: types, collections, refusals" begin
        u = LocalHaloArray(Float32, (12, 10, 8), 1; boundary_condition=:periodic)
        fill!(u, 0.1f0)
        # accumulated in the type of the value (here of `init`), converted when stored
        wide = zeros(Float64, 12)
        mapreduce_local_slices!(wide, _cellvalue, +, u; dims=1, init=0.0)
        narrow = zeros(Float32, 12)
        mapreduce_local_slices!(narrow, _cellvalue, +, u; dims=1)
        @test wide ≈ fill(80 * Float64(0.1f0), 12) && wide != narrow && narrow ≈ wide
        counts = zeros(Int, 8)
        @test mapreduce_local_slices!(counts, (s, I) -> s[I] > 0, +, u; dims=3) == fill(120, 8)

        c = MultiHaloArray(LocalHaloArray, Float32, (16, 12), 1; fields=(:a, :b), boundary_condition=:periodic)
        fill_from_global_indices!(I -> (I[1], 2 * I[2]), c)
        out = zeros(Float32, 2, 16)
        mapreduce_local_slices!(out, (s, I) -> sitevector(s, I), +, c; dims=1)
        @test out == [m == 1 ? 12f0 * i : 2f0 * sum(1:12) for m in 1:2, i in 1:16]
        f = LocalHaloArray(Float64, (6, 5), 1; leading_axes=(3,), boundary_condition=:periodic)
        fill_from_global_indices!(I -> I[1] + 10 * I[2], f)
        axis = zeros(3, 5)
        mapreduce_local_slices!(axis, (s, I) -> sitevector(s, I), +, f; dims=2)
        @test axis == [6.0 * m + 10 * sum(1:6) for m in 1:3, _ in 1:5]

        @test_throws DimensionMismatch mapreduce_local_slices!(zeros(12), (s, I) -> SVector(s[I], s[I]), +, u; dims=1)   # the components are missing
        @test_throws DimensionMismatch mapreduce_local_slices!(zeros(10), _cellvalue, +, u; dims=1)
        @test_throws ArgumentError mapreduce_local_slices!(zeros(12), _cellvalue, max, u; dims=1)                       # no neutral element
        @test_throws ArgumentError mapreduce_local_slices!(zeros(12), (s, I) -> (s[I], 1), +, u; dims=1)                 # not numbers
    end
end
