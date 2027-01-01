using Test
using HaloArrays
using LinearAlgebra: dot, norm, axpy!, axpby!, rmul!, lmul!

@testset "Local reductions, on one block and in chunks" begin
    local_u = LocalHaloArray(Int, (4,), 1; boundary_condition=:repeating)
    local_v = similar(local_u)
    interior_view(local_u) .= [1, 2, 3, 4]
    interior_view(local_v) .= [10, 20, 30, 40]

    @test mapreduce(identity, +, local_u) == 10
    @test reduce(+, local_u) == 10
    @test sum(local_u) == 10
    # dot is a two-argument reduction over owned cells
    @test dot(local_u, local_v) == dot([1, 2, 3, 4], [10, 20, 30, 40])   # 300
    @test dot(local_u, local_u) == sum(abs2, interior_view(local_u))
    @test sum(abs2, local_u) == 30

    # `dot` forwards to the interior dot, so its allocation must NOT scale with
    # the interior size (the old `mapreduce(dot, +, x, y)` materialized a full
    # interior-sized array — O(N) per call, in every Krylov inner loop).
    dot_alloc(n) = (a = LocalHaloArray(Float64, (n,), 1; boundary_condition=:periodic);
                    b = similar(a); fill!(a, 1.0); fill!(b, 2.0);
                    dot(a, b); @allocated dot(a, b))
    @test dot_alloc(16) == dot_alloc(16_000)
    @test maximum(local_u) == 4
    @test minimum(local_u) == 1
    @test mapfoldl(abs2, +, local_u) == 30
    @test mapfoldr(abs2, +, local_u) == 30
    @test mapreduce((x, y) -> x * y, +, local_u, local_v) == 300
    @test mapreduce(x -> x[1] * x[2], +, zip(local_u, local_v)) == 300
    @test all(x -> x > 0, local_u)
    @test any(x -> x == 3, local_u)

    local_fields = MultiHaloArray((; u=local_u, v=local_v))
    @test mapreduce(identity, +, local_fields) == 110
    @test sum(local_fields) == 110
    @test maximum(local_fields) == 40
    @test minimum(local_fields) == 1
    # `norm` on a collection combines per-field norms (each already global); it must
    # NOT fall through to Base's generic `norm`, which iterates the collection's
    # scalar AbstractArray interface and allocates O(N) per call (Krylov hot path).
    @test norm(local_fields) ≈ sqrt(sum(abs2, [1, 2, 3, 4, 10, 20, 30, 40]))   # √3030
    @test norm(local_fields, Inf) == 40
    @test norm(local_fields, 1) == sum(abs, [1, 2, 3, 4, 10, 20, 30, 40])
    norm_alloc(n) = (a = LocalHaloArray(Float64, (n,), 1; boundary_condition=:periodic);
                     b = similar(a); fill!(a, 1.0); fill!(b, 2.0);
                     c = MultiHaloArray((; a, b)); norm(c); @allocated norm(c))
    @test norm_alloc(16) == norm_alloc(16_000)
    @test mapfoldl(identity, +, local_fields) == 110
    @test mapfoldr(identity, +, local_fields) == 110
    @test all(x -> x > 0, local_fields)
    @test any(x -> x == 40, local_fields)

    # Single-collection reductions fold over the fields directly (no intermediate
    # results container), so allocation is independent of the field count.
    sum_alloc(n) = (c = MultiHaloArray(LocalHaloArray, Float64, (8,), 1;
                                       fields=ntuple(k -> Symbol(:f, k), n), boundary_condition=:periodic);
                    fill!(c, 1.0); sum(c); @allocated sum(c))
    @test sum_alloc(2) == sum_alloc(16)

    # the same reductions over the chunks of one storage, on threads
    chunked_u = LocalHaloArray(Int, (6,), 1; boundary_condition=:repeating, chunks=2, thread_backend=ThreadsBackend())
    chunked_v = similar(chunked_u)
    interior_view(chunked_u) .= [1, 2, 3, 4, 5, 6]
    interior_view(chunked_v) .= [10, 20, 30, 40, 50, 60]

    @test mapreduce(identity, +, chunked_u) == 21
    @test @inferred(mapreduce(identity, +, chunked_u)) == 21
    @test reduce(+, chunked_u) == 21
    @test sum(chunked_u) == 21
    @test sum(abs2, chunked_u) == 91
    @test maximum(chunked_u) == 6
    @test minimum(chunked_u) == 1
    @test mapfoldl(abs2, +, chunked_u) == 91
    @test mapfoldr(abs2, +, chunked_u) == 91
    @test mapreduce((x, y) -> x * y, +, chunked_u, chunked_v) == 910
    @test @inferred(mapreduce((x, y) -> x * y, +, chunked_u, chunked_v)) == 910
    @test mapreduce(x -> x[1] * x[2], +, zip(chunked_u, chunked_v)) == 910
    @test all(x -> x > 0, chunked_u)
    @test any(x -> x == 6, chunked_u)

    chunked_fields = MultiHaloArray((; u=chunked_u, v=chunked_v))
    @test mapreduce(identity, +, chunked_fields) == 231
    @test @inferred(mapreduce(identity, +, chunked_fields)) == 231
    @test sum(chunked_fields) == 231
    @test maximum(chunked_fields) == 60
    @test minimum(chunked_fields) == 1
    @test mapfoldl(identity, +, chunked_fields) == 231
    @test mapfoldr(identity, +, chunked_fields) == 231
    @test all(x -> x > 0, chunked_fields)
    @test any(x -> x == 60, chunked_fields)

    @testset "reductions along dimensions are refused: $(nameof(typeof(x)))" for x in
            (local_u, chunked_u, local_fields, chunked_fields)
        # Removed in 0.19: every `dims=` form reaches one refusal, not a Base
        # fallback that scalar-indexes a block or returns a local result.
        err = try sum(x; dims=1) catch e; e end
        @test err isa ArgumentError
        @test occursin("gather_haloarray", err.msg) && occursin("mapreduce_block", err.msg)
        @test_throws ArgumentError sum(abs2, x; dims=1)
        @test_throws ArgumentError maximum(x; dims=1)
        @test_throws ArgumentError minimum(x; dims=(1,))
        @test_throws ArgumentError prod(x; dims=1)
        @test_throws ArgumentError extrema(x; dims=1)
        @test_throws ArgumentError any(>(0), x; dims=1)
        @test_throws ArgumentError all(>(0), x; dims=1)
        @test_throws ArgumentError count(>(0), x; dims=1)
        @test_throws ArgumentError mapreduce(identity, +, x; dims=1)
        @test_throws ArgumentError mapreduce(identity, +, x; dims=:)
        @test_throws ArgumentError mapfoldl(identity, +, x; dims=1)
        @test_throws ArgumentError mapfoldr(identity, +, x; dims=1)
        @test_throws ArgumentError mapreduce(+, +, x, x; dims=1)
    end
    # what replaces it: reduce the gathered array
    @test sum(gather_haloarray(chunked_u)) == sum(chunked_u) == 21
    # ... or accumulate the profile per block (what scales on MPI: the reduction
    # is global, see test_reduce.jl)
    @testset "profile through mapreduce_block: $(nameof(typeof(w)))" for w in (
            LocalHaloArray(Float64, (6, 4), 1; boundary_condition=:periodic),
            LocalHaloArray(Float64, (6, 4), 1; boundary_condition=:periodic, chunks=2, thread_backend=ThreadsBackend()))
        fill_from_global_indices!(I -> 10.0 * I[1] + I[2], w)
        profile = mapreduce_block(+, w) do b
            p = zeros(size(w, 1))
            for I in interior_cells(b)
                p[global_index(b, I)[1]] += b[I]
            end
            p
        end
        @test profile == vec(sum(gather_haloarray(w); dims=2))
    end

    @testset "in-place BLAS-1 vector ops (axpy!/axpby!/lmul!/rmul!)" begin
        # These let Krylov.jl and other LinearAlgebra iterative solvers run on
        # halo arrays without scalar-indexing fallbacks; interior-only via broadcast.
        mk(v) = (a = LocalHaloArray(Float64, (4,), 1; boundary_condition=:periodic);
                 interior_view(a) .= v; a)
        x = mk([1.0, 2, 3, 4]); y = mk([10.0, 20, 30, 40])
        axpy!(2.0, x, y)
        @test collect(interior_view(y)) == [12.0, 24, 36, 48]
        @test collect(interior_view(x)) == [1.0, 2, 3, 4]           # x untouched
        lmul!(0.5, x)
        @test collect(interior_view(x)) == [0.5, 1.0, 1.5, 2.0]
        rmul!(x, 4.0)
        @test collect(interior_view(x)) == [2.0, 4.0, 6.0, 8.0]
        z = mk([1.0, 1, 1, 1]); axpby!(2.0, mk([1.0, 2, 3, 4]), 10.0, z)
        @test collect(interior_view(z)) == [12.0, 14, 16, 18]

        # On a dense Array parent these take a contiguous @simd path (not the strided
        # interior-view broadcast), so per-call allocation must be independent of the
        # vector length — a regression to a temp-allocating form would scale with N.
        blas1_alloc(op!, n) = (a = LocalHaloArray(Float64, (n,), 1; boundary_condition=:periodic);
                               b = LocalHaloArray(Float64, (n,), 1; boundary_condition=:periodic);
                               fill!(a, 1.0); fill!(b, 2.0); op!(a, b); @allocated op!(a, b))
        @test blas1_alloc((a, b) -> axpy!(2.0, a, b), 8)  == blas1_alloc((a, b) -> axpy!(2.0, a, b), 8000)
        @test blas1_alloc((a, b) -> axpby!(2.0, a, 0.5, b), 8) == blas1_alloc((a, b) -> axpby!(2.0, a, 0.5, b), 8000)
        @test blas1_alloc((a, _) -> rmul!(a, 2.0), 8)     == blas1_alloc((a, _) -> rmul!(a, 2.0), 8000)

        # the same operations in chunks, on threads
        cx = LocalHaloArray(Float64, (6,), 1; boundary_condition=:repeating, chunks=2, thread_backend=ThreadsBackend())
        cy = similar(cx)
        fill!(cx, 1.0); fill!(cy, 2.0)
        axpy!(3.0, cx, cy)
        @test all(==(5.0), interior_view(cy))
        lmul!(2.0, cy); rmul!(cy, 0.5); axpby!(1.0, cx, 2.0, cy)
        @test all(==(11.0), interior_view(cy))
    end

    @testset "contiguous-aware interior sum/dot/norm (SIMD over padded parent)" begin
        # sum/dot/norm reduce over the raw `parent` (looping trailing cartesian
        # indices, @simd on the contiguous leading dim) instead of the strided
        # interior_view — ~5× faster. This guards the `p[i, J]` index logic across
        # shapes/eltypes the 1-D Int tests above don't cover: non-square 2-D, 3-D,
        # and complex (dot conjugates the first argument).
        for (T, dims) in ((Float64, (31, 17)), (Float64, (8, 9, 10)),
                          (Float64, (50,)), (ComplexF64, (16, 16)))
            u = LocalHaloArray(T, dims, 1; boundary_condition=:periodic)
            v = LocalHaloArray(T, dims, 1; boundary_condition=:periodic)
            interior_view(u) .= rand(T, dims)
            interior_view(v) .= rand(T, dims)
            iu = vec(collect(interior_view(u)))
            iv = vec(collect(interior_view(v)))
            @test sum(u)    ≈ sum(iu)
            @test dot(u, v) ≈ dot(iu, iv)          # conj(iu)·iv reference
            @test norm(u)   ≈ norm(iu)
            @test norm(u, 1)   ≈ norm(iu, 1)
            @test norm(u, Inf) ≈ norm(iu, Inf)
        end
    end

    @testset "dots!: j inner products, one reduction" begin
        # Must equal j separate dot calls on every backend, and leave h[j+1:end] alone.
        for (T, dims) in ((Float64, (12, 7)), (ComplexF64, (9, 8)))
            for u in Any[LocalHaloArray(T, dims, 1; boundary_condition=:periodic),
                         LocalHaloArray(T, dims, 1; boundary_condition=:periodic, chunks=3, thread_backend=ThreadsBackend())]
                j = 5
                V = [similar(u) for _ in 1:j+1]
                for v in V; fill_from_global_indices!(I -> rand(T), v); end
                w = similar(u); fill_from_global_indices!(I -> rand(T), w)
                h = fill(T(NaN), j + 2)
                @test dots!(h, V, w, j) === h
                @test h[1:j] ≈ [dot(V[i], w) for i in 1:j]
                @test all(isnan, h[j+1:end])
                # generic fallback (a collection) agrees too
                m = MultiHaloArray(LocalHaloArray, T, dims, 1; fields=(:a, :b), boundary_condition=:periodic)
                Vm = [copy(m) for _ in 1:j]
                for v in Vm; for f in eachfield(v); fill_from_global_indices!(I -> rand(T), f); end; end
                wm = copy(m); for f in eachfield(wm); fill_from_global_indices!(I -> rand(T), f); end
                hm = zeros(T, j)
                @test dots!(hm, Vm, wm, j) ≈ [dot(Vm[i], wm) for i in 1:j]
                @test HaloArrays.communicator(m) === nothing
                # field-count mismatch is rejected, as for dot (the tuple broadcast
                # of the per-field products; a 1-field collection broadcasts, as in dot)
                m3 = MultiHaloArray(LocalHaloArray, T, dims, 1; fields=(:a, :b, :c), boundary_condition=:periodic)
                @test_throws DimensionMismatch dots!(hm, Vm, m3, j)
            end
        end
        # allocation-free on the serial backends (one call vs many)
        u = LocalHaloArray(Float64, (64,), 1; boundary_condition=:periodic)
        V = [fill!(similar(u), 1.0) for _ in 1:4]; w = fill!(similar(u), 2.0); h = zeros(4)
        dots_n(n) = (for _ in 1:n; dots!(h, V, w, 4); end; nothing)
        dots_n(1)
        @test @allocated(dots_n(100)) ≤ @allocated(dots_n(1)) + 16
    end

    @testset "sum widens narrow ints like Base (no overflow)" begin
        # The fast accumulator reduces in the add_sum-promoted type, so a sum of
        # Int8/Bool cells widens to Int (matching sum(::Array)) instead of
        # overflowing in the element type — on one block and in chunks.
        for mk in (() -> LocalHaloArray(Int8, (4,), 0; boundary_condition=:repeating),
                   () -> LocalHaloArray(Int8, (4,), 0; boundary_condition=:repeating, chunks=2, thread_backend=ThreadsBackend()))
            u = mk()
            for i in 1:4; u[i] = Int8(100); end
            s = sum(u)
            @test s == 400 && s isa Signed          # would be -112::Int8 without widening
        end
        b = LocalHaloArray(Bool, (5,), 0; boundary_condition=:repeating)
        interior_view(b) .= true
        @test sum(b) == 5 && sum(b) isa Integer
        # norm sums abs2 through the same accumulator, so it matches Base too.
        i16 = LocalHaloArray(Int16, (4,), 0; boundary_condition=:repeating)
        for i in 1:4; i16[i] = Int16(200); end
        @test sum(i16) == 800 && sum(i16) isa Signed        # would overflow Int16 (800 fits, use bigger)
        big16 = LocalHaloArray(Int16, (400,), 0; boundary_condition=:repeating)
        interior_view(big16) .= Int16(100)
        @test sum(big16) == 40000                            # > typemax(Int16)=32767
    end

    @testset "init= is applied once, not per chunk/rank" begin
        # A commutative reduction seeds `init` once over the whole array, not
        # once per chunk (which would return 41 instead of 31 for two chunks).
        for mk in (() -> LocalHaloArray(Int, (6,), 0; boundary_condition=:repeating),
                   () -> LocalHaloArray(Int, (6,), 0; boundary_condition=:repeating, chunks=2, thread_backend=ThreadsBackend()))
            u = mk()
            for i in 1:6; u[i] = i; end
            @test mapreduce(identity, +, u; init=10) == 10 + 21   # not 20 + 21
            @test sum(u; init=100) == 121
            @test mapreduce(x -> x, *, u; init=2) == 2 * factorial(6)
            @test mapreduce(identity, +, u) == 21                 # no-init unchanged
        end
        # Order-sensitive folds forward init into one fold over the block: exact Base.
        lu = LocalHaloArray(Int, (6,), 0; boundary_condition=:repeating)
        for i in 1:6; lu[i] = i; end
        @test mapfoldl(identity, -, lu; init=100) == foldl(-, 1:6; init=100)
        @test mapfoldr(identity, -, lu; init=100) == foldr(-, 1:6; init=100)
    end

    # The Local (single-block) path must stay allocation-free: the chunk drivers
    # take closures, and a regression (e.g. a Core.Box from a reassigned capture,
    # or a lost @inline) would show up as heap allocations on the Krylov hot path.
    # Older Julia versions leave small allocations even for correct code, so the
    # guarantee is asserted on 1.12+ only (cf. the threaded path, which inherently
    # allocates task objects and is not asserted).
    if VERSION >= v"1.12"
        @testset "Local path is allocation-free (closure elimination)" begin
            x = LocalHaloArray(Float64, (64, 64), 1; boundary_condition=:periodic)
            fill!(x, 1.0)
            y = similar(x); fill!(y, 2.0)
            alloc(f, args...) = (f(args...); @allocated f(args...))   # warm, then measure
            @test alloc(rmul!, x, 1.000001) == 0
            @test alloc(lmul!, 1.000001, x) == 0
            @test alloc(axpy!, 1e-9, x, y) == 0
            @test alloc(axpby!, 1e-9, x, 0.999999, y) == 0
            @test alloc(fill!, x, 1.5) == 0
            @test alloc(copyto!, y, x) == 0
            @test alloc(sum, x) == 0
            @test alloc(norm, x) == 0
            @test alloc(dot, x, y) == 0
            @test alloc(u -> mapreduce(abs2, +, u), x) == 0
            @test alloc(u -> any(>(0.5), u), x) == 0
            @test alloc(u -> all(>(0.0), u), x) == 0
        end
    end

    @testset "== compares interiors, ignores ghosts" begin
        for mk in (n -> LocalHaloArray(Float64, (n, 4), 1; boundary_condition=:periodic),
                   n -> LocalHaloArray(Float64, (n, 4), 1; boundary_condition=:periodic,
                       chunks=2, thread_backend=ThreadsBackend()))
            u = mk(6); v = mk(6)
            fill_from_global_indices!(I -> Float64(I[1] * I[2]), u)
            fill_from_global_indices!(I -> Float64(I[1] * I[2]), v)
            @test u == v
            synchronize_halo!(u)          # u ghosts valid, v ghosts stale
            @test u == v                  # ghosts must not affect equality
            v[3, 2] = -99.0
            @test !(u == v)               # one interior cell differs
            @test !(u == mk(4))           # size mismatch → false, no throw
        end
    end

    @testset "p-norm special cases match Base (p = 1, 3, ±Inf, 0)" begin
        vals = [3.0, -4.0, 0.0, 1.0, -2.0, 5.0]
        for u in Any[LocalHaloArray(Float64, (6,), 1; boundary_condition=:periodic),
                     LocalHaloArray(Float64, (6,), 1; boundary_condition=:periodic,
                         chunks=2, thread_backend=ThreadsBackend())]
            fill_from_global_indices!(I -> vals[I[1]], u)
            for p in (1, 3, Inf, -Inf, 0)   # -Inf = min |x|, 0 = count of nonzeros
                @test norm(u, p) ≈ norm(vals, p)
            end
        end
    end
end

# `==` compares the cells, however the two arrays hold and loop over them:
# neither the halo widths nor the chunks enter.
@testset "== across halo widths and chunks" begin
    f(I) = Float64(I[1] + 10I[2])
    l = LocalHaloArray(Float64, (8, 12), 1); wide = LocalHaloArray(Float64, (8, 12), (2, 3))
    c3 = LocalHaloArray(Float64, (8, 12), 1; chunks=3, thread_backend=ThreadsBackend()); c4 = LocalHaloArray(Float64, (8, 12), 2; chunks=4)
    arrays = (l, wide, c3, c4); foreach(u -> fill_from_global_indices!(f, u), arrays)
    @test all(x == y for x in arrays, y in arrays)
    c4[3, 7] = -1.0                                                # one cell differs
    @test all((x == c4) == (x === c4) && (c4 == x) == (x === c4) for x in arrays)
    @test l != LocalHaloArray(Float64, (8, 11), 1) && c3 != LocalHaloArray(Float64, (8, 11), 1; chunks=3)
    a = LocalHaloArray(Float64, (4, 6), 1; leading_axes=2); b = LocalHaloArray(Float64, (4, 6), 1; leading_axes=2, chunks=2)
    foreach(u -> fill_from_global_indices!(I -> Float64(sum(I)), u), (a, b))
    @test a == b && b == a
    equal_allocations(x, y) = (x == y; @allocated(x == y))
    @test equal_allocations(l, wide) == 0
end

@testset "== finds a difference in any cell" begin
    for kw in ((;), (; leading_axes=(3,)), (; trailing_axes=(2,)), (; chunks=2))
        u = LocalHaloArray(Float64, (6, 5), 2; kw..., boundary_condition=:periodic)
        fill!(u, 1.0)
        @test u == copy(u)
        for k in (firstindex(interior_view(u)), lastindex(interior_view(u)))
            v = copy(u)
            interior_view(v)[k] = 2.0
            @test v != u && u != v
        end
        v = copy(u); parent(v)[1] = 7.0           # a ghost cell is not compared
        @test v == u
    end
    @test LocalHaloArray(Float64, (6, 5), 1; boundary_condition=:periodic) != LocalHaloArray(Float64, (5, 6), 1; boundary_condition=:periodic)
end
