using Test
using HaloArrays
using LinearAlgebra: dot
using Polyester  # loads HaloArraysPolyesterExt so PolyesterBackend works
using StaticArrays: SVector

@testset "Thread backends" begin
    backends = (ThreadsBackend(), SerialBackend(), PolyesterBackend())

    function build(backend)
        u = LocalHaloArray(Float64, (16, 16), 1; boundary_condition=:periodic,
            chunks=4, thread_backend=backend)
        for I in CartesianIndices(axes(u))
            u[Tuple(I)...] = sinpi(I[1] / 8) + 2 * I[2]
        end
        synchronize_halo!(u)
        return u
    end

    # Serial backend is the ground truth; every backend must agree with it.
    ref    = build(SerialBackend())
    refsum = sum(ref)
    refmax = maximum(ref)
    refmin = minimum(ref)
    refany = any(>(5), ref)
    refall = all(>(-100), ref)
    refdot = dot(ref, ref)

    @testset "$(nameof(typeof(b)))" for b in backends
        u = build(b)

        # the backend is carried by the array and is part of its concrete type
        @test thread_backend(u) === b
        @test thread_backend(similar(u)) === b   # propagated through similar

        # reductions route through mapreduce_chunk(thread_backend(u), …) over the chunks
        @test sum(u)         ≈ refsum
        @test maximum(u)     ≈ refmax
        @test minimum(u)     ≈ refmin
        @test sum(abs2, u)   ≈ sum(abs2, ref)
        @test any(>(5), u)   == refany
        @test all(>(-100), u) == refall
        @test dot(u, u)      ≈ refdot

        # broadcast routes through foreach_chunk(thread_backend(u), …) over the chunks
        v = similar(u)
        v .= u .* 2
        @test sum(v) ≈ 2 * refsum
        @test thread_backend(v) === b

        # backend forms (the interface a backend implements)
        acc = zeros(Int, 4)
        HaloArrays.foreach_chunk(b, chunk -> (acc[chunk] = chunk), 1:4)
        @test acc == collect(1:4)
        @test HaloArrays.mapreduce_chunk(b, chunk -> 2 * chunk, +, 1:4) == 2 * sum(1:4)

        # array-level forms: the block loops run each chunk once on the array's backend
        numbers = PerBlock(identity, u)
        fill!(acc, 0)
        foreach_block(u, numbers) do s, block
            acc[block] += length(interior_cells(s))
        end
        @test acc == fill(64, 4)
        @test mapreduce_block((s, block) -> 2 * block, +, u, numbers) == 2 * sum(1:4)

        # fill! respects the backend
        fill!(u, 3.0)
        synchronize_halo!(u)
        @test maximum(u) ≈ 3.0
        @test minimum(u) ≈ 3.0
    end

    # backend is compile-time information: different backends → different types
    @test typeof(build(SerialBackend())) !== typeof(build(ThreadsBackend()))

    # an array without `chunks=` is one block: the block loops run the kernel once, inline
    ul = LocalHaloArray(Float64, (4, 4), 1; boundary_condition=:periodic)
    hits = Int[]
    foreach_block(ul, PerBlock(identity, ul)) do s, block
        push!(hits, block)
    end
    @test hits == [1]
    sl = mapreduce_block(+, ul, PerBlock(identity, ul)) do s, block
        10 * block
    end
    @test sl == 10
end

@testset "Polyester reductions: parallel, ordered, typed" begin
    P = PolyesterBackend()
    # ordered combine for a non-commutative op, uneven chunking, any length
    for n in 1:7
        @test HaloArrays.mapreduce_chunk(P, i -> [i], vcat, 1:n) == collect(1:n)
        @test HaloArrays.mapreduce_chunk(P, i -> string(i), *, 1:n) == join(1:n)
    end
    # the chunk result type follows `op`, not just `f` (Bool + Bool is Int)
    @test HaloArrays.mapreduce_chunk(P, isodd, +, 1:6) === 3
    # a non-indexable iterator takes the fallback path and still agrees
    @test HaloArrays.mapreduce_chunk(P, identity, +, (i for i in 1:5)) == 15
    # the reduction-clause path (+ * min max & | on plain-bits results) agrees
    # with Base, keeps the sign of zero, and handles static vectors
    for n in 1:7
        @test HaloArrays.mapreduce_chunk(P, i -> Float64(i), +, 1:n) == sum(Float64, 1:n)
        @test HaloArrays.mapreduce_chunk(P, i -> i, *, 1:n) == prod(1:n)
        @test HaloArrays.mapreduce_chunk(P, i -> Float64(i), max, 1:n) == n
        @test HaloArrays.mapreduce_chunk(P, i -> -i, min, 1:n) == -n
        @test HaloArrays.mapreduce_chunk(P, isodd, &, 1:n) == all(isodd, 1:n)
        @test HaloArrays.mapreduce_chunk(P, isodd, |, 1:n) == any(isodd, 1:n)
        @test HaloArrays.mapreduce_chunk(P, i -> SVector(i, 2.0i), +, 1:n) == sum(i -> SVector(i, 2.0i), 1:n)
    end
    # each thread's partial starts at Polyester's zero, so an all-(-0.0) sum is
    # +0.0 on the threaded path (Base: -0.0); the value is zero either way
    @test HaloArrays.mapreduce_chunk(P, i -> -0.0, +, 1:3) == 0.0
    @test isnan(HaloArrays.mapreduce_chunk(P, i -> i == 2 ? NaN : 1.0, max, 1:3))
    if Threads.nthreads() > 1                                   # allocation-free, call count independent
        g(i) = Float64(i)
        calls(n) = (s = 0.0; for _ in 1:n; s += HaloArrays.mapreduce_chunk(P, g, +, 1:Threads.nthreads()); end; s)
        calls(1)
        @test @allocated(calls(1)) == @allocated(calls(100))
    end
    # with more than one thread, the chunks run on more than one thread (the
    # first chunk used to be reduced on the calling thread before the others)
    if Threads.nthreads() > 1
        n = Threads.nthreads()
        ids = zeros(Int, n)
        HaloArrays.mapreduce_chunk(P, i -> (ids[i] = Threads.threadid(); 1), +, 1:n)
        @test length(unique(ids)) > 1
    end
end

@testset "Base-threads reductions and loops: parallel, ordered, typed" begin
    B = ThreadsBackend()
    for n in 1:7
        @test HaloArrays.mapreduce_chunk(B, i -> [i], vcat, 1:n) == collect(1:n)     # chunk order kept
        @test HaloArrays.mapreduce_chunk(B, i -> string(i), *, 1:n) == join(1:n)
        @test HaloArrays.mapreduce_chunk(B, i -> Float64(i), +, 1:n) == sum(Float64, 1:n)
        @test HaloArrays.mapreduce_chunk(B, i -> SVector(i, 2.0i), +, 1:n) == sum(i -> SVector(i, 2.0i), 1:n)
        seen = zeros(Int, n)
        HaloArrays.foreach_chunk(B, i -> (seen[i] += 1), 1:n)
        @test all(==(1), seen)                                          # every chunk once
    end
    @test HaloArrays.mapreduce_chunk(B, isodd, +, 1:6) === 3                         # type follows `op`
    @test HaloArrays.mapreduce_chunk(B, identity, +, (i for i in 1:5)) == 15         # non-indexable chunks
    @test (@inferred HaloArrays.mapreduce_chunk(B, i -> Float64(i), +, 1:4)) == 10.0 # type-stable
    if Threads.nthreads() > 1
        # Every chunk waits (bounded) until all chunks have started: with
        # trivial work the calling thread may otherwise run a queued task itself
        # while it waits, so the thread ids would not prove concurrency.
        n = Threads.nthreads()
        function rendezvous!(started, ids, i)
            Threads.atomic_add!(started, 1)
            t0 = time()
            while started[] < length(ids) && time() - t0 < 5
                GC.safepoint()                    # let another thread's GC proceed
                ccall(:jl_cpu_pause, Cvoid, ())
            end
            ids[i] = Threads.threadid()
            return started[] == length(ids)
        end
        ids, started = zeros(Int, n), Threads.Atomic{Int}(0)
        HaloArrays.foreach_chunk(B, i -> (rendezvous!(started, ids, i); nothing), 1:n)
        @test started[] == n && length(unique(ids)) == n                 # really parallel
        rids, rstarted = zeros(Int, n), Threads.Atomic{Int}(0)
        @test HaloArrays.mapreduce_chunk(B, i -> rendezvous!(rstarted, rids, i), &, 1:n)
        @test length(unique(rids)) == n
    end
end

# A backend that counts how often the chunks are started: one `foreach_chunk` is
# one sweep (on a task-based backend, one round of spawns).
struct CountingBackend <: ThreadBackend end
const SWEEPS = Ref(0)
HaloArrays.foreach_chunk(::CountingBackend, f, itr) =
    (SWEEPS[] += 1; foreach(f, itr); nothing)
HaloArrays.mapreduce_chunk(::CountingBackend, f, op, itr) =
    mapreduce(f, op, itr)
sweeps(f) = (SWEEPS[] = 0; f(); SWEEPS[])

@testset "Collections: bulk writes field by field" begin
    names = (:a, :b, :c)
    chunked(b) = MultiHaloArray(LocalHaloArray, Float64, (8, 12), 1; fields=names,
        boundary_condition=:periodic, chunks=4, thread_backend=b)
    local_() = MultiHaloArray(LocalHaloArray, Float64, (8, 12), 1; fields=names,
        boundary_condition=:periodic)
    init!(c, s) = (foreach(k -> fill_from_global_indices!(I -> s * (k + I[1] + 10 * I[2]), c[names[k]]), 1:3); c)
    same(c, ref) = all(n -> gather_haloarray(c[n]) == gather_haloarray(ref[n]), names)
    A = reshape(collect(1.0:96.0), 8, 12)      # a plain array: global interior coordinates

    ul, vl, wl = init!(local_(), 1.0), init!(local_(), -0.5), local_()
    @testset "$(nameof(typeof(b)))" for b in (ThreadsBackend(), SerialBackend(),
            PolyesterBackend(), CountingBackend())
        u, v, w = init!(chunked(b), 1.0), init!(chunked(b), -0.5), chunked(b)
        a = u[:b]                              # a single array applies to every field

        @test same(fill!(w, 3.0), fill!(wl, 3.0))
        @test same(w .= u .+ 2 .* v, wl .= ul .+ 2 .* vl)
        @test same(w .= u .* 0.5, wl .= ul .* 0.5)
        @test same(w .= u .* a, wl .= ul .* ul[:b])
        @test same(w .= u .+ A, wl .= ul .+ A)
        @test same(u .- v, ul .- vl)           # out of place
        @test same(zero(u), zero(ul))

        hits = zeros(Int, 4)
        foreach_block(u, PerBlock(identity, u)) do s, block
            hits[block] += length(eachfield(s))    # every field of this chunk
        end
        @test hits == fill(3, 4)
        @test mapreduce_block((s, block) -> 10 * block, +, u, PerBlock(identity, u)) == 10 * sum(1:4)
    end

    # (other names than in the loop above: rebinding `u` would box it there)
    cu, cv, cw = init!(chunked(CountingBackend()), 1.0), init!(chunked(CountingBackend()), 2.0), chunked(CountingBackend())
    # a bulk write on a collection is the write on each of its fields: one sweep per field
    @test sweeps(() -> fill!(cw, 1.0)) == 3
    @test sweeps(() -> (cw .= cu .+ 2 .* cv)) == 3
    @test sweeps(() -> (cw .= cu .+ A)) == 3
    @test sweeps(() -> foreach_block(s -> nothing, cu)) == 1
    @test sweeps(() -> fill!(cu[:a], 1.0)) == 1          # a single array: unchanged

    # collections of collections: one sweep per array, every leaf written
    nested(b) = MultiHaloArray((; p=chunked(b), q=chunked(b)))
    n, m = nested(CountingBackend()), nested(CountingBackend())
    @test sweeps(() -> fill!(m, 2.0)) == 6
    @test sweeps(() -> (n .= m .* 3)) == 6
    @test all(c -> all(k -> all(==(6.0), gather_haloarray(c[k])), names), parent(n))

    # a field-count mismatch is refused before anything is written
    two = MultiHaloArray(LocalHaloArray, Float64, (8, 12), 1; fields=(:a, :b),
        boundary_condition=:periodic, chunks=4, thread_backend=ThreadsBackend())
    three = chunked(ThreadsBackend())
    @test_throws DimensionMismatch three .= two .+ 1

    # ... at every nesting level: the first inner state must stay untouched when
    # the second one mismatches (nothing may be half written)
    pair(q) = MultiHaloArray((; p = chunked(ThreadsBackend()), q))
    dest, src = pair(chunked(ThreadsBackend())), pair(two)
    fill!(dest, 7.0); fill!(src, 1.0)
    @test_throws DimensionMismatch dest .= src .* 2
    @test all(n -> all(==(7.0), gather_haloarray(dest[:p][n])), names)

    # fields may be cut differently: a block loop over the collection follows its first field
    one_chunk = MultiHaloArray(LocalHaloArray, Float64, (8, 12), 1; fields=names,
        boundary_condition=:periodic, thread_backend=ThreadsBackend())
    mixed = MultiHaloArray((; p=one_chunk, q=three))                            # nested, other chunks
    fill!(mixed, 2.0)
    @test sum(mixed) == 2 * length(mixed)
    @test thread_backend(MultiHaloArray((; a = three[:a], b = chunked(SerialBackend())[:a]))) === ThreadsBackend()
    @test thread_backend(three) === ThreadsBackend()
    @test thread_backend(MultiHaloArray((; p=three, q=three))) === ThreadsBackend()

    # fields of different types (boundary conditions are type parameters) are
    # walked statically: nothing allocates beyond the backend's own tasks
    mixed(make; kw...) = MultiHaloArray((;
        a = make(; boundary_condition=:periodic, kw...),
        b = make(; boundary_condition=((Reflecting(), Repeating()), (Repeating(), Reflecting())), kw...)))
    cmixed() = mixed((; kw...) -> LocalHaloArray(Float64, (8, 12), 1; kw...); chunks=4, thread_backend=SerialBackend())
    lmixed() = mixed((; kw...) -> LocalHaloArray(Float64, (8, 12), 1; kw...))
    bcast!(w, u, v) = (w .= u .+ 2 .* v; nothing)
    for make in (cmixed, lmixed)
        mu, mv, mw = fill!(make(), 1.0), fill!(make(), 2.0), make()
        bcast!(mw, mu, mv)
        @test all(==(5.0), gather_haloarray(mw[:a])) && all(==(5.0), gather_haloarray(mw[:b]))
        @test (@allocated bcast!(mw, mu, mv)) == 0
        @test (@allocated fill!(mw, 0.0)) == 0
    end
end
