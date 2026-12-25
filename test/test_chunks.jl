using Test
using HaloArrays
using LinearAlgebra
using StaticArrays

# Chunks: the loops over one storage run in `chunks` pieces of its cells, cut
# along the last grid dimension. The reference is the same array in one chunk.

module ChunkKernels
using HaloArrays
flux(a, b) = 0.5 .* (a .* a .+ b .* b) .- 0.3 .* (b .- a)
function laplacian!(du, u)
    foreach_block(du, u) do d, s
        e1, e2 = unit_vector(s, 1), unit_vector(s, 2)
        @inbounds for I in interior_cells(s)
            d[I] = s[I + e1] + s[I - e1] + s[I + e2] + s[I - e2] - 4 * s[I]
        end
    end
    return du
end
# A face scatter writes the two cells of a face: on chunks it runs by colour.
function flux_difference!(du, u)
    fill!(du, 0.0)
    for dim in 1:2, color in 0:1
        foreach_block(du, u) do d, s
            @inbounds for (IL, IR) in face_pairs(s, dim, color)
                F = flux(sitevector(s, IL), sitevector(s, IR))
                siteview(d, IL) .-= F
                siteview(d, IR) .+= F
            end
        end
    end
    return du
end
# An in-place stencil reads cells that other chunks write: by colour as well.
function red_black!(u)
    for color in 0:1
        foreach_block(u) do s
            e1, e2 = unit_vector(s, 1), unit_vector(s, 2)
            @inbounds for cells in interior_cells(s, color), I in cells
                s[I] = 0.25 * (s[I + e1] + s[I - e1] + s[I + e2] + s[I - e2])
            end
        end
        synchronize_halo!(u)
    end
    return u
end
function visits!(count)
    foreach_block(count) do s
        for I in interior_cells(s)
            s[I] += 1
        end
    end
    return count
end
face_count(u, dim) = mapreduce_block(s -> length(face_pairs(s, dim)), +, u)
block_loop_allocations(du, u) = (laplacian!(du, u); @allocated laplacian!(du, u))
broadcast_allocations(du, u) = (du .= u .+ 2 .* du; @allocated du .= u .+ 2 .* du)
end

@testset "chunks of one storage" begin
    K = ChunkKernels
    init(I) = sin(0.1 * I[1]) * cos(0.07 * I[2])
    function scalar(; kw...)
        u = LocalHaloArray(Float64, (24, 27), 1; boundary_condition=:periodic, kw...)
        fill_from_global_indices!(init, u)
        synchronize_halo!(u)
        return u
    end
    function fields(; kw...)
        u = MultiHaloArray(LocalHaloArray, Float64, (24, 27), 1; fields=(:a, :b, :c), boundary_condition=:periodic, kw...)
        foreach(k -> fill_from_global_indices!(I -> init(I) + k, u[k]), 1:3)
        synchronize_halo!(u)
        return u
    end

    @testset "construction" begin
        u = scalar()
        @test thread_backend(u) === SerialBackend()
        @test length(PerBlock(b -> b, u)) == 1
        @test thread_backend(scalar(chunks=5)) === SerialBackend()      # chunks alone start no thread
        c = scalar(chunks=5, thread_backend=ThreadsBackend())
        @test thread_backend(c) === ThreadsBackend()
        @test parent(PerBlock(b -> b, c)) == 1:5
        @test parent(c) isa Matrix{Float64} && size(c) == size(u) && c == u            # chunks cut the loops, not the storage
        # arrays made from one keep its chunks
        for v in (similar(c), copy(c), similar(c, Float32), zero(c))
            @test length(PerBlock(b -> b, v)) == 5 && thread_backend(v) === ThreadsBackend()
        end
        w = LocalHaloArray(zeros(26, 29), 1, :periodic; chunks=3)
        @test length(PerBlock(b -> b, w)) == 3
        @test_throws ArgumentError scalar(chunks=0)
        @test_throws ArgumentError scalar(chunks=-2)
        @test_throws ArgumentError scalar(chunks=28)          # more chunks than rows of cells
    end

    @testset "$(nameof(typeof(tb))), $chunks chunks" for tb in (ThreadsBackend(), SerialBackend()), chunks in (2, 5, 27)
        kw = (; chunks, thread_backend=tb)
        u, c = scalar(), scalar(; kw...)

        @testset "every cell and every face once" begin
            @test all(==(1), interior_view(K.visits!(fill!(similar(c), 0.0))))
            @test K.face_count(c, 1) == K.face_count(u, 1) == 25 * 27
            @test K.face_count(c, 2) == K.face_count(u, 2) == 24 * 28
        end

        @testset "stencil, reductions, bulk operations" begin
            @test interior_view(K.laplacian!(similar(c), c)) == interior_view(K.laplacian!(similar(u), u))
            @test sum(c) ≈ sum(u) && dot(c, c) ≈ dot(u, u) && norm(c) ≈ norm(u)
            @test maximum(c) == maximum(u) && mapreduce(abs, max, c) == mapreduce(abs, max, u)
            v = fill!(similar(c), 2.0)
            @test all(==(2.0), interior_view(v))
            axpy!(0.5, c, v)
            @test interior_view(v) == 2 .+ 0.5 .* interior_view(u)
            v .= c .* c .- 3 .* v
            @test interior_view(v) == interior_view(u) .^ 2 .- 3 .* (2 .+ 0.5 .* interior_view(u))
            v .= v .+ c                                   # the destination is an operand
            @test interior_view(v) == (interior_view(u) .^ 2 .- 3 .* (2 .+ 0.5 .* interior_view(u))) .+ interior_view(u)
            @test parent(copyto!(similar(c), c)) == parent(c)
            @test interior_view(map!(x -> 2x, similar(c), c)) == 2 .* interior_view(u)
            # ordered folds: over the whole block in order, the seed once
            @test mapfoldl(identity, -, c) == mapfoldl(identity, -, u) == mapfoldl(identity, -, interior_view(u))
            @test mapfoldr(identity, -, c) == mapfoldr(identity, -, interior_view(u))
            @test mapfoldl(x -> 1, +, c; init=10) == mapfoldr(x -> 1, +, c; init=10) == 10 + 24 * 27
            @test mapreduce(x -> 1, +, c; init=10) == 10 + 24 * 27
        end

        @testset "coloured loops" begin
            @test interior_view(K.red_black!(copy(c))) == interior_view(K.red_black!(copy(u)))
            su, sc = fields(), fields(; kw...)
            a, b = K.flux_difference!(similar(su), su), K.flux_difference!(similar(sc), sc)
            @test all(k -> interior_view(a[k]) ≈ interior_view(b[k]), 1:3)
            @test sum(sc) ≈ sum(su) && dot(sc, sc) ≈ dot(su, su)
            w = similar(sc)
            w .= sc .+ 2 .* b
            @test all(k -> interior_view(w[k]) ≈ interior_view(su[k]) .+ 2 .* interior_view(a[k]), 1:3)
        end
    end

    # A plain array in a broadcast is indexed by the global interior
    # coordinates: every chunk reads its own rows of it.
    @testset "plain arrays as broadcast operands" begin
        u, c = scalar(), scalar(chunks=5, thread_backend=ThreadsBackend())
        G = [100.0 * i - j for i in 1:24, j in 1:27]
        row = reshape(collect(1.0:27.0), 1, 27)            # a dimension of size 1 expands, as in Base
        v = similar(c)
        v .= c .+ G .+ row .+ u .+ 1                       # also an array of the same grid in one chunk
        @test interior_view(v) == interior_view(u) .+ G .+ row .+ interior_view(u) .+ 1
        c .= c .+ G                                        # the destination is an operand
        @test interior_view(c) == interior_view(u) .+ G
        # an operand that matches neither the extent nor 1 along the first dimension is
        # refused, before anything is written
        before = copy(interior_view(c))
        @test_throws DimensionMismatch c .= c .+ ones(23, 27)
        @test interior_view(c) == before
        s = scalar(chunks=5)
        @test_throws DimensionMismatch copyto!(LocalHaloArray(Float64, (24, 26), 1; chunks=5), s)
    end

    @testset "map and map!" begin
        u, c = scalar(), scalar(chunks=5, thread_backend=ThreadsBackend())
        v = map(x -> 2x, c)
        @test typeof(v) === typeof(c) && v !== c && length(PerBlock(identity, v)) == 5
        @test interior_view(v) == 2 .* interior_view(u)
        w = similar(c)
        @test map!(+, w, c, v) === w
        @test interior_view(w) == 3 .* interior_view(u)
        @test map!(x -> x - 1, w, w) === w                 # in place
        @test interior_view(w) == 3 .* interior_view(u) .- 1
        @test interior_view(map(+, c, v)) == interior_view(map(+, u, map(x -> 2x, u)))
        # the halo widths may not differ
        wide = LocalHaloArray(Float64, (24, 27), 2; boundary_condition=:periodic, chunks=5, thread_backend=ThreadsBackend())
        @test_throws DimensionMismatch map!(identity, wide, c)

        # a collection: the map on each field, also through fields that are collections
        s = fields(chunks=5, thread_backend=ThreadsBackend())
        t = map(x -> x + 1, s)
        @test t isa MultiHaloArray && propertynames(t) == (:a, :b, :c)
        @test all(k -> interior_view(t[k]) == interior_view(s[k]) .+ 1, 1:3)
        r = similar(s)
        @test map!(*, r, s, t) === r
        @test all(k -> interior_view(r[k]) == interior_view(s[k]) .* (interior_view(s[k]) .+ 1), 1:3)
        nested = MultiHaloArray((; p=s, q=t))
        @test sum(map(x -> 2x, nested)) ≈ 2sum(nested)
        renamed = MultiHaloArray(LocalHaloArray, Float64, (24, 27), 1; fields=(:a, :b, :d), boundary_condition=:periodic,
                                 chunks=5, thread_backend=ThreadsBackend())
        @test_throws DimensionMismatch map!(+, r, s, renamed)
    end

    @testset "refused" begin
        @test_throws ArgumentError LocalHaloArray(Float64, (6, 3), 1; trailing_axes=(8,), chunks=4)
        @test LocalHaloArray(Float64, (6, 4), 1; trailing_axes=(2,), chunks=4) isa LocalHaloArray
    end

    @testset "per-block values" begin
        c = scalar(chunks=4)
        rows = PerBlock(b -> Ref(0), c)
        foreach_block(c, rows) do s, n
            n[] = length(interior_cells(s))
        end
        @test sum(n -> n[], parent(rows)) == 24 * 27
        @test all(n -> n[] > 0, parent(rows))
        @test_throws DimensionMismatch foreach_block((s, n) -> nothing, c, PerBlock(collect(1:3)))
    end

    @testset "three dimensions, unequal widths, a dimension without ghosts" begin
        g(I) = Float64(I[1] + 10 * I[2] + 100 * I[3])
        for halo in ((1, 1, 1), (2, 1, 1), (1, 1, 0)), chunks in (3, 7)
            u = LocalHaloArray(Float64, (6, 5, 7), halo; boundary_condition=:periodic)
            c = LocalHaloArray(Float64, (6, 5, 7), halo; boundary_condition=:periodic, chunks)
            fill_from_global_indices!(g, u); fill_from_global_indices!(g, c)
            @test c == u && sum(c) == sum(u)
            @test all(==(1), interior_view(K.visits!(fill!(similar(c), 0.0))))
            @test K.face_count(c, 1) == K.face_count(u, 1) && K.face_count(c, 2) == K.face_count(u, 2)
            v = similar(c)
            v .= 2 .* c .+ 1
            @test interior_view(v) == 2 .* interior_view(u) .+ 1
        end
        c = LocalHaloArray(Float64, (6, 5, 7), 1; boundary_condition=:periodic, chunks=3)
        u = LocalHaloArray(Float64, (6, 5, 7), 1; boundary_condition=:periodic)
        @test K.face_count(c, 3) == K.face_count(u, 3) == 6 * 5 * 8
    end

    @testset "field axes" begin
        g(I) = Float64(sum(I[d] * 10^(d - 1) for d in eachindex(I)))
        function shift!(du, u)
            foreach_block(du, u) do d, s
                e2 = unit_vector(s, 2)
                @inbounds for I in interior_cells(s)
                    siteview(d, I) .= sitevector(s, I + e2) .- sitevector(s, I - e2)
                end
            end
            return du
        end
        for (lead, trail) in (((3,), ()), ((), (3,)), ((2,), (3,)))
            kw = (; leading_axes=lead, trailing_axes=trail, boundary_condition=:periodic)
            u = LocalHaloArray(Float64, (8, 9), 1; kw...)
            c = LocalHaloArray(Float64, (8, 9), 1; kw..., chunks=4)
            fill_from_global_indices!(g, u); fill_from_global_indices!(g, c)
            synchronize_halo!(u); synchronize_halo!(c)
            @test field_axes(similar(c)) === (lead, trail)
            @test interior_view(shift!(similar(c), c)) == interior_view(shift!(similar(u), u))
            @test sum(c) == sum(u) && norm(c) ≈ norm(u)
            v = similar(c)
            v .= c .+ 2 .* c
            @test interior_view(v) == 3 .* interior_view(u)
        end
    end

    @testset "static cells" begin
        u = LocalHaloArray(SVector{2,Float64}, (8, 9), 1; boundary_condition=:periodic)
        c = LocalHaloArray(SVector{2,Float64}, (8, 9), 1; boundary_condition=:periodic, chunks=3)
        h(I) = SVector(Float64(I[1]), Float64(10 * I[2]))
        fill_from_global_indices!(h, u); fill_from_global_indices!(h, c)
        @test c == u && sum(c) == sum(u) && dot(c, c) == dot(u, u)
        v = similar(c)
        v .= 2 .* c
        @test interior_view(v) == 2 .* interior_view(u)
    end

    @testset "arrays with different chunks share a loop: the first one cuts it" begin
        a, b, c = scalar(chunks=2), scalar(chunks=3), scalar(chunks=2, thread_backend=ThreadsBackend())
        fill_from_global_indices!(I -> Float64(I[1] + 100 * I[2]), b)
        for other in (b, copyto!(c, b))
            fill!(a, 0)
            blocks = Threads.Atomic{Int}(0)
            foreach_block(a, other) do x, y
                Threads.atomic_add!(blocks, 1)
                for I in interior_cells(x)
                    x[I] = 2 * y[I]
                end
            end
            @test blocks[] == 2                                    # the chunks of the first argument
            @test interior_view(a) == 2 .* interior_view(b)
            @test dot(a, other) == dot(interior_view(a), interior_view(b))
            @test mapreduce(+, +, other, a) == 3 * sum(interior_view(b))
        end
        state = MultiHaloArray((; a, b))                           # fields with different chunks
        @test sum(state) == sum(interior_view(a)) + sum(interior_view(b))
        @test mapreduce_block(s -> sum(I -> s.a[I] - 2 * s.b[I], interior_cells(s)), +, state) == 0
    end

    @testset "one chunk allocates nothing" begin
        u = scalar()
        du = similar(u)
        @test K.block_loop_allocations(du, u) == 0
        @test K.broadcast_allocations(du, u) == 0
        s = scalar(chunks=4, thread_backend=SerialBackend())
        ds = similar(s)
        @test K.block_loop_allocations(ds, s) == 0
        @test K.broadcast_allocations(ds, s) == 0
    end
end

@testset "a plain-array operand of the wrong shape is refused before anything is written" begin
    for chunks in (1, 5), backend in (SerialBackend(), ThreadsBackend())
        s = LocalHaloArray(Float64, (24, 27), 1; chunks, thread_backend=backend)
        for M in (ones(24, 26), ones(24, 28), ones(23, 27), ones(25, 27))   # last and first dimension, short and long
            fill!(s, 0)
            @test_throws DimensionMismatch (s .= s .+ M)
            @test iszero(sum(s))
        end
        for M in (ones(24, 27), ones(24, 1), ones(1, 27), ones(24))
            fill!(s, 0)
            s .= s .+ M
            @test sum(s) == 24 * 27
        end
    end
    serial = LocalHaloArray(Float64, (24, 27), 1; chunks=5)
    add!(s, M) = (s .= s .+ M; nothing)
    M = ones(24, 27)
    add!(serial, M)
    @test (@allocated add!(serial, M)) == 0
end

@testset "an operand that is a shifted view of the destination's storage" begin
    shifted!(u) = (u .= view(parent(u), 2:17, 1:16) .+ 1; u)       # the cells one row below, ghosts included
    make(chunks) = (u = LocalHaloArray(Float64, (16, 16), 1; boundary_condition=:periodic, chunks);
                    fill_from_global_indices!(I -> I[1] + 100.0 * I[2], u); u)
    reference = interior_view(shifted!(make(1)))
    for chunks in (2, 4, 16), backend in (SerialBackend(), ThreadsBackend())
        u = LocalHaloArray(Float64, (16, 16), 1; boundary_condition=:periodic, chunks, thread_backend=backend)
        fill_from_global_indices!(I -> I[1] + 100.0 * I[2], u)
        @test interior_view(shifted!(u)) == reference
    end
end

@testset "similar refuses more chunks than rows, like the constructor" begin
    u = LocalHaloArray(Float64, (16, 16), 1; boundary_condition=:periodic, chunks=8)
    @test_throws ArgumentError similar(u, Float64, (16, 4))
    @test maximum(fill!(similar(u, Float64, (16, 8)), 1.0)) == 1.0
end
