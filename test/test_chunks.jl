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
        @test tile_count(c) == 1 && size(c) == size(u) && c == u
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

    @testset "arrays of one loop share their chunks" begin
        a, b = scalar(chunks=2), scalar(chunks=3)
        @test_throws DimensionMismatch foreach_block((x, y) -> nothing, a, b)
        @test_throws DimensionMismatch foreach_block((x, y) -> nothing, a, scalar(chunks=2, thread_backend=ThreadsBackend()))
        @test_throws ArgumentError MultiHaloArray((; a, b))
        @test MultiHaloArray((; a, b=similar(a))) isa MultiHaloArray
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
