using Test
using MPI
using HaloArrays
using StaticArrays

@testset "block loops" begin
    flux(UL, UR) = 0.5 * (UL + UR) - 0.5 * (UR - UL)

    function lap_block!(du, u)
        foreach_block(du, u) do d, s
            e1, e2 = unit_vector(s, 1), unit_vector(s, 2)
            @inbounds for I in interior_cells(s)
                d[I] = s[I + e1] + s[I - e1] + s[I + e2] + s[I - e2] - 4s[I]
            end
        end
    end
    function lap_peel!(du, u)
        tile_foreach(u) do t
            s, d = tile_parent(u, t), tile_parent(du, t)
            e1, e2 = unit_vector(u, 1), unit_vector(u, 2)
            @inbounds for I in interior_cells(CellRanges(u, t))
                d[I] = s[I + e1] + s[I - e1] + s[I + e2] + s[I - e2] - 4s[I]
            end
        end
    end
    function fv_block!(du, u)
        foreach_block(du, u) do d, s
            for dim in 1:2
                e = unit_vector(s, dim)
                @inbounds for IL in interior_faces(s, dim)
                    IR = IL + e
                    F = flux(sitevector(s, IL), sitevector(s, IR))
                    siteview(d, IL) .-= F
                    siteview(d, IR) .+= F
                end
            end
        end
    end
    function fv_peel!(du, u)
        fr = FaceRanges(u)
        tile_foreach(u) do t
            s, d = tile_parent(u, t), tile_parent(du, t)
            for dim in 1:2
                e = unit_vector(fr, dim)
                @inbounds for IL in interior_faces(fr, dim)
                    IR = IL + e
                    F = flux(sitevector(s, IL), sitevector(s, IR))
                    siteview(d, IL) .-= F
                    siteview(d, IR) .+= F
                end
            end
        end
    end
    zero_storage!(x) = foreach(t -> foreach(a -> fill!(a, 0), _arrays(tile_parent(x, t))), 1:tile_count(x))
    _arrays(a::AbstractArray{<:Number}) = (a,)
    _arrays(t::Union{Tuple,NamedTuple}) = mapreduce(_arrays, (a, b) -> (a..., b...), t)

    single = (
        "local" => () -> LocalHaloArray(Float64, (8, 6), 1; boundary_condition=:periodic),
        "threaded" => () -> ThreadedHaloArray(Float64, (4, 3), 1; dims=(2, 2), boundary_condition=:periodic),
        "threaded, serial backend" => () -> ThreadedHaloArray(Float64, (4, 3), 1; dims=(2, 2), boundary_condition=:periodic, thread_backend=SerialBackend()),
        "mpi" => () -> HaloArray(Float64, (8, 6), 1, CartesianTopology(MPI.COMM_SELF, (1, 1); periodic=(true, true)); boundary_condition=:periodic),
    )
    @testset "one field, $name" for (name, mk) in single
        u, d1, d2 = mk(), mk(), mk()
        fill_from_global_indices!(I -> 10.0 * I[1] + I[2]^2, u); synchronize_halo!(u)
        lap_block!(d1, u); lap_peel!(d2, u)
        @test gather_haloarray(d1) == gather_haloarray(d2)
        @test any(!=(0), gather_haloarray(d1))

        # global position and a reduction, no tile number
        foreach_block(d1) do b
            for I in interior_cells(b)
                g = global_index(b, I)
                b[I] = 100g[1] + g[2]
            end
        end
        @test gather_haloarray(d1) == [100.0i + j for i in 1:8, j in 1:6]
        total = mapreduce_block(+, d1) do b
            s = 0.0
            for I in interior_cells(b)
                s += b[I]
            end
            s
        end
        @test total == sum(d1)
        @test mapreduce_block((a, b) -> sum(a[I] * b[I] for I in interior_cells(a)), +, d1, d1) ≈ sum(abs2, gather_haloarray(d1))
    end

    multi = (
        "local" => k -> MultiHaloArray(LocalHaloArray, Float64, (8, 6), 1; fields=ntuple(i -> Symbol(:f, i), k), boundary_condition=:periodic),
        "threaded" => k -> MultiHaloArray(ThreadedHaloArray, Float64, (4, 3), 1; dims=(2, 2), fields=ntuple(i -> Symbol(:f, i), k), boundary_condition=:periodic),
    )
    @testset "$k fields, $name" for (name, mk) in multi, k in (1, 4, 11)
        u, d1, d2 = mk(k), mk(k), mk(k)
        fill_from_global_indices!(I -> ntuple(f -> Float64(f * I[1] + 10I[2]), k), u); synchronize_halo!(u)
        foreach(zero_storage!, (d1, d2))
        fv_block!(d1, u); fv_peel!(d2, u)
        @test all(gather_haloarray(a) == gather_haloarray(b) for (a, b) in zip(eachfield(d1), eachfield(d2)))
        @test any(!=(0), gather_haloarray(first(eachfield(d1))))
        # the face loop is conservative: on a periodic domain every field's update sums to zero
        @test all(f -> abs(sum(f)) < 1e-9, eachfield(d1))
        # a reduction over the blocks of a collection, all fields of a cell at once
        totals = mapreduce_block((a, b) -> a .+ b, u) do s
            acc = zero(sitevector(s, first(interior_cells(s))))
            for I in interior_cells(s)
                acc += sitevector(s, I)
            end
            acc
        end
        @test collect(totals) ≈ [sum(f) for f in eachfield(u)]
    end

    @testset "what a block exposes" begin
        m = MultiHaloArray(ThreadedHaloArray, Float64, (4, 3), 2; dims=(2, 2), fields=(:rho, :mx), boundary_condition=:periodic)
        seen = Vector{Any}(undef, tile_count(m))
        tile_foreach(m) do t
            cells = CellRanges(m, t)
            b = HaloBlock(tile_parent(m, t), cells)
            @test parent(b) === tile_parent(m, t)
            @test CellRanges(b) === cells
            @test interior_cells(b) == interior_cells(cells)
            @test interior_cells(b, 0) == interior_cells(cells, 0) && interior_cells(b, 1) == interior_cells(cells, 1)
            fr = FaceRanges(m)
            for dim in 1:2
                @test interior_faces(b, dim) == interior_faces(fr, dim)
                @test interior_faces(b, Dim(dim)) == interior_faces(fr, dim)
                @test interior_faces(b, dim, 1) == interior_faces(fr, dim, 1)
                @test unit_vector(b, dim) == unit_vector(fr, dim) == unit_vector(b, Dim(dim))
                @test interior_face_window(b, dim) == interior_face_window(fr, dim)
                @test interior_face_window(b, dim, 0) == interior_face_window(fr, dim, 0)
            end
            @test unit_vector(b) == unit_vector(fr)
            @test FaceRanges(b).faces == fr.faces
            @test interior_cell_window(b) == interior_cell_window(cells)
            @test interior_cell_window(b, 1) == interior_cell_window(cells, 1)
            @test interior_cell_window(b, 0; compressed_dim=2) == interior_cell_window(cells, 0, 2)
            @test linear_cell_window(b) == linear_cell_window(cells, tile_parent(m.rho, t))
            @test linear_cell_window(b, 1) == linear_cell_window(cells, tile_parent(m.rho, t), 1)
            @test propertynames(b) == (:rho, :mx)
            @test parent(b.rho) === tile_parent(m.rho, t) && parent(b.mx) === tile_parent(m.mx, t)
            @test map(parent, Tuple(eachfield(b))) == Tuple(tile_parent(m, t))
            I = first(interior_cells(b))
            @test Tuple(global_index(b, I)) == interior_to_global_index(m.rho, t, (1, 1))
            b.rho[I] = 3.0; b.mx[I] = 4.0
            @test sitevector(b, I) === SVector(3.0, 4.0)
            siteview(b, I) .+= SVector(1.0, 1.0)
            @test b.rho[I] == 4.0 && b.mx[I] == 5.0
            @test sitevector(b, LinearIndices(parent(b.rho))[I]) === SVector(4.0, 5.0)
            @test occursin("HaloBlock", repr(b))
        end
        # nested collections nest their blocks
        a() = LocalHaloArray(Float64, (4, 3), 1; boundary_condition=:periodic)
        nested = MultiHaloArray((; p=a(), q=MultiHaloArray((; x=a(), y=a()))))
        foreach_block(nested) do b
            I = first(interior_cells(b))
            @test_throws ArgumentError siteview(b, I)          # site access takes one level: the sub-block
            b.p[I] = 1.0
            siteview(b.q, I) .= SVector(2.0, 3.0)
            @test b.p[I] == 1.0 && b.q.y[I] == 3.0 && sitevector(b.q, I) === SVector(2.0, 3.0)
        end
        # a halo-0 array has cell loops, and no face loops
        h0 = LocalHaloArray(Float64, (4, 3), 0; boundary_condition=:periodic)
        foreach_block(h0) do b
            @test length(interior_cells(b)) == 12
            @test_throws ArgumentError interior_faces(b, 1)
        end
    end

    @testset "arrays of one loop must lay out their cells alike" begin
        u = LocalHaloArray(Float64, (8, 6), 1; boundary_condition=:periodic)
        @test_throws DimensionMismatch foreach_block((a, b) -> nothing, u, LocalHaloArray(Float64, (8, 6), 2; boundary_condition=:periodic))
        @test_throws DimensionMismatch foreach_block((a, b) -> nothing, u, LocalHaloArray(Float64, (8, 5), 1; boundary_condition=:periodic))
        t = ThreadedHaloArray(Float64, (4, 3), 1; dims=(2, 2), boundary_condition=:periodic)
        @test_throws DimensionMismatch foreach_block((a, b) -> nothing, t, ThreadedHaloArray(Float64, (4, 3), 1; dims=(4, 1), boundary_condition=:periodic))
        @test_throws ArgumentError foreach_block((a, b) -> nothing, t,
            ThreadedHaloArray(Float64, (4, 3), 1; dims=(2, 2), boundary_condition=:periodic, thread_backend=SerialBackend()))
        @test_throws DimensionMismatch mapreduce_block((a, b) -> 0, +, u, LocalHaloArray(Float64, (8, 6), 2; boundary_condition=:periodic))
        # a single array and a collection on the same grid go together
        m = MultiHaloArray(LocalHaloArray, Float64, (8, 6), 1; fields=(:a, :b), boundary_condition=:periodic)
        fill!(m, 2.0)
        foreach_block(u, m) do d, s
            for I in interior_cells(d)
                d[I] = sum(sitevector(s, I))
            end
        end
        @test all(==(4.0), interior_view(u))
    end

    @testset "no allocation on single-block and serial-threaded arrays" begin
        lap_alloc(du, u) = (lap_block!(du, u); @allocated lap_block!(du, u))
        fv_alloc(du, u) = (fv_block!(du, u); @allocated fv_block!(du, u))
        u, du = LocalHaloArray(Float64, (8, 6), 1; boundary_condition=:periodic), LocalHaloArray(Float64, (8, 6), 1; boundary_condition=:periodic)
        @test lap_alloc(du, u) == 0
        ts() = ThreadedHaloArray(Float64, (4, 3), 1; dims=(2, 2), boundary_condition=:periodic, thread_backend=SerialBackend())
        @test lap_alloc(ts(), ts()) == 0
        for k in (4, 11)
            mk() = MultiHaloArray(LocalHaloArray, Float64, (8, 6), 1; fields=ntuple(i -> Symbol(:f, i), k), boundary_condition=:periodic)
            @test fv_alloc(mk(), mk()) == 0
            mt() = MultiHaloArray(ThreadedHaloArray, Float64, (4, 3), 1; dims=(2, 2), thread_backend=SerialBackend(),
                                  fields=ntuple(i -> Symbol(:f, i), k), boundary_condition=:periodic)
            @test fv_alloc(mt(), mt()) == 0
        end
    end
end
