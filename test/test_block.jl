using Test
using MPI
using HaloArrays
using StaticArrays
using LinearAlgebra
using Random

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
    # the same by hand, on the storage and the ranges of the whole array
    function lap_peel!(du, u)
        s, d = parent(u), parent(du)
        e1, e2 = unit_vector(u, 1), unit_vector(u, 2)
        @inbounds for I in interior_cells(CellRanges(u))
            d[I] = s[I + e1] + s[I - e1] + s[I + e2] + s[I - e2] - 4s[I]
        end
    end
    function fv_pairs!(du, u)
        foreach_block(du, u) do d, s
            for dim in 1:2
                @inbounds for (IL, IR) in face_pairs(s, dim)
                    F = flux(sitevector(s, IL), sitevector(s, IR))
                    siteview(d, IL) .-= F
                    siteview(d, IR) .+= F
                end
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
    # Chunks share one storage, so a scatter across faces runs by colour there.
    function fv_block_colors!(du, u)
        for dim in 1:2, color in 0:1
            foreach_block(du, u) do d, s
                e = unit_vector(s, dim)
                @inbounds for IL in interior_faces(s, dim, color)
                    IR = IL + e
                    F = flux(sitevector(s, IL), sitevector(s, IR))
                    siteview(d, IL) .-= F
                    siteview(d, IR) .+= F
                end
            end
        end
    end
    function fv_pairs_colors!(du, u)
        for dim in 1:2, color in 0:1
            foreach_block(du, u) do d, s
                @inbounds for (IL, IR) in face_pairs(s, dim, color)
                    F = flux(sitevector(s, IL), sitevector(s, IR))
                    siteview(d, IL) .-= F
                    siteview(d, IR) .+= F
                end
            end
        end
    end
    function fv_peel!(du, u)
        fr = CellRanges(u)
        s, d = field_storages(u), field_storages(du)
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
    zero_storage!(x) = foreach(a -> fill!(a, 0), _arrays(field_storages(x)))
    _arrays(a::AbstractArray{<:Number}) = (a,)
    _arrays(t::Union{Tuple,NamedTuple}) = mapreduce(_arrays, (a, b) -> (a..., b...), t)

    single = (
        "local" => () -> LocalHaloArray(Float64, (8, 6), 1; boundary_condition=:periodic),
        "chunks" => () -> LocalHaloArray(Float64, (8, 6), 1; boundary_condition=:periodic, chunks=3, thread_backend=ThreadsBackend()),
        "chunks, serial backend" => () -> LocalHaloArray(Float64, (8, 6), 1; boundary_condition=:periodic, chunks=3),
        "mpi" => () -> HaloArray(Float64, (8, 6), 1, CartesianTopology(MPI.COMM_SELF, (1, 1); periodic=(true, true)); boundary_condition=:periodic),
    )
    @testset "one field, $name" for (name, mk) in single
        u, d1, d2 = mk(), mk(), mk()
        fill_from_global_indices!(I -> 10.0 * I[1] + I[2]^2, u); synchronize_halo!(u)
        lap_block!(d1, u); lap_peel!(d2, u)
        @test gather_haloarray(d1) == gather_haloarray(d2)
        @test any(!=(0), gather_haloarray(d1))

        # global position and a reduction, from the block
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
        ("local", k -> MultiHaloArray(LocalHaloArray, Float64, (8, 6), 1; fields=ntuple(i -> Symbol(:f, i), k), boundary_condition=:periodic),
         fv_block!, fv_pairs!),
        ("chunks", k -> MultiHaloArray(LocalHaloArray, Float64, (8, 6), 1; fields=ntuple(i -> Symbol(:f, i), k), boundary_condition=:periodic,
                                       chunks=3, thread_backend=ThreadsBackend()),
         fv_block_colors!, fv_pairs_colors!),
    )
    @testset "$k fields, $name" for (name, mk, faces!, pairs!) in multi, k in (1, 4, 11)
        u, d1, d2 = mk(k), mk(k), mk(k)
        fill_from_global_indices!(I -> ntuple(f -> Float64(f * I[1] + 10I[2]), k), u); synchronize_halo!(u)
        foreach(zero_storage!, (d1, d2))
        faces!(d1, u); fv_peel!(d2, u)
        @test all(gather_haloarray(a) == gather_haloarray(b) for (a, b) in zip(eachfield(d1), eachfield(d2)))
        d3 = mk(k); zero_storage!(d3); pairs!(d3, u)
        @test all(gather_haloarray(a) == gather_haloarray(b) for (a, b) in zip(eachfield(d1), eachfield(d3)))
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
        m = MultiHaloArray(LocalHaloArray, Float64, (8, 6), 2; fields=(:rho, :mx), boundary_condition=:periodic)
        storage = field_storages(m)           # the padded arrays of the fields, by name
        cells = CellRanges(m)
        b = HaloBlock(storage, cells)
        @test parent(b) === storage
        foreach_block(m) do s                                     # the block of the loop: the same storage, the same cells
            @test parent(s) === storage && CellRanges(s) === cells
        end
        @test CellRanges(b) === cells
        @test interior_cells(b) == interior_cells(cells)
        @test interior_cells(b, 0) == interior_cells(cells, 0) && interior_cells(b, 1) == interior_cells(cells, 1)
        fr = CellRanges(m)
        for dim in 1:2
            @test interior_faces(b, dim) == interior_faces(fr, dim)
            @test interior_faces(b, Dim(dim)) == interior_faces(fr, dim)
            @test interior_faces(b, dim, 1) == interior_faces(fr, dim, 1)
            @test unit_vector(b, dim) == unit_vector(fr, dim) == unit_vector(b, Dim(dim))
            # the faces as pairs of cells: same faces, same order, the upper cell one step on
            e = unit_vector(b, dim)
            @test collect(face_pairs(b, dim)) == [(IL, IL + e) for IL in interior_faces(b, dim)]
            @test collect(face_pairs(b, Dim(dim), 1)) == [(IL, IL + e) for IL in interior_faces(b, dim, 1)]
            @test collect(face_pairs(fr, dim)) == collect(face_pairs(b, dim))
            @test eltype(face_pairs(b, dim)) == typeof(first(face_pairs(b, dim)))
            @test length(face_pairs(b, dim)) == length(interior_faces(b, dim)) && size(face_pairs(b, dim)) == size(interior_faces(b, dim))
            # in a launched kernel the pairs are indexed with the launch index
            for pairs in (face_pairs(b, dim), face_pairs(b, dim, 0), face_pairs(b, dim, 1))
                @test [pairs[J] for J in CartesianIndices(size(pairs))] == collect(pairs)
                @test isempty(pairs) || pairs[Tuple(first(CartesianIndices(size(pairs))))...] == first(pairs)
            end
            @test face_pairs(b, dim) == face_pairs(fr, dim)
            @test face_pairs(b, dim, 0) == face_pairs(fr, dim, 0)
            @test all(J -> interior_faces(b, dim, 0)[J] == face_pairs(b, dim, 0)[J][1], CartesianIndices(size(face_pairs(b, dim, 0))))
        end
        @test unit_vector(b) == unit_vector(fr)
        @test CellRanges(b) == fr
        @test interior_cell_window(b) == interior_cell_window(cells, parent(m.rho))
        @test interior_cell_window(b, 1) == interior_cell_window(cells, parent(m.rho), 1)
        @test interior_cell_window(b, 0; compressed_dim=2) == interior_cell_window(cells, parent(m.rho), 0; compressed_dim=2)
        # a `Dim` keeps the type of a coloured window inferred
        @test (@inferred interior_cell_window(b, 0; compressed_dim=Dim(2))) === interior_cell_window(b, 0; compressed_dim=2)
        @test_throws ArgumentError interior_cell_window(b, 0; compressed_dim=Dim(3))
        # the window gives the Cartesian and the linear index of the same cell
        lin = LinearIndices(parent(m.rho))
        for w in (interior_cell_window(b), interior_cell_window(b, 1), interior_cell_window(b, 0; compressed_dim=2))
            @test all(CartesianIndices(size(w))) do J
                I = cell_index(w, J)
                I isa CartesianIndex && cell_index(w, Tuple(J)) === Tuple(I) &&
                    (!is_cell_inbounds(w, J) || cell_linear_index(w, J) == lin[I])
            end
        end
        @test all(J -> cell_index(interior_cell_window(b), J) == interior_cells(b)[J], CartesianIndices(size(interior_cells(b))))
        @test propertynames(b) == (:rho, :mx)
        @test parent(b.rho) === parent(m.rho) && parent(b.mx) === parent(m.mx)
        @test map(parent, Tuple(eachfield(b))) == Tuple(storage)
        I = first(interior_cells(b))
        @test Tuple(global_index(b, I)) == interior_to_global_index(m.rho, (1, 1))
        b.rho[I] = 3.0; b.mx[I] = 4.0
        @test sitevector(b, I) === SVector(3.0, 4.0)
        siteview(b, I) .+= SVector(1.0, 1.0)
        @test b.rho[I] == 4.0 && b.mx[I] == 5.0
        @test sitevector(b, LinearIndices(parent(b.rho))[I]) === SVector(4.0, 5.0)
        @test occursin("HaloBlock", repr(b))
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

    @testset "element type of a block" begin
        mk(T) = LocalHaloArray(T, (4, 4), 1; boundary_condition=:periodic)
        mixed = MultiHaloArray((; a=mk(Float32), b=mk(Float64)))
        many = MultiHaloArray(LocalHaloArray, Float32, (4, 4), 1; fields=ntuple(i -> Symbol(:f, i), 32), boundary_condition=:periodic)
        nested = MultiHaloArray((; c=mixed, w=mk(Int)))
        chunked = LocalHaloArray(ComplexF64, (4, 4), 1; boundary_condition=:periodic, chunks=2, thread_backend=ThreadsBackend())
        foreach_block(mk(Float32), mixed, many, nested, mk(SVector{3,Float32})) do bu, bm, bb, bn, bs
            @test eltype(bu) === Float32
            @test eltype(bm) === Float64 && eltype(bm.a) === Float32      # the common type of the fields
            @test (@inferred eltype(bb)) === Float32                      # at the limit of 32 fields
            @test eltype(bn) === Float64 && eltype(bn.c) === Float64
            @test eltype(bs) === SVector{3,Float32}
            @test eltype(typeof(bu)) === Float32
        end
        foreach_block(b -> (@test eltype(b) === ComplexF64), chunked)
        # what it is for: an accumulator of the right type, without naming it
        total(u) = mapreduce_block(+, u) do b
            acc = zero(eltype(b))
            for I in interior_cells(b)
                acc += b[I]
            end
            acc
        end
        u32 = mk(Float32); fill!(u32, 1.5f0)
        @test (@inferred total(u32)) === 24.0f0
    end

    @testset "the geometry of a block" begin
        axes2 = (UniformAxis(1.0, 2.0), UniformAxis(0.0, 1.0))
        arrays = (
            "local" => () -> LocalHaloArray(Float64, (8, 6), 1; boundary_condition=:periodic),
            "chunks" => () -> LocalHaloArray(Float64, (8, 6), 1; boundary_condition=:periodic, chunks=3, thread_backend=ThreadsBackend()),
        )
        @testset "$name, $(nameof(typeof(sys)))" for (name, mk) in arrays, sys in (Cartesian(), Polar())
            u, du = mk(), mk()
            g = cell_geometry(u, axes2; system=sys)
            fill_from_global_indices!(I -> 1.0 * I[1] + 0.1I[2], u); synchronize_halo!(u)

            # every metric helper on the geometry of a block, against the form on the array
            same = Ref(true)
            foreach_block(g) do gb
                for I in interior_cells(gb)
                    same[] &= cell_center(gb, I) == cell_center(g, I) && cell_width(gb, I) == cell_width(g, I) &&
                              cell_volume(gb, I) == cell_volume(g, I)
                    for D in (Dim(1), Dim(2))
                        same[] &= face_area(gb, D, I) == face_area(g, D, I) && face_center(gb, D, I) == face_center(g, D, I) &&
                                  face_distance(gb, D, I) == face_distance(g, D, I) && face_normal(gb, D, I) == face_normal(g, D, I)
                    end
                end
            end
            @test same[]

            # in a loop: the arrays and the geometry share the storage index
            content = mapreduce_block(+, u, g) do s, gb
                @test gb isa CellGeometry{typeof(sys)} && coordinate_system(gb) === sys
                @test eltype(gb) === Float64
                sum(I -> s[I] * cell_volume(gb, I), interior_cells(s))
            end
            widths = eachfield(parent(g))[3:4]
            V = gather_haloarray(u) .* gather_haloarray(widths[1]) .* gather_haloarray(widths[2]) .*
                (sys isa Polar ? gather_haloarray(g.r) : 1.0)
            @test content ≈ sum(V)
            foreach_block(du, u, g) do d, s, gb
                for I in interior_cells(s)
                    d[I] = s[I] * cell_volume(gb, I)
                end
            end
            @test sum(du) ≈ content
            # a field of the geometry by name, and the geometry alone
            first_name = first(propertynames(g))
            @test mapreduce_block(gb -> sum(I -> getproperty(gb, first_name)[I], interior_cells(parent(gb))), +, g) ≈
                  sum(getproperty(g, first_name))
            @test occursin("of one block", sprint(show, HaloArrays._block(g, CellRanges(u), 1)))
        end

        # the geometry of a block gives the loop regions of its block, and the
        # face functions take the direction as a number or as a Dim
        u = LocalHaloArray(Float64, (8, 6), 1; boundary_condition=:periodic)
        g = cell_geometry(u, axes2; system=Polar())
        foreach_block(u, g) do s, gb
            @test interior_cells(gb) == interior_cells(s)
            @test interior_cells(gb, 1) == interior_cells(s, 1)
            @test interior_faces(gb, 2) == interior_faces(s, 2) == interior_faces(gb, Dim(2))
            @test interior_faces(gb, 1, 0) == interior_faces(s, 1, 0)
            @test unit_vector(gb) == unit_vector(s) && unit_vector(gb, 2) == unit_vector(s, 2) == unit_vector(gb, Dim(2))
            I = first(interior_cells(gb))
            @test global_index(gb, I) == global_index(s, I)
            @test all(d -> face_area(gb, d, I) == face_area(gb, Dim(d), I) && face_distance(gb, d, I) == face_distance(gb, Dim(d), I) &&
                           face_center(gb, d, I) == face_center(gb, Dim(d), I) && face_normal(gb, d, I) == face_normal(gb, Dim(d), I), 1:2)
        end
        @test face_area(g, 1, CartesianIndex(3, 3)) == face_area(g, Dim(1), CartesianIndex(3, 3))
        function perimeter!(out, g)
            out[] = mapreduce_block(+, g) do gb
                acc = zero(eltype(gb))
                @inbounds for I in interior_cells(gb)
                    acc += face_area(gb, 1, I) / face_distance(gb, 2, I)
                end
                acc
            end
            return nothing
        end
        perimeter_alloc(g) = (out = Ref(0.0); perimeter!(out, g); @allocated perimeter!(out, g))
        @test perimeter_alloc(g) == 0

        # the geometry must lie on the layout of the arrays
        u = LocalHaloArray(Float64, (8, 6), 1; boundary_condition=:periodic)
        other = cell_geometry(LocalHaloArray(Float64, (8, 6), 2; boundary_condition=:periodic), axes2)
        @test_throws DimensionMismatch foreach_block((s, gb) -> nothing, u, other)

        # no allocation, with the geometry in the kernel. The measured call
        # returns nothing: `@allocated` of a call returning a Float64 counts its
        # box on Julia 1.10.
        function weighted!(out, u, g)
            out[] = mapreduce_block(+, u, g) do s, gb
                acc = zero(eltype(s))
                @inbounds for I in interior_cells(s)
                    acc += s[I] * cell_volume(gb, I) * face_area(gb, Dim(1), I)
                end
                acc
            end
            return nothing
        end
        content_alloc(u, g) = (out = Ref(0.0); weighted!(out, u, g); @allocated weighted!(out, u, g))
        g = cell_geometry(u, axes2; system=Polar())
        @test content_alloc(u, g) == 0
        cs = LocalHaloArray(Float64, (8, 6), 1; boundary_condition=:periodic, chunks=3, thread_backend=SerialBackend())
        @test content_alloc(cs, cell_geometry(cs, axes2; system=Polar())) == 0
    end

    @testset "one value per block" begin
        makers = (("Local", () -> LocalHaloArray(Float64, (8, 6), 1; boundary_condition=:periodic)),
                  ("3 chunks", () -> LocalHaloArray(Float64, (8, 6), 1; boundary_condition=:periodic, chunks=3, thread_backend=ThreadsBackend())),
                  ("3 chunks, serial", () -> LocalHaloArray(Float64, (8, 6), 1; boundary_condition=:periodic, chunks=3)))
        function noise_block!(u, rngs)
            foreach_block(u, rngs) do s, rng
                @inbounds for I in interior_cells(s)
                    s[I] = randn(rng)
                end
            end
        end
        function number_block!(u)
            foreach_block(u, PerBlock(identity, u)) do s, b
                @inbounds for I in interior_cells(s)
                    s[I] = b
                end
            end
        end
        # a scratch buffer per block: the row sums of the block, written back
        function with_buffer!(d, u, work)
            foreach_block(d, u, work) do out, s, w
                fill!(w, 0)
                @inbounds for I in interior_cells(s)
                    w[1] += s[I]
                end
                @inbounds for I in interior_cells(s)
                    out[I] = w[1]
                end
            end
        end
        @testset "$name" for (name, mk) in makers
            u, v = mk(), mk()
            rngs = PerBlock(b -> MersenneTwister(100 + b), u)
            blocks = length(rngs)
            @test blocks == length(parent(rngs)) == (name == "Local" ? 1 : 3)
            @test occursin("PerBlock", repr(rngs))
            # the block of every cell: the blocks follow one another along the last dimension
            number_block!(v)
            owner = Int.(gather_haloarray(v))
            @test all(==(owner[1, :]), eachrow(owner)) && issorted(owner[1, :]) && unique(owner) == 1:blocks
            # the kernel got the value of ITS block
            noise_block!(u, rngs)
            expected = similar(owner, Float64)
            for b in 1:blocks
                rng = MersenneTwister(100 + b)
                foreach(I -> expected[I] = randn(rng), findall(==(b), owner))
            end
            @test gather_haloarray(u) == expected

            d = mk()
            with_buffer!(d, u, PerBlock(b -> zeros(1), u))
            sums = [sum(expected[owner .== b]) for b in 1:blocks]
            @test gather_haloarray(d) ≈ sums[owner]

            # in a reduction, and built from values or from a collection or a geometry
            weights = PerBlock(collect(1.0:blocks))
            total = mapreduce_block(+, u, weights) do s, w
                acc = 0.0
                for I in interior_cells(s)
                    acc += w * s[I]
                end
                acc
            end
            @test total ≈ sum(b * sums[b] for b in 1:blocks)
            m = MultiHaloArray((; a = u, b = v))
            @test length(PerBlock(identity, m)) == blocks
            g = cell_geometry(u, UniformAxis(0, 1), UniformAxis(0, 1))
            @test parent(PerBlock(identity, g)) == 1:blocks

            # a count that does not match the blocks of the loop is refused
            @test_throws DimensionMismatch foreach_block((s, x) -> nothing, u, PerBlock(zeros(blocks + 1)))
            @test_throws DimensionMismatch mapreduce_block((s, x) -> 0.0, +, u, PerBlock(zeros(blocks + 1)))
        end
        # a PerBlock cannot lead: the first argument gives the blocks
        @test_throws MethodError foreach_block(identity, PerBlock([1]))

        noise_alloc(u, rngs) = (noise_block!(u, rngs); @allocated noise_block!(u, rngs))
        ul = makers[1][2](); @test noise_alloc(ul, PerBlock(b -> MersenneTwister(b), ul)) == 0
        us = makers[3][2](); @test noise_alloc(us, PerBlock(b -> MersenneTwister(b), us)) == 0
    end

    @testset "no allocation on one block and on chunks run in turn" begin
        lap_alloc(du, u) = (lap_block!(du, u); @allocated lap_block!(du, u))
        fv_alloc(du, u) = (fv_block!(du, u); @allocated fv_block!(du, u))
        pairs_alloc(du, u) = (fv_pairs!(du, u); @allocated fv_pairs!(du, u))
        u, du = LocalHaloArray(Float64, (8, 6), 1; boundary_condition=:periodic), LocalHaloArray(Float64, (8, 6), 1; boundary_condition=:periodic)
        @test lap_alloc(du, u) == 0
        colors_alloc(du, u) = (fv_block_colors!(du, u); @allocated fv_block_colors!(du, u))
        cs() = LocalHaloArray(Float64, (8, 6), 1; boundary_condition=:periodic, chunks=3, thread_backend=SerialBackend())
        @test lap_alloc(cs(), cs()) == 0
        for k in (4, 11)
            mk() = MultiHaloArray(LocalHaloArray, Float64, (8, 6), 1; fields=ntuple(i -> Symbol(:f, i), k), boundary_condition=:periodic)
            @test fv_alloc(mk(), mk()) == 0
            @test pairs_alloc(mk(), mk()) == 0
            mc() = MultiHaloArray(LocalHaloArray, Float64, (8, 6), 1; chunks=3, thread_backend=SerialBackend(),
                                  fields=ntuple(i -> Symbol(:f, i), k), boundary_condition=:periodic)
            @test colors_alloc(mc(), mc()) == 0
        end
    end

    @testset "the interior of a block as one array" begin
        for mk in (() -> LocalHaloArray(Float64, (8, 6), 2; boundary_condition=:periodic),
                   () -> LocalHaloArray(Float64, (8, 6), 2; boundary_condition=:periodic, chunks=3, thread_backend=ThreadsBackend()))
            u, v = mk(), mk()
            fill_from_global_indices!(I -> 10.0 * I[1] + I[2], u)
            foreach_block(v, u) do d, s
                @test size(interior_view(s)) == size(interior_cells(s))
                interior_view(d) .= 2 .* interior_view(s)
            end
            @test v == 2 .* u
            @test mapreduce_block(s -> sum(interior_view(s)), +, u) == sum(u)
        end
    end

    # The bulk operations are block loops inside the package: they must stay free of
    # allocations, also `map!` with several sources on a collection.
    @testset "bulk operations allocate nothing" begin
        map_alloc(d, a, b) = (map!(+, d, a, b); @allocated map!(+, d, a, b))
        axpy_alloc(a, b) = (HaloArrays.axpy!(2.0, a, b); @allocated HaloArrays.axpy!(2.0, a, b))
        fill_alloc(a) = (fill!(a, 1.0); @allocated fill!(a, 1.0))
        broadcast_alloc(d, a, b) = (d .= a .+ 2 .* b; @allocated(d .= a .+ 2 .* b))
        bulk_single() = LocalHaloArray(Float64, (8, 6), 1; boundary_condition=:periodic)
        bulk_fields() = MultiHaloArray(LocalHaloArray, Float64, (8, 6), 1; fields=(:a, :b, :c, :d), boundary_condition=:periodic)
        bulk_chunked() = MultiHaloArray(LocalHaloArray, Float64, (8, 6), 1; chunks=3, thread_backend=SerialBackend(),
                                        fields=(:a, :b, :c, :d), boundary_condition=:periodic)
        # fields that are collections, also three levels deep: the walk goes to the arrays
        bulk_nested() = MultiHaloArray((; c=bulk_fields(), w=bulk_fields()))
        bulk_deep() = MultiHaloArray((; a=bulk_nested(), z=bulk_fields()))
        let d = bulk_deep(), a = bulk_deep(), b = bulk_deep()
            fill!(a, 2.0); fill!(b, 3.0); fill!(a.a.w.c, 5.0)
            @test map!(*, d, a, b) === d
            @test all(==(6.0), interior_view(d.z.a)) && all(==(15.0), interior_view(d.a.w.c)) && all(==(6.0), interior_view(d.a.w.d))
            @test sum(d) == 48 * (11 * 6.0 + 15.0)
            d .= a .- 2 .* b                     # one broadcast path for every destination, nested too
            @test all(==(-4.0), interior_view(d.z.a)) && all(==(-1.0), interior_view(d.a.w.c))
        end
        for make in (bulk_single, bulk_fields, bulk_chunked, bulk_nested, bulk_deep)
            @test map_alloc(make(), make(), make()) == 0
            @test axpy_alloc(make(), make()) == 0
            @test fill_alloc(make()) == 0
            @test broadcast_alloc(make(), make(), make()) == 0
        end
    end

    # The block assignment promises the compiler independent iterations
    # (`ivdep`). That holds because an operand that overlaps the destination
    # without being the destination is copied first: these are the cases.
    @testset "broadcast in place: operands that share memory with the destination" begin
        f(I) = Float64(I[1] + 10 * I[2])
        for make in (() -> LocalHaloArray(Float64, (12, 9), 1; boundary_condition=:periodic),
                     () -> LocalHaloArray(Float64, (12, 9), 1; boundary_condition=:periodic, chunks=3, thread_backend=ThreadsBackend()))
            u = make(); v = make(); r = make()
            fill_from_global_indices!(f, u); fill_from_global_indices!(I -> 2f(I), v)
            before = gather_haloarray(u)

            # the destination as an operand, once and twice
            u .= u .+ 0.5 .* v
            @test gather_haloarray(u) == before .+ 0.5 .* gather_haloarray(v)
            fill_from_global_indices!(f, u)
            u .= u .* u .- v
            @test gather_haloarray(u) == before .* before .- gather_haloarray(v)
            fill_from_global_indices!(f, u)
            axpy!(0.5, v, u); rmul!(u, 3.0); axpby!(2.0, v, 0.5, u); lmul!(2.0, u)
            @test gather_haloarray(u) ≈ 2 .* (2 .* gather_haloarray(v) .+ 0.5 .* 3 .* (before .+ 0.5 .* gather_haloarray(v)))

            # a number, and an array of another element type
            r .= 2; @test all(==(2.0), gather_haloarray(r))
            w = similar(u, Float32); fill!(w, 1.5f0)
            r .= w .+ 1; @test all(==(2.5), gather_haloarray(r))
        end

        # a plain view of the destination's own storage, shifted by one cell:
        # every value read must be the one from before the assignment
        u = LocalHaloArray(Float64, (12, 9), 1; boundary_condition=:periodic)
        fill_from_global_indices!(f, u); synchronize_halo!(u)
        left = view(parent(u), 1:12, 2:10)                    # the cell at i - 1, ghosts included
        expected = collect(left) .+ gather_haloarray(u)
        u .= left .+ u
        @test gather_haloarray(u) == expected
    end
end
