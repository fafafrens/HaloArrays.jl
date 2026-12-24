using Test
using HaloArrays

@testset "out-of-place broadcasts promote the element type" begin
    # copy(bc) built the result with the operand's eltype instead of Base's
    # combine_eltypes: Float32.(u) came back Float64, u .> v held 0.0/1.0, and
    # u .+ 1im threw an InexactError. On one block, in chunks and on a collection.
    u = LocalHaloArray(Float64, (6, 4), 1; boundary_condition=:periodic); fill!(u, 1.5)
    v = similar(u); fill!(v, 2.0)
    t = LocalHaloArray(Float64, (6, 4), 1; boundary_condition=:periodic, chunks=2, thread_backend=ThreadsBackend()); fill!(t, 1.5)
    tv = similar(t); fill!(tv, 2.0)
    m = MultiHaloArray((; a=u, b=v))
    for (x, y) in ((u, v), (t, tv), (m, m))
        f32 = Float32.(x)
        @test eltype(f32) === Float32 && typeof(f32).name === typeof(x).name
        @test all(==(1.5f0), gather_haloarray(f32) |> g -> g isa NamedTuple ? g.a : g)
        lt = x .< y
        @test eltype(lt) === Bool
        cx = x .+ 1im
        @test eltype(cx) === ComplexF64
        @test first(gather_haloarray(cx) |> g -> g isa NamedTuple ? g.a : g) == 1.5 + 1im
    end
    @test all(gather_haloarray(u .< v))
    @test !any(gather_haloarray(m .< m).a)
    @test eltype(u .+ v) === Float64            # unchanged when nothing promotes
    # a collection operand with the wrong number of fields is a DimensionMismatch
    w = similar(m)
    @test_throws DimensionMismatch w .= m .+ MultiHaloArray((; a=u, b=v, c=u))
end

@testset "LocalHaloArray" begin
    @testset "1D boundary conditions" begin
        ha = LocalHaloArray(Int, (4,), 2; boundary_condition=((Repeating(), Reflecting()),))

        fill!(parent(ha), -1)
        interior_view(ha) .= [10, 20, 30, 40]

        boundary_condition!(ha)

        @test ha isa LocalHaloArray
        @test size(ha) == (4,)
        @test interior_size(ha) == (4,)
        @test storage_size(ha) == (8,)
        @test all(==(2), halo_width(ha))
        @test axes(ha) == (Base.OneTo(4),)
        @test interior_axes(ha) == axes(interior_view(ha))
        @test collect(eachindex(ha)) == collect(eachindex(interior_view(ha)))
        @test collect(ha) == [10, 20, 30, 40]
        @test ha[2] == 20
        ha[2] = 25
        @test ha[2] == 25
        @test parent(ha)[4] == 25
        ha[2] = 20
        @test_throws BoundsError ha[0]
        @test_throws BoundsError setindex!(ha, 25, 5)
        @test parent(ha)[1:2] == [10, 10]
        @test parent(ha)[3:6] == [10, 20, 30, 40]
        @test parent(ha)[7:8] == [40, 30]
        @test communicator(ha) === nothing
    end

    @testset "periodic boundaries wrap local interior" begin
        ha = LocalHaloArray(Int, (4,), 2; boundary_condition=:periodic)
        interior_view(ha) .= [10, 20, 30, 40]

        boundary_condition!(ha)

        @test parent(ha)[1:2] == [30, 40]
        @test parent(ha)[7:8] == [10, 20]
    end

    @testset "2D mixed boundaries" begin
        ha = LocalHaloArray(
            Int,
            (3, 4),
            1;
            boundary_condition=((Reflecting(), Repeating()), (Antireflecting(), Reflecting())),
        )

        fill!(parent(ha), -1)
        interior = interior_view(ha)
        for i in 1:size(ha, 1), j in 1:size(ha, 2)
            interior[i, j] = 10 * i + j
        end

        boundary_condition!(ha)

        @test collect(ghost_view(ha, Side(1), Dim(1))) == reshape([11, 12, 13, 14], 1, 4)
        @test collect(ghost_view(ha, Side(2), Dim(1))) == reshape([31, 32, 33, 34], 1, 4)
        @test collect(ghost_view(ha, Side(1), Dim(2))) == reshape([-11, -21, -31], 3, 1)
        @test collect(ghost_view(ha, Side(2), Dim(2))) == reshape([14, 24, 34], 3, 1)
        @test collect(interior_view(ha)) == [10 * i + j for i in 1:3, j in 1:4]
    end

    @testset "similar, copy, and broadcast" begin
        ha = LocalHaloArray(Float64, (3,), 1; boundary_condition=:repeating)
        interior_view(ha) .= [1.0, 2.0, 3.0]

        shifted = ha .+ 2
        @test shifted isa LocalHaloArray
        @test collect(interior_view(shifted)) == [3.0, 4.0, 5.0]
        @test halo_width(shifted) == halo_width(ha)

        dest = similar(ha)
        dest .= 2 .* ha
        @test collect(interior_view(dest)) == [2.0, 4.0, 6.0]

        resized = similar(ha, Float32, (2,))
        @test eltype(resized) === Float32
        @test size(resized) == (2,)
        @test storage_size(resized) == (4,)

        resized_same_eltype = similar(ha, (2,))
        @test eltype(resized_same_eltype) === Float64
        @test size(resized_same_eltype) == (2,)

        copied = copy(ha)
        interior_view(copied)[1] = -1
        @test interior_view(ha)[1] == 1.0
    end
end

@testset "boundary_condition! on a MultiHaloArray of LocalHaloArray fields" begin
    u = LocalHaloArray(Float64, (3, 2), 1; boundary_condition=:repeating)
    v = LocalHaloArray(Int, (3, 2), 1; boundary_condition=:repeating)
    for i in 1:size(u, 1), j in 1:size(u, 2)
        interior_view(u)[i, j] = i + j / 10
        interior_view(v)[i, j] = 10 * i + j
    end
    fields = MultiHaloArray((; u, v))
    @test boundary_condition!(fields) === fields
    @test parent(fields.arrays.u)[1, 2] == interior_view(u)[1, 1]
    @test parent(fields.arrays.v)[5, 3] == interior_view(v)[3, 2]
end

@testset "out-of-place broadcast and map: operand order and result type" begin
    u = LocalHaloArray(Float64, (4, 3), 1; boundary_condition=:periodic)
    fill_from_global_indices!(I -> I[1] + 10.0 * I[2], u)
    a, k, t = 0.25, 2.0, 0.5
    # a scalar sub-expression before the halo array
    @test interior_view((1 .- a) .* u) == (1 - a) .* interior_view(u)
    @test interior_view(exp.(-k .* t) .* u) == exp(-k * t) .* interior_view(u)
    @test interior_view((a .+ 1) .* (2 .* a) .+ u) == (a + 1) * (2a) .+ interior_view(u)
    @test (1 .- a) .* u isa LocalHaloArray
    c0 = MultiHaloArray((; p=u, q=copy(u)))
    @test interior_view(((1 .- a) .* c0).q) == (1 - a) .* interior_view(u)
    # `map` has the element type of its results
    positive = map(x -> x > 20, u)
    @test eltype(positive) == Bool
    @test interior_view(positive) == (interior_view(u) .> 20)
    n = LocalHaloArray(Int, (4, 3), 1; boundary_condition=:periodic)
    fill_from_global_indices!(I -> I[1] - I[2], n)
    halves = map(x -> x + 0.5, n)
    @test eltype(halves) == Float64
    @test interior_view(halves) == interior_view(n) .+ 0.5
    @test interior_view(map(+, u, n)) == interior_view(u) .+ interior_view(n)
    wide = LocalHaloArray(Float64, (4, 3), 2; boundary_condition=:periodic)
    @test_throws DimensionMismatch map(+, u, wide)
    # a collection: each field keeps its own result type
    c = MultiHaloArray((; u, n))
    m = map(x -> 2x, c)
    @test eltype(m.u) == Float64 && eltype(m.n) == Int
    @test interior_view(m.n) == 2 .* interior_view(n)
    @test eltype(map(x -> x > 0, c).n) == Bool
end

@testset "a reduction over collections with different fields is refused" begin
    a = LocalHaloArray(Float64, (4, 3), 1; boundary_condition=:periodic)
    fill!(a, 1.0)
    three = MultiHaloArray((; x=a, y=copy(a), z=copy(a)))
    two = MultiHaloArray((; x=a, y=copy(a)))
    @test mapreduce(+, +, two, two) == 4 * 12
    @test_throws DimensionMismatch mapreduce(+, +, three, two)
    @test_throws DimensionMismatch mapreduce(+, +, two, three)
end

@testset "sum of a collection widens narrow integers like sum of an array" begin
    a = LocalHaloArray(Int8, (8, 8), 1; boundary_condition=:periodic)
    fill!(a, Int8(100))
    c = MultiHaloArray((; a, b=copy(a)))
    @test sum(a) == 6400
    @test sum(c) == 12800
    @test sum(c) isa Int
    f = LocalHaloArray(Float64, (8, 8), 1; boundary_condition=:periodic)
    fill!(f, 0.5)
    @test sum(MultiHaloArray((; a, f))) == 6400 + 32.0
    @test sum(MultiHaloArray((; inner=c, f))) == 12800 + 32.0
end
