using Test, HaloArrays, MPI, LinearAlgebra
using StaticArrays: SVector
MPI.Initialized() || MPI.Init()

# `state` is what a site view is built on: a single-block array or collection,
# or the storage of one tile (`tile_parent`), the form for threaded storage.
function site_allocations(state, I, buffer)
    scalar = @allocated begin
        q = siteview(state, I)
        q[1] = q[1] + 1
    end
    q = siteview(state, I)
    gather = @allocated copyto!(buffer, q)
    scatter = @allocated copyto!(q, buffer)
    accumulation = @allocated q .+= 0.5 .* buffer
    return (scalar, gather, scatter, accumulation)
end

function exercise_siteview(state, I)
    q = @inferred siteview(state, I)
    @test q isa AbstractVector{Float64}
    @test parent(q) isa NTuple{4,Array{Float64}}          # the arrays of the site, one per field
    @test size(q) == (4,)
    @test size(q, 2) == 1
    @test axes(q) == (Base.OneTo(4),)
    @test IndexStyle(typeof(q)) == IndexLinear()
    v = [1., 2., 3., 4.]
    @test copyto!(q, v) === q
    @test (@inferred q[1]) === 1.0
    @test collect(q) == v
    out = zeros(4)
    @test copyto!(out, q) === out
    @test out == v
    for T in (Float32, Float64)
        permuted = PermutedDimsArray(zeros(T, 4), (1,))
        @test copyto!(permuted, q) === permuted
        @test permuted == v
    end
    q .+= -0.5 .* v
    @test q == v / 2
    @inbounds q[1] = q[1] + 1
    @test q[1] == 1.5
    @test q[CartesianIndex(2)] == 1
    @test sum(q) == 6
    @test dot(q, q) == sum(abs2, q)
    @test q .+ 1 == collect(q) .+ 1
    @test similar(q) isa Vector{Float64}
    @test similar(q, Int, (2, 3)) isa Matrix{Int}
    saved = copy(q)
    fill!(q, 9)
    @test all(==(9), q)
    @test saved == [1.5, 1, 1.5, 2]
    @test_throws BoundsError q[0]
    @test_throws BoundsError q[5] = 1
    # Standard Julia copying/broadcasting rejects incompatible sizes before writing.
    @test_throws DimensionMismatch q .= zeros(3)
    @test_throws BoundsError copyto!(q, zeros(5))
    @test all(==(9), q)
    short = fill(-1., 3)
    @test_throws BoundsError copyto!(short, q)
    @test_throws DimensionMismatch short .= q
    @test short == fill(-1., 3)
    q .= [2.0]  # singleton broadcast expansion
    @test q == fill(2., 4)
    larger = fill(-1., 5)
    copyto!(larger, q)
    @test larger == [2, 2, 2, 2, -1]
    copyto!(q, [7., 8.])  # copy only the source length
    @test q == [7, 8, 2, 2]
    # Fused functions, scalar expansion, and direct lazy-broadcast copies.
    q .= 2 .* sin.(v) .+ 1
    @test q ≈ 2 .* sin.(v) .+ 1
    broadcast!(+, q, v, 2)
    @test q == v .+ 2
    copyto!(q, Base.Broadcast.broadcasted(*, v, 3))
    @test q == 3v

    # Ordinary self-broadcast needs no alias-protection buffer.
    copyto!(q, v)
    q .*= 2
    @test q == 2v
    copyto!(q, v)

    # Aliasing is detected, but callers must explicitly copy overlapping sources.
    source = view(siteview(state, I), 4:-1:1)
    @test Base.mightalias(q, source)
    @test_throws ArgumentError q .= source
    @test q == v
    q .= copy(source)
    @test q == reverse(v)
    copyto!(q, v)
    @test_throws ArgumentError copyto!(view(q, 2:4), view(q, 1:3))
    @test q == v
    copyto!(view(q, 2:4), copy(view(q, 1:3)))
    @test q == [1, 1, 2, 3]
    q .= reverse(q)
    @test q == [3, 2, 1, 1]
    site_allocations(state, I, out)
    @test site_allocations(state, I, out) == (0, 0, 0, 0)
end

# A one-field collection around a single array, as a state or as tile storage.
one_field(state::HaloArrays.AbstractSingleHaloArray) = MultiHaloArray((; a=state))
one_field(storage::Array) = (; a=storage)
site_storage(state::HaloArrays.AbstractSingleHaloArray) = parent(state)
site_storage(storage::Array) = storage

@testset "Site vectors" begin
    four = (:a, :b, :c, :d)
    local_state = MultiHaloArray(LocalHaloArray, Float64, (3,2), 1;
                                 fields=four, boundary_condition=:periodic)
    I = first(interior_cells(CellRanges(local_state)))
    q = siteview(local_state, I)
    q .= [11., 12., 21., 22.]
    @test parent(local_state.a)[I] == 11
    @test parent(local_state.b)[I] == 12
    @test parent(local_state[3])[I] == 21
    @test parent(local_state[4])[I] == 22
    @test siteview(tile_parent(local_state, 1), I) == q
    synchronize_halo!(local_state)
    @test siteview(local_state, CartesianIndex(5,2)) == q
    parent(local_state.a)[I] = 42
    @test q[1] == 42

    named = MultiHaloArray(LocalHaloArray, Float64, (3,2), 1;
        fields=four, boundary_condition=:periodic)
    exercise_siteview(named, I)
    @test siteview(named, I)[2] == parent(named.b)[I]

    threaded = MultiHaloArray(ThreadedHaloArray, Float64, (3,2), 1;
        dims=(2,1), fields=four, boundary_condition=:periodic)
    # Threaded storage has no site without a tile: the storage of one tile.
    exercise_siteview(tile_parent(threaded, 2), I)
    @test all(iszero, siteview(tile_parent(threaded, 1), I))
    @test_throws ArgumentError sitevector(threaded, I)
    @test_throws ArgumentError siteview(threaded, I)[1]
    @test_throws ArgumentError siteview(threaded, I) .= 1.0
    err = try sitevector(threaded, I); nothing catch e; e end
    @test occursin("tile_parent(state, t)", err.msg) && occursin("foreach_block", err.msg)

    topology = CartesianTopology(MPI.COMM_SELF, (1,1); periodic=(true,true))
    distributed = MultiHaloArray(HaloArray, Float64, (3,2), 1, topology;
        fields=four, boundary_condition=:periodic)
    exercise_siteview(distributed, I)

    # Shared fields in a different collection/order must be recognized as aliases.
    copyto!(q, [1, 2, 3, 4])
    reordered = MultiHaloArray((; d=local_state.d, c=local_state.c, b=local_state.b, a=local_state.a))
    @test_throws ArgumentError q .= siteview(reordered, I)
    @test q == [1, 2, 3, 4]
    q .= copy(siteview(reordered, I))
    @test q == [4, 3, 2, 1]

    a = LocalHaloArray(Int, (3,2), 1; boundary_condition=:periodic)
    b = LocalHaloArray(Float64, (3,2), 1; boundary_condition=:periodic)
    mixed = siteview(MultiHaloArray((; a, b)), I)
    mixed .= [2., 3.5]
    @test mixed[1] === 2.0
    @test mixed[2] === 3.5
    @test eltype(mixed) === Float64
    @test all(x -> x isa eltype(mixed), mixed)
    @test map(identity, mixed) isa Vector{Float64}
    @test [x for x in mixed] isa Vector{Float64}
    @test Base.return_types(getindex, Tuple{typeof(mixed),Int}) == [Float64]
    @test copy(mixed) isa Vector{Float64}
    @test copy(mixed) == [2., 3.5]
    @test parent(a)[I] === 2
    @test_throws InexactError mixed[1] = 1.5

    @test !isdefined(HaloArrays, :gather_fields!)
    @test !isdefined(HaloArrays, :scatter_fields!)
    @test !isdefined(HaloArrays, :add_fields!)
end

@testset "Single-field site vectors" begin
    single = LocalHaloArray(Float64, (3,2), 1; boundary_condition=:periodic)
    threaded = ThreadedHaloArray(Float64, (3,2), 1;
        dims=(2,1), boundary_condition=:periodic)
    topology = CartesianTopology(MPI.COMM_SELF, (1,1); periodic=(true,true))
    distributed = HaloArray(Float64, (3,2), 1, topology; boundary_condition=:periodic)
    I = first(interior_cells(CellRanges(single)))

    for state in (single, tile_parent(threaded, 2), distributed)
        storage = site_storage(state)
        q = @inferred siteview(state, I)
        @test q isa AbstractVector{Float64}
        @test parent(q) === (storage,)
        @test size(q) == (1,)
        @test axes(q) == (Base.OneTo(1),)
        q[1] = 3
        @test (@inferred q[1]) === 3.0
        @test storage[I] == 3
        storage[I] = 4
        @test q[1] == 4
        q .*= 2
        @test q[1] == 8
        out = zeros(1)
        @test copyto!(out, q) === out
        @test out == [8]
        copyto!(q, [5.])
        @test sum(q) == 5
        saved = copy(q)
        q[1] = 7
        @test saved == [5]
        @test similar(q) isa Vector{Float64}
        @test_throws BoundsError q[0]
        @test_throws BoundsError q[2] = 1
        @test_throws DimensionMismatch q .= [1., 2.]
        @test_throws BoundsError copyto!(q, [1., 2.])
        @test q[1] == 7
        @test Base.mightalias(q, storage)
        @test Base.dataids(q) == Base.dataids(storage)
        # Alias detection works between a single field and a collection containing it.
        collection_view = siteview(one_field(state), I)
        @test Base.mightalias(q, collection_view)
        @test Base.mightalias(collection_view, q)
        # The site of a field and of a one-field collection holding it is the same
        # view: assigning it to itself is allowed. Another cell of the same array
        # is refused without a copy.
        @test q === collection_view
        q .= collection_view; @test q[1] == 7
        other_cell = siteview(one_field(state), I + oneunit(I))
        @test_throws ArgumentError q .= other_cell
        q .= copy(collection_view)
        @test q[1] == 7
        site_allocations(state, I, out)
        @test site_allocations(state, I, out) == (0, 0, 0, 0)
    end

    @test siteview(tile_parent(single, 1), I) == siteview(single, I)
    @test siteview(tile_parent(threaded, 1), I)[1] == 0
    @test_throws ArgumentError siteview(threaded, I)[1]
    @test_throws ArgumentError sitevector(threaded, I)
    @test_throws MethodError siteview(single, I, 1)          # no tile argument
    @test_throws MethodError sitevector(single, I, 1)
    @test_throws BoundsError siteview(single, CartesianIndex(0,2))[1]
    synchronize_halo!(single)
    @test siteview(single, CartesianIndex(5,2))[1] == siteview(single, I)[1]
    siteview(single, CartesianIndex(1,2))[1] = -3
    @test parent(single)[1,2] == -3

    # A structured cell is still a single field, with no implicit flattening.
    vector_cell = LocalHaloArray(SVector{2,Float64}, (3,2), 1; boundary_condition=:periodic)
    q = siteview(vector_cell, I)
    q[1] = SVector(2., 3.)
    @test length(q) == 1
    @test eltype(q) === SVector{2,Float64}
    @test q[1] === SVector(2., 3.)
    @test parent(vector_cell)[I] === SVector(2., 3.)
    @test copy(q) == [SVector(2., 3.)]
end
