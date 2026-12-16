using Test
using MPI
using HaloArrays

function _self_topology(dims::NTuple{N,Int}; periodic=ntuple(_ -> false, Val(N))) where {N}
    return CartesianTopology(MPI.COMM_SELF, dims; periodic=periodic)
end

@testset "Boundary conditions" begin
    @testset "1D halo fill" begin
        topology = _self_topology((1,))
        ha = HaloArray(
            Int,
            (4,),
            2,
            topology;
            boundary_condition=((Repeating(), Reflecting()),),
        )

        fill!(parent(ha), -1)
        interior_view(ha) .= [10, 20, 30, 40]

        boundary_condition!(ha)

        @test parent(ha)[1:2] == [10, 10]
        @test parent(ha)[3:6] == [10, 20, 30, 40]
        @test parent(ha)[7:8] == [40, 30]
    end

    @testset "antireflecting mirrors the boundary side" begin
        topology = _self_topology((1,))
        ha = HaloArray(
            Int,
            (4,),
            2,
            topology;
            boundary_condition=((Antireflecting(), Antireflecting()),),
        )

        fill!(parent(ha), -1)
        interior_view(ha) .= [10, 20, 30, 40]

        boundary_condition!(ha)

        @test parent(ha)[1:2] == [-20, -10]
        @test parent(ha)[7:8] == [-40, -30]
    end

    @testset "2D per-dimension boundary modes" begin
        topology = _self_topology((1, 1))
        ha = HaloArray(
            Int,
            (3, 4),
            1,
            topology;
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

    @testset "periodicity validation" begin
        nonperiodic = _self_topology((1,))
        periodic = _self_topology((1,); periodic=(true,))

        @test_throws ErrorException HaloArray(Int, (3,), 1, nonperiodic; boundary_condition=:periodic)
        @test_throws ErrorException HaloArray(Int, (3,), 1, periodic; boundary_condition=:repeating)
        @test HaloArray(Int, (3,), 1, periodic; boundary_condition=:periodic) isa HaloArray
    end

    @testset "zero halo width — boundary_condition! is a no-op" begin
        topology = _self_topology((1,))
        ha = HaloArray(Int, (4,), 0, topology; boundary_condition=:repeating)

        @test all(==(0), halo_width(ha))
        @test storage_size(ha) == (4,)
        interior_view(ha) .= [1, 2, 3, 4]

        boundary_condition!(ha)   # nothing to fill
        @test parent(ha) == [1, 2, 3, 4]
    end

    @testset "NoBoundaryCondition leaves ghost cells untouched" begin
        topology = _self_topology((1,))
        ha = HaloArray(
            Int,
            (4,),
            2,
            topology;
            boundary_condition=:noboundary,
        )

        fill!(parent(ha), -99)
        interior_view(ha) .= [10, 20, 30, 40]

        boundary_condition!(ha)

        # Ghost cells must remain unchanged after synchronize_halo!
        @test parent(ha)[1:2] == [-99, -99]
        @test parent(ha)[7:8] == [-99, -99]
        @test parent(ha)[3:6] == [10, 20, 30, 40]
    end

    @testset "NoBoundaryCondition bypasses periodicity validation" begin
        periodic = _self_topology((1,); periodic=(true,))
        # NoBoundaryCondition should be accepted even on a periodic topology
        @test HaloArray(Int, (4,), 1, periodic; boundary_condition=:noboundary) isa HaloArray
    end

    @testset "NoBoundaryCondition per-side mix with other BCs" begin
        topology = _self_topology((1,))
        ha = HaloArray(
            Int,
            (4,),
            1,
            topology;
            boundary_condition=((NoBoundaryCondition(), Reflecting()),),
        )

        fill!(parent(ha), -99)
        interior_view(ha) .= [10, 20, 30, 40]

        boundary_condition!(ha)

        # Low ghost: untouched; high ghost: reflecting
        @test parent(ha)[1] == -99
        @test parent(ha)[6] == 40
        @test parent(ha)[2:5] == [10, 20, 30, 40]
    end
end

@testset "Mirror: parity as a value, one array type for both parities" begin
    @test Reflecting() === Mirror(1)
    @test Antireflecting() === Mirror(-1)
    @test HaloArrays.to_bc(:reflecting) === Mirror(1)
    @test HaloArrays.to_bc(Reflecting) === Mirror(1)
    @test_throws ArgumentError Mirror(2)
    # even and odd fields side by side: concretely typed container, odd ghost flips sign
    bcs = [((Mirror(isodd(a) ? -1 : 1), :repeating),) for a in 1:4]
    u = ArrayOfHaloArray(LocalHaloArray, Float64, (4,), (6,), 1; boundary_conditions = bcs)
    @test isconcretetype(eltype(parent(u)))
    for a in 1:4
        parent(parent(u)[a])[2] = Float64(a)      # first interior cell
    end
    synchronize_halo!(u)
    @test [parent(parent(u)[a])[1] for a in 1:4] == [-1.0, 2.0, -3.0, 4.0]
    @test @allocated(synchronize_halo!(u)) == 0
end

# Behind a function barrier: at top level the measurement itself can box.
_sync_allocations(u) = (synchronize_halo!(u); @allocated synchronize_halo!(u))

@testset "synchronize_halo! on a MultiHaloArray of many fields allocates nothing" begin
    # Ten named 2-D fields with mixed axis parities and no condition along the
    # first dimension (a type used nowhere else in the suite, so it is compiled
    # here first). The per-field loop must not depend on how it was first
    # compiled: with an unspecialised function argument it allocated 384 bytes
    # per call once `synchronize_halo!` had first been compiled inside a
    # two-argument `foreach` closure, which is what the first call below does.
    names = Tuple(Symbol(:many_fields_, a) for a in 1:10)
    bcs = NamedTuple{names}(Tuple((:noboundary, (Mirror(isodd(a) ? -1 : 1), :repeating)) for a in 1:10))
    u = MultiHaloArray(LocalHaloArray, Float64, (3, 5), 1; boundary_conditions = bcs)
    v = similar(u)
    foreach((a, b) -> (synchronize_halo!(a); synchronize_halo!(b); nothing), (u, v), (v, u))
    for a in 1:10
        parent(getproperty(u, names[a]))[2:4, 2] .= a
    end
    synchronize_halo!(u)
    @test [parent(getproperty(u, names[a]))[3, 1] for a in 1:10] == [isodd(a) ? -a : a for a in 1:10]
    @test _sync_allocations(u) == 0
    @test _sync_allocations(v) == 0
end

@testset "Extrapolation: polynomial of order p into the ghosts" begin
    function ghosts(bc, vals)
        u = LocalHaloArray(Int, (length(vals),), 2; boundary_condition = ((bc, bc),))
        interior_view(u) .= vals
        synchronize_halo!(u)
        return parent(u)
    end
    @test ghosts(Extrapolation(0), [10, 20, 30, 40]) == [10, 10, 10, 20, 30, 40, 40, 40]   # Repeating
    @test ghosts(Extrapolation(1), [10, 20, 30, 40]) == [-10, 0, 10, 20, 30, 40, 50, 60]   # edge slope
    @test ghosts(Extrapolation(2), [1, 4, 9, 16]) == [1, 0, 1, 4, 9, 16, 25, 36]            # x^2 exactly
    @test Extrapolation() === Extrapolation(1)
    @test HaloArrays.to_bc(:extrapolating) === Extrapolation(1)
    @test_throws ArgumentError Extrapolation(-1)
    # order 3 is exact for a cubic; Float64, 2-D, extrapolating along dimension 2 only
    v = LocalHaloArray(Float64, (3, 4), 1;
        boundary_condition = ((:repeating, :repeating), (Extrapolation(3), Extrapolation(3))))
    f(x) = 2.0 - x + 0.5x^2 - 0.25x^3
    for i in 1:3, j in 1:4
        interior_view(v)[i, j] = f(j) + i
    end
    synchronize_halo!(v)
    @test parent(v)[2:4, 1] ≈ [f(0) + i for i in 1:3]
    @test parent(v)[2:4, 6] ≈ [f(5) + i for i in 1:3]
    @test parent(v)[1, 2:5] ≈ parent(v)[2, 2:5]                     # the repeating sides are untouched
    # not enough interior cells for the order
    w = LocalHaloArray(Float64, (2,), 1; boundary_condition = ((Extrapolation(2), Extrapolation(2)),))
    @test_throws ArgumentError synchronize_halo!(w)
    # allocation-free
    u = LocalHaloArray(Float64, (8,), 2; boundary_condition = ((Extrapolation(2), Extrapolation(1)),))
    interior_view(u) .= 1:8
    synchronize_halo!(u)
    @test @allocated(synchronize_halo!(u)) == 0
end

@testset "an empty block has nothing to fill (zero-extent interior)" begin
    # a zero-sized rank of an uneven decomposition reaches the fill through the
    # same single-block path; the face normal to the empty dimension has a
    # ghost layer in storage but no interior to read, so it must be skipped,
    # not rejected by the rule's cell requirement
    for (sz, bc) in (((0,), :repeating), ((0,), :reflecting), ((0, 4), :repeating), ((4, 0), :reflecting))
        u = LocalHaloArray(Float64, sz, 1; boundary_condition=bc)
        fill!(parent(u), 7.0)
        @test boundary_condition!(u) === u
        @test all(==(7.0), parent(u))                       # nothing written
        @test synchronize_halo!(u) === u
    end
    u = LocalHaloArray(Float64, (0,), 2; boundary_condition=((Extrapolation(1), Extrapolation(1)),))
    @test boundary_condition!(u) === u                       # a rule needing 2 cells, on 0
    # a nonempty block keeps its validation
    v = LocalHaloArray(Float64, (1,), 2; boundary_condition=((Extrapolation(1), Extrapolation(1)),))
    @test_throws ArgumentError boundary_condition!(v)
end
