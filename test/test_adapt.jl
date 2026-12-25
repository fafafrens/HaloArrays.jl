using Test
using HaloArrays
using MPI
using LinearAlgebra: norm, dot
using Adapt
using JLArrays   # GPUArrays' CPU reference backend: a distinct array type that
                 # errors on scalar indexing, so it exercises the GPU code paths.

MPI.Initialized() || MPI.Init()

@testset "Adapt to/from a device array type (JLArray)" begin
    @testset "LocalHaloArray" begin
        u = LocalHaloArray(Float64, (12, 9), 1; boundary_condition=:periodic)
        interior_view(u) .= rand(12, 9)

        ud = adapt(JLArray, u)
        @test parent(ud) isa JLArray                       # data moved to device
        @test eltype(ud) == Float64 && all(==(1), halo_width(ud))
        # device-native ops: JLArray throws on scalar indexing, so these passing
        # proves the paths are scalar-free.
        synchronize_halo!(ud)
        @test norm(ud) ≈ norm(u)
        @test sum(ud)  ≈ sum(u)

        uc = adapt(Array, ud)                              # round-trip back to host
        @test parent(uc) isa Array
        @test interior_view(uc) ≈ interior_view(u)
    end

    @testset "HaloArray (MPI) — buffers must follow data to the device" begin
        topo = CartesianTopology(MPI.COMM_WORLD, (0, 0); periodic=(true, true))
        bc = ((Periodic(), Periodic()), (Periodic(), Periodic()))
        h = HaloArray(Float64, (10, 10), 1, topo; boundary_condition=bc)
        interior_view(h) .= rand(10, 10)

        hd = adapt(JLArray, h)
        @test parent(hd) isa JLArray
        # the critical invariant: send/recv buffers live on the SAME device as data,
        # else the exchange would stage host↔device and hand host pointers to MPI.
        @test hd.send_bufs[1][1] isa JLArray
        @test hd.receive_bufs[1][1] isa JLArray
        @test hd.send_bufs[2][2] isa JLArray
        # global reductions agree with the host array (scalar-free GPU fallback).
        @test norm(hd) ≈ norm(h)
        @test sum(hd)  ≈ sum(h)
    end

    @testset "collections keep their type through adapt" begin
        # Without dedicated adapt_structure methods, Adapt's generic AbstractArray
        # recursion strips these wrappers to a bare device array — losing the halo
        # metadata (BCs, topology, field names).
        mk() = (u = LocalHaloArray(Float64, (4, 3), 1; boundary_condition=:periodic);
                interior_view(u) .= rand(4, 3); u)

        mha = MultiHaloArray((; rho = mk(), mom = mk()))
        mhd = adapt(JLArray, mha)
        @test mhd isa MultiHaloArray
        @test keys(parent(mhd)) == (:rho, :mom)
        @test parent(mhd.rho) isa JLArray
        @test Array(interior_view(mhd.rho)) ≈ collect(interior_view(mha.rho))

        # a cell geometry keeps its coordinate system and lands on the device
        g  = cell_geometry(mk(), UniformAxis(0, 1), UniformAxis(0, 2π); system=Polar())
        gd = adapt(JLArray, g)
        @test gd isa CellGeometry{Polar} && coordinate_system(gd) === Polar()
        @test parent(gd.r) isa JLArray && parent(gd.hθ) isa JLArray
        @test Array(parent(gd.r)) == parent(g.r)
        gh = adapt(Array, gd)                    # and back to the host
        @test gh isa CellGeometry{Polar} && parent(gh.r) isa Array
        @test cell_volume(gh, CartesianIndex(2, 2)) == cell_volume(g, CartesianIndex(2, 2))
        # the geometry of a block moves to the device like a block does
        gb = HaloArrays._block(g, CellRanges(parent(g)), 1)
        gbd = adapt(JLArray, gb)
        @test gbd isa CellGeometry{Polar} && parent(parent(gbd).r) isa JLArray
        @test cell_volume(adapt(Array, gbd), CartesianIndex(2, 2)) == cell_volume(g, CartesianIndex(2, 2))
    end

    @testset "BLAS-1 on a device parent (Array-gated kernels fall back correctly)" begin
        using LinearAlgebra: axpy!, axpby!, rmul!, lmul!
        mk(v) = (u = LocalHaloArray(Float64, (5,), 1; boundary_condition=:periodic);
                 interior_view(u) .= v; u)
        # each op on JLArray must match the same op on the host array (the scalar
        # kernels are Array-gated; device parents take the broadcast fallback).
        for (host_op, dev_setup) in (
                (x -> rmul!(x, 2.0),                  () -> (mk([1.0,2,3,4,5]),)),
                (x -> lmul!(3.0, x),                  () -> (mk([1.0,2,3,4,5]),)),
            )
            hx, = dev_setup(); host_op(hx)
            gx, = dev_setup(); gx = adapt(JLArray, gx); host_op(gx)
            @test Array(interior_view(gx)) ≈ collect(interior_view(hx))
        end
        # two-array ops
        for op in (axpy!, axpby!)
            args = op === axpy! ? (2.0,) : (2.0, 0.5)
            hx, hy = mk([1.0,2,3,4,5]), mk([10.0,20,30,40,50])
            op === axpy! ? axpy!(2.0, hx, hy) : axpby!(2.0, hx, 0.5, hy)
            gx, gy = adapt(JLArray, mk([1.0,2,3,4,5])), adapt(JLArray, mk([10.0,20,30,40,50]))
            op === axpy! ? axpy!(2.0, gx, gy) : axpby!(2.0, gx, 0.5, gy)
            @test Array(interior_view(gy)) ≈ collect(interior_view(hy))
        end
    end

    @testset "reductions on a device parent (generic _interior_acc/_interior_dot fallbacks)" begin
        using LinearAlgebra: norm, dot
        mk(v) = (u = LocalHaloArray(Float64, (5,), 1; boundary_condition=:periodic);
                 interior_view(u) .= v; u)
        hx, hy = mk([1.0, 2, 3, 4, 5]), mk([10.0, 20, 30, 40, 50])
        gx, gy = adapt(JLArray, mk([1.0, 2, 3, 4, 5])), adapt(JLArray, mk([10.0, 20, 30, 40, 50]))
        # the Array-gated SIMD kernels must be bypassed; JLArray forbids scalar indexing
        @test sum(gx) ≈ sum(hx)
        @test norm(gx) ≈ norm(hx)
        @test dot(gx, gy) ≈ dot(hx, hy)
        @test mapreduce(abs2, +, gx) ≈ mapreduce(abs2, +, hx)
        # in two dimensions the interior is not contiguous: `dot` of the two
        # views fell back to a scalar loop (an error on a GPU array)
        for T in (Float64, ComplexF64)
            a, b = (LocalHaloArray(T, (4, 3), 1; boundary_condition=:periodic) for _ in 1:2)
            fill_from_global_indices!(I -> T(I[1] + 10 * I[2]), a)
            fill_from_global_indices!(I -> T(I[1] - I[2]) * (T <: Complex ? T(1im) : one(T)), b)
            ga, gb = adapt(JLArray, a), adapt(JLArray, b)
            @test dot(ga, gb) ≈ dot(a, b)
            @test norm(ga) ≈ norm(a)
            ca, cb = MultiHaloArray((; p=ga, q=gb)), MultiHaloArray((; p=gb, q=ga))
            @test dot(ca, cb) ≈ dot(a, b) + dot(b, a)
        end
        @test fill!(gx, 7.0) === gx
        @test sum(gx) ≈ 5 * 7.0
        copyto!(gy, gx)
        @test Array(interior_view(gy)) ≈ fill(7.0, 5)
    end

    @testset "field axes keep their layout on a device" begin
        bcs = ((Reflecting(), Repeating()), (:periodic, :periodic))
        for (w, lead, trail) in (((1, 1), (4,), ()), ((2, 1), (), (3,)), ((1, 0), (2,), (3,)))
            u = LocalHaloArray(Float64, (6, 5), w; boundary_condition=bcs, leading_axes=lead, trailing_axes=trail)
            fill_from_global_indices!(I -> Float64(sum(I[d] * 10^(d - 1) for d in eachindex(I))), u)
            synchronize_halo!(u)
            g = adapt(JLArray, u)
            @test field_axes(g) === (lead, trail) && halo_width(g) === w
            fill!(g, 0.0); copyto!(interior_view(g), JLArray(collect(interior_view(u)))); synchronize_halo!(g)
            @test Array(parent(g)) == parent(u)
        end
    end
end
