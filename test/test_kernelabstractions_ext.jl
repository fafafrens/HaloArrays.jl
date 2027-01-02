using Test
using HaloArrays
using JLArrays            # GPUArrays' CPU reference backend: a KernelAbstractions non-CPU backend
using KernelAbstractions
using MPI, Adapt
const KA = KernelAbstractions

struct DirichletExt{T} <: HaloArrays.AbstractBoundaryCondition; value::T; end
(bc::DirichletExt)(u, k) = 2bc.value - u(0)

# a condition whose per-face preparation cannot be done without a ghost layer
struct NeedsGhostLayer <: HaloArrays.AbstractBoundaryCondition end
(::NeedsGhostLayer)(u, k) = -u(k - 1)
HaloArrays.prepare_boundary(bc::NeedsGhostLayer, g::HaloArrays.FaceGeometry) =
    halo_width(g) > 0 ? bc : throw(ArgumentError("NeedsGhostLayer prepared on a face without ghosts"))

@testset "KernelAbstractions extension: a width-0 face is not prepared" begin
    x = reshape(collect(1.0:42.0), 7, 6)                 # storage of a 5×6 interior, widths (1, 0)
    bc = ((Reflecting(), Repeating()), (NeedsGhostLayer(), NeedsGhostLayer()))
    cpu = LocalHaloArray(copy(x), (1, 0), bc)
    dev = LocalHaloArray(JLArray(copy(x)), (1, 0), bc)
    synchronize_halo!(cpu)
    synchronize_halo!(dev)                               # the fused launch: threw before the fix
    @test Array(parent(dev)) == parent(cpu)
    @test_throws ArgumentError HaloArrays.prepare_boundary(NeedsGhostLayer(),
        HaloArrays._face_geometry(cpu, Side(1), Dim(2), NeedsGhostLayer()))
end

@testset "KernelAbstractions extension: GPU face copies" begin
    # JLArray storage must take the kernel path for these tests to mean anything
    @test !(KA.get_backend(JLArray(zeros(2))) isa KA.CPU)

    # all-periodic single blocks: the fused fill equals the broadcast fill, 1–4D, halo 1–2
    for (dims, h) in (((6,), 1), ((5, 6), 1), ((4, 5, 6), 2), ((3, 4, 3, 4), 1))
        x = rand(dims .+ 2h...)
        ref = LocalHaloArray(copy(x), h, :periodic)
        synchronize_halo!(ref)
        dev = LocalHaloArray(JLArray(copy(x)), h, :periodic)
        @test HaloArrays._fused_fill!(dev)                        # handled by the fused kernel
        @test Array(parent(dev)) == parent(ref)
        dev2 = LocalHaloArray(JLArray(copy(x)), h, :periodic)
        synchronize_halo!(dev2)                                    # the public entry point
        @test Array(parent(dev2)) == parent(ref)
    end

    # `storage=` allocates on the device directly; the collection constructors pass it down
    jlzeros(T, d...) = JLArray(zeros(T, d...))
    g = LocalHaloArray(Float32, (5, 6), 1; boundary_condition=:periodic, storage=jlzeros)
    @test parent(g) isa JLArray{Float32,2} && size(parent(g)) == (7, 8)
    gref = LocalHaloArray(Float32, (5, 6), 1; boundary_condition=:periodic)
    interior_view(g) .= 1.0f0
    interior_view(gref) .= 1.0f0
    synchronize_halo!(g)
    synchronize_halo!(gref)
    @test Array(parent(g)) == parent(gref)
    gs = MultiHaloArray(LocalHaloArray, Float32, (5, 6), 1; fields=(:a, :b), boundary_condition=:periodic, storage=jlzeros)
    @test parent(gs.b) isa JLArray{Float32,2}

    # mixed conditions: one fused launch over all rule faces
    x = rand(8, 9)
    bc = ((Periodic(), Periodic()), (Repeating(), Repeating()))
    ref = LocalHaloArray(copy(x), 1, bc)
    synchronize_halo!(ref)
    dev = LocalHaloArray(JLArray(copy(x)), 1, bc)
    @test HaloArrays._fused_fill!(dev)
    @test Array(parent(dev)) == parent(ref)
    dev2 = LocalHaloArray(JLArray(copy(x)), 1, bc)
    synchronize_halo!(dev2)
    @test Array(parent(dev2)) == parent(ref)

    # one condition per component of a cell: the rule picks it inside the kernel
    wall = PerComponent(Repeating(), Antireflecting(), Extrapolation(1))
    for kw in ((; leading_axes=(3,)), (; trailing_axes=(3,)))
        xc = haskey(kw, :leading_axes) ? rand(3, 8, 9) : rand(8, 9, 3)
        bcc = ((wall, wall), (Periodic(), Periodic()))
        refc = LocalHaloArray(copy(xc), 1, bcc; kw...)
        synchronize_halo!(refc)
        devc = LocalHaloArray(JLArray(copy(xc)), 1, bcc; kw...)
        synchronize_halo!(devc)
        @test Array(parent(devc)) == parent(refc)
    end

    # NoBoundaryCondition faces are skipped by the fused launch: their ghosts keep the sentinel
    x = rand(7, 6, 5); x[1, :, :] .= -7.0; x[end, :, :] .= -7.0
    bcn = ((NoBoundaryCondition(), NoBoundaryCondition()), (Mirror(1), Extrapolation(1)), (Periodic(), Periodic()))
    ref = LocalHaloArray(copy(x), 1, bcn); synchronize_halo!(ref)
    dev = LocalHaloArray(JLArray(copy(x)), 1, bcn)
    @test HaloArrays._fused_fill!(dev)
    @test Array(parent(dev)) == parent(ref)
    @test all(==(-7.0), Array(parent(dev))[1, 2:end-1, 2:end-1]) && all(==(-7.0), Array(parent(dev))[end, 2:end-1, 2:end-1])
    # a block with no rule face at all is handled trivially
    @test HaloArrays._fused_fill!(LocalHaloArray(JLArray(zeros(4, 4)), 1, :noboundary))

    # the per-face kernel is still the path for a single face
    dev = LocalHaloArray(JLArray(copy(x)), 1, bcn)
    boundary_condition!(dev, Side(1), Dim(2))
    @test Array(parent(dev))[2:end-1, 1, 2:end-1] == parent(ref)[2:end-1, 1, 2:end-1]

    # MPI HaloArray on one rank, device storage: physical faces fused, periodic faces are exchange faces
    if MPI.Comm_size(MPI.COMM_WORLD) == 1
        topo = CartesianTopology(MPI.COMM_WORLD, (0, 0); periodic = (true, false))
        bch = ((Periodic(), Periodic()), (Mirror(-1), Extrapolation(2)))
        h = HaloArray(Float64, (6, 7), 1, topo; boundary_condition = bch)
        interior_view(h) .= rand(6, 7)
        hd = adapt(JLArray, h)
        @test !HaloArrays._rule_owns(hd, Side(1), Dim(1))                      # periodic: exchanged, not filled
        @test HaloArrays._rule_owns(hd, Side(2), Dim(2))
        @test HaloArrays._fused_fill!(hd)
        synchronize_halo!(h)
        @test Array(parent(hd))[2:end-1, 1] == parent(h)[2:end-1, 1]
        @test Array(parent(hd))[2:end-1, end] == parent(h)[2:end-1, end]
    end

    # rules on the device: built-ins, a custom type and a closure, fused, vs the CPU fill
    for (dims, h) in (((7,), 2), ((6, 5), 1), ((4, 5, 6), 2), ((3, 4, 3, 4), 1))
        x = rand(dims .+ 2h...)
        bcr = ntuple(d -> d == 1 ? (Mirror(-1), Extrapolation(2)) :
                          d == 2 ? (Repeating(), DirichletExt(0.5)) :
                          d == 3 ? ((u, k) -> u(0) + 0.1k, Periodic()) :
                                   (Periodic(), Mirror(1)), length(dims))
        ref = LocalHaloArray(copy(x), h, bcr); synchronize_halo!(ref)
        dev = LocalHaloArray(JLArray(copy(x)), h, bcr)
        @test HaloArrays._fused_fill!(dev)
        @test Array(parent(dev)) ≈ parent(ref)
    end

    # slab copy between a view and a dense buffer, both directions, and the shape check
    a = JLArray(rand(6, 7))
    v = view(a, 2:5, 3:5)
    buf = JLArray(zeros(4, 3))
    HaloArrays._copy_slab!(buf, v)
    @test Array(buf) == Array(a)[2:5, 3:5]
    b = JLArray(zeros(6, 7))
    HaloArrays._copy_slab!(view(b, 2:5, 3:5), buf)
    @test Array(b)[2:5, 3:5] == Array(buf)
    @test_throws DimensionMismatch HaloArrays._copy_slab!(JLArray(zeros(3, 3)), v)

    # host storage keeps the broadcast path; the device synchronization is a no-op there
    @test HaloArrays._slab_backend(view(zeros(4, 4), 1:2, 1:2), zeros(2, 2)) === nothing
    @test HaloArrays._device_synchronize(zeros(2)) === nothing
    @test HaloArrays._device_synchronize(JLArray(zeros(2))) === nothing

    # storage without a KernelAbstractions backend (BitArray) keeps working with the extension loaded
    bits = LocalHaloArray(falses(6, 6), 1, :periodic)
    interior_view(bits) .= true
    @test HaloArrays._device_synchronize(parent(bits)) === nothing
    synchronize_halo!(bits)
    @test all(parent(bits)[2:5, 1]) && all(parent(bits)[1, 2:5]) && !parent(bits)[1, 1]

    # stepped-view storage: the offset kernels do not apply, the broadcast path does
    base = rand(12, 9)
    ref = LocalHaloArray(copy(base)[1:2:12, :], 1, bc)
    synchronize_halo!(ref)
    dbase = JLArray(copy(base))
    strided = LocalHaloArray(view(dbase, 1:2:12, :), 1, bc)
    @test HaloArrays._slab_backend(ghost_view(strided, Side(1), Dim(1)), edge_view(strided, Side(2), Dim(1))) === nothing
    synchronize_halo!(strided)
    @test Array(dbase)[1:2:12, :] == parent(ref)

    # fewer interior cells than the halo width is not a periodic geometry
    @test_throws ArgumentError LocalHaloArray(zeros(5, 8), 2, :periodic)
    @test_throws ArgumentError LocalHaloArray(JLArray(zeros(5, 8)), 2, :periodic)
    @test LocalHaloArray(zeros(5, 8), 2, :repeating) isa LocalHaloArray

    # a rule capturing an array: the capture is adapted with the halo array
    # (host table → device table) and again at launch (device table → kernel form)
    table_rule(table) = FunctionBC((u, k) -> table[k] + u(0))
    x = rand(12); x[3:10] .= 1:8                      # 8 interior cells, halo 2
    ref = LocalHaloArray(copy(x), 2, ((table_rule([10.0, 20.0]), Repeating()),))
    synchronize_halo!(ref)
    @test parent(ref)[1:2] == [20.0 + 1, 10.0 + 1]      # storage index 1 is the ghost at distance 2
    host_captured = LocalHaloArray(JLArray(copy(x)), 2, ((table_rule([10.0, 20.0]), Repeating()),))
    moved = adapt(JLArray, host_captured)
    @test moved.boundary_condition[1][1].f.table isa JLArray
    @test moved.boundary_condition[1][2] === Repeating()
    synchronize_halo!(moved)
    @test Array(parent(moved)) == parent(ref)
    device_captured = LocalHaloArray(JLArray(copy(x)), 2, ((table_rule(JLArray([10.0, 20.0])), Repeating()),))
    synchronize_halo!(device_captured)
    @test Array(parent(device_captured)) == parent(ref)
    @test adapt(Array, moved).boundary_condition[1][1].f.table isa Vector{Float64}

    # BLAS-1 on device storage: the broadcast fallbacks of `_interior_map!`
    xa, ya = rand(8, 7), rand(8, 7)
    cx, cy = LocalHaloArray(copy(xa), 1, bc), LocalHaloArray(copy(ya), 1, bc)
    dx, dy = LocalHaloArray(JLArray(copy(xa)), 1, bc), LocalHaloArray(JLArray(copy(ya)), 1, bc)
    for (op!, args) in ((rmul!, (0.5,)), (lmul!, ()), (axpy!, ()), (axpby!, ()))
        if op! === rmul!
            rmul!(cx, 0.5); rmul!(dx, 0.5)
        elseif op! === lmul!
            lmul!(2.0, cy); lmul!(2.0, dy)
        elseif op! === axpy!
            axpy!(1.5, cx, cy); axpy!(1.5, dx, dy)
        else
            axpby!(1.5, cx, -0.25, cy); axpby!(1.5, dx, -0.25, dy)
        end
        @test Array(parent(dx)) ≈ parent(cx) && Array(parent(dy)) ≈ parent(cy)
    end
    @test Array(parent(dx))[1, :] == xa[1, :]                         # ghosts untouched
end

@testset "KernelAbstractions extension: a device array runs as one chunk" begin
    jlzeros(T, dims...) = JLArray(zeros(T, dims...))
    topo = CartesianTopology(MPI.COMM_SELF, (1, 1); periodic=(true, true))
    # asked for at construction: refused
    @test_throws ArgumentError LocalHaloArray(Float32, (8, 8), 1; boundary_condition=:periodic, storage=jlzeros, chunks=4)
    @test_throws ArgumentError LocalHaloArray(JLArray(zeros(Float32, 10, 10)), 1, :periodic; chunks=2)
    @test_throws ArgumentError HaloArray(Float32, (8, 8), 1, topo; boundary_condition=:periodic, storage=jlzeros, chunks=4)
    one = LocalHaloArray(Float32, (8, 8), 1; boundary_condition=:periodic, storage=jlzeros, thread_backend=ThreadsBackend())
    @test HaloArrays._block_count(one) == 1 && thread_backend(one) isa ThreadsBackend
    # moved to a device: the chunks stay behind, the cells and the backend come along
    for cpu in (LocalHaloArray(Float32, (8, 8), 1; boundary_condition=:periodic, chunks=4, thread_backend=ThreadsBackend()),
                HaloArray(Float32, (8, 8), 1, topo; boundary_condition=:periodic, chunks=4, thread_backend=ThreadsBackend()))
        fill_from_global_indices!(I -> Float32(I[1] + 10 * I[2]), cpu)
        dev = adapt(JLArray, cpu)
        @test parent(dev) isa JLArray
        @test HaloArrays._block_count(dev) == 1 && thread_backend(dev) isa ThreadsBackend
        @test HaloArrays._block_count(similar(dev)) == 1
        dev .= 2 .* dev
        @test Array(interior_view(dev)) == 2 .* interior_view(cpu)
        @test sum(dev) == 2 * sum(cpu)
        @test HaloArrays._block_count(adapt(Array, cpu)) == 4          # host to host: unchanged
    end
    # a collection moves field by field
    s = MultiHaloArray(LocalHaloArray, Float32, (8, 8), 1; fields=(:a, :b), boundary_condition=:periodic, chunks=2)
    @test all(f -> HaloArrays._block_count(f) == 1, HaloArrays.eachfield(adapt(JLArray, s)))
end

# Kernels a user writes on the blocks of `foreach_block`, launched on device
# storage (JLArrays) and compared with the same loops on the host.
@kernel function _ka_update!(d, s, cells)
    I = cells[@index(Global, Cartesian)]
    @inbounds siteview(d, I) .= 2 .* sitevector(s, I) .+ 1
end
@kernel function _ka_scatter!(d, s, pairs)
    IL, IR = pairs[@index(Global, Cartesian)]
    F = sitevector(s, IR) - sitevector(s, IL)
    @inbounds siteview(d, IL) .-= F
    @inbounds siteview(d, IR) .+= F
end
@kernel function _ka_red_black!(s, w, e)
    J = @index(Global, Cartesian)
    if is_cell_inbounds(w, J)
        I = cell_index(w, J)
        @inbounds s[I] = 0.25f0 * (s[I + e[1]] + s[I - e[1]] + s[I + e[2]] + s[I - e[2]])
    end
end
@kernel function _ka_red_black_linear!(x, w)
    J = @index(Global, NTuple)
    if is_cell_inbounds(w, J)
        i = cell_linear_index(w, J)
        st = cell_strides(w)
        @inbounds x[i] = 0.25f0 * (x[i + st[1]] + x[i - st[1]] + x[i + st[2]] + x[i - st[2]])
    end
end

# A lattice kernel in the index type of the window: the sum over the neighbours
# at `i ± stride` and the site number in the whole domain.
@kernel function _ka_neighbours!(d, site, p, w)
    J = @index(Global, NTuple)
    if is_cell_inbounds(w, J)
        i = cell_linear_index(w, J)
        @inbounds siteview(d, i) .= sum(map(@inline(s -> sitevector(p, i + s) + sitevector(p, i - s)), cell_strides(w)))
        @inbounds site[i] = global_cell_linear_index(w, J)
    end
end

# Two fields with different field axes in one launch: each has its own window,
# the same launch index gives the cell of each in its own storage.
@kernel function _ka_two_windows!(dc, dw, c, w, wc, ww)
    J = @index(Global, NTuple)
    if is_cell_inbounds(wc, J)
        i, j = cell_linear_index(wc, J), cell_linear_index(ww, J)
        e = cell_strides(wc)[1]
        @inbounds siteview(dc, i) .= sitevector(c, i + e) .- sitevector(c, i) .+ sum(sitevector(w, j))
        @inbounds siteview(dw, j) .= 2 .* sitevector(w, j) .+ sitevector(c, i)[1]
    end
end

@testset "KernelAbstractions: one launch on two fields with different field axes" begin
    new(; kw...) = LocalHaloArray(Float32, (9, 8), 1; boundary_condition=:periodic, kw...)
    host = MultiHaloArray((; c=new(leading_axes=(4,)), w=new(leading_axes=(2,), trailing_axes=(3,))))
    fill_from_global_indices!(I -> Float32(sin(I[1] + 3I[2])), host); synchronize_halo!(host)
    expected = zero(host)
    foreach_block(expected, host) do d, s
        e = unit_vector(s, 1)
        for I in interior_cells(s)
            siteview(d.c, I) .= sitevector(s.c, I + e) .- sitevector(s.c, I) .+ sum(sitevector(s.w, I))
            siteview(d.w, I) .= 2 .* sitevector(s.w, I) .+ sitevector(s.c, I)[1]
        end
    end
    dev = adapt(JLArray, host)
    @testset "index_type = $T" for T in (Int32, Int64)
        out = zero(dev)
        for color in 0:1
            foreach_block(out, dev) do d, s
                wc, ww = interior_cell_window(s.c, color; index_type=T), interior_cell_window(s.w, color; index_type=T)
                @test size(wc) == size(ww) && cell_strides(wc) != cell_strides(ww)
                _ka_two_windows!(KA.get_backend(parent(s.c)))(d.c, d.w, s.c, s.w, wc, ww; ndrange=size(wc))
            end
        end
        @test Array(interior_view(out.c)) ≈ interior_view(expected.c)
        @test Array(interior_view(out.w)) ≈ interior_view(expected.w)
    end
end

@testset "KernelAbstractions: a lattice kernel for every index type" begin
    host = MultiHaloArray(LocalHaloArray, Float32, (9, 8, 5), 1; fields=(:a, :b), boundary_condition=:periodic)
    fill_from_global_indices!(I -> (I[1] + 10I[2] + 100I[3], sin(I[1] * I[2]) + I[3]), host); synchronize_halo!(host)
    expected = similar(host)
    foreach_block(expected, host) do d, s
        for I in interior_cells(s)
            siteview(d, I) .= sum(map(e -> sitevector(s, I + e) + sitevector(s, I - e), unit_vector(s)))
        end
    end
    dev = adapt(JLArray, host)
    backend = KA.get_backend(parent(dev.a))
    sites = LinearIndices(size(host.a))
    @testset "index_type = $T" for T in (Int32, UInt32, Int64, UInt64)
        out = similar(dev); fill!(out, 0)
        number = JLArray(zeros(Int, size(parent(host.a))))
        for color in 0:1
            foreach_block(out, dev) do d, s
                w = interior_cell_window(s, color; index_type=T)
                @test w isa CellRanges{3,1,T}
                _ka_neighbours!(backend)(parent(d), number, parent(s), w; ndrange=size(w))            # a collection: nothing to pass
            end
        end
        @test all(k -> Array(interior_view(out[k])) ≈ interior_view(expected[k]), 1:2)
        @test Array(number)[interior_range(host.a)...] == sites
    end
end

@testset "KernelAbstractions: kernels launched on the blocks of a device array" begin
    init(I) = (Float32(I[1] + 10I[2]), Float32(sin(I[1]) * I[2]), 1.0f0)
    host = MultiHaloArray(LocalHaloArray, Float32, (9, 8), 1; fields=(:a, :b, :c), boundary_condition=:periodic)
    fill_from_global_indices!(init, host); synchronize_halo!(host)
    dev = adapt(JLArray, host)
    backend = KA.get_backend(parent(dev.a))
    same(x, y) = all(k -> Array(interior_view(x[k])) ≈ interior_view(y[k]), 1:3)

    # every cell: the range of the block indexed with the launch index
    dhost, ddev = similar(host), similar(dev)
    foreach_block(dhost, host) do d, s
        for I in interior_cells(s)
            siteview(d, I) .= 2 .* sitevector(s, I) .+ 1
        end
    end
    foreach_block(ddev, dev) do d, s
        cells = interior_cells(s)
        _ka_update!(backend)(d, s, cells; ndrange=size(cells))
    end
    @test same(ddev, dhost)

    # a face scatter by colour: `face_pairs(s, dim, color)[J]`
    fill!(dhost, 0); fill!(ddev, 0)
    for dim in 1:2, color in 0:1
        foreach_block(dhost, host) do d, s
            for (IL, IR) in face_pairs(s, dim, color)
                F = sitevector(s, IR) - sitevector(s, IL)
                siteview(d, IL) .-= F
                siteview(d, IR) .+= F
            end
        end
        foreach_block(ddev, dev) do d, s
            pairs = face_pairs(s, dim, color)
            _ka_scatter!(backend)(d, s, pairs; ndrange=size(pairs))
        end
    end
    @test same(ddev, dhost)

    # one colour of the cells in one launch: the window, Cartesian and linear index
    for linear in (false, true), color in 0:1
        a, g = copy(host.a), copy(dev.a)
        foreach_block(a) do s
            e = unit_vector(s)
            for cells in interior_cells(s, color), I in cells
                s[I] = 0.25f0 * (s[I + e[1]] + s[I - e[1]] + s[I + e[2]] + s[I - e[2]])
            end
        end
        foreach_block(g) do s
            w = interior_cell_window(s, color)
            linear ? _ka_red_black_linear!(backend)(parent(s), w; ndrange=size(w)) :
                     _ka_red_black!(backend)(s, w, unit_vector(s); ndrange=size(w))
        end
        @test Array(parent(g)) ≈ parent(a)
    end
end

# `mapreduce_local_slices!` on device storage: the result is a device array.
@testset "KernelAbstractions extension: mapreduce_local_slices!" begin
    h = LocalHaloArray(Float32, (12, 10, 8), 1; boundary_condition=:periodic)
    fill_from_global_indices!(I -> (I[1] + 10 * I[2] + 100 * I[3]) / 64, h)
    synchronize_halo!(h)
    g = Adapt.adapt(JLArray, h)
    obs(s, I) = @inbounds SVector(s[I], s[I] * s[I], s[I] * s[I + unit_vector(s, 2)])
    value(s, I) = @inbounds s[I]
    for dims in (1, 2, 3, (1, 2), (3, 1), (2, 3), (1, 2, 3), ())             # one launch, or planes on the device in between
        kept = map(d -> size(h, d), Tuple(dims))
        out = JLArray(fill(NaN32, 3, kept...))
        @test mapreduce_local_slices!(out, obs, +, g; dims) === out
        @test Array(out) ≈ mapreduce_local_slices!(zeros(Float32, 3, kept...), obs, +, h; dims)
        one = JLArray(fill(NaN32, kept...))
        @test Array(mapreduce_local_slices!(one, value, max, g; dims, init=-Inf32)) ==
              mapreduce_local_slices!(zeros(Float32, kept...), value, max, h; dims, init=-Inf32)
    end
    c = MultiHaloArray(LocalHaloArray, Float32, (12, 10, 8), 1; fields=(:a, :b, :c, :d), boundary_condition=:periodic)
    fill_from_global_indices!(I -> (I[1], I[2], I[3], 1) ./ 8, c)
    moments(s, I) = (v = sitevector(s, I); push(v, sum(abs2, v)))
    plane = JLArray(zeros(Float32, 5, 12, 10))
    mapreduce_local_slices!(plane, moments, +, Adapt.adapt(JLArray, c); dims=(1, 2))
    @test Array(plane) ≈ mapreduce_local_slices!(zeros(Float32, 5, 12, 10), moments, +, c; dims=(1, 2))
    @test Array(sum(plane; dims=3)) ≈ sum(Array(plane); dims=3)              # the next step stays on the device
    # the result lives where the storage lives
    @test_throws ArgumentError mapreduce_local_slices!(zeros(Float32, 12), value, +, g; dims=1)
    @test_throws ArgumentError mapreduce_local_slices!(JLArray(zeros(Float32, 12)), value, +, h; dims=1)
end

# `mapreduce_slices` on device storage: one launch per block, the result on the host.
_slice_modes(g, table) = mapreduce_slices(+, g; dims=1) do s, I
    y = global_index(s, I)[2]
    @inbounds s[I] * SVector(table[y, 1], table[y, 2])                 # a device table in the closure
end

@testset "KernelAbstractions extension: mapreduce_slices" begin
    u = LocalHaloArray(Float32, (12, 10, 8), 1; boundary_condition=:periodic)
    fill_from_global_indices!(I -> I[1] + 10 * I[2] + 100 * I[3], u)
    synchronize_halo!(u)
    A = gather_haloarray(u)
    g = Adapt.adapt(JLArray, u)
    @test parent(g) isa JLArray
    value(s, I) = @inbounds s[I]
    for d in 1:3
        @test mapreduce_slices(value, +, g; dims=d) == vec(sum(A; dims=Tuple(setdiff(1:3, d))))
    end
    @test mapreduce_slices(value, +, g; dims=(1, 2)) == dropdims(sum(A; dims=3); dims=3)
    @test mapreduce_slices(value, +, g; dims=(3, 1)) == permutedims(dropdims(sum(A; dims=2); dims=2))
    @test mapreduce_slices(value, +, g; dims=(1, 2, 3)) == A
    @test mapreduce_slices(value, max, g; dims=1, init=-Inf32) == vec(maximum(A; dims=(2, 3)))
    # several removed directions, folded on the device one at a time; a long static result
    h4 = LocalHaloArray(Float32, (4, 3, 5, 2), 1; boundary_condition=:periodic)
    interior_view(h4) .= reshape(1:120, 4, 3, 5, 2)
    g4 = adapt(JLArray, h4)
    @test mapreduce_slices(value, +, g4; dims=2) == vec(sum(interior_view(h4); dims=(1, 3, 4)))
    @test mapreduce_slices(value, max, g4; dims=(4, 1), init=-Inf32) == permutedims(dropdims(maximum(interior_view(h4); dims=(2, 3)); dims=(2, 3)))
    long = mapreduce_slices((s, I) -> s[I] * SVector(ntuple(Float32, Val(70))), +, g; dims=1)
    @test long == vec(sum(A; dims=(2, 3))) .* (SVector(ntuple(Float32, Val(70))),)
    out = zeros(Float64, 12)                                             # the host sums in the type of the result
    @test mapreduce_slices!(out, value, +, g; dims=1) === out && out == vec(sum(Float64.(A); dims=(2, 3)))

    nb = mapreduce_slices(+, g; dims=1) do s, I                          # a neighbour
        @inbounds s[I] * s[I + unit_vector(s, 2)]
    end
    @test nb ≈ [sum(A[i, :, :] .* circshift(A[i, :, :], (-1, 0))) for i in 1:12]       # Float32 sums: the order differs
    table = Float32[y * m for y in 1:10, m in 1:2]
    @test _slice_modes(g, JLArray(table)) ≈ _slice_modes(u, table)

    # a predicate counts, and `init` may widen the values: as on the host
    @test mapreduce_slices((s, I) -> s[I] > 500, +, g; dims=1) == mapreduce_slices((s, I) -> s[I] > 500, +, u; dims=1)
    ints = LocalHaloArray(Int32, (6, 5), 1; boundary_condition=:periodic)
    fill_from_global_indices!(I -> I[1] * I[2], ints)
    gi = Adapt.adapt(JLArray, ints)
    @test mapreduce_slices(value, max, gi; dims=1, init=-Inf) == mapreduce_slices(value, max, ints; dims=1, init=-Inf) == 5.0 .* (1:6)
    @test mapreduce_slices(value, max, gi; dims=1, init=typemin(Int32)) == Int32.(5 .* (1:6))

    c = MultiHaloArray(LocalHaloArray, Float32, (8, 6), 1; fields=(:a, :b), boundary_condition=:periodic)
    fill_from_global_indices!(I -> (I[1], 2 * I[2]), c)
    @test mapreduce_slices((s, I) -> sitevector(s, I), +, Adapt.adapt(JLArray, c); dims=1) ==
          mapreduce_slices((s, I) -> sitevector(s, I), +, c; dims=1)
end

# `fill_from_global_indices!` on device storage: one launch, the same cells as on the host.
@testset "KernelAbstractions extension: fill_from_global_indices! on a device" begin
    profile(I) = Float32(I[1] + 10 * I[2] + 100 * I[3])
    host = LocalHaloArray(Float32, (6, 5, 4), (2, 1, 0); boundary_condition=:periodic)
    dev = adapt(JLArray, host)
    fill!(parent(dev), -1)
    @test fill_from_global_indices!(profile, dev) === dev
    fill!(parent(host), -1); fill_from_global_indices!(profile, host)
    @test parent(dev) isa JLArray && Array(parent(dev)) == parent(host)          # the ghosts are not touched

    # a table on the device, read at the global coordinate
    table = Float32[x^2 for x in 1:6]
    with_table(u, t) = fill_from_global_indices!(I -> t[I[1]], u)
    @test Array(interior_view(with_table(dev, JLArray(table)))) == interior_view(with_table(host, table))

    # field axes: the index runs over the components too
    fh = LocalHaloArray(Float32, (5, 4), 1; leading_axes=(3,), boundary_condition=:periodic)
    fd = adapt(JLArray, fh)
    comp(I) = Float32(I[1] + 10 * I[2] + 100 * I[3])
    fill_from_global_indices!(comp, fh); fill_from_global_indices!(comp, fd)
    @test Array(parent(fd)) == parent(fh)

    # a collection: one value per field
    ch = MultiHaloArray(LocalHaloArray, Float32, (5, 4), 1; fields=(:a, :b), boundary_condition=:periodic)
    cd = adapt(JLArray, ch)
    both(I) = (Float32(I[1]), Float32(2 * I[2]))
    fill_from_global_indices!(both, ch); fill_from_global_indices!(both, cd)
    @test all(k -> Array(parent(cd[k])) == parent(ch[k]), 1:2)
    # fields with field axes: the callback sees the grid index, each field takes its components
    axes_fields() = MultiHaloArray((; c=LocalHaloArray(Float32, (6, 5), 1; leading_axes=3, boundary_condition=:periodic),
                                      w=LocalHaloArray(Float32, (6, 5), 1; trailing_axes=2, boundary_condition=:periodic),
                                      q=LocalHaloArray(Float32, (6, 5), 1; boundary_condition=:periodic)))
    per_cell(I) = (SVector{3,Float32}(I[1], I[2], I[1] * I[2]), Float32(I[1] - I[2]), 7f0)
    ah, ad = axes_fields(), adapt(JLArray, axes_fields())
    fill_from_global_indices!(per_cell, ah); fill_from_global_indices!(per_cell, ad)
    @test all(k -> Array(parent(ad[k])) == parent(ah[k]), 1:3)
    @test ah.c[3, 4, 2] == 8 && ah.w[4, 2, 2] == 2 && ah.q[4, 2] == 7
end

@testset "KernelAbstractions extension: save_blocks / load_blocks! on a device" begin
    path = joinpath(mktempdir(), "restart.bin")
    host = LocalHaloArray(Float32, (6, 5, 4), (2, 1, 0); boundary_condition=:periodic)
    fill_from_global_indices!(I -> Float32(I[1] + 10 * I[2] + 100 * I[3]), host)
    dev = adapt(JLArray, host)
    save_blocks(path, dev)                                   # written from the device
    @test interior_view(load_blocks!(zero(host), path)) == interior_view(host)
    back = load_blocks!(zero(dev), path)                     # read onto the device
    @test parent(back) isa JLArray
    @test Array(interior_view(back)) == interior_view(host)

    new(T; kw...) = LocalHaloArray(T, (4, 4), 1; boundary_condition=:periodic, kw...)
    cells = new(SVector{2,Float32})
    interior_view(cells) .= reshape(SVector{2,Float32}.(1:16, 17:32), 4, 4)
    save_blocks(path, adapt(JLArray, cells))
    @test Array(interior_view(load_blocks!(adapt(JLArray, new(SVector{2,Float32})), path))) == interior_view(cells)

    # an interior that is contiguous on the device (one dimension, a width-0 dimension first)
    line = fill_from_global_indices!(I -> Float32(I[1]), LocalHaloArray(Float32, (9,), 1; boundary_condition=:periodic))
    save_blocks(path, adapt(JLArray, line))
    @test load_blocks!(zero(line), path) == line
    flat = fill_from_global_indices!(I -> Float32(I[1] + 10 * I[2]), LocalHaloArray(Float32, (8, 4), (0, 1); boundary_condition=:periodic))
    save_blocks(path, adapt(JLArray, flat))
    @test Array(interior_view(load_blocks!(adapt(JLArray, zero(flat)), path))) == interior_view(flat)

    axes = fill!(new(Float64; leading_axes=(3,)), 7)
    save_blocks(path, adapt(JLArray, axes))
    @test load_blocks!(new(Float64; leading_axes=(3,)), path) == axes
    two = MultiHaloArray((; a=fill!(new(Float32), 5), c=fill!(new(Float32), 9)))
    save_blocks(path, adapt(JLArray, two))
    read_back = load_blocks!(adapt(JLArray, MultiHaloArray((; a=new(Float32), c=new(Float32)))), path)
    @test Array(interior_view(read_back.a)) == interior_view(two.a)
    @test Array(interior_view(read_back.c)) == interior_view(two.c)
end
