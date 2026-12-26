# ============================================================
# HaloArrays.jl — GPU tutorial  (Metal / KernelAbstractions)
#
# Requirements:
#   import Pkg; Pkg.add(["Metal", "KernelAbstractions"])
#
# Run with:
#   julia --project=examples -t 4 examples/tutorials/gpu.jl
#
# The approach transfers to any KernelAbstractions-compatible
# backend (CUDA, ROCm, oneAPI) by swapping Metal for the
# corresponding package and replacing Metal.MtlArray with
# CuArray / ROCArray / etc.
#
# Sections:
#   1. Moving a HaloArray to the GPU
#   2. Writing a KernelAbstractions kernel on halo storage
#   3. CellRanges — mapping launch indices to storage
#   4. CellRanges of one colour — checkerboard sweeps
#   5. face_pairs — finite-volume flux kernels
#   6. Heat equation on the GPU (2-D)
# ============================================================

using HaloArrays
using KernelAbstractions
using Metal              # swap for CUDA / AMDGPU / oneAPI as needed
using Printf

const KA = KernelAbstractions

# ============================================================
# 1. MOVING A HaloArray TO THE GPU
# ============================================================
#
# LocalHaloArray stores data in any AbstractArray.  To put it on
# the GPU, create the array on CPU, fill initial data, then wrap
# the GPU-transferred storage in a new LocalHaloArray:
#
#   LocalHaloArray(gpu_storage, halo_width, boundary_condition)
#
# The halo width and boundary condition carry over; only the
# backing storage changes.

println("=" ^ 60)
println("Section 1 — Moving a HaloArray to the GPU")
println("=" ^ 60)

nx, ny = 64, 64
halo   = 1

# 1. Create on CPU and fill initial data
phi_cpu = LocalHaloArray(Float32, (nx, ny), halo; boundary_condition=:periodic)
interior_view(phi_cpu) .= 1.0f0
synchronize_halo!(phi_cpu)

# 2. Transfer full halo-padded storage to Metal
phi_gpu = LocalHaloArray(Metal.MtlArray(parent(phi_cpu)), halo, :periodic)
synchronize_halo!(phi_gpu)

println("CPU backend : ", typeof(parent(phi_cpu)))
println("GPU backend : ", typeof(parent(phi_gpu)))
println("storage_size: ", storage_size(phi_gpu))    # same as CPU version
println("halo_width  : ", halo_width(phi_gpu))

# synchronize_halo! on a GPU-backed LocalHaloArray fills ghost cells
# entirely on the GPU — no CPU round-trip.

# ============================================================
# 2. WRITING A KernelAbstractions KERNEL ON HALO STORAGE
# ============================================================
#
# GPU kernels receive parent(u) — the raw halo-padded storage.
# interior_range(u) gives the CartesianIndices of interior cells;
# ghost cells live outside that range but are still valid memory,
# readable for stencil access.
#
# Launch size is the interior-cell size, not the storage size, so
# the kernel maps its global thread index I directly to an interior
# storage index by offsetting by halo_width.

println()
println("=" ^ 60)
println("Section 2 — Basic kernel on halo storage")
println("=" ^ 60)

@kernel function laplacian_kernel!(du, u, inv_dx2, inv_dy2)
    i, j = @index(Global, NTuple)
    # Shift into storage coordinates (halo offset = 1)
    h = 1
    si = i + h
    sj = j + h
    @inbounds du[si, sj] =
        (u[si+1, sj] - 2*u[si, sj] + u[si-1, sj]) * inv_dx2 +
        (u[si, sj+1] - 2*u[si, sj] + u[si, sj-1]) * inv_dy2
end

u_gpu  = phi_gpu
du_gpu = similar(u_gpu)
synchronize_halo!(u_gpu)

backend    = KA.get_backend(parent(u_gpu))
kernel!    = laplacian_kernel!(backend, (16, 16))
launch_size = interior_size(u_gpu)         # (64, 64)
inv_dx2    = Float32((nx)^2)
inv_dy2    = Float32((ny)^2)

kernel!(parent(du_gpu), parent(u_gpu), inv_dx2, inv_dy2; ndrange=launch_size)
KA.synchronize(backend)     # sync because the HOST reads the result next.
# Rule of thumb: launches on one backend queue run in order, so kernels that
# feed each other need no sync in between — synchronize only before the host
# reads device data (skipping the intermediate syncs is ~2x on Metal).

du_cpu = Array(interior_view(du_gpu))
println("max |Δu|  : ", maximum(abs, du_cpu))   # near 0 for constant field

# ============================================================
# 3. CellRanges — MAPPING LAUNCH INDICES TO STORAGE
# ============================================================
#
# Manually adding the halo offset in every kernel is error-prone.
# CellRanges encapsulates the mapping from compact launch
# coordinates (1-based, interior cells only) to storage coordinates
# (1-based, includes ghost padding).
#
# Workflow:
#   1.  foreach_block(u) do s … end hands you the block of the array:
#       its padded storage and its loop regions.
#   2.  region = interior_cell_window(s)
#   3.  Launch with ndrange = size(region); the block goes into the kernel
#       as it is.
#   4.  Inside kernel: I = cell_index(region, J)
#                      where J = @index(Global, NTuple)
#   5.  is_cell_inbounds(region, J) says whether the launch index J is a
#       cell at all: always true for all cells, needed for one colour
#       (section 4).

println()
println("=" ^ 60)
println("Section 3 — CellRanges")
println("=" ^ 60)

@kernel function fill_index_kernel!(data, region::CellRanges{2})
    J = @index(Global, NTuple)
    if is_cell_inbounds(region, J)
        I = cell_index(region, J)
        @inbounds data[I[1], I[2]] = Float32(I[1] * 100 + I[2])
    end
end

kernel2! = fill_index_kernel!(backend, (16, 16))
foreach_block(u_gpu) do s
    region = interior_cell_window(s)
    println("launch size (interior)  : ", size(region))
    println("first interior cell     : ", cell_index(region, CartesianIndex(1, 1)))   # storage coords, = (halo+1, halo+1)
    kernel2!(s, region; ndrange=size(region))
end
KA.synchronize(backend)

corner_val = Array(parent(u_gpu))[halo+1, halo+1]
println("storage[2,2] (J=1,1) : ", corner_val)   # I=(2,2) → 2*100+2 = 202.0

# ============================================================
# 4. CellRanges OF ONE COLOUR — CHECKERBOARD SWEEPS
# ============================================================
#
# For in-place Gauss-Seidel or Metropolis updates where a cell
# reads its own updated neighbours, you must split the interior cells
# into two non-adjacent subsets (checkerboard coloring).
# Cells of the same color are independent and can be updated in
# one parallel kernel launch.
#
# interior_cell_window(s, color; compressed_dim)
#   The same CellRanges type, for one colour: the launch is compressed
#   by two along compressed_dim (a free choice of spatial dimension).
#   With an odd number of cells along it the launch reaches one cell
#   past the interior on half of the rows: the kernel checks
#   is_cell_inbounds(region, J).

println()
println("=" ^ 60)
println("Section 4 — CellRanges of one colour (checkerboard)")
println("=" ^ 60)

@kernel function checkerboard_kernel!(data, region::CellRanges{2})
    J = @index(Global, NTuple)
    if is_cell_inbounds(region, J)
        I = cell_index(region, J)
        # Read 4 neighbours (already updated opposite-color cells
        # are safe because they are not in this launch)
        @inbounds begin
            nb_sum = data[I[1]+1, I[2]] + data[I[1]-1, I[2]] +
                     data[I[1], I[2]+1] + data[I[1], I[2]-1]
            data[I[1], I[2]] = nb_sum / 4.0f0
        end
    end
end

kern_cb!  = checkerboard_kernel!(backend, (16, 16))

# The colour loop is outside the block loop: the ghosts are refreshed between
# the two colours.
for color in 0:1
    synchronize_halo!(u_gpu)   # ghost broadcasts share the queue: ordered, no sync

    foreach_block(u_gpu) do s
        region_c = interior_cell_window(s, color; compressed_dim=2)
        println("color=$color  launch size : ", size(region_c))
        any(==(0), size(region_c)) || kern_cb!(s, region_c; ndrange=size(region_c))
    end
end
KA.synchronize(backend)        # once, after both colors

# ============================================================
# 5. face_pairs — FINITE-VOLUME FLUX KERNELS
# ============================================================
#
# Finite-volume loops iterate over faces.  The faces of a block are
# plain ranges, so they go into a kernel as they are:
#
#   pairs = face_pairs(s, dim[, color]) — every face touching the interior
#       along dim (the two boundary faces + the internal faces), as the two
#       cells on either side; pass a color (0/1) for the race-free
#       checkerboard used by parallel scatter.
#
# Launch over size(pairs); inside the kernel
#   IL, IR = pairs[@index(Global, Cartesian)]
# are the cells below and above the face; scatter the flux onto both.
# Two faces of the same color share no cell, so one launch per color is
# race-free; uncolored pairs are for kernels that write one cell only.

println()
println("=" ^ 60)
println("Section 5 — face_pairs")
println("=" ^ 60)

@kernel function flux_accumulate_kernel!(du, u, pairs, inv_dx)
    J = @index(Global, Cartesian)
    @inbounds begin
        IL, IR = pairs[J]
        flux = 0.5f0 * (u[IL] + u[IR]) * inv_dx   # simple central flux
        # the face contributes to both adjacent cells
        du[IL] -= flux
        du[IR] += flux
    end
end

dim = 1

# Launch the scatter once per color, after a halo refresh (the faces on the
# block boundary read a ghost cell).
synchronize_halo!(u_gpu)
fill!(du_gpu, 0.0f0)
flux_k! = flux_accumulate_kernel!(backend, (16, 16))
foreach_block(du_gpu, u_gpu) do d, s
    println("dim=1  face launch size      : ", size(face_pairs(s, dim)))
    println("dim=1  checkerboard color 0  : ", size(face_pairs(s, dim, 0)))
    println("dim=1  checkerboard color 1  : ", size(face_pairs(s, dim, 1)))
    for color in 0:1
        pairs = face_pairs(s, dim, color)
        flux_k!(d, s, pairs, Float32(nx); ndrange=size(pairs))
    end
end
KA.synchronize(backend)
println("dim=1  flux divergence, max |du| : ", maximum(abs, Array(interior_view(du_gpu))))

# ============================================================
# 6. HEAT EQUATION ON THE GPU (2-D)
# ============================================================
#
# We put everything together: GPU-backed LocalHaloArray, a
# KernelAbstractions kernel using CellRanges, and explicit
# Euler time integration.

println()
println("=" ^ 60)
println("Section 6 — Heat equation on the GPU (2-D)")
println("=" ^ 60)

@kernel function heat_rhs_kernel!(du, u, region::CellRanges{2}, inv_dx2, inv_dy2)
    J = @index(Global, NTuple)
    if is_cell_inbounds(region, J)
        I = cell_index(region, J)
        @inbounds du[I[1], I[2]] =
            (u[I[1]+1, I[2]] - 2*u[I[1], I[2]] + u[I[1]-1, I[2]]) * inv_dx2 +
            (u[I[1], I[2]+1] - 2*u[I[1], I[2]] + u[I[1], I[2]-1]) * inv_dy2
    end
end

@kernel function euler_update_kernel!(u_next, u, du, region::CellRanges{2}, dt)
    J = @index(Global, NTuple)
    if is_cell_inbounds(region, J)
        I = cell_index(region, J)
        @inbounds u_next[I[1], I[2]] = u[I[1], I[2]] + dt * du[I[1], I[2]]
    end
end

function run_heat_gpu(; n=(128,128), alpha=1.0f0, nt=200, cfl=0.4f0, groupsize=(16,16))
    h = 1

    # Build on CPU, transfer to GPU
    cpu = LocalHaloArray(Float32, n, h; boundary_condition=:periodic)
    fill_from_global_indices!(cpu) do I
        cx, cy = (n[1]+1)/2f0, (n[2]+1)/2f0
        r2 = ((I[1]-cx)/(n[1]/8f0))^2 + ((I[2]-cy)/(n[2]/8f0))^2
        return 1.0f0 + exp(-r2)
    end
    synchronize_halo!(cpu)

    u     = LocalHaloArray(Metal.MtlArray(parent(cpu)), h, :periodic)
    u_nxt = LocalHaloArray(Metal.MtlArray(similar(parent(cpu))), h, :periodic)
    du    = LocalHaloArray(Metal.MtlArray(similar(parent(cpu))), h, :periodic)

    synchronize_halo!(u)

    bk      = KA.get_backend(parent(u))
    dx      = 1.0f0 / n[1]
    dy      = 1.0f0 / n[2]
    dt      = cfl / (alpha * (inv(dx^2) + inv(dy^2)))
    inv_dx2 = alpha / dx^2
    inv_dy2 = alpha / dy^2

    rhs_k!  = heat_rhs_kernel!(bk, groupsize)
    step_k! = euler_update_kernel!(bk, groupsize)

    u0max = maximum(Array(interior_view(u)))

    cur, nxt = u, u_nxt
    for _ in 1:nt
        # halo refresh, rhs and update are chained on the backend queue — no
        # host sync inside the time loop.
        synchronize_halo!(cur)
        foreach_block(nxt, du, cur) do out, d, s
            region = interior_cell_window(s)
            rhs_k!(d, s, region, inv_dx2, inv_dy2; ndrange=size(region))
            step_k!(out, s, d, region, dt; ndrange=size(region))
        end
        cur, nxt = nxt, cur
    end
    synchronize_halo!(cur)
    KA.synchronize(bk)         # the host reads the result below

    # Bring a slice back to CPU for inspection
    result_cpu = Array(interior_view(cur))
    umax = maximum(result_cpu)

    @printf("  GPU heat: n=%dx%d  dt=%.2e  nt=%d  max(u₀)=%.4f  max(u)=%.4f\n",
        n..., dt, nt, u0max, umax)
    return cur
end

run_heat_gpu()

println()
println("GPU tutorial complete.")
