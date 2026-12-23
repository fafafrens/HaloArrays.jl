# ============================================================
# HaloArrays.jl — threads on one array (chunks) tutorial
#
# Run with:
#   julia --project=examples -t 4 examples/tutorials/threaded.jl
#
# Sections:
#   1. Chunks — one block of storage, its loops on several threads
#   2. What a chunk is: its cells and its faces
#   3. Loops that write only their own cell
#   4. Loops that write a neighbour: face colours (1-D Burgers)
#   5. In-place stencils: cell colours
#   6. Several fields, static cells, per-chunk values
# ============================================================

using HaloArrays
using Printf
using Random
using StaticArrays

println("Julia threads available: ", Threads.nthreads())

# ============================================================
# 1. CHUNKS — ONE BLOCK OF STORAGE, ITS LOOPS ON SEVERAL THREADS
# ============================================================
#
# A LocalHaloArray is one padded array.  Two keywords make its loops
# run on threads:
#
#   chunks          in how many pieces the cells are cut (default 1)
#   thread_backend  what runs the pieces (default SerialBackend():
#                   one after the other, on the calling thread)
#
# Nothing else changes: the storage, the ghost cells and
# synchronize_halo! are those of the serial array.
#
#   8 cells, halo 1, 2 chunks:
#
#     storage:   [ ghost | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | ghost ]
#     chunk 1:           | 1   2   3   4 |
#     chunk 2:                           | 5   6   7   8 |
#
# The cells are cut along the LAST grid dimension, so in 2-D and 3-D
# every chunk is a contiguous slab of memory.  The same two keywords
# exist on the MPI HaloArray: threads inside every rank.

println("=" ^ 60)
println("Section 1 — Chunks")
println("=" ^ 60)

nchunks = max(2, Threads.nthreads())
nx      = 8 * nchunks

u = LocalHaloArray(Float64, (nx,), 1; boundary_condition=:periodic,
                   chunks=nchunks, thread_backend=ThreadsBackend())

println("size           : ", size(u))
println("storage_size   : ", storage_size(u))      # one array: nx + 2 ghosts
println("tile_count     : ", tile_count(u))        # 1: there are no tiles
println("thread_backend : ", thread_backend(u))
println("chunks         : ", length(PerBlock(identity, u)))

# ============================================================
# 2. WHAT A CHUNK IS: ITS CELLS AND ITS FACES
# ============================================================
#
# foreach_block hands the kernel one block per chunk.  A block knows
# its cells (interior_cells) and its faces (face_pairs); it indexes
# the storage of the whole array.
#
# A face is named by its lower cell.  A chunk leaves the face below
# its first row to the chunk below, so the chunks together visit
# every face exactly once.

println()
println("=" ^ 60)
println("Section 2 — Cells and faces of a chunk")
println("=" ^ 60)

cells = PerBlock(b -> Ref((0, 0)), u)
faces = PerBlock(b -> Ref(0), u)
foreach_block(u, cells, faces) do s, c, f
    I = interior_cells(s)
    c[] = (global_index(s, first(I))[1], global_index(s, last(I))[1])
    f[] = length(face_pairs(s, 1))
end
for b in 1:nchunks
    println("  chunk $b: cells ", parent(cells)[b][], ", ", parent(faces)[b][], " faces")
end
println("faces in all: ", sum(f -> f[], parent(faces)), " (", nx + 1, " for one block)")

# ============================================================
# 3. LOOPS THAT WRITE ONLY THEIR OWN CELL
# ============================================================
#
# A kernel that writes the cell it visits and reads other arrays is
# safe on chunks as it stands: no two chunks write the same cell.
# Fills, broadcasts, reductions and BLAS-1 operations are of this
# kind and run chunk by chunk without any change.

println()
println("=" ^ 60)
println("Section 3 — Own-cell loops")
println("=" ^ 60)

function laplacian!(du, u)
    foreach_block(du, u) do d, s
        e = unit_vector(s, 1)
        @inbounds for I in interior_cells(s)
            d[I] = s[I + e] - 2 * s[I] + s[I - e]
        end
    end
    return du
end

fill_from_global_indices!(I -> sinpi(2 * (I[1] - 0.5) / nx), u)
synchronize_halo!(u)                # the halo refresh of one block
du = laplacian!(similar(u), u)
du .= du .* nx^2                    # broadcast: chunk by chunk
@printf("  max |u'' + (2π)² u| = %.2e\n", maximum(abs, du .+ (2π)^2 .* u))
@printf("  sum(u) = %.2e  (a reduction over the chunks)\n", sum(u))

# ============================================================
# 4. LOOPS THAT WRITE A NEIGHBOUR: FACE COLOURS (1-D BURGERS)
# ============================================================
#
# ∂u/∂t + ∂(u²/2)/∂x = 0   on [0,1] periodic, Euler + Rusanov flux.
#
# The flux through a face leaves its lower cell IL and enters its
# upper cell IR: the kernel writes TWO cells per face.  At a chunk
# boundary IR belongs to the next chunk, which is scattering at the
# same time.  The chunks share their storage and the library does
# not guard it: an uncoloured face loop on chunks gives results that
# change from run to run, without an error.
#
# The cure is to scatter one face colour at a time.  Two faces of
# one colour have no cell in common, so chunks never meet:
#
#     for color in 0:1
#         foreach_block(du, u) do d, s
#             for (IL, IR) in face_pairs(s, 1, color) ...
#
# The coloured loop is also correct on one chunk and on an MPI rank.

println()
println("=" ^ 60)
println("Section 4 — Threaded Burgers equation (1-D), faces by colour")
println("=" ^ 60)

@inline rusanov_flux(ul, ur) =
    0.5*(0.5*ul^2 + 0.5*ur^2) - 0.5*max(abs(ul), abs(ur))*(ur - ul)

# du = -∂f/∂x, accumulated face by face, one colour at a time.
function burgers_rhs!(du, u, dx)
    fill!(du, zero(eltype(du)))
    synchronize_halo!(u)
    invdx = inv(dx)
    for color in 0:1
        foreach_block(du, u) do d, s
            for (IL, IR) in face_pairs(s, 1, color)
                f = rusanov_flux(s[IL], s[IR]) * invdx
                d[IL] -= f
                d[IR] += f
            end
        end
    end
    return du
end

function burgers_step!(u_next, u, du, dt, dx)
    burgers_rhs!(du, u, dx)
    u_next .= u .+ dt .* du          # broadcast: every chunk, on the thread backend
    return u_next
end

function run_burgers(; nx=200, steps=300, cfl=0.4, kwargs...)
    u     = LocalHaloArray(Float64, (nx,), 1; boundary_condition=:periodic, kwargs...)
    u_nxt = similar(u)               # similar and copy keep the chunks
    du    = similar(u)

    dx = 1.0 / nx
    dt = cfl * dx / 1.5

    fill_from_global_indices!(u) do I
        x = (I[1] - 0.5) / nx
        0.5 + exp(-100*(x - 0.35)^2)
    end
    synchronize_halo!(u)
    m0 = sum(u)

    cur, nxt = u, u_nxt
    for _ in 1:steps
        burgers_step!(nxt, cur, du, dt, dx)
        cur, nxt = nxt, cur
    end
    synchronize_halo!(cur)
    return cur, sum(cur) - m0
end

serial, serial_err     = run_burgers()
threaded, threaded_err = run_burgers(chunks=nchunks, thread_backend=ThreadsBackend())
@printf("  one chunk : max=%.4f  mass_err=%.2e\n", maximum(serial), serial_err)
@printf("  %d chunks  : max=%.4f  mass_err=%.2e\n", nchunks, maximum(threaded), threaded_err)
@printf("  largest difference between the two: %.2e\n",
    maximum(abs, interior_view(threaded) .- interior_view(serial)))

# ============================================================
# 5. IN-PLACE STENCILS: CELL COLOURS
# ============================================================
#
# A stencil that updates u from u reads cells that another chunk is
# writing.  Updated by colour (the parity of the global index), a
# cell of one colour reads only cells of the other, so the chunks
# may update one colour at the same time.  The colour loop goes
# OUTSIDE foreach_block, with a halo refresh between the colours.

println()
println("=" ^ 60)
println("Section 5 — Red-black relaxation in place")
println("=" ^ 60)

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

function relax(; kwargs...)
    v = LocalHaloArray(Float64, (32, 32), 1; boundary_condition=:periodic, kwargs...)
    fill_from_global_indices!(I -> Float64(isodd(I[1] ÷ 4 + I[2] ÷ 4)), v)
    synchronize_halo!(v)
    foreach(_ -> red_black!(v), 1:20)
    return v
end

v1, vn = relax(), relax(chunks=nchunks, thread_backend=ThreadsBackend())
println("  20 sweeps, one chunk vs $nchunks chunks: identical = ", interior_view(v1) == interior_view(vn))

# ============================================================
# 6. SEVERAL FIELDS, STATIC CELLS, PER-CHUNK VALUES
# ============================================================
#
# The keywords pass through MultiHaloArray to every field; the fields
# of one collection must share their chunks and their thread backend.
# Static cells need nothing special.  A value per chunk (a random
# generator, a scratch buffer) is a PerBlock after the arrays.

println()
println("=" ^ 60)
println("Section 6 — Fields, static cells, per-chunk values")
println("=" ^ 60)

state = MultiHaloArray(LocalHaloArray, Float64, (nx,), 1;
    chunks=nchunks, thread_backend=ThreadsBackend(),
    boundary_conditions=(
        rho = ((Periodic(), Periodic()),),
        vel = ((Periodic(), Periodic()),),
    ))

fill_from_global_indices!(I -> (1.0, Float64(I[1]) / nx), state)   # (rho, vel) at global cell I
synchronize_halo!(state)        # rho AND vel in one call
println("max(rho), max(vel) : ", maximum(state.rho), ", ", maximum(state.vel))

vel2 = LocalHaloArray(SVector{2,Float64}, (nx,), 1; boundary_condition=:periodic,
                      chunks=nchunks, thread_backend=ThreadsBackend())
fill!(vel2, SVector(1.0, 0.0))
println("sum of static cells: ", sum(vel2))

# One generator per chunk: reproducible for a fixed number of chunks,
# whatever the number of threads.
noise = similar(u)
rngs  = PerBlock(b -> MersenneTwister(1234 + b), noise)
foreach_block(noise, rngs) do s, rng
    for I in interior_cells(s)
        s[I] = randn(rng)
    end
end
@printf("mean of the noise  : %.3f\n", sum(noise) / nx)

println()
println("Threaded tutorial complete.")
