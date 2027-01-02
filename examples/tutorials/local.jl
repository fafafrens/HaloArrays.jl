# ============================================================
# HaloArrays.jl — hands-on tutorial (single process, no MPI)
#
# Run the whole file, or step through sections in the REPL:
#   julia --project=examples -t 4 examples/tutorials/local.jl
#
#   1. What is a halo array?          (LocalHaloArray, storage layout)
#   2. Boundary conditions
#   3. Stencil loops                  (foreach_block; storage and ranges underneath)
#   4. Worked example: 1-D heat equation
#   5. Multiple fields                (MultiHaloArray: named fields on one grid)
#   6. Threads on one array           (chunks=, thread_backend=)
#   7. Several components per cell    (a field axis with sitevector / siteview, static cells)
# ============================================================

using HaloArrays
using Printf
using StaticArrays

# Section banner helper (keeps the examples below uncluttered).
section(title) = (println(); println("="^60); println(title); println("="^60))

# ============================================================
# 1. WHAT IS A HALO ARRAY?
# ============================================================
# A stencil update needs a ring of "ghost" cells around the data a process
# owns, filled from neighbours or boundary conditions before each sweep.
# LocalHaloArray wraps a plain array and tracks the halo width and boundary
# condition.  Indexing (u[i], axes, eachindex) always refers to the interior
# cells — the ghost offset is hidden from you.
#
#   storage:  [ ghost | 1 2 3 4 | ghost ]   (halo_width = 1)
#   indices the user sees:  1..4

section("1 — Storage layout")

u1d = LocalHaloArray(Float64, (4,), 1; boundary_condition=:periodic)
interior_view(u1d) .= [10.0, 20.0, 30.0, 40.0]   # interior_view = interior cells only

println("interior / storage size : ", interior_size(u1d), " / ", storage_size(u1d))  # (4,) / (6,)
println("u1d[2], axes(u1d)    : ", u1d[2], ", ", axes(u1d))                     # 20.0, (1:4,)
println("full storage         : ", collect(parent(u1d)))                        # ghosts still 0

# ============================================================
# 2. BOUNDARY CONDITIONS
# ============================================================
# synchronize_halo! fills the ghost cells from the chosen condition:
#   :periodic        ghosts wrap from the far side
#   :repeating       ghosts copy the nearest interior value (zero-gradient)
#   Reflecting()     ghost = +interior  (mirror)
#   Antireflecting() ghost = -interior  (zero value at the wall)
# N-D arrays pass one (left, right) pair per dimension.

section("2 — Boundary conditions")

function show_bc(label, bc)
    u = LocalHaloArray(Float64, (4,), 1; boundary_condition=bc)
    interior_view(u) .= [1.0, 2.0, 3.0, 4.0]
    synchronize_halo!(u)
    @printf("  %-15s %s\n", label, collect(parent(u)))
end
show_bc("periodic",       :periodic)
show_bc("repeating",      :repeating)
show_bc("reflecting",     ((Reflecting(), Reflecting()),))
show_bc("antireflecting", ((Antireflecting(), Antireflecting()),))

# One (left, right) pair per dimension:
u2d = LocalHaloArray(Float64, (3, 3), 1;
    boundary_condition=((Periodic(), Periodic()), (Reflecting(), Reflecting())))
println("  2-D mixed BC: size=", interior_size(u2d), " halo=", halo_width(u2d))

# ============================================================
# 3. STENCIL LOOPS
# ============================================================
# A stencil reads neighbours, ghosts included, so it works on the padded
# storage rather than on u[i].  foreach_block is the way to write one: it calls
# your kernel once per block and hands it one HaloBlock per array, in the order
# the arrays were given.  A block knows its storage and the cells it owns:
#
#   interior_cells(b)      the owned cells, as storage indices I
#   unit_vector(b, dim)    the step to the next cell along dim
#   b[I], b[I] = v         read / write one cell (I ± e may be a ghost)
#   global_index(b, I)     where the cell sits in the whole domain
#
# A LocalHaloArray (and an MPI HaloArray) is one block, or one block per chunk
# of its cells when it is built with `chunks=` (section 6), run on its thread
# backend.  The kernel is the same, which is why every stencil below is
# written this way.

section("3 — Stencil loops")

u = LocalHaloArray(Float64, (6,), 1; boundary_condition=:periodic)
fill_from_global_indices!(I -> Float64(I[1]), u)   # initialise from the global index: 1.0 … 6.0
du = similar(u)

# Centred difference u[i+1] - u[i-1].  Ghosts first, then the loop.
function centred_difference!(du, u)
    synchronize_halo!(u)
    foreach_block(du, u) do d, s                   # the blocks of du and of u
        e = unit_vector(s, 1)
        for I in interior_cells(s)
            d[I] = s[I + e] - s[I - e]
        end
    end
    return du
end
centred_difference!(du, u)
println("centred difference (block loop)    : ", collect(interior_view(du)))

# What foreach_block does for you.  The explicit form fetches the same two
# things by hand: the padded storage, parent(u), and the ranges of the owned
# cells, CellRanges(u).  (It does not run in chunks: that is what the block
# loop adds.)
function centred_difference_explicit!(du, u)
    synchronize_halo!(u)
    s, d = parent(u), parent(du)
    e = unit_vector(u, 1)
    for I in interior_cells(CellRanges(u))
        d[I] = s[I + e] - s[I - e]
    end
    return du
end
du_explicit = centred_difference_explicit!(similar(u), u)
println("centred difference (explicit form) : ", collect(interior_view(du_explicit)))

# The ranges themselves.  CellRanges names the cell-centred loops (all cells,
# or one checkerboard colour for Gauss-Seidel sweeps); CellRanges names the
# finite-volume flux loops: interior_faces lists the lower cell of every face
# of the block, boundary faces included.  A block gives the same ranges:
# interior_cells(b, color), interior_faces(b, dim).
cr = CellRanges(u)
println("interior cells  : ", collect(interior_cells(cr)))
println("checkerboard : ", collect.(interior_cells(cr, 0)),
        " / ", collect.(interior_cells(cr, 1)))

fr = CellRanges(u)
println("interior faces (boundary + internal): ", collect(interior_faces(fr, 1)))

# ============================================================
# 4. WORKED EXAMPLE — 1-D HEAT EQUATION
# ============================================================
# Solve  ∂u/∂t = α ∂²u/∂x²  on [0,1] with periodic BCs, explicit Euler.
# Each step: (1) synchronize_halo! to fill ghosts, (2) one block loop that
# reads u with ghost-safe stencil indices and writes the interior of u_next.

section("4 — Heat equation (LocalHaloArray)")

function heat_step!(u_next, u, alpha, dt, dx)
    synchronize_halo!(u)
    c = alpha * dt
    inv_dx2 = inv(dx^2)
    foreach_block(u_next, u) do out, data
        e = unit_vector(data, 1)
        for I in interior_cells(data)
            out[I] = data[I] + c * (data[I+e] - 2*data[I] + data[I-e]) * inv_dx2
        end
    end
    return u_next
end

# Gaussian initial condition, written once for any backend: the function gets
# the global index of each owned cell.
gaussian!(u) = fill_from_global_indices!(I -> exp(-100 * ((I[1] / size(u, 1)) - 0.5)^2), u)

# Advance nt steps and return the array that holds the result.  The swap lives
# here, outside any closure: a variable that a `do` block captures must not be
# reassigned (it would be boxed, and the loop would crawl).
function evolve_heat(u, alpha, dt, dx, nt)
    u_next = similar(u)
    for _ in 1:nt
        heat_step!(u_next, u, alpha, dt, dx)
        u, u_next = u_next, u
    end
    return u
end

function run_heat_1d(; nx=64, alpha=1.0, nt=200, cfl=0.4)
    dx = 1.0 / nx
    dt = cfl * dx^2 / alpha

    u = LocalHaloArray(Float64, (nx,), 1; boundary_condition=:periodic)
    gaussian!(u)
    u0max = maximum(u)
    u = evolve_heat(u, alpha, dt, dx, nt)

    @printf("  nx=%d  nt=%d  max(u₀)=%.4f  max(u)=%.4f\n", nx, nt, u0max, maximum(u))
    return u
end

run_heat_1d()

# ============================================================
# 5. MULTIPLE FIELDS — MultiHaloArray
# ============================================================
# Groups several fields on the same grid into one container. You can access
# fields by name (state.rho), synchronize all of them in one call, and
# broadcast across all of them at once.
#
# In a block loop the block of a collection holds every field: s.rho is the
# block of one field, eachfield(s) all of them in order.  A kernel works on
# the fields one at a time, each like a single array.  (Components that are
# used TOGETHER at a cell go into one array instead: section 7.)

section("5 — Multi-field arrays (MultiHaloArray)")

# One upwind step of every field (speed a > 0, c = a dt / dx).
function upwind_step!(next, state, c)
    synchronize_halo!(state)            # refreshes rho AND phi at once
    foreach_block(next, state) do d, s
        e = unit_vector(s, 1)
        foreach(eachfield(d), eachfield(s)) do dq, q      # (rho, phi), one after the other
            for I in interior_cells(s)
                dq[I] = q[I] - c * (q[I] - q[I - e])
            end
        end
    end
    return next
end

# Upwind advection of a density and a passive scalar (a > 0, periodic).
function run_advection_multifield(; nx=64, nt=100, cfl=0.8)
    dx = 1.0 / nx
    a  = 1.0
    dt = cfl * dx / a

    state = MultiHaloArray(LocalHaloArray, Float64, (nx,), 1; boundary_conditions=(
        rho = ((Periodic(), Periodic()),),
        phi = ((Periodic(), Periodic()),),
    ))
    fill_from_global_indices!(state) do I      # one value per field, in field order
        x = (I[1] - 0.5) / nx
        (1.0 + exp(-100*(x - 0.25)^2), sin(2π * x))
    end

    next = similar(state)
    for _ in 1:nt
        upwind_step!(next, state, a*dt/dx)
        copyto!(state, next)
    end

    @printf("  advection: nx=%d  nt=%d  max(rho)=%.4f  max(phi)=%.4f\n",
        nx, nt, maximum(state.rho), maximum(state.phi))
    return state
end

run_advection_multifield()

# Broadcast across every field at once:
state = MultiHaloArray(LocalHaloArray, Float64, (8,), 1; boundary_conditions=(
    a=((Repeating(), Repeating()),), b=((Repeating(), Repeating()),)))
state.a .= 1.0
state.b .= 2.0
state .*= 3.0
println("  after .*= 3:  a[1]=", state.a[1], "  b[1]=", state.b[1])

# ============================================================
# 6. THREADS ON ONE ARRAY — chunks=, thread_backend=
# ============================================================
# Two keywords make the loops of a LocalHaloArray run on threads: `chunks`
# cuts its cells into that many pieces (along the last dimension) and
# `thread_backend` runs the pieces.  The storage, the ghost layer and
# synchronize_halo! are those of the serial array.
#
# Nothing else changes: heat_step!, gaussian! and evolve_heat from section 4
# run as they are.  foreach_block hands the kernel one block per chunk; the
# heat stencil writes only the cell it visits, so the chunks never meet.  (A
# kernel that writes a neighbour, or updates in place, must run by colour on
# chunks: see tutorials/threaded.jl.)

section("6 — Threads on one array (chunks)")

function run_heat_1d_threaded(; nx=64, alpha=1.0, nt=200, cfl=0.4,
        chunks=Base.Threads.nthreads())
    dx = 1.0 / nx
    dt = cfl * dx^2 / alpha

    u = LocalHaloArray(Float64, (nx,), 1; boundary_condition=:periodic,
                       chunks, thread_backend=ThreadsBackend())
    gaussian!(u)
    u0max = maximum(u)
    u = evolve_heat(u, alpha, dt, dx, nt)

    @printf("  threaded: nx=%d  chunks=%d  nt=%d  max(u₀)=%.4f  max(u)=%.4f\n",
        nx, chunks, nt, u0max, maximum(u))
    return u
end

run_heat_1d_threaded()

# ============================================================
# 7. SEVERAL COMPONENTS PER CELL — A FIELD AXIS, STATIC CELLS
# ============================================================
# When the components of a cell are used together (the conserved variables of
# a fluid, a velocity vector, the nodes of an element), keep them in ONE array.
#
# A field axis: `leading_axes=(n,)` gives every cell n numbers, stored next to
# each other.  Sizes, halo width, boundary conditions and the cell loops are
# those of the grid; sitevector(s, I) reads the n components of cell I as a
# static vector (a copy), siteview(d, I) is the writable view of the same
# cell, and s[m, I] is one component.  The numbers stay plain Float64, so the
# array is a state for ODE and Krylov solvers.

section("7 — Several components per cell")

# The upwind step of section 5 on whole cells: all components in one line.
function upwind_cells!(next, state, c)
    synchronize_halo!(state)
    foreach_block(next, state) do d, s
        e = unit_vector(s, 1)
        for I in interior_cells(s)                        # the cells of the grid
            q = sitevector(s, I)                          # (rho, phi) at this cell
            siteview(d, I) .= q .- c .* (q .- sitevector(s, I - e))
        end
    end
    return next
end

function run_advection_components(; nx=64, nt=100, cfl=0.8)
    state = LocalHaloArray(Float64, (nx,), 1; leading_axes=(2,), boundary_condition=:periodic)
    foreach_block(state) do s
        for I in interior_cells(s)
            x = (global_index(s, I)[1] - 0.5) / nx
            siteview(s, I) .= (1.0 + exp(-100*(x - 0.25)^2), sin(2π * x))
        end
    end

    next = similar(state)
    for _ in 1:nt
        upwind_cells!(next, state, cfl)
        copyto!(state, next)
    end

    println("  size / grid / components    : ", size(state), " / ", grid_size(state), " / ", component_size(state))
    @printf("  advection: nx=%d  nt=%d  max(rho)=%.4f  max(phi)=%.4f\n",
        nx, nt, maximum(view(interior_view(state), 1, :)), maximum(view(interior_view(state), 2, :)))
    return state
end

run_advection_components()

# Static cells: the element type of the halo array is itself a static vector
# or matrix.  The choice for objects with their own algebra (a group element,
# a tensor): one load reads a cell, broadcast and reductions act on whole
# cells.  Such an array cannot be an ODE or GMRES state, which need a scalar
# element type: use a field axis there.

# A 2-D velocity field: one SVector{2} per cell.
vel = LocalHaloArray(SVector{2,Float64}, (16, 16), 1; boundary_condition=:periodic)
fill!(vel, SVector(1.0, 0.0))         # (u, v) in every cell
synchronize_halo!(vel)

println("  cell type / interior size   : ", eltype(vel), " / ", interior_size(vel))
println("  one cell, its u-component   : ", vel[3, 4], " / ", vel[3, 4][1])

# A 2×2 stress tensor per cell; broadcast scales every cell:
sigma = LocalHaloArray(SMatrix{2,2,Float64,4}, (8, 8), 1; boundary_condition=:repeating)
fill!(sigma, SMatrix{2,2}(1.0, 0.0, 0.0, 1.0))
sigma .*= 2.0
println("  sigma diag / off-diag    : ", sigma[1, 1][1, 1], " / ", sigma[1, 1][1, 2])  # 2.0 / 0.0

println()
println("Tutorial complete.")
