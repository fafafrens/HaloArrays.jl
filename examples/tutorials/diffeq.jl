# ============================================================
# HaloArrays.jl — OrdinaryDiffEq.jl tutorial
#
# Requirements (examples environment):
#   julia --project=examples -e '
#     using Pkg; Pkg.develop(path=pwd()); Pkg.instantiate()'
#
# Run with:
#   julia --project=examples examples/tutorials/diffeq.jl
#
# Sections:
#   1. Why HaloArrays works with OrdinaryDiffEq
#   2. The RHS contract — synchronize_halo! in the RHS
#   3. Solving a scalar decay ODE (LocalHaloArray)
#   4. Heat equation with Tsit5 (adaptive time-stepping)
#   5. Multi-field ODE state (MultiHaloArray)
#   6. A threaded array as ODE state (chunks)
#   7. Comparing DiffEq with manual time-stepping
# ============================================================

using HaloArrays
using DiffEqBase
using OrdinaryDiffEq
using Printf

# ============================================================
# 1. WHY HaloArrays WORKS WITH OrdinaryDiffEq
# ============================================================
#
# OrdinaryDiffEq.jl uses an abstract interface to work with
# arbitrary array types.  Specifically it needs:
#
#   • Base.similar(u)              — allocate workspace arrays
#   • Base.copy(u)                 — snapshot the current state
#   • Base.copyto!(dest, src)      — update state in-place
#   • Broadcast (.=, .+, .-=, …)  — arithmetic stages
#   • DiffEqBase.recursive_length  — count degrees of freedom
#
# HaloArrays implements all of these.  The DiffEqBase extension
# (loaded automatically when both packages are imported) also
# provides `recursive_length`, `NAN_CHECK`, and
# `ODE_DEFAULT_UNSTABLE_CHECK` for every halo container type.
#
# The only obligation on the user is the RHS contract described
# in Section 2.

println("=" ^ 60)
println("HaloArrays.jl — OrdinaryDiffEq tutorial")
println("=" ^ 60)

# ============================================================
# 2. THE RHS CONTRACT — synchronize_halo! IN THE RHS
# ============================================================
#
# OrdinaryDiffEq calls the RHS function f(du, u, p, t) multiple
# times per time step (once per Runge-Kutta stage for explicit
# methods; more for implicit ones).
#
# Between RHS calls, the solver performs arithmetic on `u`
# (forming stage values).  This arithmetic goes through
# broadcast, which only touches interior cells.  Ghost cells
# are therefore left in an unpredictable state after each stage.
#
# The CONTRACT is:
#
#   At the top of every RHS call, before reading any ghost cell,
#   call synchronize_halo!(u) to refresh the ghost layer.
#
# This keeps ghost validity explicit and predictable regardless
# of which solver or time-step algorithm is used.
#
# CORRECT pattern:
#
#   function my_rhs!(du, u, p, t)
#       synchronize_halo!(u)   ← always first
#       # ... stencil work: foreach_block(du, u) do d, s ... end
#       return du
#   end
#
# INCORRECT (crashes or gives wrong results):
#
#   function my_rhs!(du, u, p, t)
#       # ... stencil reading ghost cells that were never refreshed ...
#   end

println()
println("Section 2 — RHS contract explained (no runnable output)")

# ============================================================
# 3. SOLVING A SCALAR DECAY ODE (LocalHaloArray)
# ============================================================
#
# du/dt = -λ u    (exact solution: u(t) = u₀ exp(-λ t))
#
# This example intentionally does NOT use the stencil (no ghost
# read), but we include synchronize_halo! for good practice and
# to demonstrate the minimal plumbing.

println()
println("=" ^ 60)
println("Section 3 — Scalar decay ODE")
println("=" ^ 60)

function decay_rhs!(du, u, p, _t)
    lambda = p
    synchronize_halo!(u)
    du .= -lambda .* u      # broadcast over interior cells only
    return du
end

function run_decay_example(; nx=8, ny=8, lambda=0.5, tspan=(0.0, 2.0))
    u0 = LocalHaloArray(Float64, (nx, ny), 1; boundary_condition=:repeating)
    # Initial condition: fill with global indices
    fill_from_global_indices!(u0) do I
        1.0 + 0.1 * (I[1] + I[2])
    end

    prob    = ODEProblem(decay_rhs!, u0, tspan, lambda)
    sol     = solve(prob, Tsit5(); reltol=1e-8, abstol=1e-10, save_everystep=false)
    u_final = sol.u[end]

    # Verify against exact solution
    expected_factor = exp(-lambda * last(tspan))
    max_err = mapreduce((a, b) -> abs(a - expected_factor * b), max, u_final, u0)

    @printf("  decay: nx=%d×%d  λ=%.2f  t=%.1f  max_error=%.2e\n",
        nx, ny, lambda, last(tspan), max_err)
    return max_err
end

err = run_decay_example()
@assert err < 1e-6 "decay ODE error too large: $err"

# ============================================================
# 4. HEAT EQUATION WITH Tsit5 (ADAPTIVE TIME-STEPPING)
# ============================================================
#
# ∂u/∂t = α ∇²u   on [0,1]²  periodic
#
# The RHS evaluates the finite-difference Laplacian in a block
# loop: foreach_block hands the kernel the blocks of du and u, and
# u[I ± e] reaches into the ghost layer at the edge of a block.
# The same RHS serves a LocalHaloArray (in one block or in chunks
# on threads) and an MPI HaloArray.  The solver picks its own time steps based on
# the error tolerance.

println()
println("=" ^ 60)
println("Section 4 — Heat equation with adaptive Tsit5")
println("=" ^ 60)

function heat_laplacian_rhs!(du, u, p, _t)
    alpha, dx, dy = p
    synchronize_halo!(u)
    inv_dx2 = alpha / dx^2
    inv_dy2 = alpha / dy^2

    foreach_block(du, u) do d, s
        ex, ey = unit_vector(s, 1), unit_vector(s, 2)
        for I in interior_cells(s)
            d[I] = (s[I+ex] - 2*s[I] + s[I-ex]) * inv_dx2 +
                   (s[I+ey] - 2*s[I] + s[I-ey]) * inv_dy2
        end
    end
    return du
end

function run_heat_diffeq(; n=(32, 32), alpha=0.01, tspan=(0.0, 0.5),
        reltol=1e-5, abstol=1e-7)
    dx = 1.0 / n[1]
    dy = 1.0 / n[2]

    u0 = LocalHaloArray(Float64, n, 1; boundary_condition=:periodic)
    fill_from_global_indices!(u0) do I
        cx, cy = (n[1]+1)/2.0, (n[2]+1)/2.0
        r2 = ((I[1]-cx)/(n[1]/6))^2 + ((I[2]-cy)/(n[2]/6))^2
        return exp(-r2)
    end

    p    = (alpha, dx, dy)
    prob = ODEProblem{true}(heat_laplacian_rhs!, u0, tspan, p)
    sol  = solve(prob, Tsit5(); reltol, abstol, saveat=0.1)

    u_end        = sol.u[end]
    total_energy = sum(u_end)        # reductions cover the interior, globally
    peak         = maximum(u_end)

    @printf("  heat DiffEq: n=%dx%d  steps=%d  t=%.2f  peak=%.4f  total=%.4f\n",
        n..., length(sol.t)-1, last(sol.t), peak, total_energy)
    return sol
end

sol_heat = run_heat_diffeq()

# Access saved snapshots
println("  saved time points: ", round.(sol_heat.t; digits=2))
println("  typeof(sol.u[1])  : ", typeof(sol_heat.u[1]))   # LocalHaloArray

# ============================================================
# 5. MULTI-FIELD ODE STATE (MultiHaloArray)
# ============================================================
#
# Pass a MultiHaloArray directly as the
# ODE state.  The solver treats it as a single composite array.
# Inside the block loop the block of a MultiHaloArray holds every
# field; s.A is the block of field A.
#
# Example: coupled system for two species (reaction-diffusion)
#   ∂A/∂t = DA ∇²A - k A B
#   ∂B/∂t = DB ∇²B - k A B

println()
println("=" ^ 60)
println("Section 5 — Multi-field ODE state")
println("=" ^ 60)

function reaction_diffusion_rhs!(du, u, p, _t)
    DA, DB, k, dx = p
    synchronize_halo!(u)    # refreshes BOTH fields at once
    inv_dx2 = inv(dx^2)

    foreach_block(du, u) do d, s
        A, B   = s.A, s.B
        dA, dB = d.A, d.B
        ex, ey = unit_vector(s, 1), unit_vector(s, 2)
        for I in interior_cells(s)
            lapA = (A[I+ex] - 2*A[I] + A[I-ex] + A[I+ey] - 2*A[I] + A[I-ey]) * inv_dx2
            lapB = (B[I+ex] - 2*B[I] + B[I-ex] + B[I+ey] - 2*B[I] + B[I-ey]) * inv_dx2
            reaction = k * A[I] * B[I]
            dA[I] = DA * lapA - reaction
            dB[I] = DB * lapB - reaction
        end
    end
    return du
end

function run_reaction_diffusion(; n=(24, 24), tspan=(0.0, 0.2))
    dx  = 1.0 / n[1]
    bc  = ((Periodic(), Periodic()), (Periodic(), Periodic()))
    u0  = MultiHaloArray(LocalHaloArray, Float64, n, 1;
        boundary_conditions=(A=bc, B=bc))

    fill_from_global_indices!(u0.A) do I
        0.5 + 0.1*sin(2π*I[1]/n[1])
    end
    fill_from_global_indices!(u0.B) do I
        0.5 + 0.1*cos(2π*I[2]/n[2])
    end

    p    = (0.1, 0.05, 1.0, dx)
    prob = ODEProblem{true}(reaction_diffusion_rhs!, u0, tspan, p)
    sol  = solve(prob, Tsit5(); reltol=1e-4, abstol=1e-6, save_everystep=false)

    u_end = sol.u[end]
    @printf("  reaction-diffusion: n=%dx%d  maxA=%.4f  maxB=%.4f\n",
        n..., maximum(u_end.A), maximum(u_end.B))
    return sol
end

run_reaction_diffusion()

# ============================================================
# 6. A THREADED ARRAY AS ODE STATE
# ============================================================
#
# An array built with `chunks=` and a thread backend is an ODE state
# like the serial one (it is the same type): the solver's similar /
# copyto! / broadcast keep the chunks and run chunk by chunk, and a
# RHS written as a block loop needs no change: foreach_block runs the
# kernel once per chunk, on the array's thread backend.  This RHS
# writes only the cell it visits, so the chunks never meet; one that
# scatters fluxes over faces must do it by face colour
# (tutorials/threaded.jl).
#
# Run with several threads to evaluate the RHS in parallel:
#   julia --project=examples -t 4 examples/tutorials/diffeq.jl

println()
println("=" ^ 60)
println("Section 6 — A threaded array as ODE state")
println("=" ^ 60)

# RHS for the 1-D heat equation, for any backend.
function heat_rhs_1d!(du, u, p, _t)
    alpha, dx = p
    synchronize_halo!(u)            # ghosts: BCs (and the rank exchange on MPI)
    foreach_block(du, u) do d, s
        e = unit_vector(s, 1)
        for I in interior_cells(s)
            d[I] = alpha * (s[I+e] - 2*s[I] + s[I-e]) / dx^2
        end
    end
    return du
end

function run_heat_diffeq_threaded(;
        nx=32, alpha=0.01, tspan=(0.0, 0.2),
        chunks=max(1, Threads.nthreads()))

    dx = 1.0 / nx

    u0 = LocalHaloArray(Float64, (nx,), 1; boundary_condition=:periodic,
        chunks, thread_backend=ThreadsBackend())
    fill_from_global_indices!(I -> exp(-50*((I[1]/nx) - 0.5)^2), u0)

    p    = (alpha, dx)
    prob = ODEProblem{true}(heat_rhs_1d!, u0, tspan, p)
    sol  = solve(prob, Tsit5(); reltol=1e-5, abstol=1e-7, save_everystep=false)

    u_end = sol.u[end]
    @printf("  threaded heat: nx=%d  chunks=%d  peak=%.4f\n",
        nx, length(PerBlock(identity, u_end)), maximum(u_end))
    return sol
end

run_heat_diffeq_threaded()

# ============================================================
# 7. COMPARING DiffEq WITH MANUAL TIME-STEPPING
# ============================================================
#
# Use this to validate your RHS implementation: the manual
# explicit-Euler solution (or any reference) should agree with
# the DiffEq solution to within the chosen tolerance.

println()
println("=" ^ 60)
println("Section 7 — Comparing DiffEq with manual solver")
println("=" ^ 60)

# One explicit Euler step.  The kernel is its own function: the caller swaps
# `current` and `nxt` every step, and a variable that is reassigned must not be
# captured by a block-loop closure.
function heat_euler_step!(nxt, current, dt, inv_dx2)
    synchronize_halo!(current)
    foreach_block(nxt, current) do dnext, data
        e, f = unit_vector(data, 1), unit_vector(data, 2)
        for I in interior_cells(data)
            dnext[I] = data[I] + dt * (
                (data[I+e] - 2*data[I] + data[I-e]) * inv_dx2 +
                (data[I+f] - 2*data[I] + data[I-f]) * inv_dx2)
        end
    end
    return nxt
end

function manual_heat_euler(u0, alpha, dx, dt, nt)
    current = copy(u0)
    nxt     = similar(u0)
    inv_dx2 = alpha / dx^2

    for _ in 1:nt
        heat_euler_step!(nxt, current, dt, inv_dx2)
        current, nxt = nxt, current
    end
    synchronize_halo!(current)
    return current
end

function compare_solvers(; n=(32, 32), alpha=0.01, tspan=(0.0, 0.1))
    dx = 1.0 / n[1]
    # Stable explicit step for reference
    dt = 0.4 * dx^2 / (2 * alpha)
    nt = round(Int, last(tspan) / dt)

    u0 = LocalHaloArray(Float64, n, 1; boundary_condition=:periodic)
    fill_from_global_indices!(u0) do I
        exp(-50*(((I[1]-n[1]/2)/n[1])^2 + ((I[2]-n[2]/2)/n[2])^2))
    end

    # Manual Euler reference
    u_manual = manual_heat_euler(u0, alpha, dx, dt, nt)

    # DiffEq with tighter tolerance than Euler error
    p    = (alpha, dx, dx)
    prob = ODEProblem{true}(heat_laplacian_rhs!, copy(u0), tspan, p)
    sol  = solve(prob, Tsit5(); reltol=1e-7, abstol=1e-9, save_everystep=false)
    u_diffeq = sol.u[end]

    max_diff = mapreduce((a, b) -> abs(a - b), max, u_diffeq, u_manual)

    @printf("  comparison: n=%dx%d  Euler_nt=%d  max_diff=%.2e\n",
        n..., nt, max_diff)
    return max_diff
end

diff = compare_solvers()
println("  DiffEq vs Euler agree within: ", round(diff; sigdigits=3))

println()
println("DiffEq tutorial complete.")
