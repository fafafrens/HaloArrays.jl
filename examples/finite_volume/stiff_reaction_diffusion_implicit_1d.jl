# Stiff reaction–diffusion (Fisher–KPP) solved with an *implicit* SciML scheme,
# autodiff Jacobians, and a *matrix-free* Krylov solve — with the HaloArray
# itself as the ODE state.
#
#     u_t = D·u_xx + R·u·(1 − u)        (the diffusion makes it stiff)
#
# Key points:
#   • The HaloArray is the SciML state directly (no marshalling to a Vector).
#   • Implicit FBDF + `concrete_jac = false` ⇒ no dense Jacobian; the Newton/W
#     system is solved by GMRES using only matrix-vector products.
#   • The linear solver is `HaloGMRES()` from HaloArrays' LinearSolve
#     extension: it is coordinate-free, so the HaloArray is its solver vector
#     as-is (any dimensionality), with a cached workspace and optional
#     preconditioning. `HaloCG`/`HaloBiCGStab`/`HaloMINRES` work the same way.
#
# Only the state *constructor* changes between backends — the RHS is written
# for one block and runs on every block (one for Local/MPI, one per chunk, in
# parallel, with `chunks=`), and the solver and physics are identical. This file
# runs a serial and a threaded LocalHaloArray; the distributed (MPI) version is the
# companion `stiff_reaction_diffusion_implicit_mpi_1d.jl`.

using HaloArrays
using OrdinaryDiffEq
using LinearSolve
using Printf

const D = 1.0
const R = 8.0

ic(x) = 0.1 + 0.8 * exp(-50 * (x - 0.5)^2)          # a localized bump

# Backend-agnostic RHS. The stencil is written for one block; `foreach_block`
# runs it on the single block of a LocalHaloArray or of a distributed HaloArray
# (this rank's block), and on every chunk of one built with `chunks=`, on its
# thread backend. `synchronize_halo!` fills ghosts (also on the ForwardDiff Duals
# during the Jacobian-vector products).
function rhs!(du, u, p, t)
    dx2inv = p
    synchronize_halo!(u)
    foreach_block(du, u) do d, s
        e = unit_vector(s, 1)
        @inbounds for I in interior_cells(s)
            d[I] = D * (s[I - e] - 2s[I] + s[I + e]) * dx2inv + R * s[I] * (1 - s[I])
        end
    end
    return nothing
end

# Solve implicitly + matrix-free, and check against a high-accuracy explicit
# reference. Backend-agnostic: every operation here (broadcast, sum, maximum) is
# interior-only and works on any halo-array backend.
function solve_stiff(u0, f!; nx, tend = 0.3, label)
    prob = ODEProblem(f!, u0, (0.0, tend), inv((1.0 / nx)^2))
    # `HaloGMRES()` (the LinearSolve extension) runs GMRES with
    # the HaloArray itself as the solver vector — matrix-free. `concrete_jac =
    # false` keeps the Newton/W system matrix-free (Jacobian-vector products).
    alg = FBDF(linsolve = HaloGMRES(), concrete_jac = false)
    sol = solve(prob, alg; reltol = 1e-7, abstol = 1e-7, save_everystep = false)
    ref = solve(prob, Tsit5(); reltol = 1e-10, abstol = 1e-10, save_everystep = false)
    err = maximum(abs, sol.u[end] - ref.u[end])
    @printf("%-24s retcode=%s  steps=%-4d (vs Tsit5 %d)  max|impl-expl|=%.2e\n",
            label, sol.retcode, sol.stats.naccept, ref.stats.naccept, err)
    err < 1e-5 || error("$label: implicit solution disagrees with the explicit reference")
    return sol
end

function main()
    nx = 128
    u_local = LocalHaloArray(Float64, (nx,), 1; boundary_condition = :periodic)
    fill_from_global_indices!(I -> ic((I[1] - 0.5) / nx), u_local)
    solve_stiff(u_local, rhs!; nx = nx, label = "LocalHaloArray")

    chunks = max(2, Threads.nthreads())
    gnx = 64 * chunks
    u_threaded = LocalHaloArray(Float64, (gnx,), 1; boundary_condition = :periodic,
                                chunks, thread_backend = ThreadsBackend())
    fill_from_global_indices!(I -> ic((I[1] - 0.5) / gnx), u_threaded)
    solve_stiff(u_threaded, rhs!; nx = gnx, label = "LocalHaloArray, $chunks chunks")
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
