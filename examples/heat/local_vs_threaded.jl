using Printf
using DiffEqBase
using OrdinaryDiffEq

include("common.jl")

# The same 2-D periodic heat problem on a LocalHaloArray and a ThreadedHaloArray,
# solved two ways:
#   (1) hand-written explicit Euler steps (solve_heat!)
#   (2) OrdinaryDiffEq with Tsit5            (heat_rhs!)
# Both run the same code from common.jl (the stencil is one block loop); the
# only difference is the constructor. The threaded array evaluates its 2×2
# tiles on its thread backend.

const ALPHA = 1.0
const CFL   = 0.2

local_array()    = LocalHaloArray(Float64, (64, 64), 1; boundary_condition=:periodic)
threaded_array() = ThreadedHaloArray(Float64, (32, 32), 1; dims=(2, 2), boundary_condition=:periodic)

grid_spacing(u) = map(n -> 1.0 / n, size(u))

# ---- (1) hand-stepped explicit Euler --------------------------------------
function stepped(u; nt=100)
    dx = grid_spacing(u)
    dt = stable_heat_dt(ALPHA, CFL, dx)
    fill_centered_gaussian!(u; baseline=1.0, amplitude=1.0)
    solve_heat!(u; alpha=ALPHA, dt, dx, nt)
    return u
end

# ---- (2) OrdinaryDiffEq with Tsit5 ----------------------------------------
function diffeq_solve(u0; nt=100, reltol=1.0e-6, abstol=1.0e-8)
    dx    = grid_spacing(u0)
    tspan = (0.0, nt * stable_heat_dt(ALPHA, CFL, dx))
    fill_centered_gaussian!(u0; baseline=1.0, amplitude=1.0)
    sol   = solve(ODEProblem(heat_rhs!, u0, tspan, (ALPHA, dx)), Tsit5(); reltol, abstol)
    u = sol.u[end]
    synchronize_halo!(u)
    return u, sol
end

function main()
    lu, tu = stepped(local_array()), stepped(threaded_array())
    @printf("explicit Euler  Local:    size=%s tiles=1  mean=%.12f\n",
        string(size(lu)), interior_mean(lu))
    @printf("explicit Euler  Threaded: size=%s tiles=%d mean=%.12f\n",
        string(size(tu)), tile_count(tu), interior_mean(tu))

    du, dsol   = diffeq_solve(local_array())
    dtu, dtsol = diffeq_solve(threaded_array())
    @printf("OrdinaryDiffEq  Local:    size=%s tiles=1  t=%.3e mean=%.12f\n",
        string(size(du)), dsol.t[end], interior_mean(du))
    @printf("OrdinaryDiffEq  Threaded: size=%s tiles=%d t=%.3e mean=%.12f\n",
        string(size(dtu)), tile_count(dtu), dtsol.t[end], interior_mean(dtu))
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
