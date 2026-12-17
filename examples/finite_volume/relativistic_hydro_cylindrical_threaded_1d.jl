# ============================================================
# 1-D SR Hydrodynamics — cylindrical radial, geometric source, THREADED
#
#   julia -t auto --project=examples \
#       examples/finite_volume/relativistic_hydro_cylindrical_threaded_1d.jl
#
# Threaded counterpart of relativistic_hydro_cylindrical_1d.jl. Same physics
# (ultrarelativistic gas, conserved (N, M, E), geometric source S=-(α/r)(Nv,Mv,M),
# axis BC), but the state is a ThreadedHaloArray decomposed into tiles along the
# radius, and the per-cell work (source + flux) runs per tile in parallel.
#
# What changes versus relativistic_hydro_cylindrical_1d.jl:
#  * Threading does NOT hide communication — the inter-tile halo exchange is a
#    synchronous shared-memory copy (no async transfer to overlap). The win is
#    parallelism of the per-cell loops: `foreach_block` runs the kernel on every
#    tile, on the state's thread backend.
#  * Source and flux are done in ONE pass over each tile, after the ghosts are
#    filled, instead of two passes around a split exchange.
#  * Each cell's radius needs its GLOBAL index: `global_index(s, I)`, the same
#    call on a tile, on a single block and on an MPI rank.
#  * The inter-tile face flux is not double-counted: each tile updates only its
#    owned cells, so a shared face contributes -F to one tile's last cell and +F
#    to the neighbour's first cell — exactly conservative.
#
# Self-contained: HaloArrays, MPI, Printf, StaticArrays.
# ============================================================

using HaloArrays
using MPI
using Printf
using StaticArrays

const GEOMETRY = 1.0     # α: 1 cylindrical, 2 spherical, 0 planar

# ─── Equation of state: ultrarelativistic classical ideal gas ─────────────────

struct UltraRelGas
    A::Float64
end

@inline _exp_muT(μ, T) = exp(clamp(μ / T, -700.0, 700.0))

@inline pressure(eos::UltraRelGas, T, μ)         = eos.A * T^4 * _exp_muT(μ, T)
@inline charge_density(eos::UltraRelGas, T, μ)   = eos.A * T^3 * _exp_muT(μ, T)
@inline enthalpy_density(eos::UltraRelGas, T, μ) = 4.0 * pressure(eos, T, μ)
@inline sound_speed(::UltraRelGas)               = 1.0 / sqrt(3.0)

# ─── Primitive ↔ conserved (N = nW, M = wW²v, E = wW² − p) ─────────────────────

@inline function cons_from_prim(eos, T, μ, v)
    W = 1.0 / sqrt(1.0 - v^2)
    p = pressure(eos, T, μ)
    n = charge_density(eos, T, μ)
    w = enthalpy_density(eos, T, μ)
    return SVector(n * W, w * W^2 * v, w * W^2 - p)
end

@inline function _residuals(eos, E, M2, N, T, μ)
    p = pressure(eos, T, μ)
    n = charge_density(eos, T, μ)
    w = enthalpy_density(eos, T, μ)
    X = E + p
    Z = sqrt(max(X^2 - M2, 1.0e-30))
    W = X / Z
    return n * W - N, w * W^2 - X
end

function prim_from_cons(eos, U; maxit=200, tol=1.0e-11)
    N, M, E = U
    M2 = M^2
    T = max(E / (3.0 * max(N, 1.0e-12)), 1.0e-8)
    μ = T * log(max(max(N, 1.0e-12) / (eos.A * T^3), 1.0e-300))
    for _ in 1:maxit
        R1, R2 = _residuals(eos, E, M2, N, T, μ)
        δT = max(1.0e-7 * abs(T), 1.0e-9)
        δμ = max(1.0e-7 * abs(μ), 1.0e-9)
        R1T, R2T = _residuals(eos, E, M2, N, T + δT, μ)
        R1m, R2m = _residuals(eos, E, M2, N, T, μ + δμ)
        J11 = (R1T - R1) / δT;  J21 = (R2T - R2) / δT
        J12 = (R1m - R1) / δμ;  J22 = (R2m - R2) / δμ
        det = J11 * J22 - J12 * J21
        abs(det) < 1.0e-300 && break
        dT = (-R1 * J22 + R2 * J12) / det
        dμ = ( R1 * J21 - R2 * J11) / det
        T  = max(T + dT, 1.0e-10)
        μ  = μ + dμ
        (abs(dT) < tol * (abs(T) + 1.0e-12) && abs(dμ) < tol * (abs(μ) + 1.0e-12)) && break
    end
    p = pressure(eos, T, μ)
    v = M / (E + p)
    return T, μ, v
end

# ─── Fluxes ───────────────────────────────────────────────────────────────────

@inline function physical_flux(eos, U)
    T, μ, v = prim_from_cons(eos, U)
    p = pressure(eos, T, μ)
    return SVector(U[1] * v, U[2] * v + p, U[2])
end

@inline function max_wave_speed(eos, U)
    _, _, v = prim_from_cons(eos, U)
    cs = sound_speed(eos)
    return max(abs((v - cs) / (1.0 - v * cs)), abs((v + cs) / (1.0 + v * cs)))
end

@inline function rusanov_flux(eos, UL, UR)
    smax = max(max_wave_speed(eos, UL), max_wave_speed(eos, UR))
    return 0.5 * (physical_flux(eos, UL) + physical_flux(eos, UR)) - 0.5 * smax * (UR - UL)
end

# ─── Geometric source on one block (SETS du on the block's owned cells) ───────

@inline function set_geometric_source!(d, s, eos, r_min, dr)
    @inbounds for I in interior_cells(s)
        U = sitevector(s, I)
        _, _, v = prim_from_cons(eos, U)
        r = r_min + (global_index(s, I)[1] - 0.5) * dr
        siteview(d, I) .= SVector(U[1] * v, U[2] * v, U[2]) * (-GEOMETRY / r)
    end
    return d
end

# ─── RHS: source + flux, one pass per tile, tiles in parallel ─────────────────

function rel_rhs!(du, u, eos, r_min, dr)
    synchronize_halo!(u)                       # inter-tile copies + axis/outflow BC
    foreach_block(du, u) do d, s
        set_geometric_source!(d, s, eos, r_min, dr)     # du = S(U, r)
        e, scale = unit_vector(s, 1), inv(dr)
        @inbounds for IL in interior_faces(s, 1)        # du += -∂_r F
            IR = IL + e
            F  = scale * rusanov_flux(eos, sitevector(s, IL), sitevector(s, IR))
            siteview(d, IL) .-= F
            siteview(d, IR) .+= F
        end
    end
    return du
end

function ssprk2_step!(u, u1, du, eos, r_min, dr, dt)
    rel_rhs!(du, u, eos, r_min, dr)
    @. u1 = u + dt * du
    rel_rhs!(du, u1, eos, r_min, dr)
    @. u = 0.5 * u + 0.5 * (u1 + dt * du)
    return u
end

# ─── Diagnostics (area-weighted integrals, reduced over the tiles) ────────────

# (∫N r dr, ∫E r dr, max |v|) of one block; the radius comes from the global
# cell index.
function block_diagnostics(s, eos, r_min, dr)
    charge = energy = vmax = zero(dr)
    @inbounds for I in interior_cells(s)
        U = sitevector(s, I)
        _, _, v = prim_from_cons(eos, U)
        r = r_min + (global_index(s, I)[1] - 0.5) * dr
        charge += U[1] * r * dr        # ∫ N r dr
        energy += U[3] * r * dr        # ∫ E r dr
        vmax    = max(vmax, abs(v))
    end
    return charge, energy, vmax
end

sum_sum_max(a, b) = (a[1] + b[1], a[2] + b[2], max(a[3], b[3]))

# `mapreduce_block` reduces over the blocks of this process; the ranks of an MPI
# array are combined here.
across_ranks(x, op, ::Nothing) = x
across_ranks(x, op, comm) = MPI.Allreduce(x, op, comm)

function diagnostics(u, eos, r_min, dr)
    charge, energy, vmax = mapreduce_block(s -> block_diagnostics(s, eos, r_min, dr), sum_sum_max, u)
    comm = communicator(u)
    return across_ranks(charge, +, comm), across_ranks(energy, +, comm), across_ranks(vmax, max, comm)
end

# ─── Driver ───────────────────────────────────────────────────────────────────

# Hot core (r < r_mid) / cool halo, at rest; states given as (n, p):
# T = p/n, μ = T·ln(n/(A T³)).
function blast_state(eos, r, r_mid)
    n, p = r < r_mid ? (1.0, 1.0) : (0.125, 0.1)
    T = p / n
    μ = T * log(n / (eos.A * T^3))
    return cons_from_prim(eos, T, μ, 0.0)
end

function run_cylindrical_blast_threaded(; A=1.0, nx=400, ntiles=max(1, Threads.nthreads()),
        cfl=0.4, r_min=0.0, r_max=1.0, r_mid=0.3, t_end=0.40)
    nx % ntiles == 0 || error("nx=$nx must be divisible by ntiles=$ntiles")
    eos = UltraRelGas(A)
    dr  = (r_max - r_min) / nx

    # Axis (inner): N, E even → reflecting; M odd → antireflecting. Outer: outflow.
    u  = MultiHaloArray(ThreadedHaloArray, Float64, (nx ÷ ntiles,), 1; dims=(ntiles,),
        boundary_conditions=(
            N=((:reflecting, :repeating),),
            M=((:antireflecting, :repeating),),
            E=((:reflecting, :repeating),),
        ))
    u1 = similar(u)
    du = similar(u)

    fill_from_global_indices!(I -> blast_state(eos, r_min + (I[1] - 0.5) * dr, r_mid), u)
    synchronize_halo!(u)

    q0, e0, _ = diagnostics(u, eos, r_min, dr)
    @printf("Relativistic radial blast — cylindrical, THREADED (%d tiles, %d threads)\n",
        tile_count(u), Threads.nthreads())
    @printf("  nx=%d  r∈[%.2f,%.2f]  t_end=%.2f\n", nx, r_min, r_max, t_end)
    @printf("  initial  ∫N r dr=%.6f  ∫E r dr=%.6f\n", q0, e0)

    dt = cfl * dr
    t = 0.0; step = 0
    while t < t_end
        dtn = min(dt, t_end - t)
        ssprk2_step!(u, u1, du, eos, r_min, dr, dtn)
        t += dtn; step += 1
    end

    q1, e1, vmax = diagnostics(u, eos, r_min, dr)
    @printf("  final    ∫N r dr=%.6f  ∫E r dr=%.6f  vmax=%.4f  steps=%d  t=%.4f\n",
        q1, e1, vmax, step, t)
    rel_q = abs(q1 - q0) / q0
    rel_e = abs(e1 - e0) / e0
    @printf("  area-weighted drift (rel): charge=%.2e  energy=%.2e\n", rel_q, rel_e)
    println(rel_q < 5.0e-3 && rel_e < 5.0e-3 && vmax > 0.0 ?
        "  ✓ threaded run consistent: integrals conserved to discretization order, flow moving" :
        "  ✗ unexpected result")

    return u
end

run_cylindrical_blast_threaded()
