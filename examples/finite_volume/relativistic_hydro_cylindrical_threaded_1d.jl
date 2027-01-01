# ============================================================
# 1-D SR Hydrodynamics — cylindrical radial, geometric source, THREADED
#
#   julia -t auto --project=examples \
#       examples/finite_volume/relativistic_hydro_cylindrical_threaded_1d.jl
#
# Threaded counterpart of relativistic_hydro_cylindrical_1d.jl. Same physics
# (ultrarelativistic gas, conserved (N, M, E), geometric source S=-(α/r)(Nv,Mv,M),
# axis BC), but the loops over the state run in chunks of its cells along the
# radius, one chunk per thread (`chunks=`, `thread_backend=`).
#
# What changes versus relativistic_hydro_cylindrical_1d.jl:
#  * The array is still one block of storage: the halo refresh is the serial
#    one. The win is parallelism of the per-cell loops: `foreach_block` runs
#    the kernel on every chunk, on the state's thread backend.
#  * The chunks share that storage, and a face writes the two cells it
#    separates. So the source is one loop (each cell writes itself) and the
#    flux goes one face colour at a time: two faces of one colour share no cell.
#  * Each cell's radius needs its GLOBAL index: `global_index(s, I)`, the same
#    call on a chunk, on a single block and on an MPI rank.
#  * A face between two chunks is visited once, by the chunk below it: it
#    contributes -F to that chunk's last cell and +F to the first cell of the
#    next one. Exactly conservative.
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

# ─── RHS: source, then flux by face colour, chunks in parallel ────────────────

function rel_rhs!(du, u, eos, r_min, dr)
    synchronize_halo!(u)                       # axis/outflow BC
    foreach_block(du, u) do d, s
        set_geometric_source!(d, s, eos, r_min, dr)     # du = S(U, r)
    end
    scale = inv(dr)
    for color in 0:1
        foreach_block(du, u) do d, s
            @inbounds for (IL, IR) in face_pairs(s, 1, color)   # du += -∂_r F
                F = scale * rusanov_flux(eos, sitevector(s, IL), sitevector(s, IR))
                siteview(d, IL) .-= F
                siteview(d, IR) .+= F
            end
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

# ─── Diagnostics (area-weighted integrals, reduced over the chunks) ────────────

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

function diagnostics(u, eos, r_min, dr)
    return mapreduce_block(s -> block_diagnostics(s, eos, r_min, dr), sum_sum_max, u)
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

# The initial state, cell by cell: `f` gets the global index of a cell and
# returns its conserved variables.
function fill_cells!(f::F, u) where {F}
    foreach_block(u) do s
        @inbounds for I in interior_cells(s)
            siteview(s, I) .= f(global_index(s, I))
        end
    end
    return u
end

function run_cylindrical_blast_threaded(; A=1.0, nx=400, chunks=max(1, Threads.nthreads()),
        cfl=0.4, r_min=0.0, r_max=1.0, r_mid=0.3, t_end=0.40)
    eos = UltraRelGas(A)
    dr  = (r_max - r_min) / nx

    # Axis (inner): N, E even → reflecting; M odd → antireflecting. Outer: outflow.
    u  = LocalHaloArray(Float64, (nx,), 1; leading_axes=(3,),             # N, M, E per cell
        chunks, thread_backend=ThreadsBackend(),
        boundary_condition=((PerComponent(:reflecting, :antireflecting, :reflecting), :repeating),))
    u1 = similar(u)
    du = similar(u)

    fill_cells!(I -> blast_state(eos, r_min + (I[1] - 0.5) * dr, r_mid), u)
    synchronize_halo!(u)

    q0, e0, _ = diagnostics(u, eos, r_min, dr)
    @printf("Relativistic radial blast — cylindrical, THREADED (%d chunks, %d threads)\n",
        chunks, Threads.nthreads())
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
