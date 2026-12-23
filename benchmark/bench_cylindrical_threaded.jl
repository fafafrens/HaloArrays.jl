# ============================================================
# Benchmark: serial vs threaded cylindrical relativistic hydro RHS+step
#
#   for t in 1 2 4 8; do julia -t $t --project=benchmark benchmark/bench_cylindrical_threaded.jl; done
#
# Times the SSP-RK2 step (synchronize + geometric source + Rusanov flux) of the
# (N,M,E) ultrarelativistic cylindrical blast, for a serial LocalHaloArray state
# and a threaded one at equal problem size. "threaded" is the same state built
# with `chunks=Threads.nthreads()` and `ThreadsBackend()`: one block of storage,
# the loops in chunks along the radius. Prints one row per process: threads,
# ms/step (serial), ms/step (threaded), speedup.
# ============================================================

using HaloArrays
using Printf
using StaticArrays

const GEOMETRY = 1.0

struct UltraRelGas; A::Float64; end
@inline _exp_muT(μ, T) = exp(clamp(μ / T, -700.0, 700.0))
@inline pressure(eos::UltraRelGas, T, μ)         = eos.A * T^4 * _exp_muT(μ, T)
@inline charge_density(eos::UltraRelGas, T, μ)   = eos.A * T^3 * _exp_muT(μ, T)
@inline enthalpy_density(eos::UltraRelGas, T, μ) = 4.0 * pressure(eos, T, μ)
@inline sound_speed(::UltraRelGas)               = 1.0 / sqrt(3.0)

@inline function cons_from_prim(eos, T, μ, v)
    W = 1.0 / sqrt(1.0 - v^2)
    p = pressure(eos, T, μ); n = charge_density(eos, T, μ); w = enthalpy_density(eos, T, μ)
    return SVector(n * W, w * W^2 * v, w * W^2 - p)
end

@inline function _residuals(eos, E, M2, N, T, μ)
    p = pressure(eos, T, μ); n = charge_density(eos, T, μ); w = enthalpy_density(eos, T, μ)
    X = E + p; Z = sqrt(max(X^2 - M2, 1.0e-30)); W = X / Z
    return n * W - N, w * W^2 - X
end

function prim_from_cons(eos, U; maxit=200, tol=1.0e-11)
    N, M, E = U; M2 = M^2
    T = max(E / (3.0 * max(N, 1.0e-12)), 1.0e-8)
    μ = T * log(max(max(N, 1.0e-12) / (eos.A * T^3), 1.0e-300))
    for _ in 1:maxit
        R1, R2 = _residuals(eos, E, M2, N, T, μ)
        δT = max(1.0e-7 * abs(T), 1.0e-9); δμ = max(1.0e-7 * abs(μ), 1.0e-9)
        R1T, R2T = _residuals(eos, E, M2, N, T + δT, μ)
        R1m, R2m = _residuals(eos, E, M2, N, T, μ + δμ)
        J11 = (R1T - R1) / δT; J21 = (R2T - R2) / δT
        J12 = (R1m - R1) / δμ; J22 = (R2m - R2) / δμ
        det = J11 * J22 - J12 * J21; abs(det) < 1.0e-300 && break
        dT = (-R1 * J22 + R2 * J12) / det; dμ = (R1 * J21 - R2 * J11) / det
        T = max(T + dT, 1.0e-10); μ = μ + dμ
        (abs(dT) < tol * (abs(T) + 1.0e-12) && abs(dμ) < tol * (abs(μ) + 1.0e-12)) && break
    end
    p = pressure(eos, T, μ); v = M / (E + p)
    return T, μ, v
end

@inline function physical_flux(eos, U)
    T, μ, v = prim_from_cons(eos, U); p = pressure(eos, T, μ)
    return SVector(U[1] * v, U[2] * v + p, U[2])
end
@inline function max_wave_speed(eos, U)
    _, _, v = prim_from_cons(eos, U); cs = sound_speed(eos)
    return max(abs((v - cs) / (1.0 - v * cs)), abs((v + cs) / (1.0 + v * cs)))
end
@inline function rusanov_flux(eos, UL, UR)
    smax = max(max_wave_speed(eos, UL), max_wave_speed(eos, UR))
    return 0.5 * (physical_flux(eos, UL) + physical_flux(eos, UR)) - 0.5 * smax * (UR - UL)
end

# ── RHS: geometric source, then the Rusanov flux divergence. The same kernels
# for the serial and the threaded state (a block is the whole storage, or one
# chunk of it), reading and writing all fields through sitevector / siteview.
# The chunks share their storage: the source writes the cell it visits, and the
# flux, which writes the two cells of a face, goes one face colour at a time
# (two faces of one colour have no cell in common).
function rel_rhs!(du, u, eos, r_min, dr)
    synchronize_halo!(u)
    foreach_block(du, u) do d, s
        @inbounds for I in interior_cells(s)                      # du = S(U, r)
            U = sitevector(s, I); _, _, v = prim_from_cons(eos, U)
            r = r_min + (global_index(s, I)[1] - 0.5) * dr
            siteview(d, I) .= SVector(U[1] * v, U[2] * v, U[2]) * (-GEOMETRY / r)
        end
    end
    scale = inv(dr)
    for color in 0:1
        foreach_block(du, u) do d, s
            @inbounds for (IL, IR) in face_pairs(s, 1, color)     # du += -∂_r F
                F  = scale * rusanov_flux(eos, sitevector(s, IL), sitevector(s, IR))
                siteview(d, IL) .-= F
                siteview(d, IR) .+= F
            end
        end
    end
    return du
end

function step!(rhs!, u, u1, du, eos, r_min, dr, dt)
    rhs!(du, u, eos, r_min, dr)
    @. u1 = u + dt * du
    rhs!(du, u1, eos, r_min, dr)
    @. u = 0.5 * u + 0.5 * (u1 + dt * du)
    return u
end

# The initial state from a function of the global cell index, on any backend.
function fill_ic!(u, ic)
    foreach_block(u) do s
        for I in interior_cells(s)
            siteview(s, I) .= ic(global_index(s, I)[1])
        end
    end
    synchronize_halo!(u)
    return u
end

# ── timing ──
function time_steps(rhs!, u, u1, du, eos, r_min, dr, dt, nsteps; reps=4)
    step!(rhs!, u, u1, du, eos, r_min, dr, dt)            # warm up (compile)
    best = Inf
    for _ in 1:reps
        t = @elapsed for _ in 1:nsteps
            step!(rhs!, u, u1, du, eos, r_min, dr, dt)
        end
        best = min(best, t)
    end
    return best / nsteps
end

function run_bench(; A=1.0, nx=12000, cfl=0.4, r_min=0.0, r_max=1.0, r_mid=0.3, nsteps=30)
    eos = UltraRelGas(A)
    nt  = Threads.nthreads()
    dr  = (r_max - r_min) / nx; dt = cfl * dr

    prim(r) = r < r_mid ? (1.0, 1.0) : (0.125, 0.1)
    ic(gi)  = (r = r_min + (gi - 0.5) * dr; (n, p) = prim(r); T = p / n;
               cons_from_prim(eos, T, T * log(n / (A * T^3)), 0.0))

    # serial state
    us = MultiHaloArray(LocalHaloArray, Float64, (nx,), 1; boundary_conditions=(
        N=((:reflecting, :repeating),), M=((:antireflecting, :repeating),),
        E=((:reflecting, :repeating),)))
    fill_ic!(us, ic)
    serial_ms = 1e3 * time_steps(rel_rhs!, us, similar(us), similar(us), eos, r_min, dr, dt, nsteps)

    # threaded state (nt chunks of the same block)
    ut = MultiHaloArray(LocalHaloArray, Float64, (nx,), 1; chunks=nt, thread_backend=ThreadsBackend(), boundary_conditions=(
        N=((:reflecting, :repeating),), M=((:antireflecting, :repeating),),
        E=((:reflecting, :repeating),)))
    fill_ic!(ut, ic)
    threaded_ms = 1e3 * time_steps(rel_rhs!, ut, similar(ut), similar(ut), eos, r_min, dr, dt, nsteps)

    @printf("threads=%-2d  nx=%-6d  serial=%7.3f ms/step  threaded=%7.3f ms/step  speedup=%.2fx\n",
        nt, nx, serial_ms, threaded_ms, serial_ms / threaded_ms)
end

run_bench()
