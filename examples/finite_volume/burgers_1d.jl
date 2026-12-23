using HaloArrays
using Printf

burgers_flux(u) = 0.5 * u^2

function rusanov_flux(ul, ur)
    wavespeed = max(abs(ul), abs(ur))
    return 0.5 * (burgers_flux(ul) + burgers_flux(ur)) - 0.5 * wavespeed * (ur - ul)
end

# Conservative update du_i/dt = −(F_{i+½} − F_{i−½}) / dx: each face subtracts its
# Rusanov flux from the cell below it and adds it to the cell above. The loop
# is written for one block and runs on every block of the array.
function burgers_rhs!(du, u, dx)
    fill!(du, zero(eltype(du)))
    synchronize_halo!(u)

    invdx = inv(dx)
    # one colour at a time: two faces of one colour share no cell, so blocks
    # that share their storage (`chunks=`) never write the same one
    for color in 0:1
        foreach_block(du, u) do d, s
            @inbounds for (IL, IR) in face_pairs(s, 1, color)
                flux = rusanov_flux(s[IL], s[IR]) * invdx
                d[IL] -= flux
                d[IR] += flux
            end
        end
    end

    return du
end

# Forward Euler.
function finite_volume_step!(u_next, u, du, dt, dx)
    burgers_rhs!(du, u, dx)
    @. u_next = u + dt * du
    return u_next
end

burgers_initial_profile(x) = 0.5 + exp(-100 * (x - 0.35)^2)

function fill_burgers_initial_condition!(u)
    nx = size(u)[1]
    fill_from_global_indices!(I -> burgers_initial_profile((I[1] - 0.5) / nx), u)
    synchronize_halo!(u)
    return u
end

function solve_burgers!(u; steps=300, cfl=0.4)
    dx = 1 / size(u)[1]
    dt = cfl * dx / 1.5
    u_next = similar(u)
    du = similar(u)

    current = u
    next = u_next

    for _ in 1:steps
        finite_volume_step!(next, current, du, dt, dx)
        current, next = next, current
    end

    if current !== u
        copyto!(u, current)
    end
    synchronize_halo!(u)

    return (; dx, dt, time=steps * dt)
end

function run_local_burgers(; nx=200, steps=300, cfl=0.4)
    u = LocalHaloArray(Float64, (nx,), 1; boundary_condition=:periodic)
    fill_burgers_initial_condition!(u)
    initial_mass = sum(u)
    info = solve_burgers!(u; steps, cfl)
    final_mass = sum(u)
    return u, info, initial_mass, final_mass
end

function run_threaded_burgers(; nx=200, chunks=4, steps=300, cfl=0.4)
    u = LocalHaloArray(Float64, (nx,), 1; boundary_condition=:periodic, chunks, thread_backend=ThreadsBackend())
    fill_burgers_initial_condition!(u)
    initial_mass = sum(u)
    info = solve_burgers!(u; steps, cfl)
    final_mass = sum(u)
    return u, info, initial_mass, final_mass
end

function print_summary(label, u, info, initial_mass, final_mass)
    @printf("%-22s nx=%d dt=%.3e time=%.3f max=%.6f mass_error=%.3e\n",
        label,
        size(u)[1],
        info.dt,
        info.time,
        maximum(u),
        final_mass - initial_mass)
end

function main()
    nx = 200
    steps = 300
    cfl = 0.4

    local_u, local_info, local_m0, local_m1 = run_local_burgers(; nx, steps, cfl)
    print_summary("LocalHaloArray", local_u, local_info, local_m0, local_m1)

    threaded_u, threaded_info, threaded_m0, threaded_m1 =
        run_threaded_burgers(; nx, chunks=4, steps, cfl)
    print_summary("LocalHaloArray, 4 chunks", threaded_u, threaded_info, threaded_m0, threaded_m1)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
