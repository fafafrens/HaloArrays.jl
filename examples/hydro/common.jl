using HaloArrays
using DiffEqBase: ODEProblem
using MPI
using OrdinaryDiffEq
using Printf
using StaticArrays

if !MPI.Initialized()
    MPI.Init()
end

# The state is ONE array with a leading component axis: the four conserved
# variables of a cell, (rho, mx, my, energy), are stored next to each other and
# read together with `sitevector(s, I)`. Sizes, halo width and boundary
# conditions are those of the grid.
const HYDRO_COMPONENTS = (4,)

hydro_grid_size(u) = size(u)[2:3]

function primitive(U, gamma)
    rho = max(U[1], eps(eltype(U)))
    vx = U[2] / rho
    vy = U[3] / rho
    kinetic = 0.5 * rho * (vx^2 + vy^2)
    pressure = max((gamma - 1) * (U[4] - kinetic), eps(eltype(U)))
    sound_speed = sqrt(gamma * pressure / rho)
    return rho, vx, vy, pressure, sound_speed
end

function euler_flux(U, dim, gamma)
    _, vx, vy, pressure, _ = primitive(U, gamma)
    rho, mx, my, energy = U

    if dim == 1
        return SVector(mx, mx * vx + pressure, my * vx, (energy + pressure) * vx)
    else
        return SVector(my, mx * vy, my * vy + pressure, (energy + pressure) * vy)
    end
end

function max_wave_speed(U, dim, gamma)
    _, vx, vy, _, sound_speed = primitive(U, gamma)
    normal_velocity = dim == 1 ? vx : vy
    return abs(normal_velocity) + sound_speed
end

function rusanov_flux(UL, UR, dim, gamma)
    speed = max(max_wave_speed(UL, dim, gamma), max_wave_speed(UR, dim, gamma))
    return 0.5 * (euler_flux(UL, dim, gamma) + euler_flux(UR, dim, gamma)) -
           0.5 * speed * (UR - UL)
end

# Conservative face sweep along `dim` on one block: each face of one colour
# subtracts its Rusanov flux from the cell below it and adds it to the cell
# above, for the four conserved variables at once.
function apply_hydro_fluxes!(d, s, dim, color, scale, gamma)
    @inbounds for (IL, IR) in face_pairs(s, dim, color)
        F = scale * rusanov_flux(sitevector(s, IL), sitevector(s, IR), dim, gamma)
        siteview(d, IL) .-= F
        siteview(d, IR) .+= F
    end

    return d
end

# dU/dt = −∂_x F_x − ∂_y F_y: an x sweep and a y sweep on every block. A face
# writes the two cells it separates, and blocks may share their storage (an
# array built with `chunks=`), so the faces go one colour at a time: two faces
# of one colour have no cell in common.
function ideal_hydro_rhs!(du, u, p, t)
    fill!(du, zero(eltype(du)))
    synchronize_halo!(u)

    scale = (inv(p.dx), inv(p.dy))
    for dim in 1:2, color in 0:1
        foreach_block(du, u) do d, s
            apply_hydro_fluxes!(d, s, dim, color, scale[dim], p.gamma)
        end
    end

    return du
end

function initial_hydro_state(global_i, global_j, nx, ny, gamma)
    x = (global_i - 0.5) / nx
    y = (global_j - 0.5) / ny
    r2 = (x - 0.5)^2 + (y - 0.5)^2

    rho = 1.0 + 0.2 * exp(-80 * r2)
    vx = 0.0
    vy = 0.0
    pressure = 1.0 + exp(-80 * r2)
    energy = pressure / (gamma - 1) + 0.5 * rho * (vx^2 + vy^2)

    return rho, rho * vx, rho * vy, energy
end

# `fill_from_global_indices!` visits every number of the storage: `I` is
# (component, i, j).
function fill_pressure_bump!(u; gamma=1.4)
    nx, ny = hydro_grid_size(u)
    fill_from_global_indices!(I -> initial_hydro_state(I[2], I[3], nx, ny, gamma)[I[1]], u)
    synchronize_halo!(u)
    return u
end

# A global reduction over the cells: `f` gets the conserved variables of a cell.
function reduce_cells(f::F, op::Op, u) where {F,Op}
    return mapreduce_block(op, u) do s
        mapreduce(I -> f(@inbounds sitevector(s, I)), op, interior_cells(s))
    end
end

max_signal_speed(u, gamma) =
    reduce_cells(U -> max(max_wave_speed(U, 1, gamma), max_wave_speed(U, 2, gamma)), max, u)

min_pressure(u, gamma) = reduce_cells(U -> primitive(U, gamma)[4], min, u)

function hydro_diagnostics(u; gamma, dx, dy)
    cell_volume = dx * dy
    return (;
        mass=cell_volume * reduce_cells(U -> U[1], +, u),
        energy=cell_volume * reduce_cells(U -> U[4], +, u),
        min_rho=reduce_cells(U -> U[1], min, u),
        min_pressure=min_pressure(u, gamma),
        max_speed=max_signal_speed(u, gamma),
    )
end

function solve_ideal_hydro!(
        u;
        gamma=1.4,
        cfl=0.25,
        steps=80,
        adaptive=true,
        reltol=1e-5,
        abstol=1e-7,
)
    nx, ny = hydro_grid_size(u)
    dx = 1 / nx
    dy = 1 / ny
    dt = cfl * min(dx, dy) / max_signal_speed(u, gamma)
    tspan = (0.0, steps * dt)
    p = (; gamma, dx, dy)
    problem = ODEProblem{true}(ideal_hydro_rhs!, u, tspan, p)
    sol = solve(problem, Tsit5(); dt, dtmax=dt, adaptive, reltol, abstol, save_everystep=false)

    copyto!(u, sol.u[end])
    synchronize_halo!(u)

    return (;
        dx,
        dy,
        time=last(tspan),
        dt,
        method=:diffeq,
        adaptive,
        steps,
        saved_steps=length(sol.t) - 1,
    )
end

function run_ideal_hydro_2d!(u; gamma=1.4, cfl=0.25, steps=80, adaptive=true, reltol=1e-5, abstol=1e-7)
    nx, ny = hydro_grid_size(u)
    dx = 1 / nx
    dy = 1 / ny

    fill_pressure_bump!(u; gamma)
    initial = hydro_diagnostics(u; gamma, dx, dy)
    info = solve_ideal_hydro!(u; gamma, cfl, steps, adaptive, reltol, abstol)
    final = hydro_diagnostics(u; gamma, dx, dy)

    return u, info, initial, final
end

function print_hydro_summary(label, u, info, initial, final)
    if is_root(u)
        @printf(
            "%-28s method=%s adaptive=%s nx=%d ny=%d time=%.4f dtmax=%.3e steps=%d min_rho=%.6f min_p=%.6f max_speed=%.6f mass_error=%.3e energy_error=%.3e\n",
            label,
            String(info.method),
            string(info.adaptive),
            hydro_grid_size(u)[1],
            hydro_grid_size(u)[2],
            info.time,
            info.dt,
            info.steps,
            final.min_rho,
            final.min_pressure,
            final.max_speed,
            final.mass - initial.mass,
            final.energy - initial.energy,
        )
    end

    return nothing
end
