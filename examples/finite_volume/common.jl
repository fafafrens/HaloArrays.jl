using HaloArrays
using MPI
using DiffEqBase: ODEProblem
using OrdinaryDiffEq
using Printf

if !MPI.Initialized()
    MPI.Init()
end

# Semi-discrete conservative update of a scalar 1-D law,
#
#   du_i/dt = −(F_{i+½} − F_{i−½}) / dx,   F_{i+½} = numerical_flux(u_i, u_{i+1}, args...)
#
# The halo exchange is posted first and `du` is cleared while it is in flight.
# The face loop runs once per block: each face subtracts its flux from the cell
# below it and adds it to the cell above.
function _fv_rhs_1d!(du, u, numerical_flux::F, dx, args...) where {F}
    start_halo_exchange!(u)
    fill!(du, zero(eltype(du)))
    finish_halo_exchange!(u)
    boundary_condition!(u)

    invdx = inv(dx)
    foreach_block(du, u) do d, s
        e = unit_vector(s, 1)
        @inbounds for IL in interior_faces(s, 1)
            IR = IL + e
            flux = numerical_flux(s[IL], s[IR], args...) * invdx
            d[IL] -= flux
            d[IR] += flux
        end
    end

    return du
end

function _fv_fill_profile_1d!(u, profile)
    nx = size(u)[1]
    fill_from_global_indices!(I -> profile((I[1] - 0.5) / nx), u)
    synchronize_halo!(u)
    return u
end

function _fv_solve_diffeq_1d(rhs!, u0, p; dt, steps, info=(;))
    tspan = (0.0, steps * dt)
    prob = ODEProblem{true}(rhs!, u0, tspan, p)
    sol = solve(prob, Tsit5(); dt, adaptive=false, save_everystep=false)
    u = sol.u[end]
    synchronize_halo!(u)
    return u, sol, merge(info, (; dt, time=last(tspan)))
end

_fv_mass(u) = sum(u) / size(u)[1]
_fv_mass(u, dx) = dx * sum(u)

function _fv_run_local_1d(fill_initial!, solve_problem!; nx, halo=1, boundary_condition=:periodic, kwargs...)
    u0 = LocalHaloArray(Float64, (nx,), halo; boundary_condition)
    fill_initial!(u0)
    initial_mass = _fv_mass(u0)
    u, sol, info = solve_problem!(u0; kwargs...)
    return u, sol, info, initial_mass, _fv_mass(u, info.dx)
end

function _fv_run_threaded_1d(
        fill_initial!,
        solve_problem!;
        nx,
        tile_dims=(4,),
        halo=1,
        boundary_condition=:periodic,
        kwargs...,
)
    length(tile_dims) == 1 ||
        throw(ArgumentError("1D examples require one tile dimension, got $tile_dims"))
    nx % tile_dims[1] == 0 ||
        throw(ArgumentError("nx=$nx must be divisible by tile_dims[1]=$(tile_dims[1])"))

    u0 = ThreadedHaloArray(
        Float64,
        (nx ÷ tile_dims[1],),
        halo;
        dims=tile_dims,
        boundary_condition,
    )
    fill_initial!(u0)
    initial_mass = _fv_mass(u0)
    u, sol, info = solve_problem!(u0; kwargs...)
    return u, sol, info, initial_mass, _fv_mass(u, info.dx)
end

function _fv_run_mpi_1d(fill_initial!, solve_problem!; nx, halo=1, boundary_condition=:periodic, kwargs...)
    comm = MPI.COMM_WORLD
    nranks = MPI.Comm_size(comm)
    nx % nranks == 0 ||
        throw(ArgumentError("nx=$nx must be divisible by MPI ranks=$nranks"))

    topology = CartesianTopology(comm, (0,); periodic=(boundary_condition == :periodic,))
    u0 = HaloArray(Float64, (nx ÷ nranks,), halo, topology; boundary_condition)
    fill_initial!(u0)
    initial_mass = _fv_mass(u0)
    u, sol, info = solve_problem!(u0; kwargs...)
    return u, sol, info, initial_mass, _fv_mass(u, info.dx)
end

# `mapreduce_block` reduces over the blocks of this process; the ranks of an MPI
# array are combined here.
_fv_across_ranks(x, op, ::Nothing) = x
_fv_across_ranks(x, op, comm) = MPI.Allreduce(x, op, comm)

# max |u_i − exact_value(i, nx, args...)| over the whole grid, `i` the global cell index.
function _fv_max_exact_error_1d(u, exact_value::F, args...) where {F}
    nx = size(u)[1]

    block_error = mapreduce_block(max, u) do s
        err = zero(eltype(u))
        @inbounds for I in interior_cells(s)
            err = max(err, abs(s[I] - exact_value(global_index(s, I)[1], nx, args...)))
        end
        err
    end

    return _fv_across_ranks(block_error, max, communicator(u))
end

function _fv_root_print_summary(label, u, sol, info, initial_mass, final_mass; exact_error=nothing)
    max_value = maximum(u)
    mass_error = final_mass - initial_mass

    if MPI.Comm_rank(MPI.COMM_WORLD) == 0
        if isnothing(exact_error)
            @printf(
                "%-32s nx=%d dt=%.3e time=%.3f saved=%d max=%.6f mass_error=%.3e\n",
                label,
                size(u)[1],
                info.dt,
                info.time,
                length(sol.t) - 1,
                max_value,
                mass_error,
            )
        else
            @printf(
                "%-32s nx=%d a=%.2f dt=%.3e time=%.3f saved=%d max=%.6f mass_error=%.3e exact_error=%.3e\n",
                label,
                size(u)[1],
                info.velocity,
                info.dt,
                info.time,
                length(sol.t) - 1,
                max_value,
                mass_error,
                exact_error,
            )
        end
    end

    return nothing
end
