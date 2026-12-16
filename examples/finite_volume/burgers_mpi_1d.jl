# The Burgers solver of burgers_1d.jl on a distributed HaloArray:
#
#   mpiexec -n 4 julia --project=examples examples/finite_volume/burgers_mpi_1d.jl
#
# The flux loop, the time step and the initial condition are the ones of
# burgers_1d.jl; only the topology, the constructor and the printing on the
# root rank are specific to MPI.

using MPI

include(joinpath(@__DIR__, "burgers_1d.jl"))

function run_mpi_burgers(; owned_cells=100, steps=300, cfl=0.4)
    if !MPI.Initialized()
        MPI.Init()
    end

    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    topology = CartesianTopology(comm, (0,); periodic=(true,))
    u = HaloArray(Float64, (owned_cells,), 1, topology; boundary_condition=:periodic)

    fill_burgers_initial_condition!(u)
    info0 = (; dx=1 / size(u)[1])
    initial_mass = info0.dx * sum(u)

    info = solve_burgers!(u; steps, cfl)
    final_mass = info.dx * sum(u)
    max_value = maximum(u)

    if rank == 0
        @printf("%-22s ranks=%d owned/rank=%d nx=%d dt=%.3e time=%.3f max=%.6f mass_error=%.3e\n",
            "HaloArray MPI",
            MPI.Comm_size(comm),
            owned_cells,
            size(u)[1],
            info.dt,
            info.time,
            max_value,
            final_mass - initial_mass)
    end

    return u, info, initial_mass, final_mass
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_mpi_burgers()
end
