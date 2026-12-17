include(joinpath(@__DIR__, "scalar_common.jl"))

function main()
    owned_cells = (32, 32)
    sweeps = 50
    p = heatbath_parameters()
    rank = MPI.Comm_rank(MPI.COMM_WORLD)
    topology = CartesianTopology(MPI.COMM_WORLD, (0, 0); periodic=(true, true))

    mpi_phi = HaloArray(Float64, owned_cells, 1, topology; boundary_condition=:periodic)
    mpi_history = Float64[]
    run_heatbath!(mpi_phi, heatbath_rng(mpi_phi, 1234), p; sweeps, history=mpi_history)
    mpi_obs = observables(mpi_phi)
    if rank == 0
        print_observables("HaloArray MPI", mpi_phi, mpi_obs)
        print_free_scalar_check("HaloArray MPI", mpi_phi, mpi_obs, p)
        print_magnetization_trace("HaloArray MPI", mpi_history)
    end

    mpi_fields = MultiHaloArray(HaloArray, Float64, owned_cells, 1, topology;
        boundary_conditions=(phi=:periodic, chi=:periodic))
    run_heatbath!(mpi_fields, heatbath_rng(mpi_fields, 4321), p; sweeps)
    mpi_fields_obs = observables(mpi_fields)
    rank == 0 && print_observables("MPI MultiHaloArray", mpi_fields, mpi_fields_obs)

    # Independent replicas as a third dimension of halo width 0, kept whole on
    # every rank (one process along it): the ranks exchange nothing across it.
    replicas = 4
    replica_topology = CartesianTopology(MPI.COMM_WORLD, (0, 0, 1); periodic=(true, true, true))
    mpi_replicas = HaloArray(Float64, (owned_cells..., replicas), (1, 1, 0), replica_topology;
        boundary_condition=:periodic)
    run_heatbath!(mpi_replicas, heatbath_rng(mpi_replicas, 5678), p; sweeps)
    mpi_replicas_obs = observables(mpi_replicas)
    rank == 0 && print_observables("MPI, 4 replicas", mpi_replicas, mpi_replicas_obs)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
