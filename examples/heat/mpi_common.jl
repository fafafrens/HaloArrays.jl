using MPI
using HDF5   # for the optional save_hdf5 output (HaloArrays' HDF5 extension + h5write)

include("common.jl")

function run_mpi_heat(::Val{N};
        owned_dims,
        alpha=1.0,
        cfl=0.4,
        domain_length=1.0,
        nt=50,
        save_hdf5=false,
        output_name="heat_diffusion_mpi_$(N)d") where {N}
    if !MPI.Initialized()
        MPI.Init()
    end

    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    topology = CartesianTopology(comm, ntuple(_ -> 0, Val(N)); periodic=ntuple(_ -> true, Val(N)))
    u = HaloArray(Float64, owned_dims, 1, topology; boundary_condition=:periodic)

    lengths = _as_tuple(domain_length, Val(N))
    dx = ntuple(d -> lengths[d] / size(u)[d], Val(N))
    dt = stable_heat_dt(alpha, cfl, dx)

    fill_centered_gaussian!(u; baseline=1.0, amplitude=1.0)
    solve_heat!(u; alpha, dt, dx, nt)

    if save_hdf5
        A = gather_haloarray(u; root=0)              # global array on root, nothing elsewhere
        rank == 0 && h5write(output_name * ".h5", "dataset", A)   # plain HDF5.jl
    end

    final_mean = interior_mean(u)            # global: one Allreduce inside `sum`
    if rank == 0
        println("MPI heat diffusion $(N)D completed.")
        println("  ranks = ", MPI.Comm_size(comm))
        println("  topology dims = ", topology.dims)
        println("  global size = ", size(u))
        println("  dt = ", dt)
        println("  final mean = ", final_mean)
    end

    return u, final_mean
end
