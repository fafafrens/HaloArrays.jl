include("common.jl")
using HDF5   # HDF5 is a weak dependency: loading it activates the I/O extension

# Cases (file removal and creation of the starting state are outside the clock):
#   gather_haloarray           gather to the root
#   gather_haloarray+h5write   gather, then the root writes a new file
#   append_haloarray!_first    collective write into a new file: creates the
#                              file and the dataset, writes record 1
#   append_haloarray!          collective append of one record to an existing
#                              file and dataset
#
#   julia --project=benchmark benchmark/run_mpi.jl 4 gather_hdf5.jl \
#       [--ndims=2] [--owned-size=64,64] [--samples=10] [--warmups=2] [--output=prefix]

function benchmark_case!(rows, name, f, samples, warmups, metadata; comm, rank, setup=no_setup)
    sink = Ref{Any}()
    times = benchmark_times!(samples, warmups; comm, setup) do
        sink[] = f()
    end

    if rank == 0
        print_summary(name, times)
        push!(rows, benchmark_record("gather_hdf5", name, times; metadata=copy(metadata)))
    end
    return sink[]
end

function main()
    comm = ensure_mpi()
    rank = MPI.Comm_rank(comm)
    nproc = MPI.Comm_size(comm)

    options = parse_args()
    ndims = option_int(options, "ndims", 2)
    halo_width = option_int(options, "halo", 1)
    samples = option_int(options, "samples", 10)
    warmups = option_int(options, "warmups", 2)
    interior_size = option_owned_size(options, ndims, 64)
    output = option_string(options, "output", joinpath(tempdir(), "haloarrays_bench"))

    topology = make_periodic_topology(comm, ndims)
    halo = HaloArray(Float64, interior_size, halo_width, topology; boundary_condition=:periodic)
    fill_benchmark_data!(halo)

    gather_file = output * "_gather_save.h5"
    first_file  = output * "_append_first.h5"
    append_file = output * "_append.h5"
    files = (gather_file, first_file, append_file)
    foreach(file -> remove_file!(file, comm), files)

    if rank == 0
        println("Gather/HDF5 benchmark")
        println("  ranks:       ", nproc)
        println("  topology:    ", topology.dims)
        println("  ndims:       ", ndims)
        println("  owned size:  ", interior_size)
        println("  halo width:  ", halo_width)
        println("  output base: ", output)
        println("  samples:     ", samples)
        println("  warmups:     ", warmups)
        println()
    end

    metadata = Dict{String,Any}(
        "ranks" => nproc,
        "topology" => joined_tuple(topology.dims),
        "ndims" => ndims,
        "interior_size" => joined_tuple(interior_size),
        "halo_width" => halo_width,
    )
    rows = Dict{String,Any}[]

    benchmark_case!(rows, "gather_haloarray", () -> begin
        gather_haloarray(halo; root=0)
    end, samples, warmups, metadata; comm=comm, rank=rank)

    benchmark_case!(rows, "gather_haloarray+h5write", () -> begin
        A = gather_haloarray(halo; root=0)
        rank == 0 && h5write(gather_file, "dataset", A)
    end, samples, warmups, metadata; comm, rank, setup=() -> remove_file!(gather_file, comm))

    benchmark_case!(rows, "append_haloarray!_first", () -> begin
        append_haloarray!(first_file, "field", halo)
    end, samples, warmups, metadata; comm, rank, setup=() -> remove_file!(first_file, comm))

    append_haloarray!(append_file, "field", halo)        # the file and dataset exist
    benchmark_case!(rows, "append_haloarray!", () -> begin
        append_haloarray!(append_file, "field", halo)
    end, samples, warmups, metadata; comm, rank)

    foreach(file -> remove_file!(file, comm), files)

    if rank == 0
        maybe_write_csv(options, rows)
    end

    MPI.Barrier(comm)
    MPI.Finalize()
end

main()
