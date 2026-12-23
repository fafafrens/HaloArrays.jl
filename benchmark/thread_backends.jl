include("common.jl")

using Polyester              # enables PolyesterBackend (HaloArraysPolyesterExt)
using Base.Threads: nthreads

# Compare the ThreadBackend implementations on a LocalHaloArray whose loops run
# in `--chunks` pieces (default: one per Julia thread): fill!, mapreduce and
# broadcast run the chunks on `thread_backend(u)`. The array is one block of
# storage, so synchronize and boundary condition are the serial ones whatever
# the backend; they are kept as the reference. Run with several Julia threads
# to see the difference, e.g.
#   julia --project=benchmark -t 4 benchmark/thread_backends.jl --chunks=4

const _BACKENDS = Dict{Symbol,Any}(
    :threads     => ThreadsBackend(),
    :serial      => SerialBackend(),
    :polyester   => PolyesterBackend(),
)

function backend_names(options)
    raw = option_string(options, "backends", "threads,serial,polyester")
    names = Symbol.(strip.(split(raw, ",")))
    unknown = setdiff(names, collect(keys(_BACKENDS)))
    isempty(unknown) ||
        error("Unknown backends: $(join(unknown, ", ")). Choose from $(join(sort(collect(keys(_BACKENDS))), ", ")).")
    return names
end

function make_halo(interior_size, halo_width, chunks, backend)
    halo = LocalHaloArray(Float64, interior_size, halo_width;
        boundary_condition=:repeating, chunks, thread_backend=backend)
    fill_benchmark_data!(halo)
    return halo
end

# The last three cases run their chunks on the backend of the array.
function backend_cases(halo, dest)
    return (
        ("synchronize", () -> synchronize_halo!(halo)),
        ("boundary",    () -> boundary_condition!(halo)),
        ("fill",        () -> fill!(halo, 1.0)),
        ("mapreduce",   () -> mapreduce(abs2, +, halo)),
        ("broadcast",   () -> (dest .= halo .* 2)),
    )
end

function main()
    options = parse_args()
    ndims = option_int(options, "ndims", 2)
    halo_width = option_int(options, "halo", 1)
    samples = option_int(options, "samples", 30)
    warmups = option_int(options, "warmups", 5)
    interior_size = option_owned_size(options, ndims, 128)
    chunks = option_chunks(options)
    timer = Symbol(option_string(options, "timer", "manual"))
    backends = backend_names(options)

    println("ThreadBackend comparison benchmark")
    println("  ndims:         ", ndims)
    println("  owned size:    ", interior_size)
    println("  chunks:        ", chunks)
    println("  halo width:    ", halo_width)
    println("  Julia threads: ", nthreads())
    println("  backends:      ", join(backends, ", "))
    println("  samples:       ", samples)
    println("  warmups:       ", warmups)
    println("  timer:         ", timer)
    nthreads() == 1 &&
        @warn "Running with a single Julia thread; start julia with `-t N` to compare backends meaningfully."
    println()

    rows = Dict{String,Any}[]
    for name in backends
        halo = make_halo(interior_size, halo_width, chunks, _BACKENDS[name])
        dest = similar(halo)
        fill!(dest, 0.0)

        metadata = Dict{String,Any}(
            "backend" => string(name),
            "ndims" => ndims,
            "interior_size" => joined_tuple(interior_size),
            "chunks" => chunks,
            "halo_width" => halo_width,
            "threads" => nthreads(),
        )

        println("[", name, "]")
        for (case, f) in backend_cases(halo, dest)
            times = benchmark_times!(f, samples, warmups, timer)
            allocations = allocation_bytes!(f, warmups)
            label = string(case, "/", name)
            print_summary(label, times; allocations)
            push!(rows, benchmark_record("thread_backends", label, times; metadata=copy(metadata), allocations))
        end
        println()
    end

    maybe_write_csv(options, rows)
end

main()
