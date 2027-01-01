include(joinpath(@__DIR__, "common.jl"))

# Threads on one block: the loops run in `chunks` pieces of the cells, cut
# along the last dimension. The storage, the ghosts and the halo refresh are
# those of the serial array of local_2d.jl; the kernel is the same too, since
# it scatters its faces one colour at a time (common.jl).
function threaded_ideal_hydro_state(nx, ny; chunks=min(Base.Threads.nthreads(), ny), halo=1, boundary_condition=:periodic)
    return LocalHaloArray(Float64, (nx, ny), halo; leading_axes=HYDRO_COMPONENTS, boundary_condition,
        chunks, thread_backend=ThreadsBackend())
end

function run_threaded_ideal_hydro_2d(;
        nx=64,
        ny=64,
        chunks=min(Base.Threads.nthreads(), ny),
        halo=1,
        boundary_condition=:periodic,
        kwargs...,
)
    u = threaded_ideal_hydro_state(nx, ny; chunks, halo, boundary_condition)
    return run_ideal_hydro_2d!(u; kwargs...)
end

function main()
    u, info, initial, final = run_threaded_ideal_hydro_2d()
    print_hydro_summary("LocalHaloArray; chunks", u, info, initial, final)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
