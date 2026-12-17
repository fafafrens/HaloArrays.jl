# Launch a benchmark script under the mpiexec that belongs to MPI.jl in the
# active project (a system `mpiexec` that does not match starts N singletons):
#
#   julia --project=benchmark benchmark/run_mpi.jl [nranks [script [script options...]]]
#
#   julia --project=benchmark benchmark/run_mpi.jl 4                    # exchange_mpi.jl
#   julia --project=benchmark benchmark/run_mpi.jl 4 reductions.jl --samples=20
#   julia --project=benchmark -t 2 benchmark/run_mpi.jl 2 heat_solver_mpi.jl --tile-dims=2,1
#
# The script is looked up in this directory first, then as a path. Every rank
# runs with the project and the thread count of this launcher.
using MPI

function script_path(name)
    here = joinpath(@__DIR__, name)
    isfile(here) && return here
    isfile(name) && return abspath(name)
    error("run_mpi.jl: no script $name in $(@__DIR__) or at that path")
end

np          = isempty(ARGS) ? 4 : parse(Int, ARGS[1])
script      = script_path(length(ARGS) < 2 ? "exchange_mpi.jl" : ARGS[2])
script_args = ARGS[3:end]

MPI.mpiexec() do exe
    run(`$exe -n $np $(Base.julia_cmd()) --project=$(Base.active_project()) --threads=$(Threads.nthreads()) $script $script_args`)
end
