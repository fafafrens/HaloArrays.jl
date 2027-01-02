# HaloArrays.jl

Julia package (Julia ≥ 1.10, repo `fafafrens/HaloArrays.jl`): arrays with
ghost (halo) cells and one API for serial, threaded and MPI stencil/PDE
codes. A stencil written against `interior_view` / `synchronize_halo!` runs
unchanged on every backend; only the constructor changes. Storage can be a GPU
array (KernelAbstractions + Adapt). Halo arrays are also vector-space objects, so
they are the state of OrdinaryDiffEq integrators and of matrix-free Krylov solves.

## Layout

```
src/HaloArrays.jl            module, include order, the full export list
src/abstract_haloarray.jl    abstract types, backends, shared indexing/show
src/local_haloarray.jl       LocalHaloArray   (one block, one process)
src/haloarray.jl             HaloArray        (MPI, on a CartesianTopology)
src/mpi_support.jl           MPI exchange state, per-face pack/post/unpack/finish
src/cartesian_topology.jl    CartesianTopology
src/thread_backend.jl        ThreadsBackend / SerialBackend / PolyesterBackend
src/multihaloarray.jl        MultiHaloArray   (named fields), the one collection type
src/field_access.jl          siteview / sitevector / field_storages
src/boundary.jl              boundary conditions as per-cell rules bc(u, k)
src/halo_exchange.jl         synchronize_halo!, halo_exchange!, split start/finish
src/cell_ranges.jl, face_ranges.jl                    CellRanges: the cells and faces of a block
src/block.jl                 HaloBlock, foreach_block, mapreduce_block: one kernel per block
src/mapreduce_slices.jl      mapreduce_slices: a reduction that keeps some directions (profiles, planes); mapreduce_local_slices!: this rank's slices, on the device
src/cell_kernel_windows.jl    the same ranges in launched kernels: one colour, linear indices
src/interior_broadcast*.jl   broadcast over the interior
src/reduction.jl             global reductions (no `dims=`)
src/vector_space.jl          BLAS-1 (broadcasts), dot/norm, dots!
src/krylov.jl                HaloArrays.Krylov: cg!/minres!/bicgstab!/gmres!/fgmres!
src/linearsolve.jl           HaloCG/HaloGMRES/... algorithm types (methods in ext)
src/grid.jl                  coordinate systems, axes, CellGeometry
src/gather.jl, hdf5_api.jl, adapt.jl
src/block_files.jl           save_blocks / load_blocks!: a restart point, raw bytes, one file per rank
ext/                         DiffEqBase, HDF5, KernelAbstractions(+GPUArraysCore),
                             LinearSolve, KrylovKit, Polyester
test/                        runtests.jl + one test_*.jl per area (test_mpi_* need ranks)
benchmark/                   own Project.toml; see benchmark/README.md
docs/                        Documenter site (guide, indexing, loops, habits, solvers, api/)
examples/                    own Project.toml; heat, finite_volume, hydro, lattice,
                             poisson, schrodinger, dg, tutorials
CHANGELOG.md                 Keep-a-Changelog; every user-visible change gets an entry
```

`archive/old/` is ignored (`.ignore`). `LocalPreferences.toml` and every
`Manifest.toml` are gitignored: they hold one machine's MPI/HDF5 choice and
resolved versions.

## Commands

```bash
# unit tests (Aqua, JLArrays, KernelAbstractions, LinearSolve tests only run under Pkg.test)
julia --project=. -e 'using Pkg; Pkg.test()'
JULIA_NUM_THREADS=4 julia --project=. -e 'using Pkg; Pkg.test()'

# MPI tests: 2 and 4 ranks
HALOARRAYS_RUN_UNIT_TESTS=false mpiexec -n 4 julia --project=. test/runtests.jl
# if the system mpiexec does not match MPI.jl's library, use MPI.jl's:
julia --project=. -e 'using MPI; run(`$(MPI.mpiexec()) -n 2 $(Base.julia_cmd()) --project=. test/runtests.jl`)'

# example smoke tests (opt-in, slow; CI shards them 1/3..3/3)
HALOARRAYS_RUN_UNIT_TESTS=false HALOARRAYS_RUN_EXAMPLE_TESTS=true julia --project=. -e 'using Pkg; Pkg.test()'

# one test file
julia --project=. -e 'using Test, MPI, HaloArrays; MPI.Init(); include("test/test_boundary.jl")'

# benchmarks (setup once, then run)
julia --project=benchmark -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=benchmark -t 8 benchmark/stencil.jl
julia --project=benchmark benchmark/run_mpi.jl 4          # exchange_mpi.jl; HALO_BENCH_QUICK=1 for a smoke run
julia --project=benchmark benchmark/run_mpi.jl 4 reductions.jl --samples=20

# docs
julia --project=docs -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=docs docs/make.jl                          # output in docs/build
```

Test switches: `HALOARRAYS_RUN_UNIT_TESTS`, `HALOARRAYS_RUN_MPI_TESTS` (on by
default when ranks > 1), `HALOARRAYS_RUN_EXAMPLE_TESTS`, `HALOARRAYS_EXAMPLE_SHARD`.

CI (`.github/workflows/ci.yml`): unit on Julia 1.10 and 1, threaded with 2 and 4
threads, example smoke tests in 3 shards, MPI with 2 and 4 ranks. It triggers on
`pull_request` opened/synchronize/reopened against `main` only; a draft retargeted
to main or marked ready does not start it: `gh workflow run ci.yml --ref <branch>`.

The docs build fails if an exported symbol has no docstring (`checkdocs = :exports`)
and `test_public_api.jl` checks the export list, so a new export needs a docstring,
a place on a `docs/src/api/*.md` page, and a test.

## Benchmark notes

Reference numbers and every command are in `benchmark/README.md`. Things that
bite when running them:
- `Pkg.develop(path=".")` under Julia 1.11+ appends a `[sources]` table to
  `benchmark/Project.toml` (and `Pkg.update()` does the same to
  `examples/Project.toml`, reordering it too); do not commit that
  (`git checkout <env>/Project.toml`). `Pkg.status` then warns that the project
  changed since the manifest was resolved; that is harmless.
- The `benchmark` and `examples` manifests are gitignored and go stale; if a
  script fails to load a package, `Pkg.update()` in that environment.
- Launch MPI runs through `MPI.mpiexec()` of the same project, as `run_mpi.jl`
  does. Without a `LocalPreferences.toml` an environment uses the MPI from
  `MPICH_jll`, whatever the root project is pinned to.
- `benchmarktools_times!` in `benchmark/common.jl` must pass a finite `seconds`:
  BenchmarkTools 1.8 converts `seconds / sample_time` to an `Int`, so `Inf`
  throws `InexactError`.
- `stencil.jl` uses one chunk per thread and skips the threaded case, with a
  printed line, when the thread count does not divide the size.
- `run_mpi.jl <ranks> <script> --option=value` launches any benchmark script;
  options need the `=` form.
- Results are single runs unless you repeat them; small GPU sizes vary by tens
  of percent from run to run.

## API

### Arrays

```julia
u = LocalHaloArray(Float64, (64, 64), 1; boundary_condition=:periodic)
# threads on one block: loops run in chunks of the cells (last grid dimension); same keywords on HaloArray
u = LocalHaloArray(Float64, (512, 512), 1; boundary_condition=:periodic,
                   chunks=Threads.nthreads(), thread_backend=ThreadsBackend())   # default backend: SerialBackend()
# size is per rank: the domain is the size times the process grid
topo = CartesianTopology(comm, (0, 0); periodic=(true, true))
u = HaloArray(Float64, (128, 128), 1, topo; boundary_condition=:periodic)

# several fields on one grid; first argument is the backend's array type
s = MultiHaloArray(LocalHaloArray, Float64, (32, 32), 1;
                   fields=(:E, :Mx, :My, :D), boundary_condition=:periodic)
s = MultiHaloArray((; rho, mom))                      # from existing arrays
s[2] === s.mom                                        # a field by position
# fields may be collections: one field axis over all leaves, in declaration order
u = MultiHaloArray((; c, w))                          # 4 + 6 fields: size(u) == (10, nx, ny)
u.c, u.w, u[5] === u.w[1]                             # sitevector(u.c, I): site access takes one level
# a field may have field axes: MultiHaloArray((; c, w)) with leading_axes=4 and 6 has size (10, nx, ny);
# a cell is then read per field, sitevector(s.c, I), not on the collection
# at most 31 arrays in a collection (nested ones counted); more components: one array, as below
# components used together at a cell: one array with static cells
U = LocalHaloArray(SVector{4,Float32}, (16, 16, 16), 1; boundary_condition=:periodic)
# independent copies (replicas): one more dimension of halo width 0
R = LocalHaloArray(Float64, (64, 64, 8), (1, 1, 0); boundary_condition=:periodic)
```

Static cells cannot be an OrdinaryDiffEq state, and every Krylov solver but
`cg!`, like LinearSolve operators, needs a scalar element type: use a
`MultiHaloArray` there.

Every constructor takes `storage=` (`zeros` by default, e.g. `CUDA.zeros`);
`Adapt.adapt(CuArray, u)` moves an existing array with its boundary conditions.
Positional arguments are always `(T, per-block size, halo width[, topology])`.
Chunks share their storage and nothing guards it: a face scatter or an in-place
stencil on a `chunks=` array runs by colour (`face_pairs(s, d, color)`, `interior_cells(s, color)`).
The halo width is a number or a tuple per dimension (`(2, 1, 0)`); a dimension of
width 0 has no ghosts, is skipped by the exchange and refuses face loops.
Field axes (components of a cell, on both array types; sizes, widths and topology are those of the grid):
`LocalHaloArray(Float64, (64, 64), 1; leading_axes=(16,))` has size `(16, 64, 64)`;
size, halo width and boundary conditions list the grid dimensions,
`field_axes(u) == ((16,), ())` is in the type, storage code reads `_storage_halo_width`.
Cell loops are those of the grid (`I` is 2-D there); one component is `s[m, I]` or `s[I, m]`,
all of them `sitevector(s, I)` / `siteview(d, I)` as on a collection.

### Boundary conditions

`boundary_condition=` is one condition for all faces, or a tuple per dimension of
`(low, high)`: `((Reflecting(), Repeating()), (:periodic, :periodic))`.
Built-ins: `Periodic`, `Mirror(sign)` (`Reflecting()`, `Antireflecting()`),
`Repeating`, `Extrapolation(order)`, `NoBoundaryCondition`; on an array with field axes
`PerComponent(conditions...)`, one per component of a cell (`HaloArrays.component(u)`, `HaloArrays.component_index(u)` in a rule).

A condition is a per-cell rule `bc(u, k) -> value of one ghost cell`: `u` is a
`FaceCells` accessor (`u(j)` interior cell `j` in from the wall, `far(u)` the same
from the opposite wall, `global_index(u)` the ghost's global index), `k` the
ghost's distance from the wall. A custom condition is a callable type or a bare
function (wrapped as `FunctionBC`): `(u, k) -> 2g - u(0)` is a Dirichlet wall.
The same method runs on CPU, in a GPU kernel and on MPI physical faces.

Coupled conditions (ghosts of one field depend on the others): mark the faces
`NoBoundaryCondition`, subtype `AbstractCoupledBoundaryCondition`, implement
`HaloArrays.apply_coupled_bc!(bc, state, ::Side{S}, ::Dim{D})` using
`eachfield`, `edge_view`, `ghost_view`, and call `apply_coupled_bc!(bc, state)`
after `synchronize_halo!(state)`.

### Ghost cells

```julia
synchronize_halo!(u)            # exchange + boundary conditions: the only place ghosts are filled
start_halo_exchange!(u); work!(u); finish_halo_exchange!(u); boundary_condition!(u)   # split form
```

### Sizes, indices, access

| call | meaning |
|---|---|
| `size(u)`, `axes(u)` | whole domain (global) |
| `grid_size(u)`, `component_size(u)` | the cells of the domain per direction, and the shape of the components of a cell; also on a block |
| `interior_size(u)`, `interior_view(u)` | cells this block owns, ghost-free |
| `storage_size(u)`, `parent(u)` | padded backing array |
| `interior_range(u)` | owned cells in storage coordinates |
| `halo_width(u)` (tuple), `halo_width(u, d)`, `unit_vector(u, d)` | stencil offsets |
| `parent(u)`, `CellRanges(u)` | storage and ranges of the block, by hand |
| `fill_from_global_indices!(f, u)` | initialise from a function of the global index |
| `interior_to_global_index` | conversion |
| `field_storages(s)`, `siteview`, `sitevector` | multi-field access at a cell: `sitevector(block, I)` in a kernel, `sitevector(u, I)` on the state |
| `communicator(u)`, `is_root(u)` | MPI hooks |

`u[i, j]` takes global coordinates, checks ownership and is local-only on MPI:
setup and printing only. Linear indexing and slicing of a halo array are refused.

The portable loop (one function for serial, chunks on threads and MPI) is a kernel on one
block; `foreach_block` hands it one `HaloBlock` per array (the block, or one chunk of it):

```julia
function laplacian!(du, u, inv_h2)
    foreach_block(du, u) do d, s
        e1, e2 = unit_vector(s, 1), unit_vector(s, 2)
        @inbounds for I in interior_cells(s)
            d[I] = (s[I + e1] + s[I - e1] + s[I + e2] + s[I - e2] - 4s[I]) * inv_h2
        end
    end
    return du
end
```

On a block `s`: `interior_cells(s[, color])`, `face_pairs(s, dim[, color])`,
`interior_faces(s, dim)`, `unit_vector(s, dim)`, `s[I]`, `sitevector(s, I)`,
`siteview(d, I)`, `s.field`, `global_index(s, I)`, `eltype(s)`, `interior_view(s)`,
`interior_cell_window(s)`. `mapreduce_block(f, op, arrays...)` is the global
reduction, `mapreduce_slices(f, op, arrays...; dims)` the one that keeps some
directions (`f(s, I)` per cell; a plain array of the global size along `dims`), `mapreduce_local_slices!(out, f, op, arrays...; dims)` its building block (the cells of this rank; `out` plain numbers, components first, on the device, no MPI); a `CellGeometry` argument arrives as the geometry of the block
(`cell_volume(gb, I)`); a `PerBlock(b -> MersenneTwister(seed + b), u)` after
the arrays gives each kernel the value of its block (generators, scratch buffers).

Finite volume: `for (IL, IR) in face_pairs(s, dim)`, reading and scattering
all fields with `sitevector(s, IL)` / `siteview(d, IL) .-= F`. GPU and coloured
sweeps: in a launched kernel the ranges are indexed with the launch index
(`interior_cells(s)[J]`, `face_pairs(s, dim, color)[J]`); one colour of the cells
and linear indices come from the one `CellRanges`, `interior_cell_window(s[, color])`,
with `cell_index`, `cell_linear_index`, `cell_strides`, `is_cell_inbounds(w, J)`
(see `docs/src/loops.md`).
By hand, without chunks: `parent(u)`, `CellRanges(u)`; new code does not start there.
Geometry: `cell_geometry`, `Cartesian`/`Polar`/`Cylindrical`/`Spherical`,
`UniformAxis`/`EdgeAxis`, `cell_center`, `cell_volume`, `face_area`.

### Bulk operations, reductions, output

Broadcast (`u .= u .+ dt .* du`), `fill!`, `copyto!`, `axpy!`, `axpby!`, `rmul!`,
`lmul!` act on the interior. `sum`, `maximum`, `mapreduce`, `dot`, `norm`, `dots!`
are global: one `Allreduce` on MPI, a reduce over the chunks when threaded.

```julia
A = gather_haloarray(u)                      # global interior as an Array (root only on MPI, `nothing` elsewhere)
is_root(u) && sum(A; dims=2)                 # a profile: reductions take no `dims=`
append_haloarray!(file_or_name, "u", u)      # HDF5 time series (needs HDF5 loaded)
save_blocks("restart.bin", u); load_blocks!(u, "restart.bin")   # restart point, no library; then synchronize_halo!
```

### Solvers

```julia
using LinearSolve                             # HaloCG, HaloMINRES, HaloBiCGStab, HaloGMRES, HaloFGMRES
sol = solve(LinearProblem(A, b; u0 = zero(b)), HaloCG())        # always pass u0
solve(prob, FBDF(linsolve = HaloGMRES(), concrete_jac = false)) # implicit ODE: iterative linsolve required

using HaloArrays.Krylov                       # no LinearSolve needed
ws = CGWorkspace(b)
r  = cg!(x, A, b, ws; Pl = nothing, abstol = 0.0, reltol = 1e-8, maxiter = 200)
r.converged, r.iters, r.residual
```

`A` needs `mul!`, a preconditioner `ldiv!`. Krylov.jl's `KrylovJL_*` and
`SimpleGMRES` are not supported (they want a flat `AbstractVector`).

Full manual: `docs/src/guide.md`, `indexing.md`, `loops.md`, `habits.md`,
`solvers.md`, and `docs/src/api/essentials.md` for the short list.

## Conventions

Code style:
- Multiple dispatch, not `isa` ladders or type-testing ternaries. Before adding a
  check, look for a type to dispatch on (a workspace, a preconditioner, `::Nothing`,
  the array type).
- Fail by construction (a tuple broadcast that errors on a length mismatch) rather
  than added runtime checks.
- Numerical kernels read like the published algorithm: one line per step, the
  textbook's names in margin comments, shared pieces as small named helpers.
- Workspace constructors are inner constructors. `zero(eltype(u))`, never a literal `0`.
- Name helpers by their contract (in-place vs into-`z`), not by a side (left/right).
- Keep LinearSolve/SciML types out of the core kernels; they belong in `ext/`.
- One seam per concern: reductions go through `_global(r, op, communicator(u))`,
  BLAS-1 through the broadcast (`_assign!`), single-block code is written once on
  `AbstractSingleHaloArray` (`LocalHaloArray` and `HaloArray`). Do not add per-backend copies.
- Hot paths are allocation-free; a collection loop must specialise on its function
  argument and unroll over the field tuple (the 0.16.1 fix).
- Aqua's ambiguity check runs in the suite: for vector-like arguments prefer
  `StridedVector` over `AbstractVector` to avoid clashing with StaticArrays methods.
- Deprecated spellings are removed, not kept; breaking changes are marked
  **Breaking** in the changelog and bump the minor version.

Workflow:
- One concern per PR, branched from `main`. Stacked PRs are fine, but `main` takes
  squash merges, so after a merge rebase the next branch with
  `git rebase --onto origin/main` dropping the squashed commits.
- Before pushing: full `Pkg.test`, then MPI with 2 and 4 ranks, locally.
- After pushing, confirm CI actually started (see above).
- Merges are the maintainer's call: squash merge, once CI is green.
- Every PR updates `CHANGELOG.md`; a release PR bumps `Project.toml` and dates the
  changelog section.
