# Examples

Runnable examples for local, threaded, MPI-backed, GPU, and DiffEq workflows,
grouped by topic:

```
tutorials/      progressive, self-contained walkthroughs (start here)
heat/           heat diffusion — the simplest stencil
dg/             nodal discontinuous Galerkin (one element per site)
finite_volume/  conservative finite volume (Burgers, advection)
hydro/          2-D ideal hydrodynamics
lattice/        lattice field theory Monte Carlo (scalar φ⁴, SU(2) Wilson)
poisson/        matrix-free Krylov solves of a Poisson problem
schrodinger/    complex time evolution with a cached matrix-free solve
```

## Setup

Every example runs in the `examples` environment, which has the optional
packages they load (OrdinaryDiffEq, LinearSolve, StaticArrays,
HDF5, KernelAbstractions, Metal, ...). From the repository root, create it once:

```bash
julia --project=examples -e 'using Pkg; Pkg.develop(path=pwd()); Pkg.instantiate()'
```

The generated `examples/Manifest.toml` is intentionally ignored by git.

## Tutorials

Step-by-step, heavily commented walkthroughs. Each is self-contained.

```bash
julia --project=examples examples/tutorials/local.jl
julia --project=examples -t 4 examples/tutorials/threaded.jl
julia --project=examples -t 4 examples/tutorials/broadcast.jl
mpiexec -n 4 julia --project=examples examples/tutorials/mpi.jl
julia --project=examples -t 4 examples/tutorials/gpu.jl       # needs Metal.jl (macOS)
julia --project=examples examples/tutorials/diffeq.jl
```

## Discontinuous Galerkin (`dg/`)

`dg/common.jl` is a one-dimensional nodal DG reference element (Legendre-Gauss-
Lobatto nodes, mass/differentiation/stiffness matrices as static arrays), the
local Lax-Friedrichs flux, the strong-form right-hand side on a halo array whose
element type is the `SVector` of nodal values (one element per site, the
neighbours in the one-element halo), and an SSP-RK3 step.

`dg/on_model_riemann.jl` solves the large-N O(N) flow equation of
[arXiv:1903.09503](https://arxiv.org/abs/1903.09503) as a conservation law for
the Riemann initial condition and checks the numerical shock position against
the analytic Rankine-Hugoniot solution, equation (29) of the paper:

```bash
julia --project=examples examples/dg/on_model_riemann.jl
```

## Heat diffusion (`heat/`)

These use the shared finite-difference kernels in `heat/common.jl`. The single
local and MPI entry points each run the 1-D, 2-D, and 3-D cases:

```bash
julia --project=examples examples/heat/local.jl
mpiexec -n 4 julia --project=examples examples/heat/mpi.jl
```

`heat/geometry.jl` writes the heat equation as a conservative finite-volume
scheme on a `cell_geometry`: the same kernel runs on a uniform Cartesian grid
(where it reproduces the stencil above to round-off) and on a polar disk with a
graded radial axis (where it conserves the heat content exactly), on a
`LocalHaloArray` in one block and in chunks on threads:

```bash
julia --project=examples -t 2 examples/heat/geometry.jl
```

`heat/local_vs_threaded.jl` solves the same 2-D problem on a `LocalHaloArray` in
one block and with its loops in chunks on threads, both by hand (explicit Euler) and via OrdinaryDiffEq:

```bash
julia --project=examples -t 4 examples/heat/local_vs_threaded.jl
```

`heat/cpu_vs_gpu_2d.jl` solves the same 2-D periodic problem with a CPU-backed and
a Metal-backed `LocalHaloArray` (KernelAbstractions, colored face regions, the
interior-cell region API). Requires an Apple GPU supported by Metal.jl:

```bash
julia --project=examples examples/heat/cpu_vs_gpu_2d.jl
```

`heat/multigpu_mpi_2d.jl` is the **one-rank-per-GPU** pattern: each MPI rank owns a
device-resident `HaloArray` and `synchronize_halo!` exchanges ghosts GPU-to-GPU over
a CUDA-aware MPI. Runs on CPU anywhere (`HALO_BACKEND=cpu`, the default); set
`HALO_BACKEND=cuda`/`amdgpu` on a GPU node. Verified on CINECA Leonardo (4× A100) —
see [`heat/RUNNING_ON_LEONARDO.md`](heat/RUNNING_ON_LEONARDO.md) for the full,
tested cluster recipe (system MPI + system HDF5 + CUDA local toolkit + `srun
--mpi=pmix_v3`).

```bash
mpiexec -n 4 julia --project=examples examples/heat/multigpu_mpi_2d.jl    # CPU smoke test
```

To save a gathered MPI snapshot to HDF5:

```bash
mpiexec -n 4 julia --project=examples -e 'include("examples/heat/mpi.jl"); run_mpi_heat_2d(save_hdf5=true)'
```

## Finite volume (`finite_volume/`)

1-D inviscid Burgers with a conservative update and Rusanov fluxes, plus periodic
linear advection with an upwind flux. The DiffEq variants share the semi-discrete
RHS in `finite_volume/common.jl`:

```bash
julia --project=examples examples/finite_volume/burgers_1d.jl
mpiexec -n 4 julia --project=examples examples/finite_volume/burgers_mpi_1d.jl
julia --project=examples examples/finite_volume/burgers_diffeq_1d.jl
julia --project=examples examples/finite_volume/advection_diffeq_1d.jl
```

`stiff_reaction_diffusion_implicit_1d.jl` shows an **implicit** SciML solve with
autodiff Jacobians using the `HaloArray` *as the ODE state* — matrix-free
(`concrete_jac=false`), with `HaloGMRES()` from the LinearSolve extension (the
halo array is its solver vector as-is; `HaloCG`/`HaloBiCGStab`/… work the same
way). It
runs a serial and a threaded `LocalHaloArray`; the `*_mpi_1d.jl` companion
runs the same solve on a **distributed** `HaloArray` (and checks it stays
collective + matches serial). For a 2-D/3-D state, use the coordinate-free
`HaloCG`/`HaloGMRES`/`HaloBiCGStab` algorithms instead.

```bash
julia --project=examples examples/finite_volume/stiff_reaction_diffusion_implicit_1d.jl
mpiexec -n 4 julia --project=examples examples/finite_volume/stiff_reaction_diffusion_implicit_mpi_1d.jl
```

`acoustics_characteristic_1d.jl` demonstrates a **coupled** boundary condition:
1-D linear acoustics on two fields `(p, u)` with a characteristic non-reflecting
outflow that mixes both fields at the edge (via `AbstractCoupledBoundaryCondition`
+ `apply_coupled_bc!`). A right-moving pulse exits the domain with negligible
reflection.

```bash
julia --project=examples examples/finite_volume/acoustics_characteristic_1d.jl
```

### Special relativistic hydrodynamics

Valencia-form special relativistic Euler with a Rusanov flux and SSP-RK2. The
`relativistic_common.jl` file holds the shared mass-based (D, S, τ) kernels; the
other variants are self-contained. Conserved→primitive recovery is the crux:
closed-form for μ=0, a 1-D Newton on pressure for the mass-based scheme, and a
2-D Newton in (T, μ) when a conserved charge is present.

The state of every variant is one array with a leading field axis: the
conserved variables of a cell are its components (`leading_axes=(3,)` for
(D, S, τ)), read with `sitevector(s, I)` and written through `siteview(d, I)`.
A condition that differs between the variables is a `PerComponent` (the axis
of the cylindrical runs: N and E even, M odd), and the coupled outflow reads
and fills all components of the wall cells at once.

```bash
# 1-D
julia --project=examples examples/finite_volume/relativistic_hydro_1d.jl            # mass-based (D,S,τ), coupled outflow
julia --project=examples examples/finite_volume/relativistic_hydro_mu0_1d.jl        # conformal, charge-free (closed form)
julia --project=examples examples/finite_volume/relativistic_hydro_Tmu_1d.jl        # conserved charge, (T,μ) primitives
julia --project=examples examples/finite_volume/relativistic_hydro_cylindrical_1d.jl
julia --project=examples -t 4 examples/finite_volume/relativistic_hydro_cylindrical_threaded_1d.jl   # the same in chunks on threads
julia --project=examples examples/finite_volume/relativistic_hydro_repeating_1d.jl     # repeating (outflow) walls
julia --project=examples examples/finite_volume/relativistic_hydro_Tmu_diffeq_1d.jl    # (T,μ) scheme stepped by OrdinaryDiffEq

# 2-D circular blast wave (directional fluxes + Mignone–Bodo wave speeds)
julia --project=examples examples/finite_volume/relativistic_hydro_mu0_2d.jl        # conformal, μ=0  (Mx,My,E)
julia --project=examples examples/finite_volume/relativistic_hydro_Tmu_2d.jl        # with charge     (N,Mx,My,E)

# 3-D spherical blast wave
julia --project=examples examples/finite_volume/relativistic_hydro_mu0_3d.jl        # conformal, μ=0  (Mx,My,Mz,E)
julia --project=examples examples/finite_volume/relativistic_hydro_Tmu_3d.jl        # with charge     (N,Mx,My,Mz,E)
```

The multi-D runs evolve a centred over-pressure disk/sphere into a circular/
spherical blast with one explicit face sweep per axis (`sitevector` reads both
sides of a face, `siteview` scatters the flux); energy
(and, for the charge version, the charge) is conserved to ~machine precision and
the result is symmetric across axes.

## Ideal hydrodynamics (`hydro/`)

2-D non-relativistic ideal hydro in conservative variables, periodic halos,
first-order Rusanov fluxes, stepped by OrdinaryDiffEq. The state is one array
with a leading field axis, `LocalHaloArray(Float64, (nx, ny), 1; leading_axes=(4,))`:
the four conserved variables of a cell are stored next to each other and the
kernel reads them with `sitevector(s, I)`:

```bash
julia --project=examples examples/hydro/local_2d.jl
JULIA_NUM_THREADS=4 julia --project=examples examples/hydro/threaded_2d.jl
mpiexec -n 4 julia --project=examples examples/hydro/mpi_2d.jl
julia --project=examples examples/hydro/plot_2d.jl   # writes an SVG comparing initial/final fields
```

The threaded run is the local array with its loops in one chunk per thread
(`chunks=`, `thread_backend=ThreadsBackend()`); the kernel is the same, since
it scatters its fluxes one face colour at a time.

## Lattice field theory (`lattice/`)

A 2-D free scalar field heat-bath update with checkerboard sweeps and periodic
halos, one kernel for the local, threaded and MPI arrays. Both versions also run
two named fields (`MultiHaloArray`) and four independent replicas stored along
a third dimension of halo width 0:

```bash
julia --project=examples examples/lattice/scalar_local_threaded_2d.jl
mpiexec -n 4 julia --project=examples examples/lattice/scalar_mpi_2d.jl
```

Metal Monte Carlo using `LocalHaloArray` storage on the GPU with colored cell
regions. The Philox variants use stateless per-site RNG, avoiding per-sweep
random-array allocation. These require an Apple GPU supported by Metal.jl:

```bash
julia --project=examples examples/lattice/phi4_metal_2d.jl
julia --project=examples examples/lattice/phi4_metal_philox_2d.jl
julia --project=examples examples/lattice/su2_wilson_metal_2d.jl
```

2-D pure SU(2) Wilson plaquette Metropolis on the CPU, on a `LocalHaloArray`
in one block and in chunks on threads. A gauge link is one cell of type `SVector{4,Float32}`
(a unit quaternion), and the two link directions are the fields `x` and `y` of a
`MultiHaloArray`; the Metal version uses the same layout:

```bash
julia --project=examples examples/lattice/su2_wilson_local_threaded_2d.jl
JULIA_NUM_THREADS=4 julia --project=examples examples/lattice/su2_wilson_local_threaded_2d.jl
```

## Matrix-free Poisson (`poisson/`)

Wraps the `-∇²` stencil as a `SciMLOperators.FunctionOperator` and solves a
Dirichlet Poisson problem against a manufactured solution, verifying O(h²)
convergence — with the CG, BiCGStab and GMRES of `poisson/krylov_solvers.jl`,
which run directly on a halo array (`mul!`, `dot`, `norm`, broadcast), and with
the package's own `HaloCG`, `HaloMINRES`, `HaloBiCGStab` and `HaloGMRES` through
LinearSolve. Because `dot`/`norm` are global reductions,
the identical solvers and operator give a correct *distributed* solve under MPI:

```bash
julia --project=examples examples/poisson/operator.jl
mpiexec -n 4 julia --project=examples examples/poisson/mpi.jl
```

A 4-rank (2×2) run reproduces the serial n=64 result exactly (CG and GMRES match
iteration-for-iteration; all three reach error 1.5e-5). `poisson/mpi.jl` uses an
operator written with separate `hx`, `hy`, so it stays correct for any rank
decomposition (e.g. a 2×1 split → 64×32 global grid, which a single-`h` operator
would get wrong).

`poisson/krylov_solvers.jl` is a small, reusable, coordinate-free implementation
of CG / BiCGStab / GMRES (reimplemented from the standard algorithms, not copied
from Krylov.jl). It works on any vector type with `similar`, `copy`,
broadcasting, `dot`, `norm`, and `mul!` — plain arrays or any HaloArray backend.
It is there to be read: for real work use the solvers the package ships
(`HaloArrays.Krylov`, or `HaloCG`/`HaloGMRES`/... with LinearSolve), which add
preconditioning and reusable workspaces.

`poisson/cg_fused.jl` is the performance counterpoint: the same CG with its six
per-iteration array sweeps fused into three (the `p·Ap` inner product computed
inside the stencil sweep; `x`/`r` updates and `‖r‖²` in one pass per chunk).
Fewer memory sweeps and half the task barriers make the threaded backend the
fastest configuration (1.3–1.4× reproducibly on a laptop at 1024², up to 3×
when thread placement punishes the unfused version); the script self-checks
that both solvers agree.

```bash
julia --project=examples -t 4 examples/poisson/cg_fused.jl
```

## Time-dependent Schrödinger equation (`schrodinger/`)

`crank_nicolson_2d.jl` evolves a coherent Gaussian wave packet in a 2-D
harmonic trap. Each Crank–Nicolson step is a complex, matrix-free
`LinearProblem` solved directly on the halo array with a cached `HaloGMRES`
workspace. The identical Hamiltonian runs on a `LocalHaloArray` in one block
and in chunks on threads; the example checks conservation of probability and energy,
the packet's classical circular orbit, and agreement between both backends.

```bash
julia --project=examples -t 4 examples/schrodinger/crank_nicolson_2d.jl
```

## Notes

- If the machine has fewer cores than MPI ranks, add `--oversubscribe` to
  `mpiexec`.
- `mpiexec` must be the launcher of the MPI library that MPI.jl uses in the
  `examples` environment. Unless that environment is configured for a system
  MPI, it is the one MPI.jl ships:
  `julia --project=examples -e 'using MPI; run(\`$(MPI.mpiexec()) -n 4 $(Base.julia_cmd()) --project=examples examples/heat/mpi.jl\`)'`.
- The examples avoid plotting packages by default so they run headless.
