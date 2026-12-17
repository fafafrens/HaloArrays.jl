# Guide

## Main types

- [`HaloArray`](@ref): MPI-backed array with local interior cells and halo cells.
- [`LocalHaloArray`](@ref): no-MPI halo array for local problems and boundary-condition-only workflows.
- [`ThreadedHaloArray`](@ref): thread-local tiled halo array for shared-memory workflows.
- [`MultiHaloArray`](@ref): collection of named halo fields on one grid, on any backend.
- [`CartesianTopology`](@ref): MPI Cartesian topology helper.

`size(u)` and `axes(u)` describe the global logical domain for every halo
container. Local interior data is accessed through [`interior_size`](@ref),
[`interior_axes`](@ref), and [`interior_view`](@ref); the padded block with its
ghost cells is `parent(u)`. Which coordinates each function takes, and how to
convert between them, is the subject of [Index spaces](indexing.md); the
conventions that keep one code running on every backend are collected in
[Good habits](habits.md).

## Typical workflow

Most stencil updates follow this sequence:

1. Update only the interior region ([`interior_view`](@ref)`(u)`).
2. Call [`synchronize_halo!`](@ref)`(u)` before any stencil read that touches halo cells.
3. Repeat for each time step.

This keeps interior ownership explicit and halo validity predictable.

## Global and local semantics

The package separates the logical array shape from the block it stores:

- `size(u)` / `axes(u)`: the global logical shape, the same on every rank.
- `eachindex(u)`: the **global** indices of the cells this block holds, so
  `u[I]` is valid for every `I` in it on every rank.
- [`interior_size`](@ref)`(u)` / [`interior_axes`](@ref)`(u)`: the owned cells,
  ghosts excluded.
- [`interior_view`](@ref)`(u)`: a writable view of the owned cells.
- `parent(u)`: the padded block, ghosts included; [`storage_size`](@ref)`(u)`
  its size.

Scalar `u[I...]` takes global coordinates and never communicates: on an MPI
`HaloArray` it reaches this rank's cells only and warns that it is for
diagnostics. Linear indexing and slices are refused. The full account of the
coordinate systems, the accepted and refused forms and the idiomatic patterns
is in [Index spaces](indexing.md).

```julia
interior_view(u) .= data              # bulk initialisation of this block's cells
fill_from_global_indices!(f, u)       # initial condition from GLOBAL indices, any backend
parent(u)[I...]                       # storage coordinates (ghosts included), for stencils
A = gather_haloarray(u)               # the assembled global array (on the MPI root)
```

## Halo exchange

### Reading and writing all fields at one cell

Use `siteview(u, I)` to access all fields of a collection at one cell
as a lazy, writable vector, without copying values or building a container of
backing arrays. These CPU
operations use **local padded-storage indices**, including ghost cells, and
perform no communication:

```julia
u = MultiHaloArray(LocalHaloArray, Float64, (32,32), 1;
                   fields=(:rho, :mx, :my), boundary_condition=:periodic)
U = zeros(3)
I = first(interior_cells(CellRanges(u)))
q = siteview(u, I)
copyto!(U, q)                # fields -> vector
copyto!(q, U)                # overwrite fields
q .+= 0.5 .* U               # accumulate into initialized fields
snapshot = copy(q)           # independent Vector
```

When a kernel works with static arrays, `sitevector(u, I)` reads the
same fields as an `SVector{N}`, with `N` known at compile time from the type of
`u` (a `MultiHaloArray` of single arrays, or a single halo array), so the field
count is not repeated at every read:

```julia
u = MultiHaloArray(LocalHaloArray, Float64, (32, 32), 1;
                   fields=(:E, :Mx, :My, :D), boundary_condition=:periodic)
I = first(interior_cells(CellRanges(u)))
q = sitevector(u, I)        # SVector{4,Float64}, a copy of the four fields
siteview(u, I) .= 2 .* q    # write back through the view
```

It compiles to one load per field, like `SVector{4}(siteview(u, I))` written by
hand.

Both take the state itself when its fields are single blocks (`LocalHaloArray`,
MPI `HaloArray`). A `ThreadedHaloArray` has one storage per tile: there, and in
any loop meant for every backend, index the storage of one tile,
`sitevector(tile_parent(u, t), I)`, or a block, `sitevector(s, I)` inside
[`foreach_block`](@ref) (see [Cell and face loops](loops.md)).

Site access takes one level of fields. For a nested state, take the
sub-collection first:

```julia
u = MultiHaloArray((; c, w))      # c and w are collections
qc = sitevector(u.c, I)           # not sitevector(u, I), which is refused
siteview(u.w, I) .= 0
```

Single halo arrays are also supported, yielding a one-component vector:

```julia
u = LocalHaloArray(Float64, (32,32), 1; boundary_condition=:periodic)
I = first(interior_cells(CellRanges(u)))
q = siteview(u, I)
q[1] = 2.0                  # writes the cell directly
q .*= 3                     # the cell now contains 6.0
```

A vector- or matrix-valued cell is one component; its contents are not flattened.
Collections must be flat. `size(q) == field_shape(u)`; indexing and
`copyto!` follow the declaration order of the fields. Threaded arrays and
collections require a final tile ID argument. The view is not contiguous memory.

Writes take effect immediately. Take a snapshot if a calculation needs the
original state throughout an update. Site views have no internal snapshot buffer.
Operations requiring Julia to make an automatic alias-protection copy of a site
view throw `ArgumentError`; explicitly copy the source instead:

```julia
q .= copy(view(q, length(q):-1:1))
```

Alias detection is conservative, so separate views sharing field storage may
require a copy even at distinct sites. Direct self-broadcast (`q .*= 2`) and
operations with independent buffers remain supported.

Synchronize halos before reading ghost
values and refresh them before subsequent stencil reads. Do not resize or
replace fields while a view is in use. Parallel writes must access disjoint
storage or be synchronized.

Construction performs no validation: callers must supply a single array or flat fields, a valid
storage index of the correct dimension, and a valid tile (explicit for threaded
storage). Ordinary scalar indexing still checks bounds; `@inbounds` can skip it.

Copying and broadcasting use Julia's standard implementations and validation.
`copyto!` checks destination capacity (a larger destination is allowed), while
broadcasting checks compatible shapes and supports singleton expansion. There
are no additional component-length or shape checks in the site-view code.
Alias detection remains enabled.

Scalar reads convert to the state's element type (promoted for collections), so
`q[k] isa eltype(q)` holds even for mixed field types; read a field directly for its
native type. `copy(q)` and `similar(q)` allocate ordinary arrays of the same element
type. Writes convert to the destination field's type.

The public exchange API is intentionally small:

```julia
halo_exchange!(u)          # blocking MPI exchange
start_halo_exchange!(u)    # begin async exchange
finish_halo_exchange!(u)   # finish async exchange
synchronize_halo!(u)       # make halos valid for stencil use
```

For `HaloArray`, [`synchronize_halo!`](@ref) performs the exchange and then
applies physical boundary conditions where the topology has `MPI.PROC_NULL`
neighbors. For `LocalHaloArray`, it only applies boundary conditions.

Use the split async API ([`start_halo_exchange!`](@ref) + [`finish_halo_exchange!`](@ref))
to overlap communication with independent computation. The pair is the exchange
alone; call [`boundary_condition!`](@ref)`(u)` after the finish to fill the
physical-wall ghosts, as `synchronize_halo!` would.

All mutating drivers (`halo_exchange!`, `synchronize_halo!`,
`boundary_condition!`, `fill!`, `copyto!`, the BLAS-1 updates, …) return their
array on **every** backend, so backend-agnostic chaining like
`u = synchronize_halo!(u)` always works.

For `ThreadedHaloArray`, the default `halo_exchange!`, `boundary_condition!`, and
`synchronize_halo!` use a serial tile loop because this is allocation-free and
fastest for small halo surfaces. Explicit threaded variants
(`halo_exchange!(u; threads=true)`, `boundary_condition!(u; threads=true)`,
`synchronize_halo!(u; threads=true)`) are available; reach for them only after
benchmarking, when the halo surface is large.

## Boundary conditions

Built-in boundary conditions are [`Mirror`](@ref) (via [`Reflecting`](@ref), [`Antireflecting`](@ref)),
[`Repeating`](@ref), [`Extrapolation`](@ref) (a polynomial of the given order
through the interior cells nearest the wall; `Extrapolation(0)` is `Repeating`),
[`Periodic`](@ref), and [`NoBoundaryCondition`](@ref); the symbols `:reflecting`,
`:antireflecting`, `:repeating`, `:extrapolating` (linear), `:periodic`,
`:noboundary` are also accepted.

```julia
HaloArray(Float64, (64, 64), 1, topology; boundary_condition=:periodic)

HaloArray(Float64, (64, 64), 1, topology;
    boundary_condition=((Reflecting(), Repeating()), (:periodic, :periodic)))
```

Custom boundary conditions can be passed as a subtype or instance of
`AbstractBoundaryCondition`.

### Custom conditions as rules

A boundary condition is a rule for one ghost cell: a callable `bc(u, k)` that
returns the ghost value, where `u(j)` reads the interior cell `j` in from the
wall (`u(0)` touches it) and `k` is the ghost cell's distance from the wall.
The built-ins are written this way — `Repeating` is `u(0)`, `Mirror(s)` is
`s * u(k - 1)`, `Periodic` is `far(u)(k - 1)` — and so is a custom one, as a
type with one method or as a bare function in the condition tuple:

```julia
struct Dirichlet{T} <: AbstractBoundaryCondition; value::T; end
(bc::Dirichlet)(u, k) = 2bc.value - u(k - 1)        # reflection about the wall value, every layer

neumann(q, Δ) = (u, k) -> u(0) + k * Δ * q           # fixed outward flux, any halo width
u = LocalHaloArray(Float64, (64, 64), 1;
        boundary_condition = ((Dirichlet(300.0), neumann(0.0, dx)), (:periodic, :periodic)))
```

One method runs everywhere: a loop over the face on the CPU, a kernel on GPU
storage, per tile on a `ThreadedHaloArray`, on the physical faces of an MPI
`HaloArray`. In a kernel the condition travels as a kernel argument: scalar
fields and captures as they are, an array it holds (a lookup table, an inflow
profile) as a device array — `adapt(CuArray, u)` moves the conditions with the
storage (a `FunctionBC` adapts its captures; a custom type with array fields
defines its own `Adapt.adapt_structure`).
`global_index(u)` gives the ghost cell's global index for position-dependent
rules. See [`AbstractBoundaryCondition`](@ref) and [`FaceCells`](@ref).

`FunctionBC(f)` is the same thing with a name: `FunctionBC((u, k) -> 2u₀ - u(k - 1))`.
The standard conditions are short, side-independent one-liners, geometry-agnostic
(pass any grid spacing `Δ` yourself):

```julia
dirichlet(u₀)     = (u, k) -> 2u₀ - u(k - 1)                          # wall value u₀ (reflection about it)
neumann(q, Δ)     = (u, k) -> u(0) + k * Δ * q                        # outward normal flux q
robin(α, β, γ, Δ) = (u, k) -> (γ - (α/2 - β/Δ) * u(0)) / (α/2 + β/Δ)  # α·u + β·∂u/∂n = γ (halo 1)
```

`robin(1, 0, u₀, Δ)` is `dirichlet(u₀)`, `robin(0, 1, q, Δ)` is `neumann(q, Δ)`,
`dirichlet(0)` coincides with the built-in [`Antireflecting`](@ref) and zero-flux
Neumann with [`Repeating`](@ref). A position-dependent condition reads the ghost
cell's global index, so it stays correct under decomposition and in a kernel:

```julia
inflow = (u, k) -> profile(Tuple(global_index(u)))     # value varies along the face
```

Two kinds: rules (built-in or custom, **per cell**) and coupled (**cross-field**,
below).

### Coupled boundary conditions

Some schemes — characteristic reconstruction, for instance — need *all* fields'
interior edges together to fill the ghosts (the ghost state of each field depends
on the others). Mark those `(dim, side)` with [`NoBoundaryCondition`](@ref) so
`synchronize_halo!` skips them, then fill them from the whole state with a coupled
boundary condition: subtype [`AbstractCoupledBoundaryCondition`](@ref) and
implement [`apply_coupled_bc!`](@ref).

```julia
struct MyBC <: AbstractCoupledBoundaryCondition end
function HaloArrays.apply_coupled_bc!(bc::MyBC, state, s::Side{S}, d::Dim{D}, tile) where {S,D}
    for field in eachfield(state)                 # iterate the collection's fields
        edge  = edge_view(field, s, d, tile)      # interior cells at the boundary (read)
        ghost = ghost_view(field, s, d, tile)     # ghost cells (write)
        # ... transform across fields, then write `ghost` ...
    end
end

synchronize_halo!(state)          # periodic/reflecting edges, per field
apply_coupled_bc!(MyBC(), state)  # fills the NoBoundaryCondition physical edges
```

One method covers every backend: the driver passes `tile = nothing` for
`LocalHaloArray`/MPI fields (whole-array views) and the boundary tile id for
`ThreadedHaloArray` fields — you just forward it to the view helpers. The
two-argument `apply_coupled_bc!(bc, state)` visits every face that is both a
physical boundary ([`is_physical_boundary`](@ref)) and configured
`NoBoundaryCondition`.
See `examples/finite_volume/acoustics_characteristic_1d.jl`.

## Local and threaded arrays

`LocalHaloArray` is the simplest option on a single process:

```julia
u = LocalHaloArray(Float64, (64, 64, 64), 2; boundary_condition=:repeating)
interior_view(u) .= 1.0
synchronize_halo!(u)
```

The halo width is one number for all dimensions, or a tuple with one width per
dimension, on every backend. Width 0 gives a dimension without ghost cells,
for an axis no stencil steps across (an internal index, the nodes of an
element, a direction that is only reduced over):

```julia
u = LocalHaloArray(Float64, (64, 64, 8), (2, 1, 0); boundary_condition=:periodic)
halo_width(u)        # (2, 1, 0): always a tuple
halo_width(u, 1)     # 2
```

The halo refresh fills nothing along a dimension of width 0, and tiles and MPI
ranks exchange nothing across it. See [Index spaces](indexing.md#Storage).

For position-dependent initial conditions, use
[`fill_from_global_indices!`](@ref) — the callback receives the **global** index
tuple, so the same `f` produces one consistent field regardless of how the
domain is decomposed across ranks or tiles:

```julia
fill_from_global_indices!(u) do I
    exp(-((I[1] - 32)^2 + (I[2] - 32)^2) / 50)
end
```

`ThreadedHaloArray` splits the domain into local tiles and exchanges halos across
tiles using threads:

```julia
u = ThreadedHaloArray(Float64, (32, 32, 32), 2; dims=(2, 2, 2), boundary_condition=:periodic)
synchronize_halo!(u)
```

!!! tip "Choosing the tile layout `dims`"
    Julia arrays are column-major: dimension 1 is the contiguous, SIMD/prefetch
    direction. Prefer decompositions that keep it intact — `dims[1] = 1`, balance
    the remaining dimensions (e.g. 8 threads in 3-D → `dims = (1, 2, 4)`). The
    default (`nthreads()` tiles along the **last** dimension) already follows
    this rule; splitting dimension 1 chops the contiguous runs and turns the
    inter-tile edge copies into strided gathers.

### When multi-field containers are useful

A `MultiHaloArray` helps when a solver evolves several fields on one grid
(`rho`, `u`, `v`, `p`, …). Use one when all fields share geometry and halo
width and you want a single `synchronize_halo!(state)` for the whole state.
Keep independent arrays when fields need different halo widths, layouts, or
topologies.

### Choosing a layout for several components

Several numbers per cell can be stored in three ways. They differ in what sits
next to what in memory, and in which solvers accept the result as a state.

| The components are | Use | Example |
|---|---|---|
| used together at each cell (a vector, a matrix, the unknowns of one stencil) | one halo array with static cells | `LocalHaloArray(SVector{4,Float32}, (nx, ny), 1; boundary_condition=:periodic)` |
| separate or named fields, or the state of a solver | a [`MultiHaloArray`](@ref) | `MultiHaloArray(LocalHaloArray, Float64, (nx, ny), 1; fields=(:rho, :mx, :my), boundary_condition=:periodic)` |
| independent copies of one field (replicas, ensemble members) | one more dimension of halo width 0 | `LocalHaloArray(Float64, (nx, ny, R), (1, 1, 0); boundary_condition=:periodic)` |

With static cells the components of a cell are contiguous and a stencil reads
one array: prefer them when a kernel reads most components of a cell at once.
`reinterpret(reshape, E, tile_parent(u, t))` gives the same storage with a
leading component axis, for a kernel that wants plain numbers of type `E`.

A `MultiHaloArray` keeps one array per field, each with its own boundary
conditions. A field is reached by name (`state.rho`) or by position
(`state[k]`), and `fields=ntuple(k -> Symbol(:f, k), n)` names any number of
them. Its element type is a number, so it is the layout for a state handed to
OrdinaryDiffEq, to the Krylov solvers or to LinearSolve.

A dimension of halo width 0 has no ghost cells, exchanges nothing and is
skipped by the boundary conditions, so the copies never see each other; the
stencil runs over the other dimensions and the array is still one block per
tile or rank.

Two limits of static cells:

- A halo array with static cells cannot be the state of an OrdinaryDiffEq
  integrator. `solve` refuses it up front with SciML's `NonNumberEltypeError`.
- `gmres!`, `fgmres!`, `minres!`, `bicgstab!` and the `FunctionOperator` of a
  LinearSolve problem need a scalar element type. `cg!`, `dot`, `norm`, broadcast, the halo exchange,
  boundary rules, reductions (also along `dims`), HDF5 output and gather work
  with static cells.

## Reductions

Broadcast and reductions operate on the **interior** cells (halos excluded), and
the whole-array reductions are **global** — an MPI `HaloArray` combines every
rank's contribution internally, so the same code returns the same scalar on
every backend:

```julia
sum(u)             # global sum over all interior cells
maximum(u)         # global maximum
mapreduce(abs2, +, u)
using LinearAlgebra
dot(u, v)          # global inner product
norm(u)            # global 2-norm
```

`sum`/`prod`/`maximum`/`minimum` and `mapreduce` all work; `dot`/`norm` and the
in-place BLAS‑1 updates make a halo array a drop-in Krylov/`OrdinaryDiffEq`
vector. `mapfoldl`/`mapfoldr` also work, but their strict ordering makes them
incompatible with the `dims=` keyword below (use the commutative `mapreduce`
forms there).

### Reducing along dimensions

Passing `dims=` collapses only some axes and keeps a distributed array. Every
backend returns a reduced array of **the same backend** with the reduced
dimensions **dropped** (kept dimensions keep their halo width and boundary
conditions):

```julia
# the same call, returning a reduced array of u's own backend:
#   LocalHaloArray    → LocalHaloArray
#   ThreadedHaloArray → ThreadedHaloArray (tiled by the kept dimensions)
#   HaloArray (MPI)   → MaybeHaloArray    (see below)
r = sum(u; dims=2)
r = mapreduce(abs2, +, u; dims=2)   # explicit form, same result
```

For an MPI `HaloArray` the collapsed result lives only on the **coordinate‑0
slice** of the reduced dimensions and is returned as a [`MaybeHaloArray`](@ref):
`is_active(r)` is `true` on the ranks that hold it (and always `true` for serial
backends), [`gather_haloarray`](@ref)`(r)` assembles it there (a copy on
`LocalHaloArray`, the tiles stitched on `ThreadedHaloArray`, the root of the
active ranks on MPI, `nothing` elsewhere), and [`free!`](@ref)`(r)` releases
the sub-communicator it owns (optional — otherwise reclaimed at `MPI.Finalize`;
call it to keep communicator use bounded when reducing in a loop). These three
behave uniformly on every return kind, so reduction-consuming code needs no
backend branches:

```julia
r = sum(u; dims=2)
P = gather_haloarray(r)      # the assembled profile, or nothing on a rank that does not hold it
P === nothing || save(P)
free!(r)
```

One-shot reductions promote the element type like Base (so `sum` of a `Bool`
array counts in `Int`).

### Reusing a plan in a loop

Each `sum(u; dims=…)` builds and releases MPI sub-communicators. For a reduction
that runs every step, build a [`DimReductionPlan`](@ref) **once** and
[`reduce!`](@ref) into it — one `MPI.Reduce` per call, no communicator churn, and
the same call compiles on every backend:

```julia
plan = DimReductionPlan(u, 2)          # once, outside the loop
for step in 1:nsteps
    step!(u)
    profile = reduce!(plan, identity, +, u)   # overwrites the plan's output
    is_active(profile) && save(profile)
end
free!(plan)
```

A plan fixes its output element type at construction (pass `output_eltype` to
override); a promoting reduction against it errors with a pointer to the
one-shot forms. On `LocalHaloArray`/`ThreadedHaloArray` the plan build and the
whole reduction are type-stable and allocation-free (even for a runtime
`dims::Int`).

### Reducing collections

On a [`MultiHaloArray`](@ref), `dims=` uses
**collection coordinates**: the field axis comes first, then the shared
spatial axes — the same order as `size(c)`. The field axis reduces
**locally** (an elementwise fold across the fields — no communication) and
returns one bare `HaloArray` (the field names are dropped); spatial axes
reduce per field and rebuild the collection under the same names. The field
axis of a collection whose fields are collections of equal shape cannot be
reduced: reduce the inner collections. The `MaybeHaloArray` wrapper, when a spatial axis was reduced on MPI, is
always outermost.

```julia
state = MultiHaloArray((; rho, mom))    # 2-D fields → size (2, nx, ny)
sum(state; dims=1)                       # sum over fields → one HaloArray (nx, ny)
sum(state; dims=3)                       # reduce spatial-y → collection (nx,)
sum(state; dims=(1, 3))                  # both → one HaloArray (nx,)
```

`mapreduce(f, op, c; dims=dims)` and `DimReductionPlan(c, dims)` accept
collections the same way.

### Gather and output

[`gather_haloarray`](@ref)`(u)` assembles the global interior into an `Array` on
any backend (a copy on `LocalHaloArray`, stitched tiles on `ThreadedHaloArray`,
the root rank on MPI; a collection gives a `NamedTuple` with one array per
field). HDF5 output (weak dependency, `using HDF5`) is one function,
[`append_haloarray!`](@ref)`(file, name, u)`: it appends the interior as the next
step of a time-series dataset (time on the leading axis) into a file you opened
with HDF5.jl — collectively for a distributed array, each rank writing its own
block — and returns the dataset so you can attach attributes. A snapshot is a
single append. `append_haloarray!(filename, name, u)` opens the file for you on
the array's own communicator, which suits a `dims=` reduction result
(`MaybeHaloArray`). For a gathered global array use plain HDF5.jl:
`A = gather_haloarray(u); is_root(u) && h5write("snap.h5", "rho", A)`.
See [Arrays, layout & reductions](@ref) for the full API.

## Backend traits

Use [`halo_backend`](@ref)`(u)` when an algorithm needs separate implementations
for MPI, local, and threaded storage while still accepting collection wrappers.
It returns `MPIHaloBackend()`, `LocalHaloBackend()`, or `ThreadedHaloBackend()`.

```julia
update!(du, u, p) = update!(halo_backend(u), du, u, p)
update!(::Union{MPIHaloBackend,LocalHaloBackend}, du, u, p) = serial_update!(du, u, p)
update!(::ThreadedHaloBackend, du, u, p) = threaded_update!(du, u, p)
```

## Thread backends

`halo_backend` describes *where* data lives; a [`ThreadBackend`](@ref) describes
*how* a `ThreadedHaloArray`'s per-tile work is dispatched. Choose it at
construction with the `thread_backend` keyword (default `ThreadsBackend()`):

```julia
u = ThreadedHaloArray(Float64, (32, 32), 1; dims=(2, 2),
                      boundary_condition=:periodic, thread_backend=SerialBackend())
thread_backend(u)   # SerialBackend()
```

| Backend | Notes |
|---|---|
| [`ThreadsBackend`](@ref)     | Default. Base tasks (`Threads.@spawn`), no extra package; composes and nests. |
| [`PolyesterBackend`](@ref)   | Lowest overhead (`@batch`, persistent workers). Requires `using Polyester`. Does not nest. |
| [`SerialBackend`](@ref)      | Per-tile work on the calling thread — debugging races / deterministic runs. |

The backend is part of the array's concrete type (compile-time dispatch) and
propagates through `similar`, broadcast, and reductions. Add your own by defining
[`tile_foreach`](@ref)`(backend, f, itr)` and
[`tile_mapreduce`](@ref)`(backend, f, op, itr)` for a new `<:ThreadBackend`
(another threading package, a scheduler of your own):

```julia
struct MyBackend <: ThreadBackend end
HaloArrays.tile_foreach(::MyBackend, f, itr) = (foreach(f, itr); nothing)       # your parallel loop
HaloArrays.tile_mapreduce(::MyBackend, f, op, itr) = mapreduce(f, op, itr)      # your parallel reduction
```

### Choosing a backend

Both parallel backends do the same per-tile work; they differ in the fixed
cost paid per threaded call, which matters when each call does little work
(`fill!`, broadcasts, boundary fills, the halo sync, Krylov dot products):

- `ThreadsBackend` splits the tiles into one chunk per thread, spawns all but
  the first as Base tasks and works on the first itself: about 1 µs per call
  and ~6 allocations per spawned task. It nests inside other threaded code.
- `PolyesterBackend` hands the work to persistent worker threads through
  preallocated per-thread buffers: a few hundred nanoseconds per call and
  (near) zero allocations, but a `@batch` region must not run inside another
  threaded region.

For coarse-grained work — a full stencil sweep, an RHS evaluation — the spawn
cost is amortised and the backends converge. `synchronize_halo!(u; threads=true)`
copies only thin edge slabs, so whether it beats the serial default
(`threads=false`) depends on the backend overhead: measure on your problem size.

`benchmark/thread_backends.jl` measures the backends on exactly these operations.
As a rule, no threaded backend helps a purely memory-bandwidth-bound kernel scale
past the machine's memory bandwidth — the backend choice only changes the *fixed*
per-call overhead, not the bandwidth ceiling.

## Face loops

The loop helpers, the checkerboard colours and the kernel windows have their
own page, [Cell and face loops](loops.md); this and the next two sections are
the summary.

[`FaceRanges`](@ref)`(u)` gives the index ranges for finite-volume face updates,
in parent-storage indices (for kernels working on `parent(u)`/`parent(du)`). The
flux-divergence update for one direction is a loop over
[`interior_faces`](@ref)`(ranges, dim)`, every face touching the interior along
`dim`: pair each lower cell `IL` with `IL + unit_vector(ranges, dim)`, read the
state on both sides with [`sitevector`](@ref) and scatter the flux onto both
cells with [`siteview`](@ref) (the two boundary faces also write a ghost cell,
which is in-bounds and harmless):

```julia
fr = FaceRanges(u)
tile_foreach(u) do t
    s, d = tile_parent(u, t), tile_parent(du, t)       # the tile, looked up once
    e, scale = unit_vector(fr, dim), inv(dx)
    @inbounds for IL in interior_faces(fr, dim)
        IR = IL + e
        F  = scale * flux(sitevector(s, IL), sitevector(s, IR))
        siteview(d, IL) .-= F
        siteview(d, IR) .+= F
    end
end
```

`u` is a single array or a `MultiHaloArray`; `flux` takes and returns an
`SVector` with one entry per field. For a
race-free *parallel* scatter, loop one checkerboard color at a time with
`interior_faces(ranges, dim, color)`.

For collections the ranges are spatial only — select a field first.

## Cell loops

[`CellRanges`](@ref)`(u)` gives the interior-cell range. For ordinary out-of-place
stencils use [`interior_cells`](@ref); for nearest-neighbor in-place red-black
updates use [`interior_cells`](@ref)`(ranges, color)` (strided
`CartesianIndices`, so the inner loop has no parity branch). A cell's color is
its **global** parity `mod(sum(global_index), 2)`, so the checkerboard stays
continuous across tile/rank seams; on a [`ThreadedHaloArray`](@ref) build the
ranges per tile — `CellRanges(u, tile_id)` — inside the tile loop.

## Kernel regions

The range APIs are also available as compact launch metadata for GPU /
KernelAbstractions kernels: [`FaceWindow`](@ref) /
[`FaceCheckerboard`](@ref) for faces, and [`CellWindow`](@ref) /
[`CellCheckerboard`](@ref) for cells (with [`cell_index`](@ref) and
[`is_cell_index_inbounds`](@ref) to map a launch index to a storage cell). See
`examples/tutorials/gpu.jl`.

For stencil kernels, [`linear_cell_window`](@ref) gives the same cell regions
as a [`LinearCellWindow`](@ref) addressed by storage **linear** index:
[`cell_linear_index`](@ref) converts the launch index once per cell and
[`cell_strides`](@ref) are the neighbour offsets (`x[i + sμ]`, `x[i - sμ]`), so
the kernel does not redo the Cartesian→linear conversion for every neighbour
read — 1.4–2× faster on Metal for nearest-neighbour stencils in 4D. The index
type is `Int32` by default (`index_type=Int` for storages above 2³¹ elements).

With a GPU array package loaded (the extension triggers on KernelAbstractions
and GPUArraysCore, which CUDA, Metal, AMDGPU and oneAPI all load) the ghost
refresh itself runs as kernels on GPU storage: `synchronize_halo!` fills every
rule face of a block — any mix of built-in and custom conditions — in one
launch, the MPI exchange buffers use one kernel per face, and the MPI exchange
synchronizes the device before posting its sends. Nothing changes for CPU
storage.

Where an array's memory lives is the `storage=` keyword of every constructor:
`LocalHaloArray(Float32, (64, 64), 1; boundary_condition=:periodic, storage=CUDA.zeros)`
allocates the padded block on the device (`storage(T, sizes...)` is the
allocator; `zeros` by default), and the same keyword on a `ThreadedHaloArray`,
an MPI `HaloArray` (its exchange buffers follow) or a `MultiHaloArray`
places every tile or field there. Wrapping an existing
device array, `LocalHaloArray(CuArray(data), halo, bc)`, is the other way in.
