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
MPI `HaloArray`), which is convenient for setup and inspection. In a loop,
take them on the block that [`foreach_block`](@ref) passes, `sitevector(s, I)`
and `siteview(d, I)`: that form runs on every backend, including a
`ThreadedHaloArray`, which has one storage per tile and refuses the form on
the state (see [Cell and face loops](loops.md)).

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
Collections must be flat. `length(q)` is the number of fields; indexing and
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

### Field axes: several numbers per cell

A dimension that indexes the components of a cell, not positions on the grid,
is declared as a field axis. The size, the halo width and the boundary
conditions then describe the grid alone:

```julia
u = LocalHaloArray(Float64, (64, 64), 1; leading_axes=(16,), boundary_condition=:periodic)
size(u)          # (16, 64, 64): one array of numbers
field_axes(u)    # ((16,), ()): leading and trailing lengths, part of the type
halo_width(u)    # (1, 1)
```

`leading_axes` puts the components of a cell next to each other in memory, for
kernels that use them together; `trailing_axes` keeps each component one
contiguous block over the grid. Both take a number or a tuple of lengths and
may be given together. A field axis has no ghost cells and no boundary
condition. The elements are numbers, so such an array is a state for
OrdinaryDiffEq and for every Krylov solver, and broadcast, `norm` and `dot` act
on all of its entries.

The loops run over the cells of the grid. Ranges, colours, faces and unit
vectors have the dimensions of the grid, and a component is addressed by its
index next to the cell:

```julia
foreach_block(du, u) do d, s
    e1, e2 = unit_vector(s, 1), unit_vector(s, 2)        # steps on the grid
    @inbounds for I in interior_cells(s), m in 1:16      # I is a cell; s[m, I] one component of it
        d[m, I] = s[m, I + e1] + s[m, I - e1] + s[m, I + e2] + s[m, I - e2] - 4s[m, I]
    end
end
```

All components of a cell are read as one static vector and written back with
the same two functions as on a `MultiHaloArray`, so a kernel written for one
runs on the other:

```julia
foreach_block(du, u) do d, s
    e = unit_vector(s, 1)
    @inbounds for I in interior_cells(s)
        ur, ul = sitevector(s, I + e), sitevector(s, I - e)        # SVector{16,Float64}
        siteview(d, I) .= (flux(ur) - flux(ul)) / 2
    end
end
```

The length comes from the array type, so the read is as fast as on an array of
static cells. With several field axes the site has their shape, leading then
trailing: `leading_axes=(3, 3)`, or one leading and one trailing axis of length
3, give an `SMatrix{3,3}` from `sitevector(s, I)` and a 3×3 `siteview(d, I)`.

With a trailing axis the component comes last, `s[I, m]`, and the faster loop
has the components outside. `interior_cells(s, color)` colours by the position
on the grid alone, `face_pairs(s, dim)` counts grid directions, and arrays that
share the grid loop together whether they have field axes or not (a state and
a scalar coefficient). `fill_from_global_indices!(f, u)` still visits every
entry: `f` receives the index of the entry, component included.

`ThreadedHaloArray` and the MPI `HaloArray` take the same two keywords: the
per-block size, the halo width, `dims` or the topology list the grid dimensions,
and every tile or rank holds all the components of its cells.

What works on the grid works here. [`cell_geometry`](@ref)`(u, axes)` takes one
axis per grid dimension and its fields are plain arrays on the grid of `u`, so
`foreach_block(du, u, g)` hands the kernel the geometry of the block as usual.
[`linear_cell_window`](@ref)`(s)` addresses a cell by the linear index of its
first entry, with the strides of the grid: `sitevector(s, i + sμ)` reads the
neighbour cell, `siteview(d, i) .= v` writes one. Build the window from the
array or the block, which know the field axes. One thing is refused: such an
array as a field of a `MultiHaloArray`.

For position-dependent initial conditions, use
[`fill_from_global_indices!`](@ref) — the callback receives the **global** index
tuple, so the same `f` produces one consistent field regardless of how the
domain is decomposed across ranks or tiles:

```julia
fill_from_global_indices!(u) do I
    exp(-((I[1] - 32)^2 + (I[2] - 32)^2) / 50)
end
```

A `LocalHaloArray` runs its loops on several threads when it is built with
`chunks=` and a thread backend:

```julia
u = LocalHaloArray(Float64, (512, 512), 1; boundary_condition=:periodic,
                   chunks=Threads.nthreads(), thread_backend=ThreadsBackend())
```

The array is still one block of storage with one layer of ghosts, and
`synchronize_halo!` is that of a serial array. Only the loops change:
[`foreach_block`](@ref), [`mapreduce_block`](@ref), the reductions, the
broadcast and the BLAS-1 operations cut the cells into `chunks` contiguous
pieces along the last grid dimension and run them on the `thread_backend=` of
the array. The defaults are one chunk and `SerialBackend()`: a serial array,
as before. Chunks alone do not start threads: on the default backend they run
one after the other. The MPI `HaloArray` takes the same two
keywords, for threads inside every rank.

!!! warning "Chunks share their storage"
    Two chunks are two ranges of cells of the same array, and nothing stops a
    kernel from writing outside its own range. A kernel that writes only the
    cell it visits and reads only other arrays (the Laplacian `d[I] = …` of
    the next sections) is safe as it stands. A **face scatter** writes the two
    cells of a face, and at a chunk boundary the second one belongs to the
    neighbouring chunk: run it colour by colour,
    `face_pairs(s, dim, color)`. An **in-place stencil** reads cells that
    another chunk is writing: run it colour by colour,
    `interior_cells(s, color)`. An uncoloured loop of either kind gives
    results that change from run to run, without an error. See
    [Cell and face loops](loops.md).

`ThreadedHaloArray` is the other way to use threads: it splits the domain into
tiles, each with its own storage and ghosts, and exchanges halos across tiles:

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

Several numbers per cell can be stored in five ways. They differ in what sits
next to what in memory, and in which solvers accept the result as a state.

| The components are | Use | Example |
|---|---|---|
| read together at each cell (the unknowns of a flux, the nodes of an element, a matrix) | a **leading** field axis | `LocalHaloArray(Float64, (nx, ny), 1; leading_axes=4)` |
| many, updated mostly by whole-array operations, or looped one at a time on a GPU | a **trailing** field axis | `LocalHaloArray(Float64, (nx, ny), 1; trailing_axes=4)` |
| different things: own names, own boundary conditions, own element types | a [`MultiHaloArray`](@ref) | `MultiHaloArray(LocalHaloArray, Float64, (nx, ny), 1; fields=(:rho, :mx, :my))` |
| one object with its own algebra (a link matrix, a spinor) | static cells | `LocalHaloArray(SVector{4,Float32}, (nx, ny), 1)` |
| independent copies of one field (replicas, ensemble members) | one more grid dimension of halo width 0 | `LocalHaloArray(Float64, (nx, ny, R), (1, 1, 0))` |

Start from a leading field axis. The components of a cell are contiguous, a
kernel reads them as one static vector with `sitevector(s, I)`, and the
elements are numbers, so the array is also a state for OrdinaryDiffEq, the
Krylov solvers and LinearSolve. The same kernel runs on the other layouts:
`sitevector` and `siteview` are the two functions on all of them.

What each layout costs, measured on one core. The kernel is a flux difference
that reads all components of two neighbours; the bulk operation is
`u .= u .+ dt .* du`.

| ns per component | leading axis | trailing axis | static cells | `MultiHaloArray` |
|---|---|---|---|---|
| kernel, 4 components | 1.2 | 1.3 | 1.1 | 1.9 |
| kernel, 16 components | 2.3 | 2.7 | 2.2 | 8.1 |
| broadcast, 3 components | 0.33 | 0.19 | | 0.19 |
| broadcast, 16 components | 0.15 | 0.21 | | 0.19 |

Two things to read from it:

- In a kernel the leading axis equals static cells, the trailing axis is 10 to
  20% behind, and a `MultiHaloArray` falls behind as the components grow: each
  field is its own array, so one cell is read from as many places.
- A whole-array broadcast or `axpy!` is 2 to 3 times slower per
  entry on a **short** leading axis (a few components): the innermost loop
  runs over those few components. From about 16 components it is as fast as a
  plain array. `sum`, `norm` and `dot` are not affected. If the bulk
  operations dominate a short-axis problem, use a trailing axis.

A `MultiHaloArray` keeps one array per field, each with its own boundary
conditions. A field is reached by name (`state.rho`) or by position
(`state[k]`), and `fields=ntuple(k -> Symbol(:f, k), n)` names `n` of them. It
holds at most 32 arrays, counting those of fields that are collections; more
components go on a field axis. A field of a collection cannot itself have
field axes.

Static cells keep the type of the object: `U[I] * U[I + e]` multiplies two
matrices. Two limits come with them:

- A halo array with static cells cannot be the state of an OrdinaryDiffEq
  integrator. `solve` refuses it up front with SciML's `NonNumberEltypeError`.
- `gmres!`, `fgmres!`, `minres!`, `bicgstab!` and the `FunctionOperator` of a
  LinearSolve problem need a scalar element type. `cg!`, `dot`, `norm`, broadcast, the halo exchange,
  boundary rules, reductions, HDF5 output and gather work
  with static cells.

A field axis has neither limit. `reinterpret(reshape, E, tile_parent(u, t))`
shows the storage of static cells with a leading component axis, for a kernel
that wants plain numbers of type `E`.

A grid dimension of halo width 0 has no ghost cells, exchanges nothing and is
skipped by the boundary conditions, so the copies never see each other. It is
still a dimension of the grid: the cell loops run over it, where a field axis
is hidden from them.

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
vector. `mapfoldl`/`mapfoldr` also work; across tiles and ranks their order is
unspecified, so use them with an order-sensitive operation on a single block only.

### Profiles along a dimension

Reductions take no `dims=` keyword: `sum(u; dims=2)` throws an `ArgumentError`.
For a profile, gather and reduce the `Array`
(`A = gather_haloarray(u); is_root(u) && sum(A; dims=2)`), which is collective
on MPI and holds the whole domain on the root. When the domain is too large
for that, accumulate the profile into a small array per block inside
[`mapreduce_block`](@ref), indexed by [`global_index`](@ref), and combine the
blocks with `+`: the reduction is global, so every rank gets the profile of
the whole domain.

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
the array's own communicator. For a gathered global array use plain HDF5.jl:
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
*how* the per-tile work of a `ThreadedHaloArray`, or the chunks of an array
built with `chunks=`, are dispatched. Choose it at construction with the
`thread_backend` keyword (default `ThreadsBackend()` on a `ThreadedHaloArray`,
`SerialBackend()` on the other two):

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

## Cell and face loops

Sweeps are written as a kernel on one block and run with
[`foreach_block`](@ref); the page [Cell and face loops](loops.md) is the full
description, this is the summary. The kernel receives one [`HaloBlock`](@ref)
per array, the padded storage of the block with its loop regions, and is the
same on a `LocalHaloArray`, on every tile of a `ThreadedHaloArray` and on every
MPI rank.

A stencil loops over [`interior_cells`](@ref)`(s)`:

```julia
foreach_block(du, u) do d, s
    e1, e2 = unit_vector(s, 1), unit_vector(s, 2)
    @inbounds for I in interior_cells(s)
        d[I] = (s[I + e1] + s[I - e1] + s[I + e2] + s[I - e2] - 4s[I]) * inv_h2
    end
end
```

A finite-volume update loops over the faces along one direction.
[`face_pairs`](@ref)`(s, dim)` yields the cell below and the cell above every
face touching the interior; read the state on both sides with
[`sitevector`](@ref) and scatter the flux onto both cells with
[`siteview`](@ref) (the two boundary faces also write a ghost cell, which is
in bounds and harmless):

```julia
foreach_block(du, u) do d, s
    @inbounds for (IL, IR) in face_pairs(s, dim)
        F = scale * flux(sitevector(s, IL), sitevector(s, IR))
        siteview(d, IL) .-= F
        siteview(d, IR) .+= F
    end
end
```

`u` is a single array or a `MultiHaloArray`; `flux` takes and returns an
`SVector` with one entry per field.

For in-place nearest-neighbour updates (red-black Gauss–Seidel, Metropolis),
`interior_cells(s, color)` gives one checkerboard colour as strided ranges, so
the inner loop has no parity branch. A cell's colour is its **global** parity
`mod(sum(global_index), 2)`, so the checkerboard is continuous across tile and
rank seams; call `synchronize_halo!` between the colours. For a race-free
parallel scatter, `face_pairs(s, dim, color)` gives one face colour at a time.

[`mapreduce_block`](@ref) is the reducing counterpart, global like `sum`, and
a [`CellGeometry`](@ref) passed to either call arrives as the geometry of the
block (`cell_volume(gb, I)`).

## Kernel regions

The loop regions of a block are also available as compact launch metadata for
GPU / KernelAbstractions kernels (`interior_cell_window(s[, color])`,
`interior_face_window(s, d[, color])`): [`FaceWindow`](@ref) /
[`FaceCheckerboard`](@ref) for faces, and [`CellWindow`](@ref) /
[`CellCheckerboard`](@ref) for cells (with [`cell_index`](@ref) and
[`is_cell_index_inbounds`](@ref) to map a launch index to a storage cell). See
`examples/tutorials/gpu.jl`.

For stencil kernels, [`linear_cell_window`](@ref)`(s)` gives the same cell regions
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
