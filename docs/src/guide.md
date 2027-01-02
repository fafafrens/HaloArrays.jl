# Guide

## Main types

- [`HaloArray`](@ref): MPI-backed array with local interior cells and halo cells.
- [`LocalHaloArray`](@ref): no-MPI halo array for local problems and boundary-condition-only workflows; with `chunks=` its loops run on threads.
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
and `siteview(d, I)` (see [Cell and face loops](loops.md)).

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
`copyto!` follow the declaration order of the fields. The view is not contiguous memory.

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

Construction performs no validation: callers must supply a single array or flat fields and a valid
storage index of the correct dimension. Ordinary scalar indexing still checks bounds; `@inbounds` can skip it.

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
storage, on the physical faces of an MPI
`HaloArray`. In a kernel the condition travels as a kernel argument: scalar
fields and captures as they are, an array it holds (a lookup table, an inflow
profile) as a device array — `adapt(CuArray, u)` moves the conditions with the
storage (a `FunctionBC` adapts its captures; a custom type with array fields
defines its own `Adapt.adapt_structure`).
`global_index(u)` gives the ghost cell's global index for position-dependent
rules. See [`AbstractBoundaryCondition`](@ref) and [`FaceCells`](@ref).

On an array with field axes the components of a cell may need different
conditions: [`PerComponent`](@ref) takes one per component, in the order of
`sitevector(s, I)`.

```julia
# density, normal velocity, tangential velocity, energy at a solid wall in x
wall = PerComponent(Repeating(), Antireflecting(), Reflecting(), Repeating())
u = LocalHaloArray(Float64, (64, 64), 1; leading_axes=(4,),
                   boundary_condition=((wall, wall), (:periodic, :periodic)))
```

A rule of your own reads the component with `HaloArrays.component(u)`, or its
position along each field axis with `HaloArrays.component_index(u)`. Modes
``m = 0, \dots, M`` of two fields around the axis ``r = 0``, where mode ``m`` of a
field of parity ``p`` is mirrored with the sign ``(-1)^{m + p}``:

```julia
axis(parity) = (u, k) -> begin
    a, c = HaloArrays.component_index(u)         # field, mode m = c - 1
    (iseven(c - 1 + parity[a]) ? 1 : -1) * u(k - 1)
end
low = axis((0, 1))                               # field 1 is even on the axis, field 2 odd
u = LocalHaloArray(ComplexF64, (nr, nz), 2; leading_axes=(2, M + 1),
                   boundary_condition=((low, Extrapolation(1)), (:periodic, :periodic)))
```

The rule captures its table (`parity` is an argument of the function that
builds it): a rule reading a global variable is slow on the host and does not
compile in a GPU kernel.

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
function HaloArrays.apply_coupled_bc!(bc::MyBC, state, s::Side{S}, d::Dim{D}) where {S,D}
    for field in eachfield(state)                 # iterate the collection's fields
        edge  = edge_view(field, s, d)      # interior cells at the boundary (read)
        ghost = ghost_view(field, s, d)     # ghost cells (write)
        # ... transform across fields, then write `ghost` ...
    end
end

synchronize_halo!(state)          # periodic/reflecting edges, per field
apply_coupled_bc!(MyBC(), state)  # fills the NoBoundaryCondition physical edges
```

One method covers every backend. The
two-argument `apply_coupled_bc!(bc, state)` visits every face that is both a
physical boundary ([`is_physical_boundary`](@ref)) and configured
`NoBoundaryCondition`.
See `examples/finite_volume/acoustics_characteristic_1d.jl`.

The state may also be one array with field axes, when the ghosts of a component
depend on the other components: `apply_coupled_bc!(MyBC(), u)` visits the same
faces, and `edge_view(u, s, d)` / `ghost_view(u, s, d)` hold every component of
the cells at the face (`d` is a direction of the grid).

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

The halo refresh fills nothing along a dimension of width 0, and MPI
ranks exchange nothing across it. See [Index spaces](indexing.md#Storage).

### Field axes: several numbers per cell

A dimension that indexes the components of a cell, not positions on the grid,
is declared as a field axis. The size, the halo width and the boundary
conditions then describe the grid alone:

```julia
u = LocalHaloArray(Float64, (64, 64), 1; leading_axes=(16,), boundary_condition=:periodic)
size(u)          # (16, 64, 64): one array of numbers
field_axes(u)    # ((16,), ()): leading and trailing lengths, part of the type
grid_size(u)     # (64, 64): the cells of the domain
component_size(u)  # (16,): the shape of one cell, the size of `sitevector(s, I)`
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

The MPI `HaloArray` takes the same two keywords: the
per-rank size, the halo width and the topology list the grid dimensions,
and every rank holds all the components of its cells.

What works on the grid works here. [`cell_geometry`](@ref)`(u, axes)` takes one
axis per grid dimension and its fields are plain arrays on the grid of `u`, so
`foreach_block(du, u, g)` hands the kernel the geometry of the block as usual.
[`interior_cell_window`](@ref)`(s)` addresses a cell by the linear index of its
first entry, with the strides of the grid: `sitevector(s, i + sμ)` reads the
neighbour cell, `siteview(d, i) .= v` writes one. Build the window from the
array or the block, which know the field axes. One thing is refused: such an
array as a field of a `MultiHaloArray`.

For position-dependent initial conditions, use
[`fill_from_global_indices!`](@ref) — the callback receives the **global** index
tuple, so the same `f` produces one consistent field regardless of how the
domain is decomposed across ranks:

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
holds at most 31 arrays, counting those of fields that are collections; more
components go on a field axis.

The two combine: a field of a collection may have field axes of its own. That
is the layout for several objects on one grid, each with its own components,
for example conserved variables `c` and auxiliary ones `w`:

```julia
c = LocalHaloArray(Float64, (64, 64), 1; leading_axes=4, boundary_condition=:periodic)
w = LocalHaloArray(Float64, (64, 64), 1; leading_axes=6, boundary_condition=:periodic)
u = MultiHaloArray((; c, w))          # size(u) == (10, 64, 64)

foreach_block(du, u) do d, s
    for I in interior_cells(s)
        siteview(d.c, I) .= source(sitevector(s.c, I), sitevector(s.w, I))
    end
end
```

The collection keeps the names, the boundary conditions per field and the bulk
operations (`u .+ dt .* du`, `norm(u)`, a solver state); the cells are read and
written per field, `sitevector(s.c, I)`. All fields at one cell have no single
shape, so `sitevector(s, I)` on such a block is refused.

Static cells keep the type of the object: `U[I] * U[I + e]` multiplies two
matrices. Two limits come with them:

- A halo array with static cells cannot be the state of an OrdinaryDiffEq
  integrator. `solve` refuses it up front with SciML's `NonNumberEltypeError`.
- `gmres!`, `fgmres!`, `minres!`, `bicgstab!` and the `FunctionOperator` of a
  LinearSolve problem need a scalar element type. `cg!`, `dot`, `norm`, broadcast, the halo exchange,
  boundary rules, reductions, HDF5 output and gather work
  with static cells.

A field axis has neither limit. `reinterpret(reshape, E, parent(u))`
shows the storage of static cells with a leading component axis, for a kernel
that wants plain numbers of type `E`.

A grid dimension of halo width 0 has no ghost cells, exchanges nothing and is
skipped by the boundary conditions, so the copies never see each other. It is
still a dimension of the grid: the cell loops run over it, where a field axis
is hidden from them.

### Independent copies: a replica axis

Many copies of one lattice (replicas at different couplings, ensemble
members, a parameter scan) are one array with one more grid dimension of halo
width 0. One sweep, and on a GPU one launch, updates all of them, which is
what makes a small lattice worth a device: a 64² lattice swept alone costs
the launch, and 256 copies cost little more.

```julia
R   = 8
phi = LocalHaloArray(Float32, (nx, ny, R), (1, 1, 0); boundary_condition=:periodic, storage=CUDA.zeros)
beta = CuArray(Float32[0.2 + 0.005r for r in 1:R])           # one coupling per copy

@kernel function relax!(x, w, beta)
    J = @index(Global, NTuple)
    if is_cell_inbounds(w, J)
        i, s = cell_linear_index(w, J), cell_strides(w)
        r = global_cell_index(w, J)[3]                       # the copy this cell belongs to
        @inbounds x[i] = beta[r] * (x[i + s[1]] + x[i - s[1]] + x[i + s[2]] + x[i - s[2]])
    end                                                      # no s[3]: the copies do not talk
end

for color in 0:1
    w = interior_cell_window(phi, color)
    relax!(backend)(parent(phi), w, beta; ndrange=size(w))
    synchronize_halo!(phi)                                   # exchanges x and y only
end
per_copy = mapreduce_slices((s, I) -> s[I], +, phi; dims=3)  # one value per copy
```

The kernel is the one of a single lattice with the stencil left out along the
last dimension. The checkerboard colour counts the copy index too, so copies
of odd index are swept in the other colour order; neighbours in `x` and `y`
still have opposite colours, so the sweep is as valid as on one lattice.
Each copy gives the same field as a lattice of its own swept in that order.
[`global_cell_index`](@ref) and [`global_cell_linear_index`](@ref) give the copy
and the site number for per-copy parameters and random numbers, and
[`mapreduce_slices`](@ref) with `dims` the replica dimension gives one
observable per copy. Under MPI give the replica dimension one process
(`CartesianTopology(comm, (0, 0, 1))`) so that every rank holds all copies of
its part of the lattice.

Measured on Metal, a red-black sweep of a 64² lattice, in ns per site: 22.8
for one copy, 3.1 for 8, 0.48 for 64 and 0.34 for 256.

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
vector. `mapfoldl`/`mapfoldr` also work; across ranks their order is
unspecified, so use them with an order-sensitive operation on a single block only.

### Profiles along a dimension

Reductions take no `dims=` keyword: `sum(u; dims=2)` throws an `ArgumentError`.
A profile is a reduction over slices, [`mapreduce_slices`](@ref): it keeps the
directions `dims` and returns a plain `Array` of the global size along them,
the same on every rank, so the field is never gathered.

```julia
profile = mapreduce_slices((s, I) -> s[I], +, u; dims=1)          # one value per x
moments = mapreduce_slices(+, state; dims=1) do s, I              # several observables in one pass
    q = sitevector(s, I)
    SVector(q[1], q[1]^2, q[1] * s.v[I + unit_vector(s, 2)])      # fields, powers, a neighbour
end
plane = mapreduce_slices((s, I) -> s[I], +, u; dims=(1, 2))       # summed over z; fft(plane, 2) for the modes
```

The function is the body of a block kernel, so it also reads the position
(`global_index(s, I)`, for a weight such as a Fourier mode) and runs unchanged
on device storage, where only the result is copied to the host. In a loop of
measurements, make the result once and call `mapreduce_slices!(out, f, op, u; dims)`.
Any operator other than `+` needs `init`.

When the slices are only a step, not the answer, use the building block
[`mapreduce_local_slices!`](@ref): it reduces the cells of **this rank** into
an array of numbers the caller made, with the numbers of a value along the
first dimensions, and the array lives where the storage lives. On a GPU
nothing comes to the host and no rank waits for another:

```julia
f(s, I) = (v = sitevector(s, I); push(v, sum(abs2, v)))      # 5 numbers per cell
nx, ny, nz = interior_size(U[1])                              # the cells of this rank
planes = similar(parent(U[1]), Float32, 5, nx, ny)            # made once; a device array on a GPU
mapreduce_local_slices!(planes, f, +, U; dims=(1, 2))         # planes[c, x, y], summed over z
# a second kernel on `planes`, then only its small result is joined across the ranks
```

Its result is final when the domain is split only along kept directions;
split along a removed one, each rank holds the share of its own cells.

On a device, build a long result with one `SVector(ntuple(c -> ..., Val(n)))`:
splatting tuples into the constructor (`SVector(a..., b, modes...)`) does not
compile in a kernel. Many observables that separate (a few Fourier modes of a
slice) are cheaper as planes, `dims=(1, 2)`, transformed afterwards, than as one
long vector per cell.

### Gather and output

[`gather_haloarray`](@ref)`(u)` assembles the global interior into an `Array` on
any backend (a copy on `LocalHaloArray`,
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

### Restart points

Results go to HDF5; a restart point needs no library.
[`save_blocks`](@ref)`(path, u)` writes the interior of an array or of a whole
collection as raw bytes behind a short header, and
[`load_blocks!`](@ref)`(u, path)` reads it back bit for bit:

```julia
save_blocks("restart.bin", state)          # every half hour, under the same name
# ... in the next job, on a state built the same way:
load_blocks!(state, "restart.bin")
synchronize_halo!(state)                   # ghosts are not stored
```

A `LocalHaloArray` writes the one file `path`. On MPI every rank writes its own
block to `path.rank0.<save>`, `path.rank1.<save>`, ..., so nothing is gathered
and no parallel file library is involved, and the small file `path` names the
save that is the restart point. Device storage passes through the host one
array at a time.

A job stopped during a save keeps the previous restart point: a file appears
under its name only when it is complete, and on several ranks `path` is
rewritten, in one step, only once every block is on disk; the files of the
previous save are removed after that.

The array that is read into must have the same blocks, element type and number
of processes as the one that was saved (halo width, chunks and storage may
differ). Every rank compares its whole file with its block first; when one of
them refuses, a missing or shortened file included, all of them throw and no
cell is written. What else a restart needs (a step counter, the key of a random
number generator, accumulated measurements) is the program's own and goes in a
file next to it.

## Thread backends

A [`ThreadBackend`](@ref) describes
*how* the chunks of an array built with `chunks=` are dispatched. Choose it at
construction with the `thread_backend` keyword (default `SerialBackend()`):

```julia
u = LocalHaloArray(Float64, (64, 64), 1; boundary_condition=:periodic,
                   chunks=4, thread_backend=ThreadsBackend())
thread_backend(u)   # ThreadsBackend()
```

| Backend | Notes |
|---|---|
| [`SerialBackend`](@ref)      | Default. The chunks run one after the other on the calling thread: debugging races, deterministic runs. |
| [`ThreadsBackend`](@ref)     | Base tasks (`Threads.@spawn`), no extra package; composes and nests. |
| [`PolyesterBackend`](@ref)   | Lowest overhead (`@batch`, persistent workers). Requires `using Polyester`. Does not nest. |

The backend is part of the array's concrete type (compile-time dispatch) and
propagates through `similar`, broadcast, and reductions. Add your own by defining
[`HaloArrays.foreach_chunk`](@ref)`(backend, f, itr)` and
[`HaloArrays.mapreduce_chunk`](@ref)`(backend, f, op, itr)` for a new `<:ThreadBackend`
(another threading package, a scheduler of your own):

```julia
struct MyBackend <: ThreadBackend end
HaloArrays.foreach_chunk(::MyBackend, f, itr) = (foreach(f, itr); nothing)       # your parallel loop
HaloArrays.mapreduce_chunk(::MyBackend, f, op, itr) = mapreduce(f, op, itr)      # your parallel reduction
```

### Choosing a backend

Both parallel backends do the same work per chunk; they differ in the fixed
cost paid per threaded call, which matters when each call does little work
(`fill!`, broadcasts, Krylov dot products):

- `ThreadsBackend` runs at most one group of chunks per thread, spawns all but
  the first as Base tasks and works on the first itself: about 13 to 15 µs
  and 1 to 1.5 kB per call. It nests inside other threaded code.
- `PolyesterBackend` hands the work to persistent worker threads through
  preallocated per-thread buffers: a few hundred nanoseconds per call and
  (near) zero allocations, but a `@batch` region must not run inside another
  threaded region.

For coarse-grained work — a full stencil sweep, an RHS evaluation — the spawn
cost is amortised and the backends converge. `synchronize_halo!` is not
threaded: it fills the ghosts of one block.

`benchmark/thread_backends.jl` measures the backends on the small operations.
As a rule, no threaded backend helps a purely memory-bandwidth-bound kernel scale
past the machine's memory bandwidth — the backend choice only changes the *fixed*
per-call overhead, not the bandwidth ceiling.

## Cell and face loops

Sweeps are written as a kernel on one block and run with
[`foreach_block`](@ref); the page [Cell and face loops](loops.md) is the full
description, this is the summary. The kernel receives one [`HaloBlock`](@ref)
per array, the padded storage of the block with its loop regions, and is the
same on a `LocalHaloArray`, on every chunk of one built with `chunks=` and on
every MPI rank.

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
`mod(sum(global_index), 2)`, so the checkerboard is continuous across chunk and
rank seams; call `synchronize_halo!` between the colours. For a race-free
parallel scatter, `face_pairs(s, dim, color)` gives one face colour at a time.

[`mapreduce_block`](@ref) is the reducing counterpart, global like `sum`, and
a [`CellGeometry`](@ref) passed to either call arrives as the geometry of the
block (`cell_volume(gb, I)`).

## Kernel regions

In a GPU / KernelAbstractions kernel, which is launched once per work item, the
loop regions of a block are indexed with the launch index: `interior_cells(s)[J]`
is the cell and `face_pairs(s, d[, color])[J]` the two cells of a face. One
colour of the cells in a single launch, and the **linear** storage index of a
cell, come from the [`CellRanges`](@ref) of the block,
[`interior_cell_window`](@ref)`(s[, color])`: [`cell_index`](@ref) and
[`cell_linear_index`](@ref) map a launch index to the cell,
[`is_cell_inbounds`](@ref) guards a coloured launch. See
`examples/tutorials/gpu.jl`.

With the linear index a stencil reads its neighbours at `x[i + sμ]`, `x[i - sμ]`
for the [`cell_strides`](@ref) `sμ`, so the kernel does not redo the
Cartesian→linear conversion for every neighbour read: 1.4–2× faster on Metal
for nearest-neighbour stencils in 4D. The index type is `Int32` by default
(`index_type=UInt32` or `Int` for an array of the block above 2³¹ elements).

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
allocator; `zeros` by default), and the same keyword on
an MPI `HaloArray` (its exchange buffers follow) or a `MultiHaloArray`
places every field there. Wrapping an existing
device array, `LocalHaloArray(CuArray(data), halo, bc)`, is the other way in.

A device array runs as one chunk: there a chunk would be one more kernel
launch, not a thread. `chunks=` above 1 is refused on GPU storage, and
`adapt(CuArray, u)` of an array built with chunks returns one with a single
chunk (and the same thread backend).
