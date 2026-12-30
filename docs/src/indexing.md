# Index spaces

A halo array describes one logical domain but stores it in blocks, each padded
with ghost cells. Every function in the API therefore works in one of a few
coordinate systems, and the first question to ask of any index is *which space
is it in*. This page names the spaces, shows how they relate, and lists which
functions take which. The working rules that follow from it are collected in
[Good habits](habits.md).

## The spaces

Take a 1-D domain of 32 cells with halo width 2, split into four blocks (MPI
ranks). The block that owns global cells
9 to 16 sees its data as:

```
storage    1   2 │ 3   4   5   6   7   8   9  10 │ 11  12
           g   g │ ·   ·   ·   ·   ·   ·   ·   · │ g   g       g = ghost cell
interior         │ 1   2   3   4   5   6   7   8 │
global           │ 9  10  11  12  13  14  15  16 │
```

| space | `1` is … | used by |
|:------|:---------|:--------|
| **global** | the first cell of the whole domain | `size`, `axes`, `eachindex`, `u[I]`, [`fill_from_global_indices!`](@ref), [`global_index`](@ref) in a boundary rule, checkerboard colours, the array [`gather_haloarray`](@ref) returns |
| **interior** (owned) | the first cell this block owns, ghosts excluded | [`interior_view`](@ref), [`interior_size`](@ref), [`interior_axes`](@ref), the input of [`interior_to_global_index`](@ref) |
| **storage** (padded) | the first ghost cell of the block | a [`HaloBlock`](@ref) and its loop regions ([`interior_cells`](@ref), [`face_pairs`](@ref)), [`siteview`](@ref), the cell geometry, the output of [`cell_index`](@ref); underneath, `parent`, [`interior_range`](@ref), [`CellRanges`](@ref), [`CellRanges`](@ref) |
| **launch** | the first work item of a kernel | `@index(Global, NTuple)`, the input of [`cell_index`](@ref) and [`cell_linear_index`](@ref) |

On a [`LocalHaloArray`](@ref) the global and interior spaces coincide: the one
block is the whole domain. On an MPI [`HaloArray`](@ref)
they differ by the block's offset, and that offset is the
only thing a block knows about the rest of the domain. The storage space is
always the interior space shifted by the halo width.

Two more coordinate systems appear in specific places: the **face** coordinates
a boundary rule sees, and the **collection** coordinates of a multi-field state.
Both are described at the end of this page.

## Global

Every halo array reports the **whole domain**: `size(u)`, `axes(u)` and
`length(u)` are the same on every rank and every backend. This is what lets a
halo array stand in for an ordinary array in a Krylov solver or an ODE
integrator, whose code reasons about the vector as a whole.

`eachindex(u)` is the set of **global** indices of the cells this block owns:
the whole domain on the serial kinds, this rank's block on MPI. So

```julia
for I in eachindex(u)
    u[I]                      # valid on every rank
end
```

is correct everywhere, and `sum(u[I] for I in eachindex(u))` equals the
rank-local part of `sum(u)`.

Scalar indexing `u[i, j, …]` takes **global** coordinates and reaches only the
cells this block holds. A `LocalHaloArray` throws a `BoundsError` outside the
domain; an MPI `HaloArray` throws an `ArgumentError` for a cell another rank
owns, and warns once that scalar access is local-only. It is meant for setup
and diagnostics, not for stencils: it performs no communication and compiles to
a bounds check plus an offset, which is far slower than a loop over the
storage block. See [What scalar indexing accepts](@ref) below for the forms
that are refused outright.

The other global entry points are:

- [`fill_from_global_indices!`](@ref)`(f, u)`: sets every owned cell to `f(I)`
  with `I` the global index tuple. One `f` gives one consistent field whatever
  the decomposition.
- [`global_index`](@ref)`(u)` inside a boundary rule: the global
  `CartesianIndex` of the ghost cell being filled, for position-dependent
  conditions.
- The checkerboard colour of a cell is its **global** parity
  `mod(sum(I), 2)`, so red-black sweeps stay consistent across rank and chunk
  seams.
- [`gather_haloarray`](@ref)`(u)` returns the global interior as one `Array`
  (on MPI: on the root rank only).

## Interior

The interior space is the block's **owned** cells, ghosts excluded, numbered
from 1. [`interior_view`](@ref)`(u)` is a view of exactly those cells, and it is
an ordinary array: slice it, broadcast into it, pass it to any library.

```julia
v = interior_view(u)
v .= data                     # bulk initialisation of this block's cells
v[2, :]                       # slicing: a normal SubArray
interior_size(u)              # its size, (nx_owned, ny_owned, …)
interior_axes(u)              # its axes, 1-based
```

A loop does not need it: the block that [`foreach_block`](@ref) passes gives
its cells. On a
collection, `interior_view` returns a container of views, one per field.

[`interior_to_global_index`](@ref)`(u, I)` maps an interior index tuple to the
global one. The
offset is constant per block, so compute it once outside a loop:

```julia
first = interior_to_global_index(u, ntuple(_ -> 1, ndims(u)))   # global index of owned cell (1, …, 1)
```

## Storage

The storage space is the padded block itself. A kernel reaches it as the
[`HaloBlock`](@ref) that [`foreach_block`](@ref) passes, `s[I]`; the array
underneath is `parent(u)`. Interior
cell `k` sits at storage index `k .+ halo_width(u)`; ghost cells occupy the first
and last `halo_width(u, d)` positions along axis `d`. [`halo_width`](@ref)`(u)`
is a tuple with one width per dimension.

An array of either backend can have a different width in each dimension, and
width 0:

```julia
u = LocalHaloArray(Float64, (64, 64, 8), (2, 1, 0); boundary_condition=:periodic)
halo_width(u)      # (2, 1, 0)
storage_size(u)    # (68, 66, 8)
```

A dimension of width 0 has no ghost cells. [`synchronize_halo!`](@ref) fills
nothing along it and its boundary condition is not used, whatever it is, so a
stencil must not step across it. It is still a dimension of the grid: cell
loops run over it, and `size` and the global index count it. A face loop along it is refused, because the two boundary faces of
a face loop write into ghost cells: `interior_faces(ranges, 3)` throws for the
array above, while the loops along dimensions 1 and 2 run as usual.
MPI ranks exchange nothing along a dimension of width 0: on a
[`HaloArray`](@ref) no message is posted for its faces.

This is where stencils live, because here a neighbour is just an offset and the
ghosts make every neighbour read in-bounds:

```julia
s, d = parent(u), parent(du)                         # both padded blocks: storage coordinates on both sides
e1 = unit_vector(u, 1)
for I in CartesianIndices(interior_range(u))         # interior cells, storage coordinates
    d[I] = (s[I + e1] - 2s[I] + s[I - e1]) * inv_dx2
end
```

Index the **storage** on both sides. `du[I]` would read `I` as a global index,
and with a nonzero halo width every write would land one halo width off, until
it fell outside the owned cells and errored.

The loop helpers all speak storage coordinates:

- [`interior_cells`](@ref)`(s[, color])` on a block `s`: the cells it owns,
  all of them or one checkerboard colour.
- [`face_pairs`](@ref)`(s, d)`, [`interior_faces`](@ref) and
  [`unit_vector`](@ref): faces for finite-volume updates, as the two cells of
  each face or by the lower one.
- [`siteview`](@ref)`(s, I)`, [`sitevector`](@ref): all fields at storage
  cell `I` of the block.
- [`interior_range`](@ref)`(u)`: the interior as a tuple of storage ranges,
  `(h+1):(n+h)` per axis; [`CellRanges`](@ref) is
  the ranges a block carries.
- [`cell_center`](@ref), [`cell_width`](@ref), [`cell_volume`](@ref) and the
  other geometry functions: the cell at storage index `I`, of the geometry
  block that [`foreach_block`](@ref) passes when the geometry is one of its
  arguments.

[`edge_view`](@ref)`(u, side, dim)` and [`ghost_view`](@ref) are views
of the `halo`-wide bands next to one wall. Like any view they carry their own
1-based indices; a boundary condition pairs them cell by cell.

## Launch

A GPU kernel receives a work-item index from `@index(Global, Cartesian)` (or
`NTuple`), numbered from 1 over the launch range. The ranges of a block turn it
into a storage index by plain indexing:

```julia
@kernel function laplacian!(du, u, cells, e, inv_dx2)
    I = cells[@index(Global, Cartesian)]      # storage cell of this work item
    @inbounds du[I] = (u[I + e] - 2u[I] + u[I - e]) * inv_dx2
end
foreach_block(du, u) do d, s
    cells = interior_cells(s)
    laplacian!(backend, (16, 16))(d, s, cells, unit_vector(s, 1), inv_dx2; ndrange=size(cells))
end
```

`face_pairs(s, d[, color])[J]` gives the two cells of a face in the same way.
One colour of the cells, and the **linear** storage index of a cell, come from
the [`CellRanges`](@ref) of the block, [`interior_cell_window`](@ref)`(s[, color])`:
[`cell_index`](@ref)`(w, J)` is the Cartesian storage index,
[`cell_linear_index`](@ref)`(w, J)` the linear one, with the neighbours at
`x[i ± s[d]]` for `s = `[`cell_strides`](@ref)`(w)`. A coloured launch is
compressed by two along one axis, which is why its kernels check
[`is_cell_inbounds`](@ref)`(w, J)`. The index type is `Int32` by default. The
ranges, the colours and the window are described in
[Cell and face loops](loops.md).

## Face coordinates in a boundary rule

A boundary condition is a rule `bc(u, k)` for one ghost cell (see
[Custom conditions as rules](@ref) in the guide). Inside it:

- `k` is the ghost cell's distance from the wall: `1` to the halo width, along the
  face's dimension `d`, of the halo array being filled (`halo_width(h, d)` on that
  array `h`; the accessor `u` of the rule has no `halo_width`).
- `u(j)` is the interior cell `j` steps in from the wall along the face normal;
  `u(0)` touches the wall. The other coordinates are the ghost cell's own.
- [`far`](@ref)`(u)` is the same accessor from the opposite wall of the block.
- [`global_index`](@ref)`(u)` is the ghost cell's global `CartesianIndex`;
  `u.I` is its storage index and [`face_dim`](@ref)`(u)` the normal axis.

A face is named by [`Side`](@ref) (`1` the low end, `2` the high end) and
[`Dim`](@ref) (the axis), as in `edge_view(u, Side(2), Dim(1))`.

## Collection coordinates

A [`MultiHaloArray`](@ref) has one field axis **first**, then the spatial axes:
`size(state) == (n, size(field)...)`, `state[k]` is field `k` and
`state[k, I...]` a cell of it. A collection whose fields are themselves
collections (`MultiHaloArray((; c, w))`) has the same single field axis, over
all its leaf fields in declaration order: with 4 fields in `c` and 6 in `w`,
`size(state) == (10, size(field)...)`, `state[5]` is the first field of `w`,
and the sub-collections are reached by name, `state.c` and `state.w`.
`eachindex(state)` uses this order.

When a field has field axes of its own, the first axis lists the components:
each field gives all the entries of its field axes, in array order, before the
next field. With `c` of 4 components and `w` of 6 per cell,
`size(state) == (10, size(grid)...)`, `state[5, i, j]` is `w[1, i, j]`, while
`state[2]` is still the array `w`.

The per-cell accessors take **spatial** indices only: `siteview(state, I)` with
`I` a storage index, `fill_from_global_indices!(f, state)` with `f(I)` receiving
the global spatial index and returning one value per field.

## Converting between spaces

| from → to | how |
|:----------|:----|
| interior → storage | add `halo_width(u)`, coordinate by coordinate; [`interior_range`](@ref)`(u)` is the whole interior in storage coordinates |
| storage → interior | subtract `halo_width(u)` |
| interior → global | [`interior_to_global_index`](@ref)`(u, I)` |
| global → interior | `I .- first .+ 1` with `first = interior_to_global_index(u, (1, …, 1))`; `eachindex(u)` lists the global indices this block owns |
| global → storage | `u[I]` does it for one owned cell; in a loop compute `offset = first .- 1 .- halo_width(u)` once and index `parent(u)` at `I .- offset` |
| launch → storage | `interior_cells(s)[J]`, `face_pairs(s, d)[J]`, [`cell_index`](@ref)`(w, J)`, [`cell_linear_index`](@ref)`(w, J)`, [`cell_coordinates`](@ref)`(w, J)` |
| launch → global | [`global_cell_index`](@ref)`(w, J)`, inside a kernel |
| ghost cell → global | [`global_index`](@ref)`(u)` inside a rule |

## What scalar indexing accepts

A halo array reports its global shape but stores only this block's piece, so
it deliberately supports a *narrower* indexing surface than a plain
`AbstractArray`. Everything it refuses, it refuses loudly, with the fast
alternative named in the error.

**What works:**

| form | behaviour |
|:-----|:----------|
| `u[i, j, …]` (all `ndims` indices, **global** coordinates) | reads or writes the cell; on MPI only for cells this rank owns (warns; diagnostics only) |
| `u[i, j, …, 1]` (trailing `1`s past `ndims`) | allowed, per the `AbstractArray` contract (generic LinearAlgebra code such as `Diagonal`'s `ldiv!` relies on it) |

**What is refused, and what to use instead:**

| form | why | instead |
|:-----|:----|:--------|
| `u[3]`, linear indexing of an N-d array | would route generic code through a slow scalar path, and is ill-defined across ranks | `interior_view(u)[3]`, or loop `CartesianIndices(interior_view(u))` (interior) or `eachindex(u)` (global, valid in `u[I]`) |
| `u[:]`, `u[:, 1]`, `u[1:2, :]`, slices | would materialise cross-rank data cell by cell | slice the view, `interior_view(u)[:, 1]`, or [`gather_haloarray`](@ref)`(u)` for the true global array |

Everything performance-relevant, broadcast, reductions, `dot` and `norm`, the
BLAS-1 updates, is specialised and never touches scalar indexing, so these
restrictions only surface in hand-written loops over the array itself.

## Plain arrays in a broadcast

The same global-versus-local rule governs a plain-array operand in an in-place
broadcast, `u .= u .+ g`. On a `LocalHaloArray` a plain operand is
indexed by **global** interior coordinates, with the usual size-1 expansion per
dimension. On a distributed `HaloArray` a plain operand must be **owned-size**,
shaped like `interior_view(u)`: a global-shaped operand would require every
rank to hold the whole array or an implicit scatter. Distribute global data
explicitly, with [`fill_from_global_indices!`](@ref) or a gather in reverse,
and broadcast with local operands.
