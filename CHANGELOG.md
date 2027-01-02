# Changelog

All notable changes to HaloArrays.jl are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `mapreduce_local_slices!(out, f, op, arrays...; dims, init)`: the building
  block of `mapreduce_slices`. It reduces the cells of this rank, keeping the
  directions `dims`, into an array of numbers made by the caller: the numbers
  of a value of `f` along the first dimensions, then the cells of the rank
  along `dims`. The array lives where the storage lives and is overwritten; no
  rank talks to another. On a GPU the slices stay on the device for a next
  kernel, and only a small result has to cross the ranks. A slice is
  accumulated in a local variable and stored once: a plane of five sums at
  256×256×128 takes 4.4 ms on the host (`mapreduce_slices!`: 8.4 ms) and
  0.20 ms on Metal (0.34 ms, with 1.3 MB allocated per call against 3 kB).
- `grid_size(u)` and `component_size(u)`: the cells of the whole domain per
  direction of the grid, and the shape of the components of one cell (the
  lengths of the field axes, leading then trailing; the size of
  `sitevector(s, I)`). `size(u)` holds both on an array with field axes and on
  a `MultiHaloArray`. Defined on arrays, collections, the block of a block loop
  and, for `grid_size`, a `CellRanges`.

### Fixed

- `mapreduce_slices` with `+` on several ranks reduces slices of static arrays
  in place, as it does slices of numbers. They were gathered from every rank
  and folded on the host: a `768×464` plane of `SVector{5,Float32}` on 4 ranks
  took 38 ms, now 2.4 ms (a plane of `Float32`: 1.3 ms).

### Changed

- `examples/tutorials/local.jl`: the section on a `MultiHaloArray` updates its
  named fields one at a time (`eachfield`), and reading or writing all
  components of a cell (`sitevector`, `siteview`) is shown where it belongs, on
  one array with a leading field axis, next to static cells. The lattice
  examples needed no change: none reads a cell across the fields of a
  collection.
- The relativistic finite-volume examples (`examples/finite_volume/relativistic_*.jl`)
  and their two benchmarks keep the conserved variables of a cell on a leading
  field axis of one array, in place of a `MultiHaloArray`: the axis condition
  of the cylindrical runs is a `PerComponent`, the coupled outflow fills all
  components of the wall cells at once. Same kernels and identical output;
  1024² μ=0 step 152 → 146 ms serial, 22.8 → 21.9 ms on 8 threads.
- Internal names only: the helpers of `sitevector` / `siteview` say *cell*
  (`_AxisCell`, `_cell_state`, `_cell_arrays`, ...), as the rest of the source
  does; the shape of a cell is the one `_component_size`.
- The ideal-hydro example (`examples/hydro/`, `benchmark/ideal_hydro.jl`) keeps
  its state in one array with a leading field axis of four components, in
  place of a `MultiHaloArray` of four fields. Same kernel and same results;
  128², 6 steps: local 15.8 → 15.1 ms, 8 chunks 9.5 → 5.4 ms, MPI on 4 ranks
  6.7 → 4.8 ms.

## [0.22.6] — 2027-01-01

### Added

- The driver `apply_coupled_bc!(bc, u)` takes one array as well as a
  collection: on an array with field axes a coupled condition fills the ghosts
  of a component from the other components.

### Changed

- `u == v` on halo arrays is 2 to 4 times faster on CPU storage (256²:
  45 → 20 µs, the time of two plain arrays): one loop over the owned cells that stops at the first
  difference, in place of Base's comparison of two views.
- Internal names only: one number of a cell along the field axes is a *component* everywhere in the
  source (the site-access helpers said "entry").
- Internal cleanup, no behaviour change: site access on a field-axis array has
  one form for a cell of the grid and a linear storage index; `SiteView` drops
  its `similar` and `copy` methods (Base's are the same); the chunked
  broadcast cuts along `_storage_dim`; one `_compressed` method checks the
  compressed dimension.
- `benchmark/gpu_linear_cell_window.jl` is renamed `benchmark/gpu_cell_window.jl`
  (the window type it names was removed in 0.22.0).
- The `examples` environment accepts KernelAbstractions 0.10, which Metal.jl
  1.13 needs.

### Fixed

- A `HaloArray` whose block has fewer cells than the halo width along a
  dimension with a neighbour (another rank, or itself across a periodic face)
  is refused at construction. It was accepted and its ghosts were left
  unfilled or filled from ghosts; `LocalHaloArray` already refused it.
- Coupled boundary conditions on fields with **leading field axes**:
  `edge_view`, `ghost_view` and `is_physical_boundary` read their `Dim` as a
  dimension of the storage, so `Dim(1)` was the component axis (an empty view)
  and the driver `apply_coupled_bc!(bc, state)` never reached the last grid
  directions. The coupled ghosts stayed unfilled, without an error. A `Dim` is
  now a direction of the grid for every layout; trailing field axes and arrays
  without field axes were already right.

## [0.22.5] — 2026-12-31

### Changed

- HDF5.jl 0.18 is accepted (compat `0.16, 0.17, 0.18`).
- Documentation: *The shape of the launch* in the manual page on loops. On
  Metal a kernel launch whose first dimension exceeds 1024 is 1.5 to 3 times
  slower per cell; the split launch and the flat launch range, with
  measurements of both.

## [0.22.4] — 2026-12-31

### Added

- `PerComponent(conditions...)`: one boundary condition per component of a cell
  on an array with field axes (`PerComponent(Repeating(), Antireflecting(), ...)`
  as the condition of a face). It is a rule like the others: CPU, GPU kernel,
  physical faces of an MPI array. `HaloArrays.component(u)` gives a custom rule
  the component of the ghost entry it fills, `HaloArrays.component_index(u)`
  its position along each field axis. `FaceGeometry` gained a type
  parameter, the field axes of the array.

### Changed

- Internal simplification of the cell ranges, the kernel windows and
  `mapreduce_slices` (no change of behaviour). `CellRanges` loses a type
  parameter (the type of the halo widths, now `NTuple{N,Int}`): it is
  `CellRanges{N,C,T,L}`; a signature that only names `N`, `C` or `T` is
  unaffected. On a device the removed directions of `mapreduce_slices` are
  folded by the kernel that reduces the cells.
- Documentation: the examples of a rule that reads `HaloArrays.component(u)` or
  `HaloArrays.component_index(u)` capture their table in the rule; a rule
  reading a global variable does not compile in a GPU kernel.
- Tests: one launched kernel on two fields with different field axes (a window
  per field); the bound of the FGMRES residual test follows the conditioning of
  its matrix (it failed once by rounding).

## [0.22.3] — 2026-12-30

### Added

- A `MultiHaloArray` accepts fields that have field axes
  (`MultiHaloArray((; c, w))` with `c` and `w` built with `leading_axes=` or
  `trailing_axes=`): several objects on one grid, each with its own
  components per cell, its own boundary conditions and element type. Bulk
  operations, reductions, the halo refresh, restart files, `gather_haloarray`
  and the Krylov solvers work field by field as before. In a block loop a
  field of the block carries its own field axes, so `sitevector(s.c, I)` and
  `siteview(d.w, I)` read and write the cells of that field. The first axis
  of such a collection lists the components of every field
  (`size(u) == (10, nx, ny)` for 4 + 6 components; `u[5, i, j]` is
  `w[1, i, j]`), and `field_axes(u)` gives the axes of every field by name.
  All fields at one cell have no single shape there: `sitevector(s, I)` and
  `interior_cell_window(s)` on the collection are refused with a pointer to
  the field. `fill_from_global_indices!(f, u)` on the collection calls `f`
  with the index on the grid for every field; the value of a field with field
  axes is one number for all its components or the components themselves.
  A collection without field axes is unchanged.

### Fixed

- `save_blocks` and `load_blocks!` threw a `FieldError` on a one-dimensional
  `LocalHaloArray`, and on device storage whose interior is contiguous (one
  dimension, or leading dimensions of halo width 0). The header of a block is
  now built from its global range, not from the indices of a view.
- `save_blocks` on several processes: when one process could not write its
  file (or the root the name of the save) and the caller caught the error, the
  others waited for it forever. The outcome is now shared: every process
  throws an `ArgumentError` and the previous restart point stays the one that
  loads.
- A save that fails or is refused no longer leaves its `.tmp` file behind.
- `mapreduce_slices(...; dims=())` on an MPI array threw when the result was
  not a number (a static vector, or a tuple with its own operator).
- `mapreduce_slices!` into an array whose element type is not a bits type
  (`BigFloat`) on an MPI array now says so in an `ArgumentError`; such values
  cannot cross the ranks.

## [0.22.2] — 2026-12-29

### Fixed

- `mapreduce_slices` on Metal storage returned wrong sums, without an error,
  when `f` gave a static vector of more than 64 `Float32` and 128 or more
  cells lay along a removed direction. The device's own
  `reduce(op, x; dims)` is wrong there (Metal.jl, elements above 256 bytes);
  the removed directions are now folded by the package's own launches, one
  direction at a time. Results on other storage are unchanged.

## [0.22.1] — 2026-12-28

### Added

- `mapreduce_slices(f, op, arrays...; dims, init)` and the in-place
  `mapreduce_slices!(out, f, op, arrays...; dims, init)`: a reduction that
  keeps some directions of the grid. `f(s, I)` is the body of a block kernel
  (fields, neighbours, the global index; a number or a static array of
  several observables), and the result is a plain `Array` of the global size
  along `dims`, the same on every rank, so a profile or a plane needs no
  gather. Works on chunks, MPI and device storage (one launch per block, only
  the result copied to the host). The values accumulate in the type `op`
  gives them, so a predicate counts. It is not the `dims=` reduction removed
  in 0.19: nothing distributed is returned.
- `global_cell_linear_index(w, J)`: the site number of a cell in the whole
  domain, inside a launched kernel, the same for every decomposition (the
  counter of a counter-based random number generator). `CellRanges` carries
  the size of the grid (new field `global_size`), so nothing is passed, on a
  collection and with field axes too; the result is an `Int` whatever the
  index type of the window.
- `save_blocks(path, u)` and `load_blocks!(u, path)`: a restart point without
  HDF5. Every process writes the interior of its own block as raw bytes behind
  a short header (nothing is gathered); a collection goes into one file,
  device storage through the host one array at a time. A `LocalHaloArray`
  writes the file `path`; on MPI rank `r` writes `path.rank<r>.<save>` and
  `path` names the save, rewritten in one step once every block is on disk,
  so an interrupted save keeps the previous restart point. Reading is bit for
  bit; every rank first compares its whole file with its block (element type,
  global range, number of processes, length), and when one refuses all throw
  and no cell is written. Ghosts are not stored.

### Changed

- Tests launch kernels with `index_type` `Int32`, `UInt32`, `Int64` and
  `UInt64` on a device backend; the manual says when a wider type is needed.
- Manual and `sitevector` docstring: a closure handed to `map` or `sum` in a
  kernel is marked `@inline` (the sum over nearest neighbours,
  `sum(map(@inline(s -> x[i + s] + x[i - s]), cell_strides(w)))`).
- `fill_from_global_indices!` on device storage fills in one launch on the
  device (it was a host loop with scalar writes, which a GPU array refuses).
  `f` is then a kernel function; a coefficient that varies in space is a
  small device table read at the global index. At 256×256×128 on Metal:
  0.9 ms, against 5.1 ms for filling on the host and copying.
- Manual: *Independent copies: a replica axis*, a lattice with one more grid
  dimension of halo width 0 swept in one launch.

## [0.22.0] — 2026-12-28

### Changed

- **Breaking:** a `MultiHaloArray` holds at most 31 arrays (was 32), counting
  those of fields that are collections. Base stops specialising tuple
  operations at 32 elements, so with 31 a plain `map` over the fields of any
  collection is inferred and allocation-free, also in user code. More
  components go on a field axis, as before.
- **Breaking:** one struct describes the cells of a block. `CellRanges` now
  also gives the faces and is what a launched kernel takes; `FaceRanges` and
  `CellWindow` are removed.
  - `FaceRanges(u)` becomes `CellRanges(u)`: `interior_faces(ranges, dim[, color])`,
    `face_pairs(ranges, dim[, color])` and `unit_vector(ranges[, dim])` take
    the cell ranges. On a block nothing changes.
  - `interior_cell_window(x[, color])` returns the `CellRanges` of the block
    set up for a kernel (colour, index type, layout of the storage).
    `cell_index`, `cell_linear_index`, `cell_strides`, `cell_coordinates`,
    `global_cell_index` and `is_cell_inbounds` take it as before. The launch
    size is `size(w)` (was the field `w.size`); a kernel argument annotated
    `::CellWindow{2}` becomes `::CellRanges{2}`.
  - `interior_cells(w)` of ranges set up for one colour gives the strided
    boxes of that colour, so the same object serves a CPU loop and a launch.
  - The fields of `CellRanges` changed (`first`, `extent`, `halo`,
    `global_offset`, `first_face`, `color`, `layout`); `owned_cells` is
    `interior_cells(ranges)`.
- Manual and `face_pairs` docstring: the lookup of a range at a launch index
  (`face_pairs(s, dim, color)[J]`, `interior_cells(s)[J]`) is written under
  `@inbounds` in the kernel examples. With the bounds check a coloured face
  scatter on Metal was 1.5 times slower at 1024² and 128³; 32-bit index
  arithmetic made no difference. No source change.

## [0.21.1] — 2026-12-25

### Fixed

- `append_haloarray!` refused the second step of an array with static cells
  (`SVector` elements): HDF5 reads such a dataset back with a `NamedTuple`
  element type, which was compared with the element type of the array. The
  HDF5 types are compared.
- `apply_coupled_bc!(bc, state)` on a `LocalHaloArray` collection also ran on
  periodic faces and overwrote the ghosts the halo refresh had filled; on an
  MPI array it skipped them. A periodic face is not an edge of the domain on
  either: `is_physical_boundary` is `false` there, and the driver leaves it
  alone. The per-face form `apply_coupled_bc!(bc, state, side, dim)` is
  unchanged.
- Out-of-place broadcast with a scalar sub-expression before the halo array
  (`(1 .- a) .* u`, `exp.(-k .* t) .* u` with numbers `a`, `k`, `t`) threw a
  `BoundsError`, on an array and on a collection. `u .* (1 .- a)` and every
  in-place form worked.
- `gmres!` and `fgmres!` on a singular operator with `b` outside its range
  returned `converged = true` with a zero residual and `x = Inf`; `minres!`
  returned `converged = true` with `x` untouched. They now stop at the
  breakdown, not converged, with a finite iterate and its residual norm.
- `map(f, u)` kept the element type of `u`: `map(x -> x > 0, u)` was a
  `Float64` array and `map(x -> x + 0.5, u)` on an integer array threw an
  `InexactError`. The result has the element type of the values, as in Base,
  for an array and for each field of a collection. `map` of several arrays
  refuses different sizes or halo widths, like `map!`.
- `mapreduce`, `mapfoldl` and `mapfoldr` over several collections with
  different fields used the fields of the shortest silently; they throw a
  `DimensionMismatch`.
- `sum` of a collection did not widen narrow integers (`Int8` fields
  overflowed), unlike `sum` of an array, and did one reduction across ranks
  per field. It is the widened sum over the fields, combined across ranks
  once.
- `finish_halo_exchange!` on a `HaloArray` without a `start_halo_exchange!`
  before it unpacked the buffers of the previous exchange into the ghosts. It
  throws an `ArgumentError`.
- A broadcast on an array with chunks whose operand is a view of the
  destination's own storage, shifted against it, gave values that depended on
  the chunks: a chunk read rows another had already written. Such an operand
  is copied first, as Base does for one array.
- `similar(u, T, dims)` accepted more chunks than rows of cells along the last
  grid dimension, which the constructor refuses (a reduction then threw on
  the empty chunk).
- `mapreduce_block` with an array as result and an own operator returned a
  number on MPI where MPI.jl cannot register an operator (ARM, PowerPC), the
  arrays of the ranks being folded entry by entry, and threw elsewhere. The
  operator now combines the whole arrays of the ranks on every architecture.

### Changed

- Manual: the fixed cost of `ThreadsBackend` is given as 13 to 15 µs per call
  everywhere (the guide said about 1 µs); many components go on a field axis
  everywhere, also in the error for a collection of more than 32 arrays; a
  dimension of halo width 0 is no longer said to be removable by a reduction.
  `OhMyThreads` is no longer a test dependency.
- Internal, no behaviour change: jobs that were written twice are written
  once. The exchange and boundary delegators of a collection, the
  `interior_cells` / `interior_faces` / `unit_vector` forwarders of a block
  and of the face ranges, `global_to_storage_index` and `similar(u, T, dims)`
  (one method for `LocalHaloArray` and `HaloArray`), the send and receive
  buffers of the MPI exchange, the out-of-place broadcast of the two styles.
  `halo_exchange!` on a `HaloArray` starts with `start_halo_exchange!`.
  Removed: `storage_to_owned_index` (never called), and the aliases
  `_first_field`, `_field_tuple`, `_foreach_unrolled`, `unpack_ha`,
  `_make_boundary_conditions`, `_block_ndims`.

## [0.21.0] — 2026-12-24

### Added

- Ranges in launched kernels: `face_pairs(s, dim[, color])[J]` is the pair of
  cells at launch index `J` (and `interior_cells(s)[J]` the cell), so a GPU
  kernel uses the same objects as a CPU loop; launch over their `size`.
  `cell_index(w, J)` on the cell window gives the Cartesian index of the cell
  whose linear index is `cell_linear_index(w, J)`.
- Threads on one block of storage: `LocalHaloArray(...; chunks=n,
  thread_backend=ThreadsBackend())`, and the same two keywords on the MPI
  `HaloArray` (threads inside a rank). `foreach_block`, `mapreduce_block`, the
  reductions, the broadcast and the BLAS-1 operations cut the cells into `n`
  contiguous chunks along the last grid dimension and run one chunk per block
  on the thread backend. The storage, the ghosts and `synchronize_halo!` are
  those of one block (no tiles, no exchange between them); `similar`, `copy`
  and `adapt` between host arrays keep the chunks (a GPU array runs as one
  chunk: more are refused at construction and `adapt` to a device drops them), `PerBlock(f, u)` has one value per chunk, and
  `thread_backend(u)` answers for these arrays too. Each face is visited once
  (an inner chunk leaves the face below its first row to the chunk below). The
  defaults are one chunk and `SerialBackend()`: nothing changes for existing
  code, and chunks run on threads only with a thread backend that has them.
  The ordered folds (`mapfoldl`, `mapfoldr`) stay one fold over the whole
  block, on the calling thread, with `init` applied once.
  The chunks share their storage and the library does not guard it: a face
  scatter and an in-place stencil must run colour by colour
  (`face_pairs(s, d, color)`, `interior_cells(s, color)`). Refused at
  construction: more chunks than rows of cells along the last grid dimension.
  Arrays with different chunks or thread backends may share a block loop or a
  collection: the first argument (the first field) says how the loop is cut.

### Fixed

- Broadcast with a plain array of the wrong length along the last grid
  dimension (`u .= u .+ ones(24, 26)` on a 24×27 block): a longer array was
  used silently, a shorter one threw a `BoundsError` after the first chunks had
  been written. The shapes are checked once, before any chunk is assigned, and
  the error is a `DimensionMismatch`. A plain-array operand no longer
  allocates (416 B per call).

### Removed

- **Breaking:** one window for launched (GPU) kernels. `FaceWindow`,
  `FaceCheckerboard`, `interior_face_window`, `face_pair`, `CellCheckerboard`,
  `LinearCellWindow`, `linear_cell_window`, `is_cell_index_inbounds` and
  `is_cell_linear_index_inbounds` are removed.
  - Faces and all cells: index the range of the block with the launch index,
    `face_pairs(s, dim[, color])[J]` and `interior_cells(s)[J]`, and launch
    over its `size`.
  - One colour of the cells, and linear indices: `CellWindow{N,C,T}` (the
    former `LinearCellWindow`, under the shorter name), from
    `interior_cell_window(s[, color]; compressed_dim=1, index_type=Int32)` on a
    block or an array, or `interior_cell_window(ranges, storage[, color])` by
    hand. It gives `cell_index(w, J)` (Cartesian), `cell_linear_index(w, J)`
    with `cell_strides(w)`, `cell_coordinates(w, J)`, `global_cell_index(w, J)`.
  - One guard, `is_cell_inbounds(w, J)`, which takes the **launch** index (the
    old `is_cell_index_inbounds(region, I)` took the storage cell).
  - Gone with them: windows built from `CellRanges` without the storage or
    from raw index ranges, and `compressed_dim` as a positional argument (it
    is a keyword: a number, or a `Dim(d)` to keep the window type inferred).
  Measured on Metal (2-D and 3-D, red-black sweep and plain stencil): the
  Cartesian path of the one window and a range in the kernel run at the speed
  of the removed types.
- **Breaking:** `ThreadedHaloArray`, the array of shared-memory tiles, is
  removed. Threads are used through chunks on one block of storage:

  ```julia
  # before: 2×2 tiles of 256×256
  u = ThreadedHaloArray(Float64, (256, 256), 1; dims=(2, 2), boundary_condition=:periodic)
  # now: one 512×512 block, its loops in 4 chunks on threads
  u = LocalHaloArray(Float64, (512, 512), 1; boundary_condition=:periodic,
                     chunks=4, thread_backend=ThreadsBackend())
  ```

  The size is that of the whole block, no longer of one tile. A kernel written
  with `foreach_block` / `mapreduce_block` runs unchanged, with one difference:
  tiles had their own storage, chunks share it, so a face scatter and an
  in-place stencil must run colour by colour (`face_pairs(s, d, color)`,
  `interior_cells(s, color)`). Gone with the type: `ThreadedCartesianTopology`,
  `ThreadedHaloBackend`, `tile_size`, `tile_coordinates`, `neighbor_tile_id`,
  the conversions between `LocalHaloArray` and `ThreadedHaloArray`, and the
  `threads=` keyword of `synchronize_halo!`, `halo_exchange!` and
  `boundary_condition!` (the halo refresh of one block has nothing to spread
  over threads). The benchmark `threaded_sync_variants.jl` is removed with the
  exchange it timed.
- **Breaking:** the tile layer is removed: an array is one block of storage
  and nothing takes a tile number. Gone: `tile_count`, `tile_parent`,
  `tile_foreach(f, u)`, `tile_mapreduce(f, op, u)`, and the tile argument of
  `CellRanges(u, t)`, `interior_view(u, t)`, `interior_to_global_index(u, t,
  I)`, `edge_view` / `ghost_view`, and of the metric helpers (`cell_volume(g,
  I, t)`, `face_area(g, d, I, t)`, …). A kernel is a block loop:

  ```julia
  # before
  tile_foreach(u) do t
      s, d = tile_parent(u, t), tile_parent(du, t)
      for I in interior_cells(CellRanges(u, t)) … end
  end
  # now
  foreach_block(du, u) do d, s
      for I in interior_cells(s) … end
  end
  ```

  By hand, the storage of an array is `parent(u)` and its ranges
  `CellRanges(u)`; the storage of a collection is `field_storages(state)`, the
  named tuple of its arrays, and `parent(s)` of a block is that same object. A coupled boundary condition implements the
  four-argument `apply_coupled_bc!(bc, state, side, dim)`: drop the trailing
  `tile` from the method and from its `edge_view` / `ghost_view` calls. The
  two methods of a thread backend are renamed and no longer exported:
  `HaloArrays.foreach_chunk(backend, f, itr)` and
  `HaloArrays.mapreduce_chunk(backend, f, op, itr)` (were `tile_foreach` /
  `tile_mapreduce`); they take the chunk numbers `1:n`, no longer any iterator.
- **Breaking:** names that only told three kinds of array apart are removed.
  The backend trait `halo_backend(u)` with `AbstractHaloBackend`,
  `LocalHaloBackend` and `MPIHaloBackend`: dispatch on the array type
  (`LocalHaloArray`, `HaloArray`). The abstract types
  `AbstractSerialHaloArray`, `AbstractDistributedHaloArray` (one subtype each;
  both arrays are `AbstractSingleHaloArray`s) and `AbstractCartesianTopology`
  (`CartesianTopology` is the topology).

### Changed

- Benchmark reference numbers: the threaded and Metal tables of
  `benchmark/README.md`, and the Performance table of the README, were
  re-measured on chunks (2026-12-24, median of three runs). The MPI tables are
  those of 2026-12-17.
- Examples, tutorials, benchmarks and the first pages of the manual use
  threads through `chunks=` on a `LocalHaloArray`, no longer a
  `ThreadedHaloArray`. Kernels that scatter over faces (the finite-volume and
  hydro examples, the two relativistic benchmarks) do it one face colour at a
  time, so one kernel is correct on one block, on chunks and on ranks;
  measured no slower serially (ideal hydro 128², 6 steps: 18.3 ms against
  21.7) and equal to the tiled array on threads (10.0 against 9.7 to 11.1 ms).
  `tutorials/threaded.jl` is rewritten around chunks. Benchmark options:
  `--chunks=n` replaces `--tile-dims`.
- `field_storages(u)` also takes a single array (its `parent`), and on a
  collection it is generated from the type like the storage of a block, which
  it now is: `parent(s) === field_storages(state)` inside `foreach_block`.
- Internal, no behaviour change: the union `_SingleBlock` is gone; code shared
  by `LocalHaloArray` and `HaloArray` is written on their supertype
  `AbstractSingleHaloArray`, the one spelling for "an array on one block", and
  the alias `HaloArrayField` is `AbstractHaloArray`. `FaceRanges(u)` is built
  from `CellRanges(u)`, site access reads its arrays from `field_storages`,
  and the leftovers of the tile layer are gone (`interior_range(u, t)`, the
  duplicate `_geo_ndims`, the block number passed to arrays).
- Internal, no behaviour change: places that asked small per-kind helper
  functions or tested a type inside one body are one method per kind of
  array. `CellRanges` (a single array, a collection), the HDF5 writer (a rank
  writes its block, a serial array its whole interior; the file is opened by
  one process or by the ranks of a communicator), the storage of the cell
  window of an array, the normalization of `boundary_condition=`, and the
  device synchronization of the KernelAbstractions extension. Removed
  duplicates: `_geometry_field_source`, `_interior_extent`, four `_spatial_*`
  forwarders.
- Internal: one function runs the chunks of an array (`_foreach_chunk`,
  `_mapreduce_chunk` on its loop description), used by the block loops and the
  chunked broadcast; `foreach_block` holds its own loop (the one-method
  `_foreach_block` layer is gone), `size` is defined per array kind
  (`_global_size` removed), and four forwarding helpers are inlined. The test
  files `test_local_threaded_reduction.jl` and `test_hdf5_local_threaded.jl`
  are `test_local_reduction.jl` and `test_hdf5_local.jl`. No behaviour change;
  a threaded block loop allocates about 250 B less per call.
- Internal: the checkerboard ranges are built from one rule, "the indices of
  one parity in a range", for cells and for faces alike; `FaceRanges` holds
  the `CellRanges` it follows from and `CellRanges` no longer stores the parity
  of its offset beside the offset. Same cells, same faces, same loop types and
  speed. The fields and type parameters of the two types changed (they are not
  part of the documented interface: read them through `interior_cells`,
  `interior_faces`, `unit_vector`).

## [0.20.0] — 2026-12-23

### Documentation
- Guide, *Choosing a layout for several components*: rewritten around field
  axes. A leading axis is the default for components read together, a trailing
  axis for bulk-dominated or one-component-at-a-time GPU loops, a
  `MultiHaloArray` for fields that are different things, static cells for one
  object with its own algebra. With measured costs, including the slower
  whole-array broadcast on a short leading axis.
- The manual teaches the block loop first. *Cell and face loops* is written on
  `foreach_block` throughout (cells, colours, `face_pairs`, several fields,
  `mapreduce_block`, geometry, GPU launches from a block), and the ranges and
  tile storage underneath are one closing section, *Ranges and storage by
  hand*. The guide, *Index spaces*, *Good habits* and the essentials list
  follow. No code change.
- The GPU examples (`heat/cpu_vs_gpu_2d.jl`, `heat/multigpu_mpi_2d.jl`, the
  three Metal lattice examples, `tutorials/gpu.jl`) launch their kernels from
  `foreach_block`: the block goes into the kernel and its window is the
  launch. The benchmarks `bench_cylindrical_threaded.jl`,
  `bench_relhydro_mu0_2d.jl` and the heat solver harness use block loops,
  with one method for every backend where there were two; timings unchanged.

### Added
- Field axes on `LocalHaloArray`: `leading_axes=` and `trailing_axes=` declare
  dimensions that index the components of a cell (`LocalHaloArray(Float64,
  (64, 64), 1; leading_axes=(16,))` is one array of size `(16, 64, 64)`). The
  positional size, the halo width and `boundary_condition=` list the grid
  dimensions only; a field axis has no ghosts and no boundary condition.
  `field_axes(u)` returns `(leading, trailing)`. The elements are numbers, so
  the array is a solver state. The cell loops are those of the grid:
  `CellRanges`, `interior_cells` and its colours, `FaceRanges`, `face_pairs`,
  `unit_vector`, `global_index` and the kernel windows have the dimensions of
  the grid on such an array and on its blocks, and one component is `s[m, I]`
  (leading) or `s[I, m]` (trailing). `sitevector(s, I)` reads all components
  of a cell as one static array and `siteview(d, I)` writes them, as on a
  collection, so one kernel runs on both; with several field axes the site has
  their shape, leading then trailing (`leading_axes=(3, 3)`: an `SMatrix{3,3}`) (16 components, flux difference:
  2.1 ns per component leading, 2.2 trailing, 5.7 on a collection).
  `field_axes(block)` gives the lengths in a kernel. `ThreadedHaloArray` and the MPI `HaloArray` take the same keywords (tiles and ranks divide the grid, each holds all components of its cells; the topology is that of the grid).
  `cell_geometry(u, axes)` of such an array is the geometry of its grid (one axis per grid dimension, plain fields), and
  `linear_cell_window(u)` / `linear_cell_window(block)` address a cell by the linear index of its first entry, with
  `sitevector(s, i)` / `siteview(d, i)` on that index; `linear_cell_window(ranges, data)` takes `field_axes=`.
  `sum`, `norm` and `dot` run over the leading axes and the first grid dimension as one contiguous run
  (3 components leading, 256²: `norm` 0.57 -> 0.13 ns per entry, the speed of a plain array).
  A `MultiHaloArray` of such fields is refused.
- `interior_view(block)`: the interior of a single-array block as one array,
  for work that is not cell by cell (a broadcast, a BLAS call, a reduction of
  Base) inside `foreach_block` / `mapreduce_block`.
- `PerBlock`: one value for each block of a block loop, for the state a kernel
  must not share with the blocks running beside it (a random number generator,
  a scratch buffer). `PerBlock(f, u)` builds one value per block of `u`;
  passed to `foreach_block` or `mapreduce_block` after the arrays, the kernel
  receives the value of its block, so such kernels need no tile number. The
  values persist between loops. `lattice/scalar_common.jl` and
  `lattice/su2_wilson_local_threaded_2d.jl` are written this way.
- `foreach_block` and `mapreduce_block` take a `CellGeometry` among their
  arguments and hand the kernel the geometry of the block: the same type, read
  with the storage index of the loop and no tile number
  (`cell_volume(g, I)`, `face_area(g, Dim(1), I)`, `cell_center(g, I)`,
  `g.r[I]`), on Local, threaded and MPI arrays alike. `examples/heat/geometry.jl`
  is written this way and no longer needs OhMyThreads.
- `eltype` of a `HaloBlock`: the element type of its cells, for a collection the
  common type of its fields, so a kernel can start an accumulator with
  `zero(eltype(b))`.
- The geometry of a block gives the loop regions of its block:
  `interior_cells(g[, color])`, `interior_faces(g, d[, color])`,
  `unit_vector(g, d)`, `global_index(g, I)`.
- `face_pairs(b, dim[, color])`: the faces along `dim` as pairs of cells,
  `for (IL, IR) in face_pairs(s, dim)`, in place of `interior_faces` followed
  by `IR = IL + unit_vector(s, dim)`. It takes a block, the geometry of a block
  or a `FaceRanges`. In a face loop over a multi-field state it costs nothing;
  on a single scalar array it measured 6 to 10% slower than the hand-written
  pair. `face_pair(window, J)` gives the same pair in a kernel launched once
  per face, from a `FaceWindow` or `FaceCheckerboard`.
- `face_area`, `face_distance`, `face_center` and `face_normal` take the
  direction as a number as well as a `Dim`, like `unit_vector` and
  `interior_faces` (`face_area(g, 1, I)`).

### Changed
- **Breaking:** `parent(siteview(x, I))` returns the arrays of the site as a
  tuple, one per component (for an array with field axes, that one array),
  whatever `x` was: a halo array, a collection, tile storage or a block. It
  returned `x` itself for a halo array or a collection. Site access is now
  written once on storage; a halo array is converted at the entry. The site of
  a single field and of a one-field collection holding it are the same view.
- **Breaking:** `LocalHaloArray`, `HaloArray` and `ThreadedHaloArray` have a new
  type parameter after the halo widths, the lengths of the field axes
  (`((), ())` without any). Code that writes out the type parameters by
  position must add it.
- A broadcast in place on CPU storage (`u .= u .+ dt .* du`, and every other
  one whose destination is also an operand) is about 1.3 times faster, twice
  for a single operand (256²: `u .= u .* s` 16.5 -> 8.9 µs, `u .= u .+ s .* v`
  16.6 -> 12.6 µs). Behind the block loop the compiler could not see that the
  destination and the operand are the same array and ran Base's loop
  unvectorised; the package now writes that loop itself and declares its
  iterations independent, which Base's handling of overlapping operands
  guarantees. Device storage keeps the broadcast of its array type.
- `rmul!`, `lmul!`, `axpy!` and `axpby!` are these broadcasts on every backend,
  at the speed of the loops they replace (the internal `_interior_map!` kernel
  is gone).
- `map!` on halo arrays is a broadcast (`dest .= f.(sources...)`): about 3.6
  times faster for two sources (256², 45 -> 12 µs), since Base's `map!` over
  views does not vectorise.
- **Breaking:** `map!` and a `mapreduce` over several arrays refuse arrays of
  different halo width with a `DimensionMismatch`, as `axpy!`, `axpby!` and
  `dot` already did. They were the last operations to accept them, through a
  second block loop kept for that alone. `==` still compares interiors whatever
  the widths, and `copyto!(interior_view(a), interior_view(b))` copies between
  two single-block arrays of different width.
- **Breaking:** a `MultiHaloArray` holds at most 32 arrays, counting those of
  fields that are collections; a larger one is refused at construction. Julia
  stops specialising tuples at that length, and a state of that many components
  is better one array anyway: with a component dimension of halo width 0
  (`LocalHaloArray(T, (n, nx, ny), (0, 1, 1))`), which is also a solver state,
  or with static cells (`SVector{n,T}`).
- The bulk operations (`fill!`, `copyto!`, `map!`, `rmul!`, `lmul!`, `axpy!`,
  `axpby!`, `fill_from_global_indices!`) and the local part of every reduction
  (`sum`, `mapreduce`, `dot`, `norm`, `any`, `all`, `==`) are block loops inside
  the package: each kernel takes its storage and its interior from a `HaloBlock`
  instead of a tile number, and they run through `foreach_block` itself, the
  only block loop in the package. Results and speed are unchanged; on a task-threaded
  array a call allocates about 190 B more (0 B on single-block and serial
  arrays, as before).
- One rule for every bulk operation on a collection: it is the operation on
  each of its fields (`fill!`, `map!` and broadcast now work like `axpy!`,
  `dot` and `norm` already did), and a field that is a collection does the same
  one level down. A single array runs one loop over its blocks, the same code
  for a single-block and a threaded array. Results are unchanged.
  On a threaded collection `fill!`, `map!` and a broadcast therefore start the
  thread backend once per field, where 0.16.2 to 0.19 started it once per call.
  This costs only with small tiles on the task backends (`ThreadsBackend`:
  ideal hydro step at 128² on 2×2 tiles 8.7 → 12.6 ms; no difference at 512²);
  `PolyesterBackend` has no start-up cost and is unaffected (6.8 and 6.1 ms),
  and is the backend to use for small tiles.
- **Breaking:** `mapreduce_block` is global, like `sum` and `mapreduce`: it
  applies `f` to every block and reduces the results over the tiles and, on an
  MPI `HaloArray`, over the ranks. It used to stop at the process. On MPI every
  rank must call it and every rank gets the same value; remove the
  `MPI.Allreduce` you applied to its result (with `+` the old code would now
  count every rank twice over). Results on `LocalHaloArray` and
  `ThreadedHaloArray` are unchanged. The examples lose their `across_ranks`
  helpers.

### Fixed
- `dot` on GPU storage threw "Scalar indexing is disallowed" for an array of
  two or more dimensions (and so did `cg!` and every solver built on it): the
  inner product of the two interior views fell back to a scalar loop. It is now
  one device reduction; `sum` and `norm` were not affected.
- `copyto!` between collections whose fields differ in type (element type or
  boundary conditions) no longer allocates (288 B for 4 fields, 15 kB for 31).
- Broadcast into a collection whose fields are collections no longer allocates
  (176 B to 6 kB per call before, depending on the backend).
- A collection whose fields are collections no longer allocates in `map!` with
  two or more sources (about 1 kB per call before), nor, on Julia 1.10 and
  depending on what had been compiled earlier, in `foreach_block`:
  `tile_parent` of a collection resolves the nesting from the type instead of
  calling itself on the sub-collections.
- A reduction with a combining function of your own (`mapreduce(f, op, u)`
  with an `op` other than `+`, `*`, `min`, `max`, `&`, `|`, `xor`, for example
  one that combines tuples) threw on an MPI `HaloArray` on ARM and PowerPC
  machines, where MPI.jl cannot register a user-defined operator. There the
  partial results of all ranks are now gathered and folded in rank order;
  x86 keeps the single `Allreduce`.

## [0.19.0] — 2026-12-17

### Removed
- **Breaking:** `ArrayOfHaloArray`, the collection that held its fields in an
  `AbstractArray` and addressed them by index, is removed. Write instead:
  - components used together at a cell (a vector, a matrix, the unknowns of one
    stencil): one halo array with static cells,
    `LocalHaloArray(SVector{4,Float32}, (nx, ny), 1; boundary_condition=:periodic)`;
  - separate fields, or the state of an OrdinaryDiffEq integrator, of a Krylov
    solver other than `cg!` or of a LinearSolve problem: a `MultiHaloArray`. `state[k]` returns field
    `k` like `state.name`, and `fields=ntuple(k -> Symbol(:f, k), n)` names any
    number of fields;
  - independent copies of one field (replicas): one more dimension of halo
    width 0, `LocalHaloArray(Float64, (nx, ny, R), (1, 1, 0); boundary_condition=:periodic)`.

  The manual has the comparison under *Choosing a layout for several
  components*. What existed only for the array-backed collection goes with it:
  - a field container with more than one axis (`U[a, b]`, a matrix-shaped
    `siteview`): `siteview` of a collection is always a vector, in field order;
    a matrix per cell is an `SMatrix` cell;
  - `gather_haloarray` returning one array with the field axes first, and
    `append_haloarray!` writing a collection as one HDF5 dataset with field
    axes: a `MultiHaloArray` gathers to a `NamedTuple` of arrays and is written
    as a group with one dataset per field, as before; an array with static
    cells gathers to, and is written as, one array of static cells;
  - reducing along one of several field axes (`sum(U; dims=2)` giving a smaller
    collection); reductions along dimensions are removed altogether, see below;
  - `similar(c, T, dims)` with another number of fields;
  - a field count that is not part of the collection's type, per-field boundary
    conditions passed as an array (`boundary_conditions=[...]`; a `MultiHaloArray` takes them as a
    `NamedTuple`), and `halo_width`, `tile_count`, `tile_size`,
    `tile_coordinates`, `neighbor_tile_id`, `CellRanges` and `FaceRanges` of a
    plain `Array` of halo arrays (pass one of the arrays, or the collection).
- **Breaking:** reductions along dimensions are removed: the `dims=` keyword
  of `sum`, `prod`, `maximum`, `minimum`, `extrema`, `any`, `all`, `count`,
  `mapreduce` on a halo array or a `MultiHaloArray`, `DimReductionPlan`,
  `reduce!` and `free!`. A call with `dims=` throws an `ArgumentError` that
  names the replacements:
  - gather, then reduce the `Array`:
    `A = gather_haloarray(u); is_root(u) && sum(A; dims=2)` (collective on MPI,
    the whole domain on the root);
  - or accumulate the profile into a small array per block in
    `mapreduce_block`, and `MPI.Allreduce` it over `communicator(u)`.

  The global reductions (`sum(u)`, `maximum(u)`, `mapreduce(f, op, u)`, `any`,
  `all`, `dot`, `norm`, `dots!`) are unchanged.
- **Breaking:** `MaybeHaloArray`, the wrapper around the result of a reduction
  along dimensions on MPI, is removed with everything defined on it (broadcast,
  indexing, `similar`/`copy`/`zero`, `dot`/`norm`, reductions, `swap!`,
  `rotate!`, `reflect!`, Adapt, `gather_haloarray`, `append_haloarray!`) and
  the unexported `HaloArrays.getdata`. `is_active` stays for halo arrays,
  collections and topologies (a `HaloArray` built on an inactive
  `CartesianTopology`). `gather_haloarray(u)` of an MPI `HaloArray` returns
  the `Array` on the root and `nothing` on the other ranks, as before.
  The benchmarks `reduction_plan.jl` and `reduce_save.jl` go with them.
- **Breaking:** a nested `MultiHaloArray` has one layout. A collection, flat
  or nested, has exactly one field axis over all its leaf fields in
  declaration order: `size(u) == (n_leaves, spatial...)`, `u[k]` is leaf `k`
  and `u[k, I...]` a cell of it. Before, a collection whose fields were
  collections with the same number of fields got a second field axis (a state
  `(c, w)` with 4 and 4 fields had size `(2, 4, nx, ny)`, with 4 and 6 fields
  `(10, nx, ny)`), so `ndims` depended on two field counts being equal. What
  changes, for a nested collection with equal field counts only:
  - `size`, `axes`, `ndims`, `eachindex`, `interior_size` and `storage_size`
    have one field axis (`(8, nx, ny)` above);
  - `u[outer, inner, I...]` becomes `u[k, I...]` with `k` counting the leaves
    in declaration order, and `u[k]` is leaf `k`, not the `k`-th
    sub-collection (use `u.c`, `u.w`);
  - `fill_from_global_indices!(f, u)` takes the values of `f(I)` in
    declaration order (all of `c`, then all of `w`), not interleaved;
  - `similar(u, T, dims)` takes `(n_leaves, spatial...)`.

  Flat collections and nested ones with different field counts are unchanged,
  and so are `u.c`, `similar`, `copy`, broadcast, `synchronize_halo!`,
  reductions, `gather_haloarray` (nested `NamedTuple`s) and HDF5 output
  (groups of groups) of a nested collection.
- **Breaking:** `MultiHaloArray` has four type parameters,
  `MultiHaloArray{T,D,S,C}`; the layout parameter and the unexported
  `HaloArrays.Stacked` and `HaloArrays.LeafAxis` are removed.
- **Breaking:** `field_shape` is removed: it is always `(n,)` now. The number
  of leaf fields is `size(u, 1)`; `length(siteview(u, I))` is the number of
  fields of a flat collection.
- **Breaking:** `FieldCollection` is no longer a name: `MultiHaloArray` is the
  collection type itself, not an alias, so dispatch on `MultiHaloArray` (or on
  `AbstractHaloCollection`).
- **Breaking:** `field_storages!` is removed. `field_storages(u)` returns the
  storages under the field names without allocating, and
  `tile_parent(u, t)` is what a loop uses.
- **Breaking:** `swap!`, and the `LinearAlgebra.rotate!` and
  `LinearAlgebra.reflect!` methods for halo arrays and collections, are
  removed; nothing in the package or its solvers used them. Write the update
  as a broadcast over the interior, with a copy where both outputs need both
  old values: `tmp .= x; x .= c .* x .+ s .* y; y .= c .* y .- conj(s) .* tmp`
  for a rotation, `tmp .= x; x .= y; y .= tmp` for a swap. Two arrays of a
  time stepper are swapped by exchanging the variables, `u, unew = unew, u`.
  `axpy!`, `axpby!`, `rmul!`, `lmul!`, `dot`, `norm` and `dots!` stay.
- **Breaking:** `HaloKrylovKit`, the LinearSolve algorithm that ran KrylovKit's
  linear solvers, is removed. Write `HaloGMRES()`, `HaloCG()` or
  `HaloBiCGStab()` instead of `HaloKrylovKit(:gmres)`, `(:cg)` or
  `(:bicgstab)`: the same matrix-free solve, with a cached workspace and
  preconditioning. KrylovKit itself still works on a halo array or a
  collection (`KrylovKit.linsolve`, `eigsolve`, `exponentiate` called
  directly); that extension now loads with `KrylovKit` alone, without
  LinearSolve. The two implicit reaction-diffusion examples use `HaloGMRES()`
  and print the same results; the `examples` environment no longer depends on
  KrylovKit.
- **Breaking:** `OhMyThreadsBackend` and its extension are removed, and with
  them the `scheduler=` keyword of `tile_foreach` / `tile_mapreduce`, which
  only that backend read. Use `ThreadsBackend()` (the default, also task
  based) or `PolyesterBackend()`. A backend of your own is still two methods,
  now without the keyword: `HaloArrays.tile_foreach(::MyBackend, f, itr)` and
  `HaloArrays.tile_mapreduce(::MyBackend, f, op, itr)`; one that wraps
  OhMyThreads is `tforeach(f, itr)` and `tmapreduce(f, op, itr)` in those two.
  OhMyThreads can still be used directly in a kernel over
  `1:tile_count(u)`.
- **Breaking:** the function-first forms with an explicit backend,
  `tile_foreach(f, backend, itr)` and `tile_mapreduce(f, op, backend, itr)`,
  are removed. Write `tile_foreach(u) do t … end` and
  `tile_mapreduce(op, u) do t … end` on the array, or the backend-first
  interface call `tile_foreach(backend, f, itr)`.
- **Breaking:** the three-argument site accessors `sitevector(u, I, tile)` and
  `siteview(u, I, tile)` (also on a `CellGeometry`) are removed: they looked
  the tile up at every access. Site access has three forms: on a collection of
  single-block fields `sitevector(u, I)`; on the storage of one tile
  `sitevector(tile_parent(u, t), I)`; on a block `sitevector(s, I)` inside
  `foreach_block`. Replace `siteview(u, I, t)` with
  `siteview(tile_parent(u, t), I)`, with `tile_parent(u, t)` taken once
  outside the loop. On a `ThreadedHaloArray`, `sitevector(u, I)` and an access
  through `siteview(u, I)` throw an `ArgumentError` as before, whose message
  now names the two forms to use. The metric helpers keep their tile argument
  (`cell_volume(g, I, tile)`), and are faster with it on a threaded geometry
  (34 to 0.5 ns per cell for a volume and a face area in 2-D).
- **Breaking:** `SiteView` has no dimension and no tile parameter: a site view
  is always a vector, `SiteView{T,C,I} <: AbstractVector{T}`.

### Changed
- `benchmark/README.md`: every reference number is measured again
  (2026-12-17, Apple M4 Max, the state that becomes 0.19.0) and no longer
  includes the trailing barrier of the old MPI timer. New references: the HDF5
  append to an existing file, the coloured sweeps of the GPU linear cell
  window. The README's performance table follows.
- Examples are written with block loops: one `foreach_block` /
  `mapreduce_block` kernel per stencil, flux loop and diagnostic, the same on
  `LocalHaloArray`, `ThreadedHaloArray` and MPI `HaloArray`, in place of
  per-backend method pairs, type tests and direct OhMyThreads loops over
  tiles (threading goes through the array's thread backend). Initial
  conditions use `fill_from_global_indices!`. `burgers_mpi_1d.jl` reuses the
  kernels of `burgers_1d.jl`. Results are unchanged.
- No example uses `ArrayOfHaloArray`. An SU(2) link is one `SVector{4,Float32}`
  cell and the two link directions are the fields of a `MultiHaloArray` (CPU
  and Metal; same output, the Metal sweep 1.6 to 1.9 times faster); the scalar
  heat bath stores its replicas along a third dimension of halo width 0; the
  acoustics state is a `MultiHaloArray` with fields `p` and `u`; the tutorials
  show static cells for vector and tensor fields.
- Internal: unused code is removed and duplicated methods are merged, with no
  change to the exported API. Unexported helpers that are gone:
  `HaloArrays.interior_face_range` (use `interior_faces(FaceRanges(u), dim)`),
  `HaloArrays.unwrap`, `HaloArrays.active`, `HaloArrays.inactive`,
  `HaloArrays.map_over_field`,
  `HaloArrays.face_side`, `HaloArrays.versors(u)` (`versors(Val(N))` stays),
  `halo_width(u, Dim(d))` (use `halo_width(u, d)`) and
  `HaloArrays.inactive_cartesian_topology(n::Int)`.
  Edge cases that changed with the merges: `interior_to_global_index` on a
  `LocalHaloArray` checks its index like the other array types (an index
  outside the block throws `BoundsError`); `storage_size(u, i)` with `i`
  beyond the dimensions throws on every array type; `edge_view`, `ghost_view`
  and `interior_to_global_index` on a `ThreadedHaloArray` without a tile throw
  an `ArgumentError` instead of a `MethodError`.

### Fixed
- `map(f, u)` and `map!(f, dest, u...)` on a `ThreadedHaloArray` threw a
  `MethodError`. `map!` is now one sweep over the tiles on the array's thread
  backend, with the fields of a `MultiHaloArray` inside each tile; on
  single-block arrays the result is unchanged.
- Benchmarks (`benchmark/`): the MPI timer stops its clock before the trailing
  `MPI.Barrier`, so MPI timings no longer include a barrier and are not
  comparable with earlier ones. The HDF5 cases time an append to an existing
  file and, separately, the first write; the
  ideal-hydro case times the steps only (`<backend>_steps`). The rank-local
  cases of `reductions.jl` run on rank 0 alone. `run_mpi.jl` launches any
  benchmark script with its options
  (`julia --project=benchmark benchmark/run_mpi.jl 4 reductions.jl --samples=20`).
  `threaded.jl`, the `--local-size` option, the `--owned-size` alias of
  `heat_solver_local_threaded.jl` and the `mod` variant of
  `gpu_linear_cell_window.jl` are removed.
- Examples: `tutorials/threaded.jl` computed a global index from a storage
  index (off by the halo width); the SU(2) Metal example seeds its random
  counter from the global cell index, like the φ⁴ one; the face-scatter kernel
  of `tutorials/gpu.jl` is now launched, once per colour; several comments said
  the opposite of the code (order of the split exchange, what CI runs).
  `examples/Project.toml` gains `StaticArrays`, and every documented command
  uses `--project=examples`: the root project cannot load OhMyThreads, HDF5 or
  OrdinaryDiffEq. `heat/local.jl` has a `main`, so the smoke test runs it.
- Examples: `prim_from_cons` of `finite_volume/relativistic_common.jl` boxed a
  variable captured by its residual closure (2800 B per call): the right-hand
  side at 400 cells goes from 2.25 ms and 4.1 MB to 0.054 ms and 0 B.
  `relativistic_hydro_cylindrical_1d.jl` takes the radius from the global
  index, so it is correct on tiles and ranks; the stiff reaction-diffusion
  examples ran a threaded state on one thread.

## [0.18.0] — 2026-12-16

### Added
- Every array takes a halo width per dimension, including width 0:
  `LocalHaloArray(Float64, (64, 64, 8), (2, 1, 0))`, and the same for
  `ThreadedHaloArray` and `HaloArray`. A dimension of width 0 has no ghost
  cells: the halo refresh fills nothing along it (tiles exchange nothing and
  MPI ranks post no message across it) and its boundary condition is not used. Cell loops, broadcast, reductions (also along `dims`),
  gather, HDF5 output, collections, block loops, kernel windows and GPU storage
  work with any widths. A boundary rule receives distances up to the width of
  its own dimension.
- `foreach_block(f, arrays...)`: run a kernel once per block, passing one
  `HaloBlock` per array. A block is the storage of one tile (or of the whole
  Local or MPI array) together with its ranges, so a kernel no longer fetches
  `tile_parent`, builds `CellRanges(u, t)` / `FaceRanges(u)` or handles a tile
  number: `interior_cells(b)`, `interior_faces(b, d)`, `unit_vector(b, d)`,
  `b[I]`, `sitevector(b, I)`, `siteview(b, I)`, `b.field`, `eachfield(b)`,
  `global_index(b, I)`. The block also gives the checkerboard colours and the
  GPU kernel windows (`interior_cell_window(b[, color])`,
  `interior_face_window(b, d[, color])`, `linear_cell_window(b[, color])`),
  and can be passed into a KernelAbstractions kernel as it is. Arrays that do
  not lay out their cells alike (block size, halo width, tiling, thread
  backend) are refused. `mapreduce_block(f, op, arrays...)` reduces over the
  blocks of this process. Speed equals the hand-written `tile_parent` loop:
  2-D face scatter of 4 fields at 1024², 8 tiles, 2.52 ms against 2.54 ms, and
  11.1 ms for the three-argument accessors.

### Changed
- `FaceRanges(u)` no longer throws on an array without ghost cells. A face
  loop needs halo width 1 or more along its own dimension only:
  `interior_faces(ranges, dim)` and `interior_face_window(ranges, dim)` throw
  for a dimension of width 0 and work for the others.
- **Breaking:** `halo_width(u)` returns a tuple with one width per dimension,
  `(2, 2)` where it returned `2`; `halo_width(u, d)` is the width of dimension
  `d`. Code that did arithmetic with the width either broadcasts
  (`Tuple(I) .- halo_width(u)`) or names the dimension
  (`i - halo_width(u, 1)`). The constructors take the halo as one number, as
  before, or as a tuple with one width per dimension:
  `LocalHaloArray(Float64, (64, 64), (1, 1))`.
- **Breaking:** `sitevector` and `siteview` take one level of fields. A state
  whose fields are themselves collections (`u = MultiHaloArray((; c, w))` with
  `c`, `w` collections) is refused with an `ArgumentError`; take the
  sub-collection first: `sitevector(u.c, I)`, `siteview(du.w, I) .-= F`, on
  tile storage `sitevector(tile_parent(u, t).c, I)`, and on a block
  `sitevector(b.c, I)`. A site is then one
  component per field, in field order, on the state and on its tile storage
  alike (the two used to order the components of a stacked nested collection
  differently). Nested states are unchanged everywhere else: broadcast,
  reductions, `synchronize_halo!`, indexing, time steppers.

### Fixed
- `sitevector` and `siteview` broke down on states of more than 32 fields:
  Base stops specialising tuple operations above 32 elements, and the
  accessors walked the field tuple. At 33 fields a site read took 1 µs and
  1.1 kB, a site write 41 µs and 38 kB, per cell (on tile storage the write
  already at 32 fields). A site is now the tuple of its field arrays, built
  with a field walk that has no length limit, and every site operation is
  ordinary code on that tuple: at 33 fields a read takes 5 ns and a write
  9 ns, with no allocation. The same code serves single arrays, collections,
  tile storage and GPU kernels (checked on Metal at 33 fields); speed at small
  field counts is unchanged.
- The same limit in the rest of the collection code. `tile_parent` of a
  collection of 32 or more fields returned an abstract type, so a tile loop
  written the recommended way (`s, d = tile_parent(u, t), tile_parent(du, t)`)
  dispatched at run time on every access: a 33-field right-hand side cost
  about 800 ns and 3.6 kB per cell. Above 32 fields broadcast and `axpy!`
  allocated 36 kB per call, `fill!`, `copyto!`, `synchronize_halo!`, `dot`,
  `norm` and `sum` 0.5 to 1.1 kB. Every walk over the fields of a collection
  (`tile_parent`, the bulk operations, the reductions, `all`/`any`, `copy`)
  now writes one call per field for any field count, and none of them
  allocates at 33 or 48 fields.

## [0.17.2] — 2026-12-11

### Fixed
- Broadcast on a `MultiHaloArray` of four or more fields allocated, growing
  quadratically with the field count: `@. u1 = u + dt * du` took 96 B for 4
  fields, 992 B for 11 and 2352 B for 16 on single-block fields, and 640 B /
  7.4 kB / 18.7 kB on threaded fields, per call and independent of the grid
  size. The field walk is now written out per field and allocates nothing for
  any number of fields.
- A broadcast assignment into a site, `siteview(du, I) .-= F`, was slow on a
  collection: each component write searched the field tuple at run time, about
  n² comparisons per site for n fields. A face scatter on the halo arrays
  themselves cost 233 ns per cell with 11 fields in 2-D (476 in 3-D) and 25
  (42) with 4 fields. The assignment is now written out as one store per
  field whenever the field count is part of the type (tuple-backed
  collections, single arrays, tile storage): 115 (173) and 6.5 (12) ns per
  cell, the same as per-field stores written by hand. A collection whose
  fields are held in an `Array`, and matrix-shaped sites, keep the generic
  loop. Checked in a Metal kernel for 1 to 16 fields. On a threaded collection, take `tile_parent(u, t)` once per tile as
  before: the tile lookup is a separate cost.

## [0.17.1] — 2026-12-10

### Added
- `global_cell_index(region, J)`: the global index of a kernel work item's cell,
  for `CellWindow`, `CellCheckerboard` and `LinearCellWindow`. It is the same on
  every tile and MPI rank, so a position-dependent coefficient or the counter of
  a counter-based random number generator no longer depends on the
  decomposition. `cell_coordinates(w, J)` gives the storage coordinates of the
  cell for a `LinearCellWindow`. The `index_type` of a `LinearCellWindow` must
  therefore hold the global index of the block's last cell as well as
  `length(data)` (an `ArgumentError` otherwise); unsigned types keep working.
- `CellRanges` and the three cell windows store `global_offset`, the global
  index minus the storage coordinate. The positional constructors of
  `CellWindow` and `CellCheckerboard` still work and give a zero offset; code
  that compares a window from `interior_cell_window` with a hand-built one must
  now pass the offset.

### Changed
- The lattice example `phi4_metal_philox_2d.jl` takes its random-number counter
  from `global_cell_index`.
- Documentation: mark closures in kernel bodies `@inline` (a non-inlined
  neighbour-sum closure made an O(4) sweep 7 times slower on an A100).

## [0.17.0] — 2026-12-09

### Removed
- **Breaking:** `accumulate_flux_divergence!` is removed, with its `read` /
  `scatter!` hooks and its `do`-block form. The conservative flux update is an
  explicit face loop over `sitevector` / `siteview`, which needs no hand-written
  per-field accessors and is the same on every backend.

  Before:

  ```julia
  conserved_cell(d, I) = SVector(d.Mx[I], d.My[I], d.E[I])
  add_conserved!(d, I, s, U) = (d.Mx[I] += s * U[1]; d.My[I] += s * U[2]; d.E[I] += s * U[3]; d)

  accumulate_flux_divergence!(field_storages(du), field_storages(u), FaceRanges(u), dim, inv(dx),
      flux, conserved_cell, add_conserved!)
  ```

  After:

  ```julia
  fr = FaceRanges(u)
  tile_foreach(u) do t
      s, d = tile_parent(u, t), tile_parent(du, t)      # the tile, looked up once
      e, scale = unit_vector(fr, dim), inv(dx)
      @inbounds for IL in interior_faces(fr, dim)
          IR = IL + e
          F  = scale * flux(sitevector(s, IL), sitevector(s, IR))
          siteview(d, IL) .-= F
          siteview(d, IR) .+= F
      end
  end
  ```

  A single-field update `accumulate_flux_divergence!(parent(du), parent(u), fr,
  dim, inv(dx), flux)` is the same loop; there `sitevector(s, IL)` is an
  `SVector{1}`, or index the arrays directly, `d[IL] -= F; d[IR] += F`. The
  relativistic hydro examples, the ideal hydro example (`examples/hydro/`) and
  the two benchmarks (`bench_relhydro_mu0_2d.jl`, `bench_cylindrical_threaded.jl`)
  use the loop and no longer define `conserved_cell` / `add_conserved!`.

### Added
- `sitevector` and `siteview` accept the storage of one tile, as
  `tile_parent(state, t)` returns it: a padded array, or a tuple or `NamedTuple`
  of them, nested like the collection. A tile loop resolves the tile once,

  ```julia
  tile_foreach(u) do t
      s, d = tile_parent(u, t), tile_parent(du, t)
      @inbounds for IL in interior_faces(fr, dim)
          IR = IL + e
          F  = scale * flux(sitevector(s, IL), sitevector(s, IR))
          siteview(d, IL) .-= F
          siteview(d, IR) .+= F
      end
  end
  ```

  and runs as fast as hand-written per-field reads and stores. The
  three-argument forms `sitevector(u, I, t)` / `siteview(du, I, t)` are
  unchanged, but on a `ThreadedHaloArray` collection they look the tile up at
  every access, which the compiler cannot hoist out of a loop that also writes.
  2-D relativistic hydro step at 1024², 8 tiles (M4 Max, 8 threads): 63 ms with
  the three-argument forms, 22.6 ms with the tile-storage forms, 23.5 ms with
  the hand-written `accumulate_flux_divergence!` hooks; serial 163 / 154 /
  160 ms. The tile storage of an `Array`-backed `ArrayOfHaloArray` (an array of
  arrays, a runtime field count) is refused with an `ArgumentError`.
- On tile storage, `sitevector` and `siteview` also accept a linear storage
  index (`cell_linear_index` of a `LinearCellWindow`), with neighbours at
  `i ± cell_strides(w)[d]`: one offset per cell for all fields. In a Metal
  kernel for an O(4) checkerboard Metropolis sweep in 3-D this matches
  hand-written per-field access; the `CartesianIndex` form, where every field
  converts its own index, was 1.4 to 1.5 times slower.

### Fixed
- `examples/heat/RUNNING_ON_LEONARDO.md`: the run commands now export
  `HALO_BACKEND=cuda`. The example defaults to the CPU backend, so the commands
  as written ran on the CPU and still printed `OK`. The recipe was re-run on
  CINECA Leonardo on 2026-12-03 from a fresh clone and depot (0.16.2, Julia
  1.12.6, CUDA.jl 6.4.1; 1 and 4× A100, same norms as the CPU reference), and
  the prose about a batch script is replaced by a script matching the 4-GPU
  batch job that ran.

## [0.16.2] — 2026-11-24

### Added
- `tile_foreach(f, state)` and `tile_mapreduce(f, op, state)` accept a
  collection (`MultiHaloArray`, `ArrayOfHaloArray`): the fields share one
  decomposition, so the kernel runs once per tile on the collection's thread
  backend and reads every field of the tile through `tile_parent(state, tile)`.
  A multi-field kernel no longer has to name a threading package. The ideal
  hydro example uses it instead of a hard-wired `OhMyThreads.tforeach`, so its
  right-hand side follows `thread_backend=` (with `PolyesterBackend` the
  128² run went from 354 ms, the two thread pools fighting, to 8.6 ms).

### Changed
- `fill!` and broadcast on a collection of threaded fields are **one tile
  sweep** with the fields inside each tile, instead of one sweep per field: a
  state of n fields starts the thread backend once per operation, not n times.
  On a four-field 128² state in 2×2 tiles with the default `ThreadsBackend`
  (8 threads, M4 Max): `fill!` 60 → 22 µs and 5.3 → 1.9 KB, `w .= u .+ a .* du`
  59 → 19 µs; a six-step ideal-hydro run 15.1 → 11.0 ms. Single arrays and
  collections of single-block fields give the same results as before. On
  threaded fields a field-count mismatch at any nesting level is reported
  before any cell is written.
- The fields of a collection must share their **thread backend**, and nested
  collections their **tiling**: `MultiHaloArray((; a, b))` with `a` on
  `ThreadsBackend` and `b` on `SerialBackend` is an `ArgumentError`, and an
  `ArrayOfHaloArray` of two states with different tile grids a
  `DimensionMismatch` (direct fields already had to share the tiling; nested
  ones were not compared). One sweep has one tiling and runs on one backend.
  `thread_backend(state)` returns it for a collection.

### Fixed
- Broadcast on a collection whose fields have different types (per-field
  boundary conditions, for instance) allocated on every call, on every backend
  (544 bytes for two `LocalHaloArray` fields): the field loop indexed the
  field tuple at run time. The fields are walked statically now and the
  broadcast is allocation-free.

## [0.16.1] — 2026-11-06

### Fixed
- `synchronize_halo!`, `halo_exchange!` and `boundary_condition!` on a
  collection could allocate on every call (384 bytes for a ten-field
  `MultiHaloArray`), depending on how they were first compiled: the per-field
  loop did not specialise on its function argument, so once inference had
  widened it (for instance after a first call from inside a two-argument
  `foreach` closure) every call went through a dynamic `foreach` that boxed the
  collection and its field tuple. The loop is specialised and unrolled over the
  field tuple now, allocation-free however it was first compiled.

## [0.16.0] — 2026-11-05

### Added
- Three manual pages: *Index spaces* (global, interior, storage, launch and
  tile coordinates, which function takes which, the conversions, the accepted
  and refused indexing forms), *Cell and face loops* (`CellRanges`,
  `FaceRanges`, the cell and face checkerboard colours and why one is global
  and the other local, every kernel window and the linear windows) and *Good
  habits* (the conventions that keep one code running on every backend).
  `interior_to_global_index` has a generic docstring (only the threaded
  method had one); the
  `accumulate_flux_divergence!` docstring no longer claims to skip the ghost
  side of a boundary face (it scatters onto both cells; the ghost write is
  harmless).
- `storage=` on every constructor: `LocalHaloArray(Float32, dims, h;
  storage=CUDA.zeros)` allocates the padded block through
  `storage(T, sizes...)` (`zeros` by default), and the same keyword on
  `ThreadedHaloArray`, the MPI `HaloArray` (its exchange buffers follow the
  storage), `MultiHaloArray` and `ArrayOfHaloArray` places every tile or field
  there. It replaces the `storage=` that only the local `ArrayOfHaloArray`
  form had.

- The rule contract for boundary conditions: a condition is callable as
  `bc(u, k)` and returns one ghost cell's value, `u` a `FaceCells` accessor
  (`u(j)` the interior cell `j` in from the wall, `far(u)` the same from the
  opposite wall, `global_index(u)` the ghost cell's global index) and `k` the
  ghost cell's distance from the wall. The built-ins are one line each; a
  custom condition is a type with one call method, or a bare function
  `(u, k) -> value` in the condition tuple (wrapped as `FunctionBC`). The
  copy conditions (`Periodic`, `Repeating`, `Mirror`) return the source cell
  as it is — a copy, so a `BigFloat` field keeps its precision whatever the
  current default; `Extrapolation` lowers to a `Stencil` in
  `prepare_boundary(bc, ::FaceGeometry)` (weighted interior cells per ghost
  layer, built once per face); every other rule is called as it is. One method
  runs on the CPU, in a kernel on GPU storage, per tile and on MPI physical
  faces.
- On GPU storage, `synchronize_halo!` fills every rule face of a block in
  **one launch**: the KernelAbstractions extension scans the prepared faces
  (`FaceGeometry` + prepared rule) in a single kernel and applies each face's
  stencil or custom rule — any mix of conditions, `NoBoundaryCondition` and
  exchange faces skipped, on `LocalHaloArray` and on the physical faces of an
  MPI `HaloArray`; it replaces the all-periodic kernel of 0.16's extension
  draft (#97), which it outperforms. Metal, 48⁴ Float32: 0.057 ms per
  refresh all-periodic, 0.059 with mixed conditions (halo 2: 0.108), 128³:
  0.011 ms, vs 0.06–0.17 ms with one launch per face; bit-identical to the
  CPU.
- `HaloArraysKernelAbstractionsExt` (loads with KernelAbstractions and
  GPUArraysCore, i.e. with any GPU array package): the face copies of
  `synchronize_halo!` on GPU storage run as kernels instead
  of broadcasts on views — one kernel per slab for the exchange-buffer
  pack/unpack and for mixed boundary conditions, one fused kernel for an
  all-periodic `LocalHaloArray`. A refresh of a 48⁴ Float32 block on Metal goes
  from 0.17 ms to 0.06 ms (halo 2: 0.37 → 0.11 ms), bit-identical. CPU storage,
  and any run without the extension, keep the previous broadcasts.
- `adapt` moves the boundary conditions with the halo array: a `FunctionBC`
  adapts its captures (`Adapt.adapt_structure(to, ::FunctionBC)`), so a rule
  that reads a lookup table or an inflow profile stored in an array runs in
  the GPU fill kernel — the table captured on the host moves to the device
  with `adapt(CuArray, u)`, a device table captured directly is converted to
  its kernel form at launch. The built-in conditions hold no arrays and are
  unchanged; a custom rule type with array fields defines its own
  `Adapt.adapt_structure` method.

### Changed
- One constructor per collection family. `MultiHaloArray(FT, T, geometry,
  halo[, topology]; fields, boundary_condition | boundary_conditions,
  kwargs...)` and `ArrayOfHaloArray(FT, T, field_shape, geometry, halo[,
  topology]; …)` (or `boundary_conditions` alone, whose size is the field
  shape) resolve the conditions and map the backend's own constructor
  `FT(T, geometry, halo[, topology]; boundary_condition=bc, kwargs...)` over
  them; the topology and every other keyword (`dims`, `thread_backend`,
  `storage`) pass through. The nine `MultiHaloArray` and eleven
  `ArrayOfHaloArray` per-backend methods, the four `_make_field` helpers and
  the private local field builder are gone; the `field_shape` form now works
  for MPI fields too. `HaloArray` keeps the data form, the topology form, the
  inferred-topology form and the `Float64` forwarder: the positional
  boundary-condition forms `HaloArray(T, dims, halo, topology, bc)` and
  `HaloArray(T, dims, halo, bc)` are removed (use `boundary_condition=`).
  Integer arguments (`Int32` dims, `Int8` halo) are normalized everywhere.

- Every reduction is written once: the local part (per tile) followed by
  `_global(r, op, communicator(u))`, which is the identity on the serial
  backends and one `Allreduce` on an MPI `HaloArray`. The eleven
  `HaloArray`-specific copies in `mpi_support.jl` (`mapreduce`, the folds,
  `any`/`all`/`==`, `dot`/`norm`/`sum`, `dots!`) are gone; the `zip` forms are
  one method. `dot` and `norm` on a multi-field state combine across ranks
  **once** (they did one `Allreduce` per field), so a Krylov inner product on
  a collection is one collective.
- The MPI exchange keeps one request per face and direction (`HaloCommState`
  is two `UnsafeMultiRequest`s): the blocking exchange waits on all slots, the
  split exchange on one face's slot, which MPI.jl's multi-request items make
  directly waitable. The parallel per-face request vectors, the state-tuple
  shims and the `*_unsafe!` layer are gone; the exchange is four per-face
  steps (`_pack_face!`, `_post_face!`, `_unpack_face!`, `_finish_face!`) and
  three drivers. `_has_neighbor` is the one place that knows `PROC_NULL`.
- The in-place BLAS-1 updates are one kernel: `_interior_map!(f, dest, rng[, src])`
  (a contiguous `@simd` loop on a dense `Array` parent, a broadcast over the
  interior views on anything else) and its two-output form `_interior_map2!`;
  `rmul!`/`lmul!`/`axpy!`/`axpby!`/`swap!`/`rotate!`/`reflect!` are one
  closure each instead of twelve hand-written loops and fallbacks, at the same
  speed (256³: identical timings) and allocation-free. `lmul!(s, x)` now
  multiplies on the left (it was `rmul!`, wrong for a non-commutative cell
  type). Tested on device storage (JLArrays) against the CPU.
- `LocalHaloArray` and `HaloArray` are the two single-block kinds
  (`_SingleBlock`, one alias instead of three spellings): `interior_view`,
  `edge_view`/`ghost_view`, scalar indexing and `show` are written once on
  the union (the MPI kind adds its warning, error text and topology line
  through three one-line hooks); `ghost_origin` is one method for every
  single kind and threaded tile; `halo_width(u)` one instance method. Gone:
  the duplicated `versors`/`map`, `full_range`, `full_tile_size`, the
  tile-first `boundary_condition!(t, tile, side, dim)` nothing called.
  `HaloArray`'s `show` uses the `LocalHaloArray` wording.

- **Breaking:** `FunctionBC(f)` takes the per-cell rule `f(u, k) -> value`
  instead of the slab function `f(ghost, edge, side, dim, hw, origin)`. The
  slab form had no GPU kernel and duplicated what a rule expresses in one line
  (`(u, k) -> 2g - u(0)` for a Dirichlet wall, `(u, k) -> value(Tuple(global_index(u)))`
  for a position-dependent one); `grid.jl`'s axis continuation and the DG
  example are converted.
- `Mirror`, `Repeating`, `Extrapolation` and (on `LocalHaloArray`) `Periodic`
  are implemented as stencils (one traversal of the face per condition) instead
  of broadcasts on reversed / sliced views; same values, integer-exact
  extrapolation weights. The weights are computed from binomials with overflow
  checking (the previous product form overflowed for high orders). The slab
  helpers `_reflect_into!`, `_repeating_into!`, `_extrapolate_into!` and
  `_band_view` are gone (internal).
- **Breaking:** the extrapolation order is a type parameter,
  `Extrapolation{order}` (`Extrapolation(order)` still constructs it; the
  `order` field is gone): the stencil it lowers to is sized at compile time,
  for any order. Conditions of different orders in one `ArrayOfHaloArray` are
  different types (unlike the two `Mirror` parities).

### Removed
- Every deprecated spelling, all silent since their replacement arrived:
  `LocalMultiHaloArray` / `ThreadedMultiHaloArray` (use
  `MultiHaloArray(LocalHaloArray, …)` / `MultiHaloArray(ThreadedHaloArray, …)`);
  `halo_exchange_threads!` / `boundary_condition_threads!` /
  `synchronize_halo_threads!` (the `threads=true` keyword);
  `mapreduce_haloarray_dims(f, op, u, dims)` (`mapreduce(f, op, u; dims)`);
  `global_size(u)` and the fallback that let a downstream type define it
  instead of `_global_size` (`size(u)` is global on every kind; on an inactive
  `MaybeHaloArray` use `size(parent(u))`); the grid accessors with the
  coordinate system as first argument, `cell_center(system, g, …)` and six
  siblings from 0.10 (the geometry carries its system); the pre-0.3
  four-argument `apply_coupled_bc!(bc, state, side, dim)` form and the
  `applicable` router in front of the user's method — a coupled condition
  defines the one `tile`-generic method, and a missing one is a `MethodError`.
- Uncalled definitions: `@maybe_delegate`, `apply_if_active`, `to_tuple`,
  `active_fields`, the one-argument `similar(::Broadcasted)` on the halo
  styles (Base always passes the element type), and the hand-written
  `size(u, i)`, `axes(u, i)`, `length`, `ndims`, `eltype` that repeated
  Base's `AbstractArray` defaults on the single kinds, the collections and
  `MaybeHaloArray`.

### Fixed
- Posting a halo exchange while a split exchange is in flight on the same
  `HaloArray` (`start_halo_exchange!` without `finish_halo_exchange!`) is an
  `ArgumentError`; the blocking and the split exchange share request slots, and
  the second post overwrote live handles.
- The boundary fill on an empty block (a zero-extent rank of an uneven
  decomposition) is a no-op: the face normal to the empty dimension has a
  ghost layer in storage but no interior, and `FaceGeometry` gives it an
  empty ghost range (it was a nonempty range with zero interior cells, so the
  rule's cell requirement threw). `ghost_origin` no longer bounds-checks the
  block either; on a `ThreadedHaloArray` its tile argument is required (the
  first tile's origin silently stood in for a missing one).
- `mapreduce`/`mapfoldl`/`mapfoldr` over a single array zipped with a
  collection is an `ArgumentError`, like `dot`; it reached Base's
  materializing multi-array fallback.
- The `getindex` and `setindex!` local-only warnings on an MPI `HaloArray`
  each warn once (they shared one `maxlog=1` site, so only the first ever did).
- `eachindex(u)` on an MPI `HaloArray` is the global index block this rank
  owns, so `for I in eachindex(u); u[I]` is valid on every rank. It gave the
  interior view's 1-based indices: correct on rank 0 only, an "index not
  owned" error (or, with a split along another dimension, the wrong cell) on
  the others. The serial kinds already returned the global interior.
- Scalar indexing of a `LocalHaloArray` (`u[i, j]`, `u[i, j] = v`) allocated
  80 bytes per access through a boxed `Union{Nothing, Tuple}` splat; it is
  allocation-free now. This is the path every broadcast with a plain array and
  every generic Base fallback takes.
- `copyto!` between collections of different element types (a `Float32` copy
  of a `Float64` state) required identical types and fell to Base's
  cell-by-cell fallback (scalar indexing, rank-local under MPI); any pair of
  collections with the same fields works now.
- The reductions (`mapreduce`, `mapfoldl`/`mapfoldr`, `any`, `all`) accept any
  callable as the reducer, not only a `Function`: a callable struct used to
  reach Base's generic methods, rank-local under MPI and scalar-indexed on GPU
  storage.
- `dot` between a single halo array and a collection is an `ArgumentError`
  instead of Base's generic `dot`, which was rank-local and silently returned a
  number whenever the lengths agreed.
- `dot` on array-valued cells goes through `LinearAlgebra.dot` (allocation-free)
  instead of a two-iterator `mapreduce` that allocated per cell.

- MPI `HaloArray` on GPU storage: the sends read device memory directly, and
  nothing ordered them after the asynchronous pack copies. The exchange now
  packs every face first, synchronizes the device (through the extension; a
  no-op on the CPU) and only then posts the sends.
- `LocalHaloArray` rejects a periodic dimension with fewer interior cells than
  the halo width (`ArgumentError`): the periodic "edge" would reach into the
  ghosts, so the fill read what it wrote (order-dependent on the CPU, a race in
  a kernel).

## [0.15.0] — 2026-11-03

### Added
- `LinearCellWindow` with `linear_cell_window`, `cell_linear_index`,
  `is_cell_linear_index_inbounds` and `cell_strides`: launch metadata for GPU
  cell kernels that address the storage by linear index (`Int32` by default),
  so a stencil reads its neighbours at `i ± sμ` with one add each instead of
  redoing the Cartesian→linear conversion for every `x[I + eμ]`. Same regions,
  compressed colored launch and global parity per tile as `interior_cell_window`.
  Measured on Metal (48⁴, Float32): colored Metropolis 2.1×, force kernel 1.4×,
  bit-identical results.
- `benchmark/gpu_linear_cell_window.jl`: Cartesian vs linear addressing and
  `mod` vs `& 1`, Metal or CUDA, 2D–4D, with a bit-identity check.

### Changed
- `cell_index(::CellCheckerboard)` computes the parity shift with `& 1`
  instead of `mod(·, 2)` (identical for every signed `Int`): 1.45× on a Metal
  colored kernel, no API change.

## [0.14.0] — 2026-10-30

### Changed
- **Breaking:** the even and odd wall reflections are one boundary condition,
  `Mirror(sign)`, with the parity as an `Int8` field (`+1` even, `-1` odd)
  instead of the two singleton types `Reflecting` and `Antireflecting`. The two
  names remain as constructors returning `Mirror(1)` and `Mirror(-1)`, the
  symbols `:reflecting`/`:antireflecting` map to them, and `to_bc` also accepts
  the bare names, so existing calls are unchanged. Only code that used the names
  as types breaks: replace `isa Reflecting` by `=== Reflecting()` or `isa Mirror`.
  Reason: the boundary condition is a type parameter of every halo array, so a
  collection mixing both parities (the components of a vector or tensor at a
  symmetry axis) had an abstract field container and `synchronize_halo!`
  dispatched at run time once per field, 16 bytes and ~70 ns each. With one type
  for both parities the container is concrete and the refresh is static and
  allocation-free (310 µs → 68 µs and 4000 → 0 allocations on a 10×400
  `ArrayOfHaloArray`).

### Added
- `Mirror(sign)`, exported, with a docstring; `Reflecting()` and
  `Antireflecting()` documented as its two constructors.
- `Extrapolation(order = 1)`: polynomial extrapolation into the ghost cells.
  Each ghost cell takes the value of the degree-`order` polynomial through the
  `order + 1` interior cells nearest the wall (Lagrange weights, integers at the
  cell positions, so integer arrays are exact); `Extrapolation(0)` is
  `Repeating`. Works on every backend; the interior, or the tile, must hold
  `order + 1` cells along that dimension. Symbol `:extrapolating` for the linear
  case.

## [0.13.0] — 2026-10-26

### Changed
- **Breaking:** the Krylov.jl path is gone. `HaloKrylov(:method)` and the
  `init_cacheval` hook that built Krylov.jl's workspace on a halo array are
  removed, and `Krylov` is no longer a weak dependency; the LinearSolve
  extension now activates on `LinearSolve` alone. The hook was a workaround for
  Krylov.jl's `S(undef, n)` allocations, only ever worked for 1-D states, and
  was ambiguous with LinearSolve's own `KrylovJL` methods on an N-D state.
  Replace `HaloKrylov(:gmres)` with `HaloGMRES()` (or `HaloCG()`, …), or with
  the new `HaloKrylovKit(:gmres)`.

### Added
- `HaloKrylovKit(method = :gmres; kwargs...)` (`:gmres`, `:cg`, `:bicgstab`): a
  LinearSolve algorithm backed by KrylovKit.jl, in a new extension active with
  `LinearSolve` + `KrylovKit`. KrylovKit is VectorInterface-generic, so a halo
  array of any dimensionality or a field collection is its vector as-is; the
  operator is applied through `mul!`, so OrdinaryDiffEq's matrix-free `W`
  operator works (LinearSolve's own `KrylovKitJL` calls the operator, which `W`
  is not). `kwargs` go to the KrylovKit algorithm; `tol`/`maxiter` come from
  LinearSolve's tolerances. No preconditioning (a non-identity `Pl`/`Pr` throws).
- The `_check_batched_rhs_support` opt-out is scoped to the package's own
  algorithms (it was declared on every `AbstractKrylovSubspaceMethod`), and the
  one-time "tolerance update not implemented" warning OrdinaryDiffEq logged for
  them is silenced (tolerances were already honoured through the cache).

- `HaloGMRES` and `HaloBiCGStab` accept a right preconditioner `Pr` (LinearSolve
  convention: `Pl⁻¹ A Pr⁻¹ y = Pl⁻¹ b`, `x = Pr⁻¹ y`), alone or together with
  `Pl`. With `Pr` only the monitored residual is the true residual. `HaloCG`
  still takes `Pl` only and `HaloMINRES` neither; both throw on an unsupported
  preconditioner instead of ignoring it.
- `gmres!`/`fgmres!` and `HaloGMRES`/`HaloFGMRES` take `orth = :auto | :mgs |
  :cgs2`. `:cgs2` is classical Gram–Schmidt applied twice: the `j` inner products
  of an Arnoldi step go through `dots!`, so a step costs three global reductions
  instead of `j + 1`, at twice the local orthogonalisation work. `:auto` is
  `:cgs2` on a distributed `HaloArray` and `:mgs` elsewhere.
- `dots!(h, V, w, j)`: the inner products of `w` with `V[1:j]` in one global
  reduction (one `Allreduce` of `j` numbers on a distributed `HaloArray`; the
  local/threaded backends reduce locally as `dot` does). The primitive for
  classical Gram–Schmidt in GMRES.
- `HaloArrays.Krylov`: the matrix-free solvers behind `HaloCG`/`HaloMINRES`/
  `HaloBiCGStab`/`HaloGMRES`/`HaloFGMRES` now live in the package as
  `cg!`/`minres!`/`bicgstab!`/`gmres!`/`fgmres!` with explicit workspaces
  (`CGWorkspace(b)`, `GMRESWorkspace(b; restart)`, …) and a `Result`, usable
  without LinearSolve (`using HaloArrays.Krylov`). Preconditioners are anything
  with `ldiv!`; `nothing` is none. The LinearSolve extension is glue only.
- `HaloFGMRES(; restart)`: flexible GMRES (Saad). The right preconditioner may
  change between iterations — a nested `HaloCG`/`HaloBiCGStab` solve with a few
  iterations, smoother sweeps, a multigrid cycle — where `HaloGMRES` would
  silently lose convergence. `Pl` is accepted as a fixed linear operator; stores
  the `restart` preconditioned directions (twice the memory of `HaloGMRES`).
- `ldiv!`/`rdiv!` with a `UniformScaling` (`I`, `c*I`) on a halo array of any
  dimensionality, as an interior-only broadcast (LinearAlgebra's methods are
  `AbstractVecOrMat`-only). The Halo solvers' `c*I` preconditioner was silently
  treated as the identity; it now divides by `c`.

### Fixed

- `HaloKrylovKit(:gmres)`: LinearSolve's `maxiters` was passed to KrylovKit as
  its GMRES `maxiter`, which counts restart cycles of up to `krylovdim`
  products each, and `iters` reported the cycle count. `maxiters` is now
  converted to cycles and `iters` is the number of operator applications, as
  for the other solvers. A scaled `c*I` preconditioner is rejected like any
  other (it was silently treated as the identity).
- `cg!`/`HaloCG` reports a breakdown (`⟨p, Ap⟩ = 0`: not converged, after the
  last good iterate) instead of spinning to `maxiter` on NaNs, and its monitored
  measure is `√|⟨r, Pl⁻¹r⟩|`, so a negative-definite pair such as
  OrdinaryDiffEq's `W = J - M/γ` on a diffusion operator is handled as the same
  iteration on `-A x = -b`. `bicgstab!`/`HaloBiCGStab` reports its breakdowns
  (`⟨r̂, r⟩ = 0`, `⟨r̂, v⟩ = 0`, `t = 0`) the same way.
- `gmres!`/`fgmres!` no longer do a second global reduction of `b` at entry;
  `fgmres!` without `Pr` reads the correction from the Arnoldi basis instead of
  copying every basis vector.
- `HaloCG`/`HaloBiCGStab`/`HaloGMRES` with a left preconditioner: the stopping
  test compared the *preconditioned* residual against `reltol * ‖b‖`, so the
  effective tolerance was scaled by `‖b‖/‖M⁻¹b‖` — a strongly scaled `Pl`
  reported `Success` at a true relative residual of ~1e-5 for `reltol = 1e-10`
  (or over-solved). `reltol` is now relative to `b` in the same norm the loop
  monitors (`‖M⁻¹b‖`, and `√⟨b, M⁻¹b⟩` for CG); unpreconditioned solves are
  unchanged.
- `dot`, `swap!`, `rotate!` and `reflect!` on two field collections with
  different field counts now throw `DimensionMismatch`. They combined the fields
  with `zip`/`foreach`, which stop at the shorter tuple, so a partial result was
  returned silently; they now broadcast over the two field tuples, which checks
  the lengths, unrolls at compile time and allocates nothing.
- `norm(halo, 0)` on vector-valued cells (an `SVector` eltype) returned a
  `MethodError`; it now returns the count of nonzero cells in the scalar type of
  a norm (`Float64` for an `SVector{3,Float64}` eltype), as Base does, and
  keeps `Float32` for a `Float32` array.
- `vec(halo)` is the identity on any halo array — a single array of any
  dimensionality, a field collection (`MultiHaloArray`, …) or a
  `MaybeHaloArray` — so a 2-D/3-D halo array or a collection now works as the
  state of an implicit `OrdinaryDiffEq` solve with a matrix-free `linsolve`
  (`HaloCG`, `HaloGMRES`, …), as the solver docs already described. Before, the
  integrator `vec`-wrapped the state into a `ReshapedArray` and failed while
  building its `W` operator (`similar` of a 1-D `Dims` on an N-D geometry)
  before any linear solver ran; only 1-D single arrays worked, where `vec` was
  already the identity. A collection is never 1-D to Base (its `size` is
  `(fields..., spatial...)`), so no collection state worked before.

## [0.12.1] — 2026-10-07

### Added
- `sitevector(state, I[, tile])`: the leaf fields at a site as an `SVector{N}`,
  with `N` taken from the type of `state` (a `MultiHaloArray`, nested or not,
  or a single halo array). It compiles to the same code as
  `SVector{N}(siteview(state, I))` but removes the hand-written `N`. An
  `ArrayOfHaloArray` backed by an `Array` has a runtime field count, so on its
  own or nested in a `MultiHaloArray` it throws an `ArgumentError` and keeps
  the explicit form.

## [0.12.0] — 2026-10-05

### Added
- `ThreadsBackend()`: per-tile work as Base tasks (`Threads.@spawn`), no extra
  package. The tiles are split into one chunk per thread; all chunks but the
  first are spawned and the calling thread works on the first meanwhile.
  Reductions combine chunk results in order and are type-stable.

### Changed
- **Breaking:** `ThreadsBackend()` is the default thread backend of
  `ThreadedHaloArray` (was `OhMyThreadsBackend()`), and OhMyThreads is no longer
  a dependency: `OhMyThreadsBackend` moved to the `HaloArraysOhMyThreadsExt`
  extension and needs `using OhMyThreads` (a clear error says so otherwise). The
  new default has about a quarter of OhMyThreads' per-call overhead and
  allocations; OhMyThreads remains the choice for its schedulers (dynamic load
  balancing via `tile_foreach(...; scheduler=...)`).

## [0.11.0] — 2026-10-03

### Changed
- **Breaking:** `cell_geometry` returns a `CellGeometry{Sys}`, which carries
  its coordinate system in its type, instead of a bare `MultiHaloArray`. The
  metric helpers take the geometry alone: `cell_volume(g, I[, tile])`,
  `cell_center`, `cell_width`, `face_center(g, Dim(d), I[, tile])`,
  `face_distance`, `face_area`, `face_normal`. Passing the wrong system can no
  longer give wrong numbers silently (before, `cell_volume(Cartesian(), g, I)`
  on a polar geometry returned a Cartesian volume), and kernels no longer
  thread the system through every call. `coordinate_system(g)` returns it.
- The geometry forwards what geometry code uses to its `MultiHaloArray`:
  property access (`g.r`, `g.hθ`), `field_storages`, `siteview`, `tile_parent`,
  `tile_count`, `synchronize_halo!`, `gather_haloarray` and `append_haloarray!`.
  `parent(g)` is the `MultiHaloArray`, for broadcasting or passing it where a
  collection is expected. `adapt(CuArray, g)` (any Adapt target) moves the
  geometry to the device and keeps its coordinate system.

### Fixed
- Reductions on the Polyester thread backend (`sum`, `norm`, `dot`,
  `mapreduce`, `maximum`, `minimum`, `any`, `all`, on threaded arrays and
  collections) run in parallel: the first chunk of tiles used to be reduced on
  the calling thread before the others started, which made them serial with
  2 threads and never better than twice the ideal time with more. They are
  about twice as fast with 2 threads and no longer allocate for `+ * min max &
  |` on plain-bits results (Polyester's reduction clause). One difference from
  Base on that path: a sum whose every term is `-0.0` returns `+0.0`.

### Deprecated
- The system-first helpers, `cell_volume(system, g, I[, tile])` and the
  others, still work for one release with a deprecation warning. On a
  `CellGeometry` they throw `ArgumentError` when the system differs from the
  geometry's own; on a bare `MultiHaloArray` they use the given system.

## [0.10.2] — 2026-10-03

### Fixed
- A `MultiHaloArray` whose fields have different field shapes is accepted
  again (0.10.1 rejected it with `DimensionMismatch`), now with consistent
  dimensions: a named collection mixing, say, a 4-field and a 6-field
  collection, or a single array and a collection, has one field axis over all
  its leaves in declaration order. A `(; v, w)` with 4 + 6 fields on a 6×6 grid
  has size `(10, 6, 6)`, `length` 360, `siteview` a 10-vector, and is indexed
  `c[leaf, x, y]`; broadcasts, reductions (a `dims=1` reduction folds all
  leaves), `similar`, `fill_from_global_indices!` (one value per leaf, in that
  order), `field_storages!`, gather, HDF5 output and `cell_geometry` all work.
  Fields of equal field shape keep the outer-then-inner axes of 0.10.1, and an
  `ArrayOfHaloArray` still requires equal field shapes.
- `mapreduce` and `map!` on a single halo array stay allocation-free whatever
  was compiled before them. Their check that the other arrays have the same
  interior went through a shared `foreach`/`foldl` instance, which a reduction
  over collections with fields of different types could leave less precisely
  inferred; later single-array calls then allocated 16 bytes each.

### Changed
- `FieldCollection` has a fifth type parameter, the field layout `L`
  (`Stacked`, or `LeafAxis` for named fields of different field shapes),
  chosen by the constructor; the `MultiHaloArray` and `ArrayOfHaloArray`
  aliases carry it too. Type checks and method signatures written with four
  parameters (`x isa MultiHaloArray{T,D,S,C}`, `f(x::MultiHaloArray{T,D,S})`)
  still match every layout. Calling `FieldCollection{T,D,S,C}(arrays)` directly
  no longer works; construct through `MultiHaloArray(...)` /
  `ArrayOfHaloArray(...)`, as documented.
- Internal: one leaf lookup serves site views, scalar indexing,
  `fill_from_global_indices!` and `field_storages!`, so all of them handle field
  containers whose axes do not start at 1; layout-dependent methods dispatch on
  `L` instead of branching.

## [0.10.1] — 2026-10-02

### Fixed
- **Nested collections** (a `MultiHaloArray` or `ArrayOfHaloArray` whose fields
  are themselves collections) are now one consistent array. Before, `ndims`
  counted only the outer field axis while `size` listed the inner one too, so
  `size(c, 4)` returned 1, `c[o, i, x, y]` threw `BoundsError`, `siteview`,
  `gather_haloarray` and `cell_geometry` failed, a spatial `dims=` reduction
  folded the inner field axis instead, and ragged nestings (inner collections
  with different field counts, or a leaf next to a collection) were accepted
  with a size that did not match their element count. Now `ndims`, `size`,
  `length`, `axes`, `field_shape` (outer container shape followed by the inner
  one) and `n_field` agree; indexing, `siteview` (a matrix over the full field
  shape, outer index fastest), `gather_haloarray`, `cell_geometry` and spatial
  `dims=` reductions work; ragged nestings throw `DimensionMismatch`; reducing
  over a field axis of a nested collection throws `ArgumentError`.
- `fill_from_global_indices!` accepts a collection: `f(I)` returns a scalar for
  every field, or one value per leaf field (tuple, `SVector` or array in
  column-major `field_shape` order).

## [0.10.0] — 2026-10-02

### Added
- **Cell geometry.** `cell_geometry(u, axes; system, T)` builds a
  `MultiHaloArray` of coordinates and widths on the layout of any halo array
  or collection (same backend, halo, tiling, topology, device): the interior
  from the global index, the ghosts by one `synchronize_halo!` (the exchange
  across ranks, tiles and periodic edges; a `FunctionBC` continuing the axis on
  physical edges). Axes: `UniformAxis(a, b)`, `EdgeAxis(edges)` and
  `cell_edges(breaks, counts)` for graded distributions. Coordinate systems:
  `Cartesian`, `Polar`, `Cylindrical`, `Spherical` (radius first; missing
  extents count as unit length/angle), with `coordinate_names`.
- **Metric helpers**, allocation-free, reading the site through `siteview`
  (geometry, padded-storage index, and the tile id on a threaded geometry):
  `cell_center`, `cell_width`, `cell_volume`, `face_center`, `face_distance`,
  `face_area`, `face_normal`. Volumes and face areas are exact integrals of the
  metric over the cell; `face_distance` is the physical centre-to-centre
  distance (`r Δθ` along an angle). Plus-face convention: the minus face of `I`
  is the plus face of `I - e_d`.
- `map_dims(f, Val(N))`: `(f(Dim(1)), …, f(Dim(N)))` unrolled with `f` inlined,
  so a do-block over directions keeps every `Dim`-dispatched helper static and
  costs the same as a hand-written recursion.
- Examples: `heat/geometry.jl` (conservative finite-volume heat equation on a
  geometry: reproduces the stencil on a Cartesian grid to round-off, conserves
  the heat content on a graded polar disk, checks the discrete Laplacian of a
  harmonic function) and `dg/` (a 1-D nodal discontinuous Galerkin reference
  element and the large-N O(N) flow of arXiv:1903.09503, with the shock
  position checked against the analytic Rankine-Hugoniot solution).

### Changed
- Comments, example and benchmark READMEs no longer mention the names
  deprecated in 0.9.0; `show` methods of every array kind are tested.

## [0.9.1] — 2026-10-01

### Fixed
- Out-of-place broadcasts promote the element type like Base: `Float32.(u)`,
  `u .> v` and `u .+ 1im` give `Float32`, `Bool` and `ComplexF64` arrays on
  every container kind. Before, the result kept the operand's element type
  (`u .> v` held `0.0`/`1.0`, and `u .+ 1im` threw an `InexactError`). A
  function whose result type cannot be inferred gives the inferred union or
  `Any` element type, as a comprehension would.
- A collection broadcast whose operand has a different number of fields than
  the destination throws `DimensionMismatch` instead of a `BoundsError`.
- Broadcast styles follow Base's `Style{M}(Val(N))` constructor convention, so
  an in-place broadcast mixing a collection with a single halo array of the
  fields' shape (`w .= state .+ u`) applies the array to every field instead of
  throwing a `MethodError`; the out-of-place form has no collection prototype
  and throws `DimensionMismatch`.

### Changed (internal)
- The four broadcast styles share one set of precedence rules and tree walkers
  (`_find_operand`, `_map_operands`); the collection and `MaybeHaloArray` files
  keep only their own semantics (−160 lines). One set of boundary-condition
  mode methods serves every backend, with a trailing tile argument.

## [0.9.0] — 2026-09-30

This release also ships the 0.8.1 changes below, which were tagged in git but
never registered.

### Changed
- **Breaking:** HDF5 output is one function, `append_haloarray!`, replacing
  `append_haloarray_to_file!`, `gather_and_save_haloarray`,
  `gather_and_append_haloarray!`, `create_haloarray_output_file`, and
  `write_haloarray_timestep!` (and the unexported `save_array_hdf5` and
  `create_*_dataset_from_haloarray` helpers). `append_haloarray!(file_or_group,
  name, u)` appends the interior as the next step of a time-series dataset into a
  file the caller opened (collectively for MPI) and returns the dataset or group;
  `append_haloarray!(filename, name, u)` opens the file on the array's own
  communicator (the form for `MaybeHaloArray` results). The on-disk layout is
  unchanged (time on the leading axis; a `MultiHaloArray` is a group with one
  dataset per field). Filenames are used as given: no `.h5` is appended. The
  preallocated fixed-size dataset mode is gone; appending to a chunked
  extendable dataset with the file kept open costs the same.

  | 0.8 | 0.9 |
  |---|---|
  | `append_haloarray_to_file!(f, name, u)` | `append_haloarray!(f * ".h5", name, u)` |
  | `gather_and_append_haloarray!(f, name, u)` | same, or the gather recipe below |
  | `gather_and_save_haloarray(f, u)` | `A = gather_haloarray(u); is_root(u) && h5write(f * ".h5", "dataset", A)` |
  | `create_haloarray_output_file` + `write_haloarray_timestep!` | `h5open(f, "w", comm, MPI.Info()) do file … append_haloarray!(file, name, u) … end` |

### Added
- `gather_haloarray` accepts a `MaybeHaloArray`: active ranks gather on its
  sub-communicator, inactive ranks return `nothing`, so the gather recipe above
  works for `dims=` reduction results too.
- `threads=true` keyword on `halo_exchange!`, `boundary_condition!`, and
  `synchronize_halo!` runs a `ThreadedHaloArray`'s per-tile work in parallel
  (other backends accept and ignore it).
- `MultiHaloArray(LocalHaloArray, …)` and `MultiHaloArray(ThreadedHaloArray, …)`
  accept the `fields=` / `boundary_condition=` shorthand.

### Deprecated
One name per operation. The old names still work with a deprecation warning and
will be removed in 0.10:

| Deprecated | Use |
|---|---|
| `halo_exchange_threads!(u)`, `boundary_condition_threads!(u)`, `synchronize_halo_threads!(u)` | the same function with `threads=true` |
| `LocalMultiHaloArray(T, dims, halo; …)` | `MultiHaloArray(LocalHaloArray, T, dims, halo; …)` |
| `ThreadedMultiHaloArray(T, tile, halo; …)` | `MultiHaloArray(ThreadedHaloArray, T, tile, halo; …)` |
| `LocalMultiHaloArray(nt)`, `ThreadedMultiHaloArray(nt)` | `MultiHaloArray(nt)` (validates the field geometry) |
| `mapreduce_haloarray_dims(f, op, u, dims)` | `mapreduce(f, op, u; dims)` (also `sum(u; dims)` etc.) |
| `global_size(u)` | `size(u)` (on an inactive `MaybeHaloArray`, `size(getdata(u))`: `size` itself is all zeros there, `global_size` looked through). A downstream array type that defines `global_size` keeps working through `size` during the window. |

### Fixed
- `MultiHaloArray(nt)` and `ArrayOfHaloArray([…])` reject threaded fields that
  share a global size but not a tiling (tile size or tile grid); before, only
  the `ThreadedMultiHaloArray` constructor checked this, and a mismatched
  collection let tile-indexed operations address different global cells in
  different fields.

### Removed (internal)
- The second, `MPI.Request`-based halo-exchange implementation and its seven
  unexported compatibility wrappers (`halo_exchange_wait!`, `halo_exchange_async!`, …);
  the public `halo_exchange!` / `start_halo_exchange!` / `finish_halo_exchange!`
  are unchanged. Also the unreferenced `full_view`, `setactive`,
  `apply_if_active!`, `_dim_slab_range`, and `mapreduce_mhaloarray_dims`.

## [0.8.1] — 2026-09-30

### Added
- `gather_haloarray` works on every backend and on collections: `LocalHaloArray`
  returns a copy of its interior, `ThreadedHaloArray` stitches its tiles,
  `ArrayOfHaloArray` gives an array with the field axes first, and
  `MultiHaloArray` a `NamedTuple` of per-field arrays. The HDF5 extension now
  assembles snapshots through it.

### Fixed
- `norm` and `dot` work for any cell type: nested static arrays (an `SVector` of
  `SMatrix` links) recurse to their scalars, and a struct cell that defines
  `abs2`/`dot` uses them. Both threw a `MethodError` since 0.4.1 (the helper
  assumed every non-number cell iterates over numbers). Numeric and flat
  `SVector` cells are unchanged, and all cases are type-stable with no
  allocations.
- `sum` and `mapreduce` of static-array cells (`SVector`, `SMatrix`, nested) on
  the MPI backend threw `MethodError: strides(::SVector)`: MPI.jl sent the value
  down its strided-buffer path. They now reduce through an isbits wrapper.

## [0.8.0] — 2026-09-30

### Changed
- **Breaking:** `siteview` of an `ArrayOfHaloArray` is shaped like the fields:
  fields of size `(2, 2, nx, ny, nz)` give a lazy 2×2 matrix, with `q[a, b]` the
  field `(a, b)` at the site. `size(q) == field_shape(state)`. Linear indexing
  and `copyto!` with flat buffers are unchanged (column-major), but broadcasts
  now need operands of the site's shape; use `vec(q)` with flat buffers.
  `copy(q)` and `similar(q)` return arrays of that shape. One-dimensional field
  shapes, `MultiHaloArray`, and single arrays are unaffected.
- The Metal lattice examples (`phi4_metal_2d.jl`, `phi4_metal_philox_2d.jl`,
  `su2_wilson_metal_2d.jl`) no longer refresh halos and synchronize the device at
  the end of every sweep; 2.6–6.5× faster on an M2 with bit-identical results.

### Fixed
- The README's MPI `HaloArray` constructor example threw on a periodic topology;
  it now passes `boundary_condition=:periodic`.

## [0.7.0] — 2026-09-30

### Added
- `siteview` also accepts single local, threaded, and MPI halo arrays, exposing
  the cell as a writable one-component vector in padded-storage coordinates.

### Changed
- **Breaking:** replace `gather_fields!`, `scatter_fields!`, and `add_fields!`
  with `siteview(state, I[, tile])`, a writable vector of components at a local
  padded-storage site. Use `copyto!(buffer, q)`, `copyto!(q, buffer)`, and
  `q .+= scale .* buffer`. Construction trusts caller-provided fields, indices,
  and tiles without validation. Copying and broadcasting retain Julia's standard
  capacity and shape checks; scalar indexing retains bounds checks. `copy(q)`
  gives an independent vector snapshot. Site views carry no internal snapshot buffer;
  operations requiring an automatic alias-protection copy throw `ArgumentError`.
  Copy overlapping sources explicitly. Scalar site reads convert to the
  collection's promoted element type, so `q[k] isa eltype(q)` holds for mixed
  field types.

## [0.6.2] — 2026-09-16

### Added
- **`field_storages!(dest, c)`**, an in-place companion to
  `field_storages`. `field_storages` builds a fresh container on every
  call, which allocates for an `ArrayOfHaloArray` — its field count is not part
  of its type, so the result cannot be a stack-allocated tuple. A hot loop that
  works on the raw padded storages can now hoist one container out of the loop
  and refill it here, staying allocation-free; `similar(field_storages(c))`
  gives a suitable `dest`.

### Changed
- **The flat-collection test in `gather_fields!`/`scatter_fields!`/`add_fields!`
  is now a `@boundscheck`.** It previously ran on every call, `@inbounds`
  included, costing roughly 1.5 ns per `gather_fields!` — about 14% of an
  `@inbounds` call on an 11-field collection, and the whole reason a hot loop
  had to reach past the accessors to `field_storages`. It is now skipped along
  with the other validation, so passing a *nested* collection under `@inbounds`
  is undefined: the loop reaches a field with no storage accessor and raises
  `MethodError` instead of `ArgumentError`, and `scatter_fields!`/`add_fields!`
  may already have written the flat fields preceding it. Only the checked path
  still guarantees no partial writes. Ordinary checked calls are unchanged.

## [0.6.0] — 2026-09-10

### Added
- **`do`-block forms for the tile drivers.** Julia's `do`-syntax always passes
  the closure as the first argument, so the backend-first signatures could not
  be used with it. `tile_foreach`/`tile_mapreduce` gained function-first
  forwarding methods, plus array-level forms — `tile_foreach(f, u)` and
  `tile_mapreduce(f, op, u)` — that route through the array's own tile driver:
  inline on a single-block array (Local/MPI: one tile), across
  `thread_backend(u)` on a `ThreadedHaloArray`. For explicit scheduler control,
  the backend form is still there.
- **`do`-block forms for `reduce!` and `accumulate_flux_divergence!`.**
  `reduce!(f, plan, op, u)` covers every plan flavour (Serial/MPI/Collection) at
  once via the `DimReductionPlan` supertype. `accumulate_flux_divergence!` gained
  a flux-first form taking `read`/`scatter!` as keywords; `du`/`u` are typed as
  the raw storages they already must be, which keeps it unambiguous with the
  flux-last method.

### Changed
- **The LinearSolve extension now requires LinearSolve 5** (`compat` moved from
  `"3"` to `"5"`). LinearSolve 5 refuses an `AbstractMatrix` right-hand side for
  Krylov subspace methods, treating the extra columns as a batch of independent
  vectors; the coordinate-free `HaloCG`/`HaloMINRES`/`HaloBiCGStab`/`HaloGMRES`
  solvers take a whole N-D field as `b`, so a 2-D halo array tripped that guard.
  They now opt out of it — they only ever touch `b` through broadcasts and the
  halo-aware dot product, so a 2-D `b` was never a batched right-hand side.

### Fixed
- **The `MultiHaloArray` group-append path validates existing child datasets.**
  `append_haloarray!(group, ::MultiHaloArray)` still reused a child dataset by
  name with no shape/eltype check — the one appending entry point 0.5.0's
  validation missed — so a mismatched existing field took silent partial-slab
  appends. It now routes through the same validate-or-create call as the
  single-array path.
- **Appending to a fixed-size dataset is refused up front.** The appendable
  validator now also checks that the time axis is extendable: a same-shaped
  dataset created by `create_haloarray_output_file` previously passed the
  shape check and then failed deep inside `HDF5.set_extent_dims`. The two
  dataset-reuse validators now share one kind/eltype core so they cannot
  drift.
- **`map!`/`map` over multiple halo arrays reject mismatched geometry.** They
  were the one multi-array kernel class left without the 0.5.0 guard: Base's
  `map!` zips the interior views and silently stops at the shortest (scrambled
  for multidimensional interiors, where Base's own `map` throws).
- **Multi-array reductions accept equal interiors with different halo
  widths again.** The 0.5.0 guard compared padded storage, so
  `mapreduce(+, +, x_halo1, w_halo2)` with identical interiors threw where
  0.4.x computed the correct result — this path only reads interior views, so
  it now checks interior geometry only (`map!` uses the same relaxed check;
  the padded-parent kernels `copyto!`/BLAS-1/`dot` keep the strict one).
- **A distributed `HaloArray` operand in a threaded broadcast is refused
  explicitly** (its interior is rank-local, not global — the global-window
  slicing is now restricted to serial backends), and the `MaybeHaloArray`
  wrapper gained the same instructive linear/slice-indexing refusal as the
  single arrays.
- **`isassigned` reports actual slot assignment and answers `false` for
  refused index forms instead of throwing.** It attempts the read: an
  unassigned reference slot (`Vector{Any}(undef, …)` before writing) is
  `false`, as are out-of-range and refused forms — on Julia 1.10,
  `Base.isassigned` only swallows `BoundsError`, so the instructive
  `ArgumentError` for linear indexing previously escaped it and crashed
  generic callers.

## [0.5.0] — 2026-07-15

### Changed
- **The indexing contract is documented and its errors are instructive.** A
  halo array supports full-dimension **global** scalar indexing only (owned
  cells only under MPI, plus the trailing-`1`s the `AbstractArray` contract
  requires). Linear indexing (`u[3]` on an N-d array) and slices
  (`u[:]`, `u[:, 1]`, ranges, index vectors) are unsupported by design — they
  would route through slow generic scalar paths and cannot assemble cross-rank
  data. They now throw an `ArgumentError` naming the alternative
  (`interior_view(u)[...]` / `gather_haloarray(u)`) instead of a bare
  `BoundsError` or an obscure generic-fallback failure, and the guide gained
  an *Indexing* section spelling out the contract and the idiomatic patterns.

### Removed
- **The pre-0.3 deprecation shims** (`get_send_view`/`get_recv_view` →
  `edge_view`/`ghost_view`, `get_comm` → `communicator`, `isactive` →
  `is_active`), deprecated since 0.3. Removing exported names is breaking:
  the next release is **0.5.0**.
- **The dead `check` keyword** on the `MultiHaloArray`/`ArrayOfHaloArray`/
  `LocalMultiHaloArray`/`ThreadedMultiHaloArray` NamedTuple/array constructors —
  it was accepted and silently ignored (field-compatibility checks always run).
- **`save_array_hdf5` no longer prints** a "Rank 0 wrote data …" line to
  stdout on every save.

### Fixed
- **Threaded in-place broadcast accepts plain global-shaped operands.**
  `t .= t .+ g` on a `ThreadedHaloArray` sent a plain array `g` whole to every
  tile, so any layout with more than one tile along a dimension threw
  `DimensionMismatch`. A plain-array operand is indexed by **global** interior
  coordinates: each tile now sees a view of its own global window, with Base's
  size-1 broadcast expansion per dimension preserved. A `LocalHaloArray`
  operand (whose interior spans the same global grid) is sliced the same way.
  Operands matching neither the global extent nor 1 in some dimension are
  refused with a clear `DimensionMismatch`. Out-of-place mixing
  (`t .+ g`) keeps its existing semantics (a plain global `Array`). Migration
  note: a plain operand sized to the **tile** interior, which 0.4.x happened
  to apply per tile (a layout-dependent accident), is now refused — pass the
  global-shaped operand instead.
- **Two-array kernels reject mismatched geometry instead of corrupting memory.**
  `axpy!`/`axpby!`/`swap!`/`rotate!`/`reflect!` and `dot` index both padded
  parents with one array's interior range under `@inbounds`, with no shape
  check — `axpy!` into a smaller array was an out-of-bounds write (observed
  crashing the process), and `dot`/multi-array `mapreduce` on mismatched arrays
  returned silently partial results (the lazy `zip` truncates; Base throws).
  All of them now run the same geometry guard `copyto!` always had (global
  size + tile layout + halo width; ~50 ns, allocation-free — noise next to any
  interior sweep) and raise `DimensionMismatch`.
- **HDF5 appends validate an existing dataset before reusing it.** The
  append path (`append_haloarray_to_file!`/`create_dataset_from_haloarray`)
  reused a dataset by name with no shape/eltype check — the same hole fixed in
  0.4.1 for the fixed-size path — so appending a smaller array silently wrote a
  partial slab per step. A mismatch now raises
  `DimensionMismatch`/`ArgumentError`.

## [0.4.1] — 2026-07-15

### Added
- **A matrix-free 2-D time-dependent Schrödinger example.** A coherent Gaussian
  state in a harmonic trap is advanced with Crank–Nicolson and a cached complex
  `HaloGMRES` solve. The same Hamiltonian kernel runs on `LocalHaloArray` and
  `ThreadedHaloArray`, with checks for probability/energy conservation, the
  expected circular orbit, and agreement between both backends.

### Fixed
- **`FaceRanges` on a halo-width-0 array throws instead of corrupting memory.**
  The face sweep includes the two boundary faces, which scatter into ghost
  cells; with `halo = 0` there are none, the range started at storage index 0,
  and the `@inbounds` flux loop wrote out of bounds (observed crashing the
  process). The face sweep is undefined without ghosts, so construction now
  raises a clear `ArgumentError`.
- **`permutedims`/`reverse` on a halo array throw instead of mislabelling the
  boundary condition.** Base's generic fallbacks permuted/flipped the data but
  copied the boundary-condition tuple verbatim — attached to the original
  axes/sides — so the next `synchronize_halo!` filled the ghosts wrong (and
  under MPI only this rank's block was touched). There is no meaningful generic
  behaviour, so they now refuse with an escape hatch: apply the operation to
  `collect(interior_view(u))` and build a new halo array with the intended
  boundary condition.
- **`adapt` preserves collection and Maybe wrappers.** `adapt(CuArray, state)`
  on a `MultiHaloArray`/`ArrayOfHaloArray`/`MaybeHaloArray` fell through
  Adapt's generic `AbstractArray` recursion and returned a **bare device
  array**, silently dropping the halo metadata (boundary conditions, topology,
  field names, active flag). Dedicated `adapt_structure` methods now adapt
  each field through the existing single-array rules (device send/recv buffers
  included) and rebuild the same wrapper.
- **`HaloCG`/`HaloGMRES`/`HaloBiCGStab` apply a supplied preconditioner instead
  of silently ignoring it.** The coordinate-free `solve!` methods dropped
  `cache.Pl`/`cache.Pr`, so a `Pl = M` passed through LinearSolve did nothing.
  They now apply `Pl` as a left preconditioner (`z = M⁻¹r` via `ldiv!`): `HaloCG`
  runs preconditioned CG, `HaloGMRES`/`HaloBiCGStab` left-precondition every
  operator product. The identity default is a no-op, so the unpreconditioned
  path stays byte- and reduction-identical. A right preconditioner (`Pr`) — which
  these solvers can't apply — now raises a clear error rather than being dropped,
  and `HaloMINRES` rejects any preconditioner (preconditioned MINRES needs the
  SPD Lanczos rework; use `HaloCG`/`HaloGMRES`).
- **HDF5 fixed-size output validates an existing dataset before reusing it.**
  Reopening a file reused a dataset by name with no shape/eltype check, silently
  corrupting it (or erroring late) when the geometry, `num_timesteps`, or eltype
  differed. A mismatch now raises `DimensionMismatch`/`ArgumentError`.
- **`norm`/`dot` work for vector-valued cells (e.g. `SVector` fields).** The
  fast 2-norm accumulated `abs2(cell)` and `dot` accumulated `conj(x)*y`, both
  undefined for an `SVector` element, so `norm(u)`/`dot(u, u)` on an otherwise
  supported `SVector` halo array threw a `MethodError` instead of returning the
  scalar Base returns (which recurses `abs2`/`dot` into the element). The
  reductions now fold each cell's Euclidean contribution to a scalar via
  element helpers that inline to `abs2`/`conj*` for numeric elements — so the
  `Float64`/`Complex` hot path is byte-for-byte identical and still
  allocation-free — and fall to `sum(abs2, ·)`/`dot(·, ·)` for a static vector.
  The general-`p` `norm` likewise reduces `norm(cell)` (equal to `abs` for
  scalars), and an inactive `MaybeHaloArray` contributes the correct *scalar*
  zero. Works on every backend (`Local`/`Threaded`/MPI `HaloArray`).
- **Cell checkerboard colors are anchored to the *global* cell index, not
  storage.** `interior_cells(ranges, color)` derived a cell's color from its
  tile/rank-local storage parity, so with an odd local extent the red/black
  pattern restarted at every tile/rank seam — adjacent cells straddling a
  boundary could share a color, breaking the race-freedom that colored
  in-place updates rely on. `CellRanges` now carries the global index of its
  first interior cell (pass the tile id on a `ThreadedHaloArray`:
  `CellRanges(u, tile_id)`), and the color is `mod(sum(global_index), 2)`, so
  the checkerboard is continuous across every seam. `CellCheckerboard` carries
  the matching global-origin `parity` offset for GPU launch kernels. Faces are
  unchanged (each tile owns separate face storage, so intra-tile local parity
  is already race-free).
- **`mapreduce`/`sum` with `init=` seed once, not per tile/rank.** `init` was
  forwarded into every tile-local (and, on MPI, per-rank) reduction, so
  `mapreduce(identity, +, u; init=10)` returned `41` instead of `31` on a
  two-tile array (an extra `init` per tile). A commutative reduction now folds
  `init` in exactly once, after the tiles/ranks are combined. Order-sensitive
  `mapfoldl`/`mapfoldr` forward `init` into the fold (exact Base on a single
  tile; the cross-tile order is unspecified regardless — use `mapreduce` for a
  commutative reduction).
- **`sum`/`norm` widen narrow integers like Base.** The fast interior
  accumulator seeded at the element type, so `sum` of a `Bool`/`Int8`/`Int16`
  halo array overflowed in that type (e.g. `sum` of four `Int8(100)` returned
  `-112::Int8` instead of `400`) — unlike `sum(::Array)`, which widens via
  `add_sum`. It now accumulates in the `add_sum`-promoted type on every
  backend; `Float64` is unchanged (the reduction stays byte-for-byte identical
  and allocation-free). `dot` is unchanged (it matches Base's `dot`, which does
  not widen the per-element product).

## [0.4.0] — 2026-07-13

### Added
- **`DimReductionPlan` / `reduce!` / `free!`** — a reusable dimensional
  reduction for distributed `HaloArray`s. `mapreduce_haloarray_dims` used to
  pay two `MPI.Comm_split` collectives plus a `Cart_create` on *every* call
  and leak the communicators embedded in the returned topology (repeated
  calls — e.g. saving a profile each step — eventually exhaust MPI context
  ids). The plan builds the slice and root communicators once with
  `MPI.Cart_sub` (the purpose-built sub-grid call, replacing the hand-rolled
  color/key splits), preallocates the reduced output array, and each
  `reduce!(plan, f, op, u)` then costs a single `MPI.Reduce` — build it once
  outside a hot loop, `free!(plan)` when done. The plan is geometry-only, so
  one plan serves any `f`/`op` over arrays sharing the topology and interior
  size. `benchmark/reduction_plan.jl` measures plan reuse against the one-shot
  path (3.5–3.8× per call at 4 ranks).
- **`sum(u; dims=…)` (and `prod`/`maximum`/`minimum`/`mapreduce`) now work on a
  distributed `HaloArray`** instead of throwing: the `dims=` keyword runs a
  transient `DimReductionPlan` — built, used, and released within the call —
  and returns a fresh reduced array each time, with the reduced dimensions
  dropped, on the coordinate-0 slice of the topology (a `MaybeHaloArray`),
  matching `mapreduce_haloarray_dims` semantics rather than Base's
  kept-singleton-dims shape. **The result owns its sub-communicator**:
  `free!(result)` releases it (optional; reclaimed at `MPI.Finalize`), keeping
  communicator use bounded when reducing in a loop. `mapfoldl`/`mapfoldr` with
  `dims=` still throw (a cross-rank slice reduction reorders the fold), and
  `init=` is rejected (it would be folded in once per rank).
- **`dims=` reductions are backend-preserving**: `LocalHaloArray` returns a
  reduced `LocalHaloArray`; `ThreadedHaloArray` returns a reduced
  `ThreadedHaloArray` whose tile layout is the original layout with the
  reduced dimensions dropped (same thread backend — and the assembly runs in
  parallel over the reduced tiles through it, race-free since each task owns
  one output tile); collections
  (`MultiHaloArray`, `ArrayOfHaloArray`, any backend) reduce every field and
  rebuild the same collection kind. Only the distributed backend wraps in
  `MaybeHaloArray` — the one case where the result may be absent on a rank.
  `is_active`/`interior_view`/`free!` behave uniformly on all of them
  (`interior_view` now passes through `MaybeHaloArray`, active-guarded;
  `free!` is a safe no-op on serial results), so backend-generic code needs
  no branches. `mapreduce_haloarray_dims` gained the matching methods (and
  `mapreduce_mhaloarray_dims` now covers both collection kinds through it).
  Breaking detail: `mapreduce(f, op, u::LocalHaloArray; dims)` previously
  leaked Base's semantics (a plain `Array` with kept singleton dims).
- **`examples/poisson/cg_fused.jl`** — the performance counterpoint to the
  coordinate-free Krylov solvers: the same CG with its six per-iteration array
  sweeps fused into three (`p·Ap` accumulated inside the stencil sweep; the
  `x`/`r` updates and `‖r‖²` in one pass per tile). Fewer sweeps and half the
  task barriers make the threaded backend the fastest configuration (1.3–1.4×
  reproducibly on a laptop at 1024², more when thread placement punishes the
  unfused version); one `Allreduce` hook keeps it MPI-correct, and the script
  self-checks against the textbook `cg!`. Runs in the CI smoke tests.

- **`DimReductionPlan` is backend-generic**: `DimReductionPlan(u, dims)` +
  `reduce!` + `free!` now compile and run unchanged on `LocalHaloArray` and
  `ThreadedHaloArray` too (a lightweight serial plan holding the preallocated
  reduced output; `free!` is a no-op and the plan stays usable), so hot-loop
  code that hoists a plan is write-once across backends. A plan's output
  element type is fixed at construction — `eltype(u)` unless overridden with
  the new `output_eltype` keyword — and promoting reductions against it throw
  a descriptive `ArgumentError` instead of an `InexactError`/MPI type
  mismatch. The one-shot forms are now literally transient plans (built with
  the `Base.promote_op`-predicted element type, one `reduce!`, released), so
  they promote like Base on **every** backend: `sum(::Bool array; dims=…)`
  counts in `Int` on Local, Threaded, and MPI alike. `reduce!` also
  normalizes `Base.add_sum`/`mul_prod` itself, so driving a plan with Base's
  internal reducers works on non-Intel MPI just like the keyword forms.
- **`LocalHaloArray` ↔ `ThreadedHaloArray` conversion** —
  `ThreadedHaloArray(u::LocalHaloArray; dims)` splits a block into a tile grid
  and `LocalHaloArray(u::ThreadedHaloArray)` assembles the tiles back. Both are
  pure in-process re-layout (no communication) that carry over the element
  type, halo width, boundary conditions, and device, copying only the interior
  (ghosts left for the next `synchronize_halo!`). The MPI direction is
  deliberately absent — crossing the distribution boundary is a collective
  scatter/gather (`gather_haloarray` / explicit construction), not a convert.
- **`benchmark/reduce_save.jl`** — saving a reduced quantity of a distributed
  array three ways: gather→reduce→save (gather the whole array to root),
  reduce→gather→save, and reduce→collective-save (no gather). The in-place
  reductions move `global_size[dim]×` less data and run 5–8× faster than
  gathering the full array; the no-gather collective write is the most scalable
  at large rank counts.

### Changed
- **`mapreduce_haloarray_dims` is reimplemented over the transient
  `DimReductionPlan`** (identical results and return type): communicator
  construction drops from two `Comm_split`s plus a `Cart_create` to two
  `Cart_sub`s, the reduce-side communicator is freed within the call instead
  of leaking, and the one remaining communicator is owned by the returned
  array (`free!`-able, see above). The internal `subcomm_for_slices`,
  `root_topology_multi`, and `coords_to_color_multi` helpers this replaced
  are removed.
- The scalar (no-`dims`) `mapreduce` path normalizes `Base.add_sum`/
  `Base.mul_prod` to `+`/`*` before building the `MPI.Op`, so the builtin
  `MPI_SUM`/`MPI_PROD` apply — required on non-Intel architectures, where
  MPI.jl cannot register custom reduction operators (previously
  `sum(u; dims=:)` errored there).
- `CartesianTopology` prints compactly (`dims`/`coords`/`periodic`) instead of
  dumping raw communicator handles and neighbor tables into every `HaloArray`
  display.
- **GPU examples synchronize once per sweep/step instead of after every kernel
  launch** (`heat/cpu_vs_gpu_2d.jl`, `tutorials/gpu.jl`, both `phi4_metal` and
  `su2_wilson_metal`): launches on one backend queue execute in order, so only
  the host-read boundary needs a sync — measured 2× on an M2 GPU, bit-identical
  results. The GPU tutorial now teaches the rule.
- `benchmark/stencil.jl` tiles along the last dimension (`dims=(1,nt)`), the
  layout the `ThreadedHaloArray` docstring recommends (its threaded halo
  refresh measures ~3.7× cheaper than the first-dimension split).
- **The two benchmark directories are unified into `benchmark/`** (the Julia
  convention): the quick-start throughput harnesses and the former
  `benchmarks/` CLI micro-suite now live together under one environment and
  one README. The micro-suite was brought up to the 0.3.0 API (`versors` →
  `unit_vector`; `gather_hdf5.jl` now loads the HDF5 weak dependency it
  needs), and every script was smoke-run (serial, threaded, 2-rank MPI, and
  Metal).
- **New `benchmark/checkerboard_inout.jl`** compares a checkerboard stencil
  sweep in-place vs out-of-place vs a single-pass Jacobi, on both CPU and Metal:
  the single-pass update is ~2–3× faster than the two-pass red-black sweep on
  both backends (one launch vs two on the GPU; contiguous SIMD vs stride-2
  access on the CPU), quantifying the cost of the coloring that in-place
  updates require.
- **Docs: a "Choosing between OhMyThreads and Polyester" section** in the guide,
  with the measured guidance (default OhMyThreads for coarse per-tile work;
  `PolyesterBackend` for many thin per-tile ops, where its `@batch` pool avoids
  the task-spawn cost — measurably faster and near-allocation-free).
- **`DiffEqBase` and `OrdinaryDiffEq` compat allow 7** (`"6, 7"`), verified on
  the 7 stack (DiffEqBase v7.6.1 / OrdinaryDiffEq v7.1.2) with no extension
  changes. (`LinearSolve` stays at `3`: LinearSolve 5 is currently
  incompatible with OrdinaryDiffEq 7's `OrdinaryDiffEqRosenbrock`, which pins
  LinearSolve < 5.)
- **The collection field-axis fold runs through the shared tile driver** —
  parallel on a `ThreadedHaloArray`'s thread backend, inline on single-block
  backends — like every other reduction path (no hand-rolled per-element loops
  remain).
- **Docs: a "Reductions" section** in the guide covering global reductions, the
  `dims=` forms and their return types, `DimReductionPlan`/`reduce!` hot loops,
  and collection reductions.

### Changed (breaking)
- **Collection `dims=` reductions use collection-global coordinates and can
  reduce the field axis.** A `MultiHaloArray`/`ArrayOfHaloArray` presents as an
  array with axes `(field…, spatial…)`, but `sum(c; dims=d)` previously
  forwarded `d` to each field's *spatial* reduction — so the field axis was
  unreachable and `dims` was off by the field-axis count versus `size(c)`.
  Now `dims` is interpreted in the collection's own coordinates: field axes
  (`1:F`) reduce **locally** (an elementwise fold across fields — no
  communication, no plan, a bare result), collapsing all fields into one
  `HaloArray` (`MultiHaloArray` drops the names) or a partial set into a
  smaller collection; spatial axes (`F+1:D`) reduce per field as before.
  `MaybeHaloArray` wraps the result (outermost) only when a spatial axis was
  reduced on MPI. Migration: shift spatial `dims` up by the number of field
  axes — e.g. for 2-D fields `sum(c; dims=2)` (old spatial-1) becomes
  `sum(c; dims=3)`. `mapreduce_mhaloarray_dims` and the collection form of
  `mapreduce_haloarray_dims` follow the same coordinates.
- **`DimReductionPlan` extends to collections.** `DimReductionPlan(c, dims)`
  returns a plan that classifies the axes once and holds one reused per-field
  array plan for the spatial axes, so a hoisted collection reduction rebuilds
  no MPI communicators; the collection one-shot (`sum(c; dims=…)`) is a
  transient such plan, mirroring the array path.
- **Distributed `collect`/`iterate` error instead of returning garbage.** An
  MPI `HaloArray` reports its global shape but holds only this rank's block, so
  a generic whole-array `collect`/`iterate` produced a global-shaped array
  half-filled with uninitialised garbage. They now error, pointing to
  `gather_haloarray(u)` (global, collective) or `interior_view(u)` (this rank's
  block). `LocalHaloArray`/`ThreadedHaloArray` are single-process — all data is
  present — so their `collect`/`iterate` are unchanged. An inactive
  `MaybeHaloArray` likewise reported a global-shaped `size` with `length 0`
  (violating `length == prod(size)`); it now reports an empty shape (`size` and
  `axes`), so the invariant holds and `collect` returns a clean empty array.

### Performance
- **Array `dims=` reductions are now type-stable and allocation-free in setup.**
  `dims` canonicalization (`_canonical_dims`) is tuple-based and constant-
  foldable — a fast `(Int(d),)` path plus an already-sorted-tuple path, with
  the `collect/sort!/unique!` Vector kept only as a fallback for unsorted/
  duplicate input — so it no longer allocates and a literal `dims` propagates
  to a concrete `NTuple`. The kept dims are built with `ntuple(Val(N-K))` (a
  K-dim reduction always drops exactly K dims, so the kept length is type-
  known) instead of a value-length filter, and the plan constructors `map`
  over that tuple rather than `ntuple(…, Val(length(keep)))`. Result:
  `sum(u; dims=2)`, `mapreduce_haloarray_dims`, `DimReductionPlan`, and the
  hoisted `reduce!` all infer a concrete result on `LocalHaloArray` /
  `ThreadedHaloArray`, even for a runtime `dims::Int`. (The collection
  one-shot stays dynamic — its field-vs-spatial split length is value-
  dependent — but a hoisted collection `reduce!` is stable.)

### Fixed
- **`mapfoldl`/`mapfoldr` with `dims=` throw a clean error on every backend**:
  the guard covered only `ThreadedHaloArray`, so on a `LocalHaloArray` the
  call fell through to Base's dims-less `mapfoldl`, producing an obscure
  "no method matching mapfoldl(…; dims)" `MethodError` instead of the intended
  "folds with `dims=` are not supported" `ArgumentError`.
- **`interior_range(m::MaybeHaloArray)` is active-guarded** like
  `interior_view`: an inactive reduction result used to return valid-looking
  ranges into its placeholder data (silently reading zeros) while
  `interior_view` correctly errored — the two accessors now agree.
- **`free!` on a primary `HaloArray` gives a descriptive error** instead of a
  `MethodError`: `free!` releases only the sub-communicator of a reduction
  result (a `MaybeHaloArray`); calling it on a bare, unwrapped `HaloArray`
  (which owns its topology) now explains that rather than failing on dispatch.
- **`dims=` reductions keep GPU-backed arrays on the device**: the reduced
  output (and, on MPI, its exchange buffers) is allocated with `similar` on
  the source's parent instead of the CPU `zeros` constructors, and the
  result assembly uses broadcast assignments instead of strided `copyto!`.
  Previously `sum(adapt(JLArray, u); dims=2)` threw "Scalar indexing is
  disallowed" and any GPU dims-reduction would have landed on the host.
- **`ThreadedHaloArray` dims-reductions returned silently wrong values**: the
  generic tile driver combined the per-tile reduced arrays with `op` across
  *all* tiles — elementwise-mixing tiles that lie along kept dimensions (e.g.
  column sums over a `(2,1)` tiling summed the two tile halves together). The
  tiled backend now reduces each tile and assembles: tiles along removed
  dimensions combine with `op`, tiles along kept dimensions land at their
  global offset. `mapfoldl`/`mapfoldr` with `dims=` on a tiled array throw
  instead of going through the same broken combine.
- **Three examples never ran their simulation**: `relativistic_hydro_mu0_2d`,
  `mu0_3d` and `Tmu_3d` had the driver call commented out, so the CI smoke
  tests only checked that they parse. The drivers auto-run again.
- The examples environment could not resolve against HaloArrays 0.3.0
  (`examples/Project.toml` required DiffEqBase 7; the package compat says 6).

## [0.3.0]

### Changed (breaking)
- **One initializer, one callback.** `fill_from_local_indices!` was removed: a
  local-index fill makes the global field depend on the domain decomposition,
  contradicting the backend-agnostic promise (`interior_view(u) .= …` covers the
  rare legitimate use). `fill_from_global_indices!` is the single initializer;
  its callback receives the **index tuple** `f(I)` (the docstring previously
  showed a splatted form that never worked) and it returns `u`.
- **Uniform returns.** Every public mutating driver now returns its array on
  every backend — `halo_exchange!`, `start_/finish_halo_exchange!`,
  `boundary_condition!` (whole-array, per-face, collections, threaded) and the
  `_threads!` variants. The MPI methods previously returned `nothing`, breaking
  backend-agnostic chaining.
- **`unit_vector` is the single name for Cartesian unit steps** — new methods on
  halo arrays and `Val(N)` (`unit_vector(u[, dim])`) absorb the internal
  `face_offset` (deleted) and the private `versors` the examples used to reach for.
- **View helpers renamed and reordered**: `get_send_view(s, d, u[, tile])` →
  `edge_view(u, s, d[, tile])` and `get_recv_view(…)` → `ghost_view(u, s, d[, tile])`
  — array first like every other helper, tile last, and names that are correct in
  both of their roles (boundary conditions *and* the MPI exchange, which sends the
  edge and receives into the ghost). `tile = nothing` means "whole array", so
  backend-generic code can pass a tile handle straight through.
- **`get_comm` → `communicator`, `isactive` → `is_active`** — the last `get_`
  holdouts and the one predicate that didn't follow the package's underscored
  naming.
- **Coupled boundary conditions: one method, every backend.** The canonical
  signature is now `apply_coupled_bc!(bc, state, side, dim, tile)` with
  `tile === nothing` on Local/MPI fields and the boundary tile id on threaded
  fields — mirroring `FunctionBC`'s backend-uniform design. The legacy split
  4-arg / per-tile 5-arg methods still dispatch.
- **Every per-tile operation is written once over the tile drivers.** Two tiny
  drivers over the one-tile decomposition (single-block arrays are a one-tile
  decomposition; `ThreadedHaloArray` splits its tiles across the thread
  backend) — `_foreach_tile` and its reduce sibling `_mapreduce_tile` — replace
  the per-backend method pairs: `fill!`, `copyto!`, `fill_from_global_indices!`,
  the BLAS-1 family (`rmul!`/`lmul!`/`axpy!`/`axpby!` and
  `swap!`/`rotate!`/`reflect!`), and the reductions' local parts
  (`mapreduce`/`mapfoldl`/`mapfoldr`, `any`/`all`, `sum`, `norm`, `dot`). The
  MPI `HaloArray` reductions are now literally `Allreduce(local part)`, so each
  reduction's local math exists in exactly one place. A/B benchmarked: values
  bit-identical, Local path 0-alloc and time-identical, threaded within noise.
- **`copyto!` between halo arrays now validates shape on every backend** — one
  uniform guard (global size, tile layout, per-tile padded storage). This
  subsumes the old threaded-only checks and newly rejects copies between arrays
  with **different halo widths**, which the single-block path previously
  performed as a silently misaligned raw-storage copy.
- **Boundary-condition ghost-fill kernels pair `ghost_view` with `edge_view`.**
  Each is a single fused broadcast: Reflecting/Antireflecting mirror via a
  reversed-range view (the reversal is side-independent in slab-local
  coordinates), Repeating broadcast-expands the wall slice across the ghost
  thickness, and local Periodic is one copy from the opposite side's edge —
  visibly the same operation as the halo exchange (`_periodic_into!` deleted).
  On GPU parents each face is one kernel launch instead of one per halo layer.

### Deprecated
- `get_send_view`, `get_recv_view` (all arities, old argument order), `get_comm`,
  and `isactive` remain as `@deprecate` shims; they will be removed in 0.4.

### Fixed
- **Implicit OrdinaryDiffEq solves on distributed states.** OrdinaryDiffEq wraps
  every iterative linear solver with error-weight preconditioners
  `Diagonal(weight)` where `weight` is a halo array; LinearAlgebra's generic
  diagonal kernels apply them by scalar-indexing *global* indices — fine on one
  rank by accident, an error on 2+. New elementwise `mul!`/`ldiv!` methods for
  `Diagonal`-of-halo-array route through the interior broadcast (no
  communication, every backend).
- **`iterate(::ThreadedHaloArray)` returned the indices, not the values**, so
  `collect`, comprehensions, and generic `copyto!` silently produced `1, 2, 3, …`
  regardless of contents.
- **CI actually runs the distributed implicit regression test** — the MPI job now
  installs OrdinaryDiffEq/LinearSolve/Krylov; previously the runtests gate
  silently skipped `test_mpi_implicit.jl` while the job stayed green.
- **`norm(u, p)` honors Base's contract for the special exponents**: `p = -Inf`
  (minimum `|x|`) and `p = 0` (count of nonzeros) previously went through the
  generic `abs(x)^p` branch and returned garbage; `p = 1` no longer pays a float
  power per element. Collection p-norms mirrored. (The p-norm stays expressed in
  global `mapreduce` vocabulary, which is what makes the MPI p-norm correct by
  inheritance.)

### Added
- **`benchmark/` harness** — stencil throughput (Local vs Threaded, Mcell/s) and
  MPI exchange cost vs message size including how much the split
  `start_/finish_halo_exchange!` overlap hides (`HALO_BENCH_QUICK=1` for smoke runs).
- **`Diagonal`-of-halo-array operators** (`mul!` 3/5-arg, `ldiv!` 2/3-arg) —
  Jacobi/error-weight preconditioning works on every backend.
- **`FieldCollection` is exported** (the concrete type behind the
  `MultiHaloArray`/`ArrayOfHaloArray` aliases).
- **Device-array test coverage for the reductions** — `sum`/`norm`/`dot`/
  `mapreduce`/`fill!`/`copyto!` on a JLArray-backed array (scalar indexing
  forbidden), locking the generic non-`Array` fallbacks of
  `_interior_acc`/`_interior_dot`; previously only the BLAS-1 ops were
  device-tested.

## [0.2.0]

### Added
- **`FunctionBC`** — a custom per-field boundary condition from a plain function,
  running inside `synchronize_halo!` like a built-in and on every backend (single,
  MPI, threaded). Called per face as `f(ghost, edge, side, dim, hw, origin)`, where
  `origin` is the global `CartesianIndex` of the ghost slab — so position-dependent
  conditions are a broadcast that stays correct under MPI/thread decomposition and
  runs on GPU. One mechanism now covers value-, gradient-, and position-based BCs;
  cross-field conditions remain `apply_coupled_bc!`.
- **Multi-GPU MPI example** (`examples/heat/multigpu_mpi_2d.jl`): one MPI rank per
  GPU, a device-resident `HaloArray`, and GPU-to-GPU **CUDA-aware-MPI** halo
  exchange — **validated on CINECA Leonardo** (1 and 4× A100, global `‖u‖₂`
  bit-identical to the CPU reference).
- **`examples/heat/RUNNING_ON_LEONARDO.md`** — a tested HPC deployment recipe
  (system OpenMPI + system parallel HDF5 + CUDA local toolkit + `srun --mpi=pmix_v3`).
- **`Adapt.jl` support** — move a `HaloArray` between host and device (`cu(halo)` /
  `adapt`), with device-following halo buffers.
- **LinearSolve / Krylov extension** — matrix-free solvers that operate directly on
  halo arrays as coordinate-free vectors: `HaloKrylov`, `HaloCG`, `HaloBiCGStab`,
  `HaloMINRES`, `HaloGMRES`.
- **`norm` for `MultiHaloArray` / `ArrayOfHaloArray` / `MaybeHaloArray`.**

### Changed
- **Kernel-region types renamed** for clarity ("region" now reads as a *range*
  concept; these are positioned launch windows): `CellKernelRegion`→`CellWindow`,
  `FaceKernelRegion`→`FaceWindow`, and the 2-colored (red-black) variants
  `ColoredCellKernelRegion`→`CellCheckerboard`, `ColoredFaceKernelRegion`→
  `FaceCheckerboard`. The cell/face range and window accessors were also made more
  idiomatic — the `get_` prefix was dropped (`get_send_view`/`get_recv_view`/
  `get_comm` keep theirs) and the separate colored accessors were folded into the
  base ones via an optional `color` argument (dispatch). The family is now
  `interior_cells(ranges[, color])`, `interior_faces(ranges, dim[, color])`,
  `interior_cell_window`/`interior_face_window(ranges[, …][, color])` (a `color`
  returns the checkerboard variant), plus `unit_vector(ranges, dim)`.
- **Face loops simplified to one accessor.** The separate `left_face`/
  `internal_face`/`right_face` (and their `*_window`) were collapsed into a single
  `interior_faces(ranges, dim)` — every face touching the interior — and the
  flux-divergence loop now scatters each face's flux onto *both* adjacent cells
  (the two boundary faces also write a ghost cell, which is in-bounds and harmless,
  so the per-face owned-side flags on `FaceWindow`/`FaceCheckerboard` are gone).
  `accumulate_flux_divergence!` keeps the same signature.
- **HDF5 is now a weak dependency** (`HaloArraysHDF5Ext`): `using HaloArrays` no
  longer pulls in HDF5 (and its MPI-built JLLs, which clash with a system
  CUDA-aware MPI). The I/O API loads only when you `using HDF5`.
- Examples use a single KernelAbstractions path for both CPU and GPU (removed the
  hand-written CPU scalar loops).
- `to_bc` (boundary-condition normalization) now uses multiple dispatch instead of
  an `if`/`isa` ladder, so a new `:symbol` shortcut can be registered by an
  extension via `to_bc(::Val{:name})` without editing the package.
- README trimmed to essentials.

### Performance
- Fast contiguous `@simd` interior reductions for `sum`/`dot`/`norm` (~5× on the
  matrix-free Krylov path), gated on `::Array` parents so GPU parents keep a
  device-side fallback.
- BLAS-1 contiguous SIMD kernels for `axpy!`/`axpby!`/`rmul!`/`lmul!` on `Array`
  parents; `swap!`/`rotate!`/`reflect!` made GPU-safe.
- Collection and `dot` reductions are now zero-allocation.

### Fixed
- Closed an `O(N)` hot-path allocation leak in collection/`Maybe` `norm`.
- Multi-GPU example world-age error (load the GPU package at top level).
- Keep interior reductions GPU-safe (SIMD only for `Array` parents).
- CI: documentation `@autodocs` source-file selection and the MPI-test environment
  updated for the HDF5 weak-dependency move; bumped Node-20 GitHub Actions to
  Node-24 versions.

## [0.1.0]

- Initial version: `LocalHaloArray`, `ThreadedHaloArray`, and MPI `HaloArray`
  behind one halo-exchange API; multi-field containers; boundary conditions
  (periodic, reflecting, antireflecting, repeating, custom, coupled); global
  reductions; `gather` and HDF5 output; OrdinaryDiffEq integration; thread-backend
  abstraction (OhMyThreads / Serial / Polyester); KernelAbstractions GPU path.

[0.2.0]: https://github.com/fafafrens/HaloArrays.jl/releases/tag/v0.2.0
[0.1.0]: https://github.com/fafafrens/HaloArrays.jl/releases/tag/v0.1.0
