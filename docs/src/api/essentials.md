# API essentials

A short tour of the names most programs need. Everything here is documented in
full on the reference pages that follow — this page is the "start here" so the
common API isn't buried among the advanced kernel and threading internals.

## Arrays

- Single-process: [`LocalHaloArray`](@ref)
- Distributed (MPI): [`HaloArray`](@ref) on a [`CartesianTopology`](@ref)
- Threads: the same two, built with `chunks=n, thread_backend=ThreadsBackend()`
  (their loops run in chunks of the cells)
- Several fields on one grid: [`MultiHaloArray`](@ref) — built per backend with
  `MultiHaloArray(LocalHaloArray, …)` / `MultiHaloArray(HaloArray, …)`; a
  field is reached by name or by position

## Reading and sizing the data

- [`interior_view`](@ref) — a view of the ghost-free cells this process owns
  (read or write the owned region directly)
- Sizes: [`interior_size`](@ref) (owned), `size` (whole domain),
  [`grid_size`](@ref) and [`component_size`](@ref) (the domain without the
  components of a cell, and the shape of those components),
  [`storage_size`](@ref) (padded backing); index ranges with
  [`interior_range`](@ref)
- `parent` — the field container of a collection; `field_storages` —
  the raw padded backing array of every field, for ghost-offset stencils
  ([`field_storages`](@ref))

## Filling and updating

- `fill!(u, x)` sets the interior only; broadcast (`u .= …`) and reductions
  (`sum`, `maximum`, `mapreduce`, …) all operate on the interior
- Initialise from a coordinate function with
  [`fill_from_global_indices!`](@ref)

## Ghost cells

- [`synchronize_halo!`](@ref) fills every ghost cell — applying boundary
  conditions and exchanging between ranks — in one call
- Boundary-condition types: [`Periodic`](@ref), [`Mirror`](@ref) (constructed by
  [`Reflecting`](@ref) and [`Antireflecting`](@ref)), [`Repeating`](@ref),
  [`Extrapolation`](@ref), [`PerComponent`](@ref), and [`NoBoundaryCondition`](@ref)
  (opt out so you can fill an edge yourself)

## Finite-volume kernels

- [`foreach_block`](@ref) — run a kernel once per block, with one
  [`HaloBlock`](@ref) per array: the storage and the ranges of that block, the
  same on every backend; start every loop here
- [`mapreduce_block`](@ref) — the same with a result, reduced over the whole
  domain (chunks and MPI ranks)
- [`mapreduce_slices`](@ref) — a reduction that keeps some directions: a
  profile or a plane of the whole domain as a plain array, without a gather;
  [`mapreduce_local_slices!`](@ref) is its building block, the slices of this
  rank in an array that stays on the device
- [`PerBlock`](@ref) — one value per block (a random number generator, a
  scratch buffer), handed to the kernel of that block
- [`interior_cells`](@ref) — the cells a block owns, all or one checkerboard
  colour, for stencils, source terms and in-place sweeps
- [`face_pairs`](@ref) — the faces along one direction as pairs of cells, for
  the conservative face-flux update; [`interior_faces`](@ref) underneath
- [`CellRanges`](@ref) — the cells and faces of a block as one struct, for
  code that takes the storage itself and for launched kernels
- [`siteview`](@ref) — a lazy, writable vector of all fields at a local storage
  index; use `copyto!` and broadcasting to read, overwrite, or accumulate
- [`sitevector`](@ref) — the same fields as an `SVector{N}`, `N` from the
  type of the state; for static-array kernels that read a cell and write back
  through `siteview`
  (both take a block, `sitevector(s, I)`, or its storage, `sitevector(parent(s), I)`)

## Distributed (MPI)

- [`CartesianTopology`](@ref) — the process decomposition
- [`gather_haloarray`](@ref) — assemble the global interior into an `Array` on any
  backend (on MPI: the root rank only)

## HDF5 output

- [`append_haloarray!`](@ref) — append the interior as the next step of a
  time-series dataset, into a file you opened with HDF5.jl (collective for MPI)
  or by filename; a snapshot is one append. Gathered snapshots need no library
  call: `A = gather_haloarray(u); is_root(u) && h5write(file, name, A)`

## Restart

- [`save_blocks`](@ref)`(path, u)` / [`load_blocks!`](@ref)`(u, path)` — a restart
  point without a library: each rank writes its own block as raw bytes, the old
  file is replaced only by a complete new one, reading is bit for bit

---

The reference pages below document **every** exported name, grouped by area —
types, the array/layout/reduction core, halo exchange and boundary conditions,
and the loop & kernel-region machinery for GPU/threaded stencils.
