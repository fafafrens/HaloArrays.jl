# Good habits

The package is built so that code written for one backend runs on the others.
That holds as long as the code respects a few conventions, most of which follow
from the [index spaces](indexing.md). This page states them as rules, each with
the reason and the idiomatic form.

## Own the interior, let the package fill the ghosts

Write only to the owned cells, through [`interior_view`](@ref) or
[`fill_from_global_indices!`](@ref), and call [`synchronize_halo!`](@ref)
before any read that touches a ghost cell. The ghosts are stale until then:
whatever the last synchronisation left there.

```julia
interior_view(u) .= initial
synchronize_halo!(u)              # ghosts valid from here
for step in 1:nsteps
    stencil!(du, u)               # reads ghosts
    interior_view(u) .+= dt .* interior_view(du)
    synchronize_halo!(u)          # again, before the next read
end
```

`synchronize_halo!` is the **only** place ghosts are filled, on every backend:
the exchange between ranks plus the boundary conditions at the
physical walls. Do not write ghost cells by hand. The one exception is a
coupled boundary condition, which fills the faces you marked
[`NoBoundaryCondition`](@ref) through [`apply_coupled_bc!`](@ref) after the
synchronisation.

Use the split form, [`start_halo_exchange!`](@ref) and
[`finish_halo_exchange!`](@ref), only to overlap communication with work that
does not read the ghosts. The pair is the **exchange alone**: it fills the ghosts
that face a neighbouring rank and does nothing at a physical wall (on a
`LocalHaloArray` both calls are no-ops). The physical-wall ghosts stay stale
until you call [`boundary_condition!`](@ref) after the finish, which is the
second half of what `synchronize_halo!` does:

```julia
start_halo_exchange!(u)
interior_only_work!(u)        # reads no ghost cell
finish_halo_exchange!(u)
boundary_condition!(u)        # now every ghost is valid
stencil!(du, u)
```

## Initialise from global indices

A position-dependent initial condition is a function of the **global** index.
Hand it to [`fill_from_global_indices!`](@ref) and let each block fill the
cells it owns:

```julia
fill_from_global_indices!(u) do I
    exp(-((I[1] - 32)^2 + (I[2] - 32)^2) / 50)
end
```

The same `f` gives the same field on one process or on any number
of ranks. A loop over `u[I]` does the same on the serial kinds, slowly, and on
MPI fails for every cell another rank owns. For a collection return one value
per field.

The same applies inside a boundary rule: a condition that varies along the
wall reads [`global_index`](@ref)`(u)`, never the storage index.

## Write hot loops in storage coordinates

A stencil reads neighbours, and a neighbour is an offset in the padded block.
Loop over the cells of a block, which are storage indices, and index the block:

```julia
foreach_block(du, u) do d, s
    e1, e2 = unit_vector(s, 1), unit_vector(s, 2)
    @inbounds for I in interior_cells(s)
        d[I] = (s[I + e1] + s[I - e1] + s[I + e2] + s[I - e2] - 4s[I]) * inv_h2
    end
end
```

Never put `u[i, j]` in such a loop. Scalar indexing takes global coordinates,
checks ownership on every access and, on MPI, warns that it is local-only. It
exists for setup and for printing a value. Linear indexing and slicing of the
halo array are refused outright; slice `interior_view(u)` instead.

## Write one loop for every backend

The loop above is that loop. [`foreach_block`](@ref) runs the kernel once on
a `LocalHaloArray` or on each rank's block of an MPI `HaloArray`, and once per
chunk of an array built with `chunks=`, on the array's [`thread_backend`](@ref). The
kernel takes everything from its blocks (cells, faces, colours, the global
position of a cell), so nothing in it names a backend or a chunk:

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

The chunks of a threaded array run concurrently: a kernel writes only to the
blocks it receives, and accumulates through [`mapreduce_block`](@ref), not
into a captured variable. The chunks are
pieces of one storage, and the kernel must also stay inside its piece: a face
scatter and an in-place stencil run colour by colour there
(`face_pairs(s, d, color)`, `interior_cells(s, color)`).

When you do need a branch between a local and an MPI array, write one method
per type (`LocalHaloArray`, `HaloArray`) rather than testing the type.

## Prefer the bulk operations

Broadcast, `fill!`, `copyto!`, the BLAS-1 updates (`axpy!`, `axpby!`,
`rmul!`, `lmul!`) and the reductions (`sum`, `maximum`, `mapreduce`,
`dot`, `norm`, [`dots!`](@ref)) are written once per backend: interior-only,
threaded over chunks, one kernel on GPU storage, and global on MPI with a
single reduction. They are the fast path and the portable path:

```julia
u .= u .+ dt .* du            # interior only, every backend
r = norm(u)                   # the same number on every rank
```

A plain array in an in-place broadcast is indexed by **global** interior
coordinates on a `LocalHaloArray`, so it is domain-sized,
and must be **owned-size**, shaped like `interior_view(u)`, on MPI. Distribute
global data with `fill_from_global_indices!` first.

## Treat collective calls as collective

On MPI, `synchronize_halo!`, every reduction, `dot`, `norm`,
[`gather_haloarray`](@ref) and
[`append_haloarray!`](@ref) are collective: every rank must call them, in the
same order. Never guard them with a rank test. Test the **result** instead:

```julia
A = gather_haloarray(u)               # every rank calls it
is_root(u) && h5write("snap.h5", "rho", A)
```

[`is_root`](@ref) and [`is_active`](@ref) are `true` on the serial backends,
and `gather_haloarray` returns the array on a `LocalHaloArray`, so the pattern needs no backend branch.
Diagnostics that read `u[I]` on one rank are fine; they do not communicate.

## Allocate once

Build arrays with `similar`, `zero` or `copy` of an existing one so the halo
width, boundary conditions, topology and storage carry over. Preallocate the
work arrays of a time loop outside it.

Every mutating driver returns its array on every backend, so
`u = synchronize_halo!(u)` and `du = laplacian!(du, u, c)` chain safely.

## Keep the storage consistent

Where an array's memory lives is the `storage=` keyword of its constructor,
`storage=CUDA.zeros` or `Metal.zeros` for a device array. The exchange buffers
of an MPI `HaloArray` follow it, the fields of a collection inherit it, and
`similar` preserves it. Moving an existing array with `adapt(CuArray, u)`
moves its boundary conditions too, including the arrays a custom rule
captures. Do not mix host and device arrays in one operation: a broadcast
between them falls back to scalar indexing.

## On a GPU

- No scalar indexing anywhere in the time loop; it is one transfer per element.
- Index the ranges of a block under `@inbounds` in a kernel
  (`@inbounds IL, IR = face_pairs(s, d, color)[J]`): the bounds check of the
  lookup made a coloured face scatter 1.5 times slower on Metal.
- Write stencils as kernels over the ranges of the block (`interior_cells(s)[J]`)
  or, for nearest neighbours, [`interior_cell_window`](@ref)`(s)` with
  [`cell_linear_index`](@ref) and [`cell_strides`](@ref); keep
  the index type `Int32` unless the storage exceeds `2^31` elements.
- Mark a closure handed to `map` or `sum` inside a kernel `@inline`
  (`sum(map(@inline(s -> x[i + s] + x[i - s]), cell_strides(w)))`): the
  compiler may otherwise leave a call in the kernel, which one project
  measured as 7 times slower on an A100.
- On Metal keep the first dimension of a launch at 1024 or below: a longer one
  is 1.5 to 3 times slower per cell. Split the launch or launch a flat range
  ([The shape of the launch](loops.md#The-shape-of-the-launch)).
- Keep the ghost refresh on the device. With a GPU array package loaded,
  `synchronize_halo!` fills all rule faces in one launch and the MPI exchange
  packs its buffers with kernels. One MPI rank per GPU, with a GPU-aware MPI,
  is the supported multi-GPU layout.
- Bring data to the host once, with `gather_haloarray` or `Array(interior_view(u))`,
  not cell by cell.

## With threads

- Threads on one array: `LocalHaloArray(...; chunks=Threads.nthreads(),
  thread_backend=ThreadsBackend())`, or the same keywords on the MPI
  `HaloArray`. The halo refresh stays that of one block. Loops that write a
  neighbour or update in place need colours; the library does not check it.
- Write face scatters by colour from the start
  (`for dim in 1:N, color in 0:1`, `face_pairs(s, dim, color)`): the loop is
  then correct on one block, on chunks and on ranks, and measured no slower
  on a serial array.
- Choose the [`ThreadBackend`](@ref) by per-call overhead: `ThreadsBackend`
  for large loops, `PolyesterBackend` for many small calls, `SerialBackend`
  (the default) to debug a race.

## With several fields

Put fields that share geometry and halo width in a [`MultiHaloArray`](@ref),
so one `synchronize_halo!(state)` and one
`dot(state, state)` cover them all, and the Krylov solvers see one vector.
Keep separate arrays when the halo widths or layouts differ. Read and write
all fields at one cell through [`siteview`](@ref) or [`sitevector`](@ref);
iterate the fields with [`eachfield`](@ref).

A kernel that couples the fields is one block loop over the collection
itself: `foreach_block(dstate, state) do d, s … end` hands the kernel every
field of the block, read with `sitevector(s, I)` and written with
`siteview(d, I)`. Do not loop over the fields and run a block loop on each:
that starts the thread backend once per field.

The bulk operations on a collection (`fill!`, broadcast, `axpy!`, `norm`, …)
do work field by field, so on a threaded collection each of them starts the
thread backend once per field. With small chunks on `ThreadsBackend` that
start-up cost shows (about 13 µs each); `PolyesterBackend` has none and is the
backend for small chunks. A state of many components is better one array with a
field axis than a collection (see
[Choosing a layout for several components](@ref)).

## Instead of …

| instead of | write |
|:-----------|:------|
| `for i in 1:nx, j in 1:ny; u[i, j] = f(i, j); end` | `fill_from_global_indices!(I -> f(I...), u)` |
| `u[i, j]` inside a stencil | `s[I]` over `interior_cells(s)` in `foreach_block(u) do s … end` |
| a hand-written loop on `parent(u)` and `CellRanges(u)` | `foreach_block(u) do s … end` |
| `IR = IL + unit_vector(u, d)` for every face | `for (IL, IR) in face_pairs(s, d)` |
| `u[:, 1]`, `vec(u)`, `u[3]` | `interior_view(u)[:, 1]`, `vec(interior_view(u))`, or `gather_haloarray(u)` |
| writing `parent(u)` ghost cells by hand | `synchronize_halo!(u)`, or a boundary rule, or `apply_coupled_bc!` |
| `if rank == 0; s = sum(u); end` | `s = sum(u)` on every rank, then `is_root(u) && …` |
| `sum(u; dims=2)` | `mapreduce_slices((s, I) -> s[I], +, u; dims=1)`: a plain array of the kept directions, on every rank |
| `u isa HaloArray ? mpi_path : serial_path` | a method on `HaloArray`, one on `LocalHaloArray` |
| `Array(u)` on a distributed array | `gather_haloarray(u)` |
| `cu(parent(u))` and rewrapping | `storage=CUDA.zeros` at construction, or `adapt(CuArray, u)` |
