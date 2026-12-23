# Cell and face loops

A sweep over a halo array is written once, as a kernel on one **block**.
[`foreach_block`](@ref) runs the kernel on every block and hands it one
[`HaloBlock`](@ref) per array: the padded storage of that block together with
its loop regions. A `LocalHaloArray` or an MPI `HaloArray` is one block, or,
built with `chunks=`, one block per chunk of its cells, run on its thread
backend; a `ThreadedHaloArray` has one block per tile. The kernel is the same
on all of them and never sees a chunk or tile number:

```julia
function laplacian!(du, u, inv_h2)
    foreach_block(du, u) do d, s                   # the blocks of du and of u
        e1, e2 = unit_vector(s, 1), unit_vector(s, 2)
        @inbounds for I in interior_cells(s)
            d[I] = (s[I + e1] + s[I - e1] + s[I + e2] + s[I - e2] - 4s[I]) * inv_h2
        end
    end
    return du
end
```

A block answers one question: *which storage cells does this sweep visit, in
what order, and which of them may be updated at the same time?* Its indices
are **storage coordinates**, ghosts included, so every neighbour read is in
bounds (see [Index spaces](indexing.md)). Fill the ghosts with
[`synchronize_halo!`](@ref) before the loop, as always.

A 1-D block with halo width 1 and six owned cells, as the block sees it:

```
storage index    1   2   3   4   5   6   7   8
                 g   ·   ·   ·   ·   ·   ·   g      interior_cells(s) = 2:7
global index         1   2   3   4   5   6          global_index(s, I)
cell colour          1   0   1   0   1   0          mod(global index, 2)
faces, by IL       1   2   3   4   5   6   7        face_pairs(s, 1) = (1, 2), (2, 3), …, (7, 8)
face colour        1   0   1   0   1   0   1        mod(IL, 2)
```

| on a block `s` | gives |
|:---------------|:------|
| [`interior_cells`](@ref)`(s)`, `interior_cells(s, color)` | the cells it owns, all or one colour |
| [`face_pairs`](@ref)`(s, d)`, `face_pairs(s, d, color)` | its faces along `d`, as the pair of cells on either side |
| [`interior_faces`](@ref)`(s, d[, color])`, [`unit_vector`](@ref)`(s, d)` | the faces by their lower cell, and the step across one |
| `s[I]`, `s[I] = v` | one cell of a single array |
| [`sitevector`](@ref)`(s, I)`, [`siteview`](@ref)`(s, I)` | all fields of a collection at one cell |
| `s.rho`, [`eachfield`](@ref)`(s)` | the block of one field of a collection |
| [`global_index`](@ref)`(s, I)` | the position of a cell in the whole domain |
| `eltype(s)` | the number type, for an accumulator |
| `interior_view(s)` | the owned cells of a single-array block as one array (a broadcast, a BLAS call) |
| [`interior_cell_window`](@ref)`(s[, color])`, [`interior_face_window`](@ref)`(s, d[, color])`, [`linear_cell_window`](@ref)`(s[, color])` | the launch windows of [Kernel windows](@ref) |

The arrays of one call are indexed with the same storage index, so they must
lay out their cells alike: the same block size and halo width, and on threaded
arrays the same tiling and thread backend. Anything else is refused before the
kernel runs. Blocks of a threaded array run concurrently, so a kernel writes
only to the blocks it receives.

## Cell loops

[`interior_cells`](@ref)`(s)` is the `CartesianIndices` of every cell the block
owns. This is the loop of the Laplacian above: an out-of-place stencil, a
source term, anything that reads neighbours and writes a different array.
[`unit_vector`](@ref)`(s, d)` is the step to the next cell along `d`.

When a term depends on where the cell is, ask the block:
[`global_index`](@ref)`(s, I)` is the position in the whole domain, the same on
one block, on every tile and on every rank.

```julia
foreach_block(u) do s
    @inbounds for I in interior_cells(s)
        i, j = Tuple(global_index(s, I))
        s[I] = sinpi(2 * (i - 0.5) / nx) * cospi(2 * (j - 0.5) / ny)
    end
end
```

### Checkerboard colours

An **in-place** nearest-neighbour update, Gauss–Seidel, SOR, a Metropolis
sweep, must not read a neighbour that is being written at the same time. The
checkerboard splits the cells into two colours such that no two cells of one
colour are neighbours, so one colour can be updated in any order, in parallel,
reading only the other.

A cell's colour is the parity of its **global** index, `mod(sum(I), 2)` with
`I` the global index tuple. Global, not storage, so that the colouring is one
continuous checkerboard across rank and tile seams: the ghost cells a block
receives from its neighbour have the colour they have in the neighbour.

[`interior_cells`](@ref)`(s, color)` returns the cells of one colour, `0` or
`1`, as a **tuple** of strided `CartesianIndices`: a checkerboard in `N`
dimensions is not one rectangular stride-2 range, so the helper fixes the
parity of the first `N-1` coordinates in every one of the `2^(N-1)` ways and
lets the last coordinate step by two. Iterate the tuple, then each range:

```julia
h2 = dx^2
for color in (0, 1)
    foreach_block(u, rhs) do s, f
        e1, e2 = unit_vector(s, 1), unit_vector(s, 2)
        @inbounds for cells in interior_cells(s, color), I in cells
            s[I] = 0.25 * (s[I + e1] + s[I - e1] + s[I + e2] + s[I - e2] - h2 * f[I])
        end
    end
    synchronize_halo!(u)        # the other colour's ghosts changed on the neighbours
end
```

The colour loop is **outside** `foreach_block`, and the synchronisation
between the colours is part of the method: after colour 0 is updated on every
block, colour 1 reads colour-0 neighbours, some of which sit in the ghost
cells and were updated by another rank or tile. Only an update that reads no
neighbour may loop over both colours inside one block.

## Face loops

A finite-volume update evaluates one numerical flux per **face** and scatters
it, with opposite signs, onto the two cells the face separates.
[`face_pairs`](@ref)`(s, d)` yields those two cells for every face along `d`
that touches the interior: `n + 1` faces for `n` cells, the first and last of
them the two boundary faces, `ghost | interior` and `interior | ghost`.

```julia
foreach_block(du, u) do d, s
    @inbounds for (IL, IR) in face_pairs(s, dim)       # the cell below and the cell above each face
        F = numerical_flux(s[IL], s[IR])
        d[IL] -= F * inv_dx
        d[IR] += F * inv_dx
    end
end
```

At the two boundary faces one of the two writes lands on a ghost cell of `du`.
That cell is allocated, nobody reads it, and the next `synchronize_halo!(du)`
overwrites it, so the loop has no branch.

A face is named by its **lower** cell: [`interior_faces`](@ref)`(s, d)` is the
range of the lower cells, and the upper one is `IL + unit_vector(s, d)`;
`face_pairs` is that sum done for you. Because of the boundary faces, a face
loop along `d` needs a halo width of at least 1 along `d`: on an array with
[a width per dimension](indexing.md#Storage) the face helpers throw for a
dimension of width 0 and work along the others.

### Face colours

Two faces along `d` that are adjacent share a cell, so a **parallel** scatter
over all faces races on every cell. Faces two apart share nothing.
`face_pairs(s, d, color)` (and `interior_faces(s, d, color)`) gives the faces
whose lower cell has coordinate parity `color` along `d`, with step 2 in that
direction; scatter one colour, then the other. The face colour is the parity
of the **storage** coordinate, not the global one: the race it prevents is
between writes into one block's storage, and nothing has to agree across a
seam. The two colours together are the full face set.

The blocks of an array built with `chunks=` are pieces of **one** storage, so
there the scatter above must be written by colour: at a chunk boundary the
upper cell of a face belongs to the next chunk, which is scattering at the
same time.

```julia
for dim in 1:2, color in 0:1
    foreach_block(du, u) do d, s
        @inbounds for (IL, IR) in face_pairs(s, dim, color)
            F = flux(s[IL], s[IR])
            d[IL] -= F
            d[IR] += F
        end
    end
end
```

Each face is still visited once: an inner chunk leaves the face below its
first row to the chunk below. The same loop is correct on every other array
(one block, tiles, ranks), so a kernel written by colour runs everywhere.

## Several fields at one cell

The block of a [`MultiHaloArray`](@ref) holds every field, and one storage
index addresses the same cell of all of them. Two accessors read and write
all the fields there:

- [`sitevector`](@ref)`(s, I)` returns the fields at cell `I` as an
  `SVector{N}`, `N` known from the type of the block: a copy, for arithmetic.
- [`siteview`](@ref)`(s, I)` returns a lazy, writable vector of the fields,
  for writing back.

A cell update of a conserved state, every field read once, every field written
once, is then one `SVector` expression:

```julia
foreach_block(dstate, state) do d, s
    e1, e2 = unit_vector(s, 1), unit_vector(s, 2)
    @inbounds for I in interior_cells(s)
        q = sitevector(s, I)                           # SVector{4}: ρ, ρu, ρv, E at this cell
        siteview(d, I) .= rhs(q, sitevector(s, I + e1), sitevector(s, I - e1),
                                 sitevector(s, I + e2), sitevector(s, I - e2))
    end
end
```

and the conservative flux update, where the numerical flux takes and returns
an `SVector`, is the face loop of the previous section:

```julia
foreach_block(dstate, state) do d, s
    @inbounds for (IL, IR) in face_pairs(s, dim)
        F = scale * hll_flux(sitevector(s, IL), sitevector(s, IR))
        siteview(d, IL) .-= F
        siteview(d, IR) .+= F
    end
end
```

It runs as fast as per-field reads and stores written by hand. One field of
the block is `s.rho`, itself a block (`s.rho[I]`); [`eachfield`](@ref)`(s)`
gives them all.

Both accessors take one level of fields. With a nested state, such as
`u = MultiHaloArray((; c, w))` where `c` and `w` are collections, take the
sub-collections of the block and work on each:

```julia
foreach_block(du, u) do d, s
    @inbounds for I in interior_cells(s)
        siteview(d.c, I) .= rhs_c(sitevector(s.c, I), sitevector(s.w, I))
        siteview(d.w, I) .= rhs_w(sitevector(s.c, I), sitevector(s.w, I))
    end
end
```

## Reductions

[`mapreduce_block`](@ref)`(f, op, arrays...)` applies `f` to every block and
reduces the results with `op` over the whole domain: over the tiles and, on
MPI, over the ranks, like `sum` and `mapreduce`. Every rank calls it and every
rank gets the same value. Use it for what a cell-wise `mapreduce(f, op, u)`
cannot express: a reduction that reads neighbours or several fields, or
depends on the position.

```julia
gradient_energy(u, inv_dx) = mapreduce_block(+, u) do s
    acc = zero(eltype(s))
    e1 = unit_vector(s, 1)
    @inbounds for I in interior_cells(s)
        acc += ((s[I + e1] - s[I]) * inv_dx)^2
    end
    acc
end
```

`f` may return a number, a tuple or `NamedTuple` (with an `op` that combines
two of them), an `SVector`, or a small array reduced elementwise with `+`,
which is how a profile along one direction is accumulated: index it by
`global_index(s, I)`.

## Geometry

A [`CellGeometry`](@ref) goes into the same call and arrives as the geometry
of the block, so the metric helpers take the storage index alone on every
backend:

```julia
heat_content(u, g) = mapreduce_block(+, u, g) do s, gb
    acc = zero(eltype(s))
    @inbounds for I in interior_cells(s)
        acc += s[I] * cell_volume(gb, I)
    end
    acc
end
```

On the geometry of a block: [`cell_center`](@ref)`(gb, I)`,
[`cell_width`](@ref), [`cell_volume`](@ref); for the face above cell `I` along
`d`, [`face_area`](@ref)`(gb, d, I)`, [`face_distance`](@ref),
[`face_center`](@ref), [`face_normal`](@ref); one coordinate, `gb.r[I]`. It
also gives the loop regions of its block (`interior_cells(gb)`,
`face_pairs(gb, d)`, `unit_vector(gb, d)`, `global_index(gb, I)`), so a kernel
that needs only the geometry takes only the geometry.

## State of a block

Blocks of a threaded array run at the same time, so a kernel must not share a
random number generator or a scratch buffer with the kernels of the other
blocks. A [`PerBlock`](@ref) holds one value for each block; pass it after
the arrays and the kernel receives the value of its block:

```julia
rngs = PerBlock(b -> MersenneTwister(seed + b), phi)     # f(b) once per block, b = 1, 2, …
work = PerBlock(b -> zeros(16), phi)                     # one buffer per block

for color in (0, 1)
    foreach_block(phi, rngs, work) do s, rng, w          # the generator and the buffer of this block
        e1, e2 = unit_vector(s, 1), unit_vector(s, 2)
        @inbounds for cells in interior_cells(s, color), I in cells
            mean = kappa * (s[I + e1] + s[I - e1] + s[I + e2] + s[I - e2]) / denom
            s[I] = mean + sigma * randn(rng)
        end
    end
    synchronize_halo!(phi)
end
```

The values are built once, outside the loop, so a buffer costs no allocation
per sweep. A `LocalHaloArray` and each MPI rank are one block (seed by rank
yourself, `seed + MPI.Comm_rank(comm)`), or one per chunk when built with
`chunks=`; a `ThreadedHaloArray` has one per tile. The random stream therefore follows the decomposition: for numbers that
do not depend on it, key a counter-based generator on
[`global_index`](@ref)`(s, I)`, as in [Global position in a kernel](@ref).
[`mapreduce_block`](@ref) takes a `PerBlock` in the same way.

## On a GPU

On device storage the block is launched, not looped. The blocks go into a
KernelAbstractions kernel as they are, and the launch window comes from the
block (see [Kernel windows](@ref)):

```julia
@kernel function update!(d, s, w)
    I = cell_index(w, @index(Global, Cartesian))   # the storage cell of this work item
    @inbounds siteview(d, I) .= rhs(sitevector(s, I))
end

foreach_block(dstate, state) do d, s
    w = interior_cell_window(s)
    update!(backend)(d, s, w; ndrange = w.size)
end
```

A kernel launched once per face gets the two cells of its face from
[`face_pair`](@ref)`(window, J)`, the counterpart of `face_pairs`.

## Kernel windows

A `CartesianIndices` is a poor kernel argument. The windows are the same
regions as isbits structs: `first`, the launch `size` to pass as `ndrange`,
and whatever the mapping needs. Inside the kernel, [`cell_index`](@ref)`(region,
J)` turns the work-item index `J` from `@index(Global, NTuple)` into the storage
cell, for every window type. See `examples/tutorials/gpu.jl`.

[`CellWindow`](@ref), from [`interior_cell_window`](@ref)`(s)`, covers every
interior cell; the launch is exact.

[`CellCheckerboard`](@ref), from `interior_cell_window(s, color;
compressed_dim=1)`, covers one colour. The launch is **compressed by two** in
`compressed_dim`: it has `cld(n, 2)` work items along that axis, and
`cell_index` reconstructs the cell by stepping two along it and shifting by 0
or 1 to land on the colour. When the extent is odd the last work item can
reconstruct a cell one past the interior, so a colour kernel always guards with
[`is_cell_index_inbounds`](@ref)`(region, I)`:

```julia
@kernel function red_black!(s, region::CellCheckerboard{2}, h2, f)
    J = @index(Global, NTuple)
    I = cell_index(region, J)
    if is_cell_index_inbounds(region, I)
        @inbounds s[I...] = 0.25 * (s[I[1]+1, I[2]] + s[I[1]-1, I[2]] +
                                    s[I[1], I[2]+1] + s[I[1], I[2]-1] - h2 * f[I...])
    end
end
for color in (0, 1)
    foreach_block(u, rhs) do s, f
        region = interior_cell_window(s, color)
        red_black!(backend, (16, 16))(s, region, h2, f; ndrange=region.size)
    end
    synchronize_halo!(u)
end
```

The window carries the block's parity offset, so the colour is the global one
here too. `compressed_dim` is a free choice; the default is the first axis.

[`FaceWindow`](@ref), from [`interior_face_window`](@ref)`(s, d)`, maps `J` to
the lower cell and stores the `offset` to the upper one, `IR = IL +
region.offset`; [`face_pair`](@ref)`(region, J)` returns both. [`FaceCheckerboard`](@ref), from `interior_face_window(s, d,
color)`, is one face colour with a `stride` of two along `d`; face launches are
exact, the in-bounds check only guards against launch overshoot.

### Linear-index windows

A kernel that addresses the storage through a Cartesian index redoes the
conversion to a linear address for every neighbour read. A
[`LinearCellWindow`](@ref), from [`linear_cell_window`](@ref)`(s[,
color])`, converts once per cell: [`cell_linear_index`](@ref)`(w, J)` is the
storage linear index of the work item's cell and [`cell_strides`](@ref)`(w)`
are the neighbour offsets, so a nearest-neighbour stencil reads `x[i + s[d]]`
and `x[i - s[d]]` with one add each. The index type is `Int32` unless the
storage exceeds `2^31` elements (`index_type=Int`). Measured on Metal this is
1.4 to 2 times faster than `cell_index` for nearest-neighbour stencils in 4-D.

```julia
@kernel function update!(x, w, m2)
    J = @index(Global, NTuple)
    if is_cell_linear_index_inbounds(w, J)  # takes the LAUNCH index, unlike is_cell_index_inbounds
        i = cell_linear_index(w, J)
        s = cell_strides(w)
        ϕ₊ = map(sμ -> x[i + sμ], s)
        ϕ₋ = map(sμ -> x[i - sμ], s)
        x[i] = ...
    end
end
foreach_block(u) do s
    w = linear_cell_window(s, color)
    update!(backend)(parent(s), w, m2; ndrange=w.size)    # the kernel indexes the plain array
end
```

With several fields, [`sitevector`](@ref) and [`siteview`](@ref) take the same
linear index on the storage of the block (`ϕ = parent(s)`, a tuple
or `NamedTuple` of padded arrays): `sitevector(ϕ, i)` reads every field at the
cell, `sitevector(ϕ, i + s[d])` at a neighbour, and `siteview(ϕ, i) .= q`
writes. One offset serves all fields. With a `CartesianIndex` each field
converts its own index: an O(4) checkerboard Metropolis sweep in 3-D on Metal
(four fields, six neighbours) ran 1.4 to 1.5 times slower that way, and the
linear form matched hand-written per-field access.

### Global position in a kernel

Every cell window carries the block's offset between storage and global
coordinates, so [`global_cell_index`](@ref)`(region, J)` is the position of the
work item's cell in the whole domain, the value `interior_to_global_index`
gives on the host. It is the same on one block, on every tile and on every MPI
rank. Use it for whatever must not depend on the decomposition: a coefficient
that varies in space, or the counter of a counter-based random number
generator, so that a Monte Carlo run gives the same fields on 1 or 4 ranks.

```julia
g    = global_cell_index(w, J)                    # in the kernel; (gx, gy, gz)
site = UInt64(g[1] - 1) + GX * (UInt64(g[2] - 1) + GY * UInt64(g[3] - 1))   # GX, GY: size(u), passed in
```

For a `LinearCellWindow`, [`cell_coordinates`](@ref)`(w, J)` gives the storage
coordinates of the cell (the counterpart of `cell_index`); neither needs a
division.

Closures in a kernel body, such as the `map(sμ -> ..., s)` above, should be
marked `@inline` once they capture several arrays: `map(@inline(sμ ->
sitevector(ϕ, i + sμ) + sitevector(ϕ, i - sμ)), s)`. Left to the compiler, such
a closure can stay a real function call that passes its captures through stack
memory. An O(4) Metropolis sweep on an A100 ran 7 times slower that way (0.45
against 0.06 ns per site), with no error or warning; `@device_code_llvm` shows
the calls and the `alloca`s.

Note the two in-bounds guards differ: [`is_cell_index_inbounds`](@ref) takes
the reconstructed storage cell, [`is_cell_linear_index_inbounds`](@ref) takes
the launch index, before any conversion. A full linear window needs no guard
and the check returns `true`.

## Which form

| sweep | on a block `s` |
|:------|:---------------|
| out-of-place stencil, source term, any read-neighbours-write-elsewhere | `interior_cells(s)`; `interior_cell_window(s)` on a GPU |
| in-place nearest-neighbour update (Gauss–Seidel, SOR, Metropolis) | `interior_cells(s, color)`; `interior_cell_window(s, color)` on a GPU; `synchronize_halo!` between the colours |
| conservative flux update | `face_pairs(s, d)`, with `sitevector` / `siteview` for several fields; `interior_face_window(s, d)` and `face_pair` on a GPU |
| the same with a parallel scatter and no atomics | `face_pairs(s, d, color)`; `interior_face_window(s, d, color)` on a GPU |
| all fields of a collection at one cell | `sitevector(s, I)` to read, `siteview(s, I)` to write |
| a sum, norm or profile that reads neighbours or several fields | `mapreduce_block` |
| a generator or a scratch buffer of the block | `PerBlock(f, u)`, passed after the arrays |
| metric factors | pass the `CellGeometry` to the same call: `cell_volume(gb, I)`, `face_area(gb, d, I)` |
| nearest-neighbour stencil on a GPU | `linear_cell_window(s)` with `cell_strides` |

## Ranges and storage by hand

A block is two things you can also take yourself: the storage of one tile,
[`tile_parent`](@ref)`(u, t)` (`parent(u)` for a single-block array), and its
ranges, [`CellRanges`](@ref)`(u, t)` and [`FaceRanges`](@ref)`(u)`.
`parent(s)`, `CellRanges(s)` and `FaceRanges(s)` return them from a block.
Every helper of this page takes the ranges where it takes a block
(`interior_cells(cr)`, `interior_faces(fr, d)`, `face_pairs(fr, d)`,
`interior_cell_window(cr)`), and the site accessors take the storage of a tile
(`sitevector(tile_parent(state, t), I)`), so the Laplacian of the top of the
page is, written by hand:

```julia
tile_foreach(u) do t                               # 1:tile_count(u), on the thread backend
    s, d = tile_parent(u, t), tile_parent(du, t)
    e1, e2 = unit_vector(u, 1), unit_vector(u, 2)
    @inbounds for I in interior_cells(CellRanges(u, t))
        d[I] = (s[I + e1] + s[I - e1] + s[I + e2] + s[I - e2] - 4s[I]) * inv_h2
    end
end
```

This is the layer `foreach_block` is built on. It has no advantage in speed,
and new code has no reason to start here. If you do write it, build the
ranges per tile and look the tile up once, outside the cell loop: on a
`ThreadedHaloArray`, `sitevector(state, I)` on the collection has no storage
to address and throws, and a loop that looked its tile up at every access
would reload it after every store (a 2-D relativistic flux loop ran 2.7 times
slower that way).
