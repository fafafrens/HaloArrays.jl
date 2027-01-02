# Cell and face loops

A sweep over a halo array is written once, as a kernel on one **block**.
[`foreach_block`](@ref) runs the kernel on every block and hands it one
[`HaloBlock`](@ref) per array: the padded storage of that block together with
its loop regions. A `LocalHaloArray` or an MPI `HaloArray` is one block, or,
built with `chunks=`, one block per chunk of its cells, run on its thread
backend. The kernel is the same
on all of them and never sees a chunk number:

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
| [`interior_cell_window`](@ref)`(s[, color])` | [The cell window](@ref) of a launched kernel |

The arrays of one call are indexed with the same storage index, so they must
lay out their cells alike: the same block size and halo width. Anything else is refused before the
kernel runs. The chunks of a threaded array run concurrently, so a kernel writes
only to the blocks it receives.

## Cell loops

[`interior_cells`](@ref)`(s)` is the `CartesianIndices` of every cell the block
owns. This is the loop of the Laplacian above: an out-of-place stencil, a
source term, anything that reads neighbours and writes a different array.
[`unit_vector`](@ref)`(s, d)` is the step to the next cell along `d`.

When a term depends on where the cell is, ask the block:
[`global_index`](@ref)`(s, I)` is the position in the whole domain, the same on
one block, on every chunk and on every rank.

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
continuous checkerboard across rank and chunk seams: the ghost cells a block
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
cells and were updated by another rank. Only an update that reads no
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
(one block, ranks), so a kernel written by colour runs everywhere.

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
reduces the results with `op` over the whole domain: over the chunks and, on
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

The chunks of a threaded array run at the same time, so a kernel must not share a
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
`chunks=`. The random stream therefore follows the decomposition: for numbers that
do not depend on it, key a counter-based generator on
[`global_index`](@ref)`(s, I)`, as in [Global position in a kernel](@ref).
[`mapreduce_block`](@ref) takes a `PerBlock` in the same way.

## On a GPU

On device storage the block is launched, not looped: the kernel body runs once
per launch index `J` and must find its cell itself. The blocks go into a
KernelAbstractions kernel as they are.

The ranges of a block are plain data, so the kernel takes the same object the
CPU loop iterates and indexes it with the launch index; the launch runs over
its `size`:

```julia
@kernel function update!(d, s, cells)
    @inbounds begin
        I = cells[@index(Global, Cartesian)]       # the storage cell of this work item
        siteview(d, I) .= rhs(sitevector(s, I))
    end
end
foreach_block(dstate, state) do d, s
    cells = interior_cells(s)
    update!(backend)(d, s, cells; ndrange = size(cells))
end

@kernel function scatter!(d, s, pairs, scale)
    @inbounds begin
        IL, IR = pairs[@index(Global, Cartesian)]  # the two cells of this face
        F = scale * flux(sitevector(s, IL), sitevector(s, IR))
        siteview(d, IL) .-= F
        siteview(d, IR) .+= F
    end
end
for dim in 1:2, color in 0:1                       # one colour: no two faces share a cell
    foreach_block(dstate, state) do d, s
        pairs = face_pairs(s, dim, color)
        scatter!(backend)(d, s, pairs, scale; ndrange = size(pairs))
    end
end
```

## The cell window

Two things a range cannot give a kernel: one colour of the cells in a single
launch, and the linear storage index of a cell. Both come from the
[`CellRanges`](@ref) of the block set up for a kernel, [`interior_cell_window`](@ref)`(s[, color])`:
the same isbits struct a loop uses, with a colour, an index type and the layout
of the storage; pass `size(w)` as `ndrange`. For a launch
index `J` from `@index(Global, NTuple)` or `@index(Global, Cartesian)`:

| call | gives |
|:-----|:------|
| [`cell_index`](@ref)`(w, J)` | the cell as a Cartesian storage index |
| [`cell_linear_index`](@ref)`(w, J)`, [`cell_strides`](@ref)`(w)` | the cell as a linear storage index, and the offsets of its neighbours |
| [`global_cell_index`](@ref)`(w, J)`, [`global_cell_linear_index`](@ref)`(w, J)` | the position of the cell in the whole domain, and its site number there |
| [`is_cell_inbounds`](@ref)`(w, J)` | whether `J` is a cell at all |

See `examples/tutorials/gpu.jl`.

### One colour

A colour of the cells is several strided boxes, and a launch is one
rectangle. `interior_cell_window(s, color; compressed_dim=1)` launches over a
rectangle **compressed by two** along `compressed_dim`: it has `cld(n, 2)` work
items along that axis, and the cell of a work item is found by stepping two
along it and shifting by 0 or 1 to land on the colour. When the extent is odd
the last work item of half of the rows is one past the interior, so a colour
kernel always guards with [`is_cell_inbounds`](@ref)`(w, J)`:

```julia
@kernel function red_black!(s, w, e, h2, f)
    J = @index(Global, Cartesian)
    if is_cell_inbounds(w, J)
        I = cell_index(w, J)
        @inbounds s[I] = 0.25 * (s[I + e[1]] + s[I - e[1]] + s[I + e[2]] + s[I - e[2]] - h2 * f[I])
    end
end
for color in (0, 1)
    foreach_block(u, rhs) do s, f
        w = interior_cell_window(s, color)
        red_black!(backend, (16, 16))(s, w, unit_vector(s), h2, f; ndrange=size(w))
    end
    synchronize_halo!(u)
end
```

The window carries the block's offset, so the colour is the global one here
too. `compressed_dim` is a free choice; the default is the first axis. A window
of all cells, `interior_cell_window(s)`, is exact and its guard is always
`true`.

### Linear index

A kernel that addresses the storage through a Cartesian index redoes the
conversion to a linear address for every neighbour read.
[`cell_linear_index`](@ref)`(w, J)` converts once per cell and
[`cell_strides`](@ref)`(w)` are the neighbour offsets, so a nearest-neighbour
stencil reads `x[i + s[d]]` and `x[i - s[d]]` with one add each;
their sum over all directions is
`sum(map(@inline(s -> x[i + s] + x[i - s]), cell_strides(w)))`. Mark such a
closure `@inline`: the strides are a tuple, so `map` unrolls, but whether the
closure is inlined into the kernel is the compiler's choice, and a call left
in a GPU kernel is slow (a project measured 7 times on an A100; on Metal the
plain closure was inlined and as fast as the sum written out). The index type is `Int32` by default and must hold the linear
index of the last cell of ONE array of the block: pass `index_type=UInt32`
up to `2^32` elements and `index_type=Int` above. A window that does not fit
is refused when it is built. The site number in the whole domain is separate
(below) and may be wider than the window's type.
Measured on Metal this is 1.4 to 2 times faster than `cell_index` for
nearest-neighbour stencils in 4-D.

```julia
@kernel function update!(x, w, m2)
    J = @index(Global, NTuple)
    if is_cell_inbounds(w, J)
        i = cell_linear_index(w, J)
        s = cell_strides(w)
        ϕ₊ = map(sμ -> x[i + sμ], s)
        ϕ₋ = map(sμ -> x[i - sμ], s)
        x[i] = ...
    end
end
foreach_block(u) do s
    w = interior_cell_window(s, color)
    update!(backend)(parent(s), w, m2; ndrange=size(w))    # the kernel indexes the plain array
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

The window carries the block's offset between storage and global coordinates,
so [`global_cell_index`](@ref)`(w, J)` is the position of the
work item's cell in the whole domain, the value `interior_to_global_index`
gives on the host. It is the same on one block and on every MPI
rank. Use it for whatever must not depend on the decomposition: a coefficient
that varies in space, or the counter of a counter-based random number
generator, so that a Monte Carlo run gives the same fields on 1 or 4 ranks.

```julia
g    = global_cell_index(w, J)                    # in the kernel; (gx, gy, gz)
site = global_cell_linear_index(w, J)             # the site number: 1-based, column-major over the grid
```

The ranges carry the size of the grid, so nothing is passed, for a collection
and with field axes too. The site number is an `Int`, so a domain of more
than `2^31` cells is numbered correctly whatever the index type of the
window.

[`cell_coordinates`](@ref)`(w, J)` gives the storage coordinates of the cell in
the window's index type (`cell_index` without the conversion to `Int`); none of
these needs a division. With a range in the kernel, the block gives the same
position: [`global_index`](@ref)`(s, I)`.

Closures in a kernel body, such as the `map(sμ -> ..., s)` above, should be
marked `@inline` once they capture several arrays: `map(@inline(sμ ->
sitevector(ϕ, i + sμ) + sitevector(ϕ, i - sμ)), s)`. Left to the compiler, such
a closure can stay a real function call that passes its captures through stack
memory. An O(4) Metropolis sweep on an A100 ran 7 times slower that way (0.45
against 0.06 ns per site), with no error or warning; `@device_code_llvm` shows
the calls and the `alloca`s.

### The shape of the launch

`ndrange=size(w)` gives the launch the shape of the window. On Metal that
shape has a threshold: a thread group holds at most 1024 threads, and a launch
whose FIRST dimension is longer runs 1.5 to 3 times slower per cell. The
symptom shows only when sizes are compared: a red-black sweep of one array
took 0.19 ns per cell at 2048×256² (a colour is 1024 cells long) and 0.53 at
2056×256². Which direction the window compresses does not matter, and neither
does an explicit `workgroupsize`. It is a property of the launch, not of the
window, so the remedy is in the launch; both forms below give the same field,
bit for bit, as the plain one.

**Split the launch.** The cells of one colour do not read each other, so a
colour may be launched in pieces along the first direction, each at most 1024
long. The kernel adds the offset of its piece to the launch index; nothing
else changes, and no ghost refresh is needed between the pieces:

```julia
@kernel function update!(x, w, offset)
    J = @index(Global, NTuple) .+ offset
    if is_cell_inbounds(w, J)
        i = cell_linear_index(w, J)
        ...
    end
end
n = size(w)
step = cld(n[1], cld(n[1], 1024))                            # equal pieces, each at most 1024
for lo in 0:step:n[1]-1
    update!(backend)(x, w, (Int32(lo), Int32(0), Int32(0)); ndrange=(min(step, n[1] - lo), n[2], n[3]))
end
```

**Launch a flat range.** One launch over the number of cells; the kernel
rebuilds the launch index of the window from the flat one:

```julia
@kernel function update!(x, w, n1, n2)                       # n1, n2: the first two sizes of the window, Int32
    k = Int32(@index(Global, Linear)) - Int32(1)
    J = (k % n1 + Int32(1), (k ÷ n1) % n2 + Int32(1), k ÷ (n1 * n2) + Int32(1))
    if is_cell_inbounds(w, J)
        i = cell_linear_index(w, J)
        ...
    end
end
n = map(Int32, size(w))
update!(backend)(x, w, n[1], n[2]; ndrange=prod(size(w)))
```

The number of cells of the launch must fit the index type.

Which of the two is faster depends on the kernel, so measure both. Metal,
M4 Max, ns per cell, shape of the window / split / flat:

| kernel | lattice | shape of the window | split | flat |
|---|---|---|---|---|
| red-black average of one `Float32` array | 2048×256² | 0.19 | 0.19 | 0.15 |
| | 2056×256² | 0.53 | 0.20 | 0.15 |
| | 3072×256² | 0.36 | 0.19 | 0.16 |
| O(4) Metropolis and overrelaxation, four fields (a user's code) | 1536×256² | 2.06 | 2.00 | 1.99 |
| | 3072×256² | 2.71 | 2.10 | 2.40 |

A light stencil gains from the flat range at every size, below the threshold
too. A kernel that reads many neighbours of several fields is as fast with
either below the threshold and faster split above it. Making the long
direction the last one of the grid avoids the threshold without touching the
launch. Other devices were not measured.

## Which form

| sweep | on a block `s` |
|:------|:---------------|
| out-of-place stencil, source term, any read-neighbours-write-elsewhere | `interior_cells(s)`; the same range indexed with the launch index on a GPU |
| in-place nearest-neighbour update (Gauss–Seidel, SOR, Metropolis) | `interior_cells(s, color)`; `interior_cell_window(s, color)` on a GPU; `synchronize_halo!` between the colours |
| conservative flux update | `face_pairs(s, d)`, with `sitevector` / `siteview` for several fields; `face_pairs(s, d)[J]` on a GPU |
| the same with a parallel scatter and no atomics | `face_pairs(s, d, color)`; `face_pairs(s, d, color)[J]` on a GPU |
| all fields of a collection at one cell | `sitevector(s, I)` to read, `siteview(s, I)` to write |
| a sum or norm that reads neighbours or several fields | `mapreduce_block` |
| a profile or a plane: one value per slice of the grid | `mapreduce_slices(f, op, u; dims)` |
| the same for the cells of this rank, kept on the device for a next kernel | `mapreduce_local_slices!(out, f, op, u; dims)` |
| a generator or a scratch buffer of the block | `PerBlock(f, u)`, passed after the arrays |
| metric factors | pass the `CellGeometry` to the same call: `cell_volume(gb, I)`, `face_area(gb, d, I)` |
| nearest-neighbour stencil on a GPU | `interior_cell_window(s)` with `cell_linear_index` and `cell_strides` |

## Ranges and storage by hand

A block is two things you can also take yourself: the storage, `parent(u)`
(for a collection [`field_storages`](@ref)`(state)`, the named tuple of the
arrays of its fields), and its ranges, [`CellRanges`](@ref)`(u)`.
`parent(s)` and `CellRanges(s)` return them from a block.
Every helper of this page takes the ranges where it takes a block
(`interior_cells(cr)`, `interior_faces(fr, d)`, `face_pairs(fr, d)`,
`interior_cell_window(cr, parent(u))`), and the site accessors take the storage
(`sitevector(parent(s), I)`), so the Laplacian of the top of the
page is, written by hand:

```julia
s, d = parent(u), parent(du)
e1, e2 = unit_vector(u, 1), unit_vector(u, 2)
@inbounds for I in interior_cells(CellRanges(u))
    d[I] = (s[I + e1] + s[I - e1] + s[I + e2] + s[I - e2] - 4s[I]) * inv_h2
end
```

This is the layer under `foreach_block`. It has no advantage in speed, it
does not run in chunks, and new code has no reason to start here.
