# ============================================================
# The cells of a block in a launched (GPU) kernel
#
# A kernel is launched once per launch index `J` and has no loop. For all cells
# or all faces the ranges of the block are enough: `interior_cells(s)[J]`,
# `face_pairs(s, dim, color)[J]`. Two things a range cannot give:
#
# - one colour of the cells in ONE launch: it is several strided boxes, so the
#   launch is a rectangle compressed by two along one dimension and each item
#   is shifted by 0 or 1 to land on the colour;
# - the LINEAR storage index of a cell. A stencil that reads `x[I + eμ]` redoes
#   the Cartesian→linear conversion for every neighbour: N multiplies in 64-bit
#   integers, which GPUs emulate (Apple) or run at reduced rate. With the
#   linear index the neighbours are at `i ± sμ`, one add each, in the index
#   type of the window (Int32 by default). Measured on Metal, 48⁴,
#   nearest-neighbour stencils: 1.4× (force kernel) to 2.1× (coloured Metropolis).
#
# `interior_cell_window` sets the ranges of a block up for both: it is the same
# `CellRanges`, with a colour, an index type and the layout of one storage array.
# ============================================================

# ---- construction -------------------------------------------------------

@inline function _column_major_strides(::Type{T}, sz::NTuple{N,Int}) where {T,N}
    ntuple(Val(N)) do d
        s = 1
        for k in 1:d-1
            s *= sz[k]
        end
        T(s)
    end
end

function _check_linear_index_type(::Type{T}, data::AbstractArray) where {T}
    length(data) <= typemax(T) || throw(ArgumentError(
        "a storage of $(length(data)) elements does not fit index_type=$T; pass index_type=Int"))
    return nothing
end

# The index type must also hold the global index of every cell of the window
# (`global_cell_index`): the last one is the largest.
function _check_global_index_type(::Type{T}, ranges::_LoopRanges) where {T}
    last_global = Tuple(last(_owned_cells(ranges))) .+ ranges.global_offset
    all(<=(typemax(T)), last_global) || throw(ArgumentError(
        "the global cell index $(last_global) of this block does not fit index_type=$T; pass index_type=Int"))
    return nothing
end

# With field axes a cell is several entries of the storage. The window addresses
# the FIRST entry of each cell, and its strides are those of the grid dimensions:
# the leading axes are ahead of them in the storage and multiply in.
_field_axis_count((leading, trailing)) = length(leading) + length(trailing)

function _check_storage_ndims(::CellRanges{N}, data, axes) where {N}
    grid = N
    ndims(data) == grid + _field_axis_count(axes) || throw(ArgumentError(
        "interior_cell_window: the ranges have $grid grid dimensions and the storage $(ndims(data)); " *
        "for an array with field axes build the window from the array or the block, " *
        "interior_cell_window(u) or interior_cell_window(block), or pass field_axes=field_axes(u)"))
    return nothing
end

@inline _first_entry(data, first_cell::CartesianIndex, (leading, trailing)) =
    LinearIndices(size(data))[map(one, leading)..., first_cell, map(one, trailing)...]
@inline _grid_strides(::Type{T}, data, (leading, trailing), ::Val{G}) where {T,G} =
    ntuple(d -> _column_major_strides(T, size(data))[length(leading) + d], Val(G))

# The compressed dimension as a `Val`: it is in the type of the window. A number
# is known at run time only; a `Dim(d)` keeps the window type inferred.
@inline _compressed(cells::CellRanges, compressed_dim::Integer) = Val(_check_compressed_dim(cells, Int(compressed_dim)))
@inline _compressed(cells::CellRanges, ::Dim{D}) where {D} = Val(_check_compressed_dim(cells, D))
@inline function _check_compressed_dim(::CellRanges{N}, dim::Int) where {N}
    1 <= dim <= N ||
        throw(ArgumentError("compressed_dim must be a spatial dimension in 1:$N, got $dim"))
    return dim
end

# `storage_color` is the parity, in storage coordinates, of the cells to visit.
# The result is the same ranges in the index type `T`, with the colour and the
# layout of `data`.
function _cell_window(::Val{C}, storage_color::Integer, ranges::_LoopRanges{N}, data::AbstractArray,
                      axes, ::Type{T}) where {C,N,T<:Integer}
    _check_storage_ndims(ranges, data, axes)
    _check_linear_index_type(T, data)
    _check_global_index_type(T, ranges)
    layout = (first=T(_first_entry(data, first(_owned_cells(ranges)), axes)), strides=_grid_strides(T, data, axes, Val(N)))
    return CellRanges{N,C,T,typeof(ranges.halo),typeof(layout)}(
        map(T, ranges.first), ranges.extent, ranges.halo,
        # negative on the first block (minus the halo width), which an unsigned
        # type cannot hold: stored modulo `T`, and added back with the same
        # wrapping arithmetic
        map(o -> o % T, ranges.global_offset),
        map(T, ranges.first_face), T(storage_color), layout)
end

"""
    interior_cell_window(x; index_type=Int32)
    interior_cell_window(x, color; compressed_dim=1, index_type=Int32)
    interior_cell_window(ranges, data[, color]; field_axes=((), ()), kwargs...)

The [`CellRanges`](@ref) of `x`, a block of a block loop or a single-block halo
array, set up for a kernel that is launched once per cell (GPU,
KernelAbstractions): all cells, or one checkerboard `color` (`0`/`1`, the
**global** parity of the cell, as in [`interior_cells`](@ref)). A coloured
launch is compressed by two along `compressed_dim` (a free choice: a number, or
a [`Dim`](@ref), which keeps the type of the ranges inferred) and its
kernel checks [`is_cell_inbounds`](@ref). Launch over `size(w)`.

For a launch index `J`:

| call | gives |
|---|---|
| [`cell_index`](@ref)`(w, J)` | the cell as a Cartesian storage index: `s[I]`, `sitevector(s, I)`, geometry |
| [`cell_linear_index`](@ref)`(w, J)` | the cell as a linear storage index; neighbours at `i ± s` with [`cell_strides`](@ref)`(w)` |
| [`global_cell_index`](@ref)`(w, J)` | the position of the cell in the whole domain |
| [`is_cell_inbounds`](@ref)`(w, J)` | whether `J` is a cell at all (a compressed launch can overshoot by one) |

`index_type` is the type of that arithmetic (`Int32` by default, native on
GPUs).

`index_type` must hold `length` of the storage and the global index of the
block's last cell (an `ArgumentError` otherwise); it may be unsigned.

On an array with field axes ([`field_axes`](@ref)) the window is that of the
grid: `cell_index` is the grid cell, `cell_linear_index` the first entry of the
cell and the strides step from cell to cell, so `sitevector(s, i + sμ)` and
`siteview(d, i)` take the linear index as they take a `CartesianIndex`.

The last form takes the [`CellRanges`](@ref) and the storage array by hand.

```julia
w = interior_cell_window(s, color)            # host, once per colour
@kernel function update!(x, w, m2)
    J = @index(Global, NTuple)
    if is_cell_inbounds(w, J)
        i = cell_linear_index(w, J)
        s = cell_strides(w)
        ϕ₊ = map(sμ -> x[i + sμ], s)          # neighbours: one add each
        ϕ₋ = map(sμ -> x[i - sμ], s)
        x[i] = ...
    end
end
update!(backend)(parent(s), w, m2; ndrange=size(w))
```
"""
function interior_cell_window(ranges::_LoopRanges, data::AbstractArray;
                              index_type::Type{T}=Int32, field_axes=_no_field_axes) where {T<:Integer}
    return _cell_window(Val(0), 0, ranges, data, field_axes, T)
end

function interior_cell_window(ranges::_LoopRanges, data::AbstractArray, color::Integer;
                              compressed_dim=1, index_type::Type{T}=Int32,
                              field_axes=_no_field_axes) where {T<:Integer}
    compressed = _compressed(ranges, compressed_dim)
    storage_color = mod(_check_loop_color(color) - _storage_parity(ranges), 2)
    return _cell_window(compressed, storage_color, ranges, data, field_axes, T)
end

@inline interior_cell_window(u::AbstractSingleHaloArray, color::Integer...; kwargs...) =
    interior_cell_window(CellRanges(u), parent(u), color...; field_axes=field_axes(u), kwargs...)

# ---- from a launch index to a cell ---------------------------------------

# The launch: one item per cell, or, for a colour, half the cells along the
# compressed dimension `C`, rounded up.
Base.size(w::CellRanges{N,0}) where {N} = w.extent
Base.size(w::CellRanges{N,C}) where {N,C} = ntuple(d -> d == C ? cld(w.extent[d], 2) : w.extent[d], Val(N))

"""
    cell_strides(w)

Storage strides of the ranges of [`interior_cell_window`](@ref): the linear offsets of the nearest
neighbours, `x[i + sμ]` / `x[i - sμ]` (the linear-index counterpart of
[`unit_vector`](@ref)).
"""
@inline cell_strides(w::CellRanges) = w.layout.strides

# `foldl`, not `sum`: `sum` promotes Int32 to Int.
@inline _dot_tuple(a::NTuple{N,<:Integer}, b::NTuple{N,<:Integer}) where {N} =
    foldl(+, ntuple(d -> a[d] * b[d], Val(N)))

# The cell of launch index `J`, as offsets from the first cell in the window's
# index type. All cells: one step per launch index.
@inline _cell_offset(::CellRanges{N,0,T}, J::NTuple{N,<:Integer}) where {N,T} =
    ntuple(d -> T(J[d]) - one(T), Val(N))
# One colour: two steps per launch index along `C`, then a shift of 0 or 1
# along `C` so that the coordinates sum to the colour.
@inline function _cell_offset(w::CellRanges{N,C,T}, J::NTuple{N,<:Integer}) where {N,C,T}
    off = ntuple(d -> (T(J[d]) - one(T)) * (d == C ? T(2) : one(T)), Val(N))
    delta = (w.color - foldl(+, w.first) - foldl(+, off)) & one(T)
    return ntuple(d -> off[d] + (d == C ? delta : zero(T)), Val(N))
end

"""
    cell_linear_index(w, J)

Storage **linear** index of the cell at launch index `J` (a tuple or a
`CartesianIndex`) of the ranges of [`interior_cell_window`](@ref), in the window's index type. Read
the neighbours at `i ± s` with `s` in [`cell_strides`](@ref)`(w)`.
"""
@inline cell_linear_index(w::CellRanges{N}, J::NTuple{N,<:Integer}) where {N} =
    w.layout.first + _dot_tuple(_cell_offset(w, J), w.layout.strides)
@inline cell_linear_index(w::CellRanges{N}, J::CartesianIndex{N}) where {N} = cell_linear_index(w, Tuple(J))

"""
    cell_coordinates(w, J)

Storage coordinates of the cell at launch index `J` of the ranges of [`interior_cell_window`](@ref),
as a tuple in the window's index type: [`cell_index`](@ref) without the
conversion to `Int`, for kernels that work in 32-bit integers throughout.
"""
@inline cell_coordinates(w::CellRanges{N}, J::NTuple{N,<:Integer}) where {N} = map(+, w.first, _cell_offset(w, J))
@inline cell_coordinates(w::CellRanges{N}, J::CartesianIndex{N}) where {N} = cell_coordinates(w, Tuple(J))

"""
    cell_index(w, J)

Cartesian storage index of the cell at launch index `J` of the ranges of
[`interior_cell_window`](@ref): a `CartesianIndex` for a `CartesianIndex`, a tuple for a
tuple. It is what `s[I]`, `sitevector(s, I)`, `unit_vector` offsets and the
geometry take.

```julia
@kernel function update!(d, @Const(u), w, e)
    J = @index(Global, Cartesian)
    if is_cell_inbounds(w, J)
        I = cell_index(w, J)
        d[I] = u[I + e[1]] + u[I - e[1]] - 2u[I]
    end
end
```
"""
@inline cell_index(w::CellRanges{N}, J::NTuple{N,<:Integer}) where {N} = map(Int, cell_coordinates(w, J))
@inline cell_index(w::CellRanges{N}, J::CartesianIndex{N}) where {N} = CartesianIndex(cell_index(w, Tuple(J)))

"""
    is_cell_inbounds(w, J)

Whether the launch index `J` of the ranges of [`interior_cell_window`](@ref) is a cell of the block.
Always `true` for all cells. A coloured launch is compressed by two and rounded
up, so with an odd number of cells along the compressed dimension it reaches one
cell past the interior on half of the rows: guard the kernel body with it.
"""
@inline is_cell_inbounds(::CellRanges{N,0}, ::NTuple{N,<:Integer}) where {N} = true
@inline is_cell_inbounds(w::CellRanges{N,C,T}, J::NTuple{N,<:Integer}) where {N,C,T} = _cell_offset(w, J)[C] < T(w.extent[C])
@inline is_cell_inbounds(w::CellRanges{N}, J::CartesianIndex{N}) where {N} = is_cell_inbounds(w, Tuple(J))

"""
    global_cell_index(w, J)

**Global** index of the cell at launch index `J` of the ranges of [`interior_cell_window`](@ref): its
position in the whole domain, 1-based, the same on every MPI rank (the value of
[`interior_to_global_index`](@ref) for that cell), as a tuple in the window's
index type.

Use it inside a kernel for anything that must not depend on the decomposition:
a position-dependent coefficient. The site number for a counter-based random
number generator is [`global_cell_linear_index`](@ref).

```julia
@kernel function update!(x, w, gsize)
    J = @index(Global, NTuple)
    if is_cell_inbounds(w, J)
        g = global_cell_index(w, J)                       # (gx, gy) in the whole domain
        x[cell_linear_index(w, J)] = profile(g[1], gsize[1])
        ...
    end
end
```

For a coloured window check [`is_cell_inbounds`](@ref) first, as for the cell
itself.
"""
@inline global_cell_index(w::CellRanges{N}, J::NTuple{N,<:Integer}) where {N} =
    map(+, cell_coordinates(w, J), w.global_offset)
@inline global_cell_index(w::CellRanges{N}, J::CartesianIndex{N}) where {N} = global_cell_index(w, Tuple(J))

"""
    global_cell_linear_index(w, J, global_size)

**Global** linear index of the cell at launch index `J` of the ranges of
[`interior_cell_window`](@ref): its position in the whole domain of size
`global_size` (`size(u)` of the array), 1-based and column-major,
`LinearIndices(global_size)[global_cell_index(w, J)...]`. It is the same on
every MPI rank and for every decomposition, so it is the site number for a
counter-based random number generator.

The arithmetic is done in the integer type of `global_size`: `size(u)` gives
`Int`, which holds any domain; a domain of fewer than 2³² cells may pass
`UInt32.(size(u))` to stay in 32 bits. The index type of the window only has
to hold the coordinates of the block, not the site number.

```julia
@kernel function update!(x, w, gsize, key, sweep)
    J = @index(Global, NTuple)
    if is_cell_inbounds(w, J)
        site = global_cell_linear_index(w, J, gsize)      # same on 1 block or many
        r = random_numbers(site, sweep, key)
        ...
    end
end
```
"""
@inline function global_cell_linear_index(w::CellRanges{N}, J::NTuple{N,<:Integer}, global_size::NTuple{N,<:Integer}) where {N}
    S = eltype(global_size)
    return _column_major(map(g -> g % S, global_cell_index(w, J)), global_size)
end
@inline global_cell_linear_index(w::CellRanges{N}, J::CartesianIndex{N}, global_size::NTuple{N,<:Integer}) where {N} =
    global_cell_linear_index(w, Tuple(J), global_size)
# 1 + (g[1] - 1) + n[1] * ((g[2] - 1) + n[2] * (...)), by Horner from the last dimension.
@inline _column_major(g::Tuple{Any}, n::Tuple{Any}) = g[1]
@inline _column_major(g::Tuple, n::Tuple) = g[1] + n[1] * (_column_major(Base.tail(g), Base.tail(n)) - one(n[1]))

"""
    neighbor_sum(f, steps)

`f(s) + f(-s)` summed over the `steps`, a tuple of the offsets to the
neighbours along each direction: [`cell_strides`](@ref)`(w)` for a linear
index, [`unit_vector`](@ref)`(s)` for a Cartesian one. It is the sum over the
`2N` nearest neighbours of a lattice update, unrolled over the directions with
`f` inlined at every call, whatever the compiler would decide for a closure
passed to `sum` or `map`.

```julia
i = cell_linear_index(w, J)
σ = neighbor_sum(s -> sitevector(ϕ, i + s), cell_strides(w))      # all fields, 2N neighbours
lap = neighbor_sum(e -> u[I + e], unit_vector(u)) - 2 * length(unit_vector(u)) * u[I]
```
"""
Base.@propagate_inbounds neighbor_sum(f::F, steps::Tuple) where {F} = _neighbor_sum(f, steps...)
Base.@propagate_inbounds _neighbor_sum(f::F, s) where {F} = (@inline f(s)) + (@inline f(-s))
Base.@propagate_inbounds _neighbor_sum(f::F, s, rest::Vararg{Any,M}) where {F,M} =
    (@inline f(s)) + (@inline f(-s)) + _neighbor_sum(f, rest...)
