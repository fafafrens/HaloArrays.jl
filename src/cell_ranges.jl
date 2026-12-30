"""
    CellRanges(halo)

The cells of one block: which storage indices it owns, where they sit in the
whole domain, and where its faces start. It is the one description of a block's
cells, for loops and for launched kernels; functions take it and give the piece
they need.

| call | gives |
|---|---|
| `interior_cells(ranges)` | all interior cells, a `CartesianIndices` |
| `interior_cells(ranges, color)` | one checkerboard colour, a tuple of strided boxes |
| `interior_faces(ranges, dim[, color])`, `face_pairs(ranges, dim[, color])` | the faces along `dim` |
| `unit_vector(ranges[, dim])` | the step from a cell to its neighbour |
| [`interior_cell_window`](@ref)`(ranges, data[, color])` | the same ranges set up for a launched kernel: `cell_index`, `cell_linear_index`, ... |

For a `MultiHaloArray` the ranges are spatial only. Apply
them after selecting an individual field.

The type parameters are the number of grid dimensions `N`, the dimension `C`
along which a coloured launch is compressed (`0`: all cells) and the index type
`T` of the arithmetic in a launched kernel (`Int` until
[`interior_cell_window`](@ref) picks one).
"""
struct CellRanges{N,C,T<:Integer,L}
    first::NTuple{N,T}           # storage coordinates of the first owned cell
    extent::NTuple{N,Int}        # owned cells per dimension
    halo::NTuple{N,Int}          # ghost layers per dimension
    global_offset::NTuple{N,T}   # global index minus storage coordinate, per dimension, for this rank (modulo `T`)
    global_size::NTuple{N,Int}   # cells of the whole domain per dimension: the site number of a cell
    first_face::NTuple{N,T}      # lower cell of the first face of this block, per dimension
    color::T                     # the storage parity of the cells of a coloured launch (`C != 0`)
    layout::L                    # `nothing`, or `(first, strides)` of one storage array: linear indices in a kernel
end
# The ranges of a loop: all cells, no storage layout.
const _LoopRanges{N} = CellRanges{N,0,Int,Nothing}

# A whole block owns the face below its first cell (it scatters into a ghost).
# A chunk of a block does not along the dimension it is cut: that face belongs
# to the chunk below, so the chunks together visit every face once.
CellRanges(indices::CartesianIndices, halo, global_offset, global_size) =
    CellRanges(indices, halo, global_offset, global_size, map(r -> first(r) - 1, indices.indices))
CellRanges(indices::CartesianIndices{N}, halo, global_offset, global_size, first_face) where {N} =
    CellRanges{N,0,Int,Nothing}(Tuple(first(indices)), size(indices), halo, global_offset, global_size, first_face, 0, nothing)

# The owned cells as one box, whatever the ranges are set up for.
@inline _owned_cells(r::CellRanges{N}) where {N} =
    CartesianIndices(ntuple(d -> Int(r.first[d]):(Int(r.first[d]) + r.extent[d] - 1), Val(N)))

# Chunk `b` of `n` of a range: contiguous, in order, together the whole range.
@inline _chunk_rows(rows::AbstractUnitRange, b::Integer, n::Integer) =
    (first(rows) + ((b - 1) * length(rows)) ÷ n):(first(rows) + (b * length(rows)) ÷ n - 1)

# Chunk `b` of `n` of the cells of a block, cut along the LAST grid dimension:
# contiguous in storage, and the inner loops keep their length.
@inline function _cell_chunk(cells::_LoopRanges, b::Integer, n::Integer)
    ranges = _owned_cells(cells).indices
    rows = _chunk_rows(last(ranges), b, n)
    owned = CartesianIndices((Base.front(ranges)..., rows))
    first_face = (Base.front(cells.first_face)..., b == 1 ? last(cells.first_face) : first(rows))
    return CellRanges(owned, cells.halo, cells.global_offset, cells.global_size, first_face)
end

# The cells of a collection are those of its fields, which share the grid.
CellRanges(c::AbstractHaloCollection) = CellRanges(_geometry_field(c))
# The cells of the whole domain per grid dimension (field axes left out).
@inline _grid_size(u::AbstractSingleHaloArray) = _grid_part(size(u), field_axes(u))
# A single array: its owned cells on the grid (field axes left out) and where
# they sit in the global domain.
function CellRanges(u::AbstractSingleHaloArray)
    indices = CartesianIndices(_spatial_interior_range(u))
    origin = _grid_part(_block_origin(u), field_axes(u))
    global_offset = map(-, origin, Tuple(first(indices)))
    return CellRanges(indices, halo_width(u), global_offset, _grid_size(u))
end

"""
    interior_cells(ranges)

Return the interior-cell Cartesian index range. Ranges set up for one colour
([`interior_cell_window`](@ref) with a colour) give the strided boxes of that
colour, as `interior_cells(ranges, color)` does.
"""
interior_cells(ranges::CellRanges{N,0}) where {N} = _owned_cells(ranges)
interior_cells(ranges::CellRanges) = map(CartesianIndices, _parity_boxes(_owned_cells(ranges).indices, Int(ranges.color)))

# ---- colours ------------------------------------------------------------

@inline function _check_loop_color(color::Integer)
    (color == 0 || color == 1) ||
        throw(ArgumentError("color must be 0 or 1, got $color"))
    return Int(color)
end

# The indices of parity `p` in a range.
@inline _parity_range(r::AbstractUnitRange, p::Integer) = (first(r) + mod(p - first(r), 2)):2:last(r)

# The cells of a box whose coordinates sum to the parity `p`: with the first
# coordinate even the others must sum to `p`, with it odd to `p - 1`. In `N`
# dimensions that is `2^(N-1)` strided boxes.
@inline _parity_boxes(r::Tuple{AbstractUnitRange}, p::Integer) = ((_parity_range(r[1], p),),)
@inline _parity_boxes(r::Tuple, p::Integer) =
    (_with_first(_parity_range(r[1], 0), _parity_boxes(Base.tail(r), p))...,
     _with_first(_parity_range(r[1], 1), _parity_boxes(Base.tail(r), p - 1))...)
@inline _with_first(x, boxes::Tuple) = map(box -> (x, box...), boxes)

# A cell's colour is its GLOBAL parity `mod(sum(global_index), 2)`: the same
# across chunks and ranks. In storage coordinates that is the colour shifted
# by the parity of the block's offset.
@inline _storage_parity(ranges::_LoopRanges) = mod(sum(ranges.global_offset), 2)

"""
    interior_cells(ranges, color)

Return a tuple of strided `CartesianIndices` that cover one checkerboard color
of the interior cells. Colors are `0` and `1`, chosen by the cell's **global**
parity `mod(sum(global_index), 2)`, so the coloring is consistent across
chunk and rank boundaries.
"""
interior_cells(ranges::_LoopRanges, color::Integer) =
    map(CartesianIndices, _parity_boxes(_owned_cells(ranges).indices, _check_loop_color(color) - _storage_parity(ranges)))
