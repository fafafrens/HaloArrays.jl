"""
    CellRanges(halo)

Precompute Cartesian index ranges for interior-cell loops.

For a `MultiHaloArray` the ranges are spatial only. Apply
them after selecting an individual field.

- `interior_cells(ranges)`: all interior cells.
- `interior_cells(ranges, color)`: branch-free checkerboard
  subranges for nearest-neighbor in-place updates.
"""
struct CellRanges{A,Halo,G}
    owned_cells::A
    halo::Halo
    global_offset::G     # global index minus storage coordinate, per dimension, for this rank
    first_face::G        # lower cell of the first face of this block, per dimension
end
# A whole block owns the face below its first cell (it scatters into a ghost).
# A chunk of a block does not along the dimension it is cut: that face belongs
# to the chunk below, so the chunks together visit every face once.
CellRanges(indices::CartesianIndices, halo, global_offset) =
    CellRanges(indices, halo, global_offset, map(r -> first(r) - 1, indices.indices))

# Chunk `b` of `n` of a range: contiguous, in order, together the whole range.
@inline _chunk_rows(rows::AbstractUnitRange, b::Integer, n::Integer) =
    (first(rows) + ((b - 1) * length(rows)) ÷ n):(first(rows) + (b * length(rows)) ÷ n - 1)

# Chunk `b` of `n` of the cells of a block, cut along the LAST grid dimension:
# contiguous in storage, and the inner loops keep their length.
@inline function _cell_chunk(cells::CellRanges, b::Integer, n::Integer)
    ranges = cells.owned_cells.indices
    rows = _chunk_rows(last(ranges), b, n)
    owned = CartesianIndices((Base.front(ranges)..., rows))
    first_face = (Base.front(cells.first_face)..., b == 1 ? last(cells.first_face) : first(rows))
    return CellRanges(owned, cells.halo, cells.global_offset, first_face)
end

# The cells of a collection are those of its fields, which share the grid.
CellRanges(c::AbstractHaloCollection) = CellRanges(_geometry_field(c))
# A single array: its owned cells on the grid (field axes left out) and where
# they sit in the global domain.
function CellRanges(u::AbstractSingleHaloArray)
    indices = CartesianIndices(_spatial_interior_range(u))
    origin = _grid_part(_block_origin(u), field_axes(u))
    global_offset = map(-, origin, Tuple(first(indices)))
    return CellRanges(indices, halo_width(u), global_offset)
end

"""
    interior_cells(ranges)

Return the interior-cell Cartesian index range.
"""
interior_cells(ranges::CellRanges) = ranges.owned_cells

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
@inline _storage_parity(ranges::CellRanges) = mod(sum(ranges.global_offset), 2)

"""
    interior_cells(ranges, color)

Return a tuple of strided `CartesianIndices` that cover one checkerboard color
of the interior cells. Colors are `0` and `1`, chosen by the cell's **global**
parity `mod(sum(global_index), 2)`, so the coloring is consistent across
chunk and rank boundaries.
"""
interior_cells(ranges::CellRanges, color::Integer) =
    map(CartesianIndices, _parity_boxes(ranges.owned_cells.indices, _check_loop_color(color) - _storage_parity(ranges)))
