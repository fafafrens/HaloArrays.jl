# _loop_strided_range / _check_loop_color are shared with face_ranges.jl
# (defined there, included first).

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
    parity_offset::Int   # storage↔global sum-parity offset for this rank
    global_offset::G     # global index minus storage coordinate, per dimension, for this rank
    first_face::G        # lower cell of the first face of this block, per dimension
end
# A whole block owns the face below its first cell (it scatters into a ghost).
# A chunk of a block does not along the dimension it is cut: that face belongs
# to the chunk below, so the chunks together visit every face once.
CellRanges(indices::CartesianIndices, halo, parity_offset, global_offset) =
    CellRanges(indices, halo, parity_offset, global_offset, map(r -> first(r) - 1, indices.indices))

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
    return CellRanges(owned, cells.halo, cells.parity_offset, cells.global_offset, first_face)
end

# A cell's color is its GLOBAL parity `mod(sum(global_index), 2)`, kept consistent
# across rank seams by `parity_offset` — the one bit by which this block's
# storage parity differs from global.
# The cells of a collection are those of its fields, which share the grid.
CellRanges(c::AbstractHaloCollection) = CellRanges(_geometry_field(c))
# A single array: its owned cells on the grid (field axes left out) and where
# they sit in the global domain.
function CellRanges(u::AbstractSingleHaloArray)
    indices = CartesianIndices(_spatial_interior_range(u))
    origin = _grid_part(_block_origin(u), field_axes(u))
    global_offset = map(-, origin, Tuple(first(indices)))
    parity_offset = mod(sum(global_offset), 2)
    return CellRanges(indices, halo_width(u), parity_offset, global_offset)
end

# The faces follow from the cells: along `dim` the lower cells run from one
# before the first owned cell (`first_face`) to the last one.
function FaceRanges(cells::CellRanges)
    owned = cells.owned_cells.indices
    return FaceRanges(_face_ranges(owned, cells.halo, cells.first_face), unit_vector(Val(length(owned))), cells.halo)
end
FaceRanges(u::AbstractHaloArray) = FaceRanges(CellRanges(u))

"""
    interior_cells(ranges)

Return the interior-cell Cartesian index range.
"""
interior_cells(ranges::CellRanges) = ranges.owned_cells

@inline function _cell_color_mask(::Val{N}, color::Int, subrange_id::Int) where {N}
    prefix_bits = ntuple(d -> d == N ? 0 : ((subrange_id - 1) >>> (d - 1)) & 1, Val(N))
    last_bit = mod(color - sum(prefix_bits), 2)
    return ntuple(d -> d == N ? last_bit : prefix_bits[d], Val(N))
end

# Branch-free checkerboard in STORAGE coordinates; the caller shifts the color by
# `parity_offset` (see `interior_cells`) so the result lands on global parity.
@inline function _colored_cell_subrange(indices::CartesianIndices{N},
                                        mask::NTuple{N,Int}) where {N}
    first_tuple = Tuple(first(indices))
    region_size = size(indices)

    return CartesianIndices(ntuple(Val(N)) do d
        delta = mod(mask[d] - mod(first_tuple[d], 2), 2)
        len = region_size[d] <= delta ? 0 : cld(region_size[d] - delta, 2)
        start = first_tuple[d] + delta
        _loop_strided_range(start, len, 2)
    end)
end

@inline function _colored_cell_ranges(indices::CartesianIndices{N},
                                      color::Integer) where {N}
    checked_color = _check_loop_color(color)
    return ntuple(Val(2^(N - 1))) do subrange_id
        mask = _cell_color_mask(Val(N), checked_color, subrange_id)
        _colored_cell_subrange(indices, mask)
    end
end

"""
    interior_cells(ranges, color)

Return a tuple of strided `CartesianIndices` that cover one checkerboard color
of the interior cells. Colors are `0` and `1`, chosen by the cell's **global**
parity `mod(sum(global_index), 2)`, so the coloring is consistent across
chunk and rank boundaries.
"""
function interior_cells(ranges::CellRanges, color::Integer)
    # shift the requested color by this block's storage↔global parity offset
    storage_color = mod(_check_loop_color(color) - ranges.parity_offset, 2)
    return _colored_cell_ranges(interior_cells(ranges), storage_color)
end
