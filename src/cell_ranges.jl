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
    parity_offset::Int   # storage↔global sum-parity offset for this tile/rank
    global_offset::G     # global index minus storage coordinate, per dimension, for this tile/rank
end

# A cell's color is its GLOBAL parity `mod(sum(global_index), 2)`, kept consistent
# across tile/rank seams by `parity_offset` — the one bit by which this tile's
# storage parity differs from global. Pass the tile id on a `ThreadedHaloArray`;
# single-block backends have one tile.
CellRanges(halo) = CellRanges(halo, 1)

# The cells of a collection are those of its fields, which share the grid.
CellRanges(c::AbstractHaloCollection, tile_id::Integer) = CellRanges(_geometry_field(c), tile_id)
# A single array: its owned cells on the grid (field axes left out) and where
# they sit in the global domain.
function CellRanges(u::AbstractSingleHaloArray, tile_id::Integer)
    indices = CartesianIndices(_spatial_interior_range(u))
    origin = _grid_part(_block_origin(u, tile_id), field_axes(u))
    global_offset = map(-, origin, Tuple(first(indices)))
    parity_offset = mod(sum(global_offset), 2)
    return CellRanges(indices, halo_width(u), parity_offset, global_offset)
end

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
tile/rank boundaries. On a [`ThreadedHaloArray`](@ref) build the ranges per
tile — `CellRanges(u, tile_id)` — so each tile carries its own parity offset.
"""
function interior_cells(ranges::CellRanges, color::Integer)
    # shift the requested color by this tile's storage↔global parity offset
    storage_color = mod(_check_loop_color(color) - ranges.parity_offset, 2)
    return _colored_cell_ranges(interior_cells(ranges), storage_color)
end
