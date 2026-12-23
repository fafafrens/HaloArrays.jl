@inline function _check_face_dim(halo, dim::Int)
    spatial_ndims = _spatial_ndims(halo)
    1 <= dim <= spatial_ndims ||
        throw(ArgumentError("dim must be a spatial dimension in 1:$spatial_ndims, got $dim"))
    return nothing
end

# The two boundary faces along `dim` scatter into ghost cells; with halo width
# 0 along `dim` there are none — the range would start at storage index 0 and
# the @inbounds flux loop would corrupt memory. A face sweep along a dimension
# without ghosts is refused. (The transverse dimensions are interior only, so
# their widths do not matter.)
@inline _require_face_ghosts(halo::Tuple, dim::Int) =
    (halo[dim] >= 1 || _throw_no_face_ghosts(dim); nothing)
@noinline _throw_no_face_ghosts(dim) = throw(ArgumentError(
    "a face loop along dimension $dim requires halo width >= 1 in that dimension: " *
    "the boundary faces scatter into the ghost cells, which it does not have."))

# Every face along `dim` of the owned ranges, by its lower cell: from
# `first_face[dim]` (one below the first owned cell for a whole block).
@inline _face_range(owned::NTuple{N,AbstractUnitRange}, dim::Int, first_face::NTuple{N,Int}) where {N} =
    ntuple(d -> d == dim ? (first_face[d]:last(owned[d])) : (first(owned[d]):last(owned[d])), Val(N))

# The faces of every dimension, as stored by FaceRanges. A dimension without
# ghosts has no face loop (`interior_faces` refuses it); its entry is empty.
@inline _face_ranges(owned::NTuple{N,AbstractUnitRange}, halo::NTuple{N,Int},
                     first_face::NTuple{N,Int}=map(r -> first(r) - 1, owned)) where {N} =
    ntuple(dim -> CartesianIndices(halo[dim] >= 1 ? _face_range(owned, dim, first_face) : map(_ -> 1:0, owned)), Val(N))

"""
    FaceRanges(halo)

Precompute the face index ranges and offsets for conservative flux-divergence
loops. The stored indices identify the lower-index cell of each face; add
`unit_vector(ranges, dim)` to reach the upper-index cell. The faces along a
dimension need halo width ≥ 1 in that dimension (the two boundary faces scatter
into ghost cells): `interior_faces(ranges, dim)` throws for a dimension of
width 0.

For a `MultiHaloArray` the ranges are spatial only. Apply
them after selecting an individual field.

[`interior_faces(ranges, dim)`](@ref interior_faces) gives every face touching the
interior along `dim` (the two boundary faces plus the internal faces) as one
iterable; a conservative update scatters each face's flux onto both cells:

```julia
ranges = FaceRanges(u)
e      = unit_vector(ranges, dim)
udata  = parent(u); dudata = parent(du)

for IL in interior_faces(ranges, dim)
    IR   = IL + e
    flux = numerical_flux(udata[IL], udata[IR])
    dudata[IL] -= flux       # ghost write at the two boundary faces is in-bounds & harmless
    dudata[IR] += flux
end
```
"""
struct FaceRanges{F,D,Halo}
    faces::F          # per-direction: every face touching the interior (lower-index cells)
    unit_vector::D
    halo::Halo
end

function FaceRanges(halo)
    spatial_ndims = _spatial_ndims(halo)
    return FaceRanges(
        _face_ranges(_spatial_interior_range(halo), halo_width(halo)),
        ntuple(d -> unit_vector(halo, d), Val(spatial_ndims)),
        halo_width(halo),
    )
end

"""
    interior_faces(ranges, dim)
    interior_faces(ranges, dim, color)

Every face touching the interior along `dim`, identified by its lower-index cell
`IL`: the low-boundary `ghost | interior` face, the internal `interior | interior`
faces, and the high-boundary `interior | ghost` face — one contiguous iterable.
Pair each `IL` with `IL + unit_vector(ranges, dim)`. With a `color` (`0`/`1`)
argument, returns one race-free checkerboard color (for parallel scatter).
"""
function interior_faces(ranges::FaceRanges, dim::Int)
    _require_face_ghosts(ranges.halo, dim)
    return ranges.faces[dim]
end
interior_faces(ranges::FaceRanges, ::Dim{D}) where {D} = interior_faces(ranges, D)
"""
    face_pairs(x, dim)
    face_pairs(x, dim, color)

The faces along `dim` as pairs of cells: iterating yields `(IL, IR)`, the cell
below and the cell above each face, with `IR = IL + unit_vector(x, dim)`. The
faces and their order are those of [`interior_faces`](@ref), which gives `IL`
alone; `color` selects one checkerboard colour in the same way. `x` is a block
of a block loop (a [`HaloBlock`](@ref) or the geometry of one) or a
[`FaceRanges`](@ref); `dim` is a number or a [`Dim`](@ref).

```julia
foreach_block(dstate, state) do d, s
    @inbounds for (IL, IR) in face_pairs(s, dim)
        F = scale * flux(sitevector(s, IL), sitevector(s, IR))
        siteview(d, IL) .-= F
        siteview(d, IR) .+= F
    end
end
```

A face is still named by its lower cell, so the geometry of a face is
`face_area(g, dim, IL)`. In a launch-style kernel, which has no loop, use
[`face_pair`](@ref) on the face window.
"""
@inline face_pairs(x, dim, color...) = FacePairs(interior_faces(x, dim, color...), unit_vector(x, dim))

struct FacePairs{R<:CartesianIndices,E<:CartesianIndex}
    lower::R       # the lower cell of every face
    step::E        # from the lower cell to the upper one
end
@inline function Base.iterate(p::FacePairs, state...)
    next = iterate(p.lower, state...)
    next === nothing && return nothing
    IL, state = next
    return (IL, IL + p.step), state
end
Base.IteratorSize(::Type{<:FacePairs{R}}) where {R} = Base.IteratorSize(R)
Base.length(p::FacePairs) = length(p.lower)
Base.size(p::FacePairs) = size(p.lower)
Base.eltype(::Type{<:FacePairs{R,E}}) where {R,E} = Tuple{E,E}

"""
    unit_vector(x[, dim])

The `CartesianIndex` unit step along dimension `dim` (with no `dim`, the tuple
of unit steps for every dimension). `x` can be a `FaceRanges`, a halo array, or
a `Val(N)` dimension count; `dim` may be an `Int` or a `Dim{D}`. Add it to a
lower-face index `IL` to reach the cell across the face,
`IL + unit_vector(x, dim)`, or use it as a stencil offset,
`u[I + unit_vector(u, dim)]`.
"""
unit_vector(ranges::FaceRanges) = ranges.unit_vector
unit_vector(ranges::FaceRanges, dim::Int) = ranges.unit_vector[dim]
unit_vector(ranges::FaceRanges, ::Dim{D}) where {D} = unit_vector(ranges, D)

@inline unit_vector(::Val{N}) where {N} = map(CartesianIndex, versors(Val(N)))
@inline unit_vector(::Val{N}, dim::Int) where {N} = CartesianIndex(versors(Val(N))[dim])

@inline function unit_vector(halo, dim::Int)
    _check_face_dim(halo, dim)
    return unit_vector(Val(_spatial_ndims(halo)), dim)
end
@inline unit_vector(halo, ::Dim{D}) where {D} = unit_vector(halo, D)
@inline unit_vector(halo::AbstractSingleHaloArray) = unit_vector(Val(_spatial_ndims(halo)))

# Shared by face- and cell-range/region loops (defined here as face_ranges.jl is
# included first). _spatial_ndims / _spatial_interior_range dispatch the spatial
# dimensionality and interior range over single arrays and collections.
@inline function _check_loop_color(color::Integer)
    (color == 0 || color == 1) ||
        throw(ArgumentError("color must be 0 or 1, got $color"))
    return Int(color)
end

@inline _loop_strided_range(first_index::Int, len::Int, stride::Int) =
    first_index:stride:(first_index + stride * (len - 1))

@inline function _colored_face(indices::CartesianIndices{N}, dim::Int, color::Integer) where {N}
    checked_color = _check_loop_color(color)
    first_tuple = Tuple(first(indices))
    region_size = size(indices)
    delta = mod(checked_color - mod(first_tuple[dim], 2), 2)
    colored_size_dim = region_size[dim] <= delta ? 0 : cld(region_size[dim] - delta, 2)

    return CartesianIndices(ntuple(Val(N)) do d
        len = d == dim ? colored_size_dim : region_size[d]
        stride = d == dim ? 2 : 1
        start = first_tuple[d] + (d == dim ? delta : 0)
        _loop_strided_range(start, len, stride)
    end)
end

interior_faces(ranges::FaceRanges, dim::Int, color::Integer) =
    _colored_face(interior_faces(ranges, dim), dim, color)
interior_faces(ranges::FaceRanges, ::Dim{D}, color::Integer) where {D} =
    interior_faces(ranges, D, color)

