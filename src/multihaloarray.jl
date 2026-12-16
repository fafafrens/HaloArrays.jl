# ============================================================
# MultiHaloArray: same-geometry halo fields held in a NamedTuple, each reached
# by name or by position. Geometry, reductions, broadcast, boundary conditions
# and data operations of the collection are defined here and on
# AbstractHaloCollection (abstract_haloarray.jl).
# ============================================================

"""
    MultiHaloArray(Backend, T, dims, halo[, topology]; boundary_conditions, kwargs...)
    MultiHaloArray(Backend, T, dims, halo[, topology]; fields, boundary_condition, kwargs...)
    MultiHaloArray(named_tuple_of_fields)

A collection of several **named** halo-array fields sharing the same geometry
(dimensionality, interior size, halo width, and backend). Access a field by
name (`state.rho`), refresh them all with one [`synchronize_halo!`](@ref)`(state)`,
and broadcast/reduce over all fields at once (`state .*= 2`).

`Backend` is the field type: [`LocalHaloArray`](@ref), [`ThreadedHaloArray`](@ref)
(with `dims=` for the tile grid), or [`HaloArray`](@ref) (MPI, with a
`topology`). `boundary_conditions` is a `NamedTuple` mapping each field name to
its boundary condition, the field names being its keys; `fields=(:rho, :p)` with
one `boundary_condition` for all of them is the shorthand. Every other keyword
(`dims`, `thread_backend`, `storage`, …) goes to the field constructor, so
`storage=CUDA.zeros` places every field on the device. Or pass a `NamedTuple`
of pre-built arrays, which must share geometry, halo width, backend, and (for
threaded fields) tiling.

Use this when a solver evolves several fields on one grid (e.g. `rho`, `u`, `v`,
`p`). A field is also reached by position, `state[k]`, and
`fields=ntuple(k -> Symbol(:f, k), n)` names any number of them.

Fields may themselves be collections. When they share their field shape
(`MultiHaloArray((; a, b))` with `a`, `b` collections of 4 fields each) the
result has the outer field axis followed by the inner ones, size
`(2, 4, spatial...)`, indexed `c[outer, inner..., spatial...]`. When they do not
(a 4-field and a 6-field collection, or a single array next to a collection)
the result has one field axis over all its leaves in declaration
order, size `(10, spatial...)`, indexed `c[leaf, spatial...]`. Either way
`length(c)` is the number of elements and `siteview` gives every leaf.

# Examples
```julia
state = MultiHaloArray(LocalHaloArray, Float64, (64, 64), 1; boundary_conditions=(
    rho = ((Periodic(), Periodic()), (Periodic(), Periodic())),
    p   = ((Reflecting(), Reflecting()), (Periodic(), Periodic())),
))
state.rho .= 1.0
synchronize_halo!(state)   # refreshes every field
q = MultiHaloArray(ThreadedHaloArray, Float64, (32, 32), 1; dims=(2, 2),
                   fields=(:rho, :p), boundary_condition=:periodic)
```
"""
struct MultiHaloArray{T,D,S,C<:NamedTuple,L} <: AbstractHaloCollection{T,D,S}
    arrays::C
end

# ---- field-compatibility checks ------------------------------------------
# Every field must match the first in spatial dimensionality, interior size,
# halo width and backend. Nested fields may differ in field shape; the
# collection then lists its leaves along one field axis (LeafAxis).
# `labeled_fields` is an iterable of (name, field) pairs (the name only
# colours the error message).
function _check_fields_compatible(what::AbstractString, ref, labeled_fields)
    ref_ndims   = _spatial_ndims(ref)
    ref_size    = _spatial_interior_size(ref)
    ref_halo    = halo_width(ref)
    ref_backend = halo_backend(ref)
    for (label, a) in labeled_fields
        _spatial_ndims(a) == ref_ndims ||
            throw(ArgumentError("$what field `$label` has dimensionality $(_spatial_ndims(a)) != $ref_ndims"))
        _spatial_interior_size(a) == ref_size ||
            throw(DimensionMismatch("$what field `$label` has interior size $(_spatial_interior_size(a)) != $ref_size"))
        halo_width(a) == ref_halo ||
            throw(DimensionMismatch("$what field `$label` has halo width $(halo_width(a)) != $ref_halo"))
        halo_backend(a) isa typeof(ref_backend) ||
            throw(ArgumentError("$what field `$label` has backend $(typeof(halo_backend(a))) != $(typeof(ref_backend))"))
        _check_same_layout(what, label, a, ref)
    end
    return nothing
end

# Threaded fields must also share the tiling and the thread backend: equal
# global sizes with different tile sizes or tile grids would let tile-indexed
# operations (siteview with a tile id, per-tile kernels, the one tile sweep of
# `fill!` and broadcast) address different global cells in different fields,
# and one sweep runs on one backend. A nested collection is compared through
# its geometry leaf: its own fields were checked against it when it was built.
@inline _check_same_layout(what, label, a, ref) =
    _check_same_tiling(what, label, _geometry_field(a), _geometry_field(ref))
@inline _check_same_tiling(what, label, a, ref) = nothing
function _check_same_tiling(what, label, a::ThreadedHaloArray, ref::ThreadedHaloArray)
    tile_size(a) == tile_size(ref) ||
        throw(DimensionMismatch("$what field `$label` has tile size $(tile_size(a)) != $(tile_size(ref))"))
    a.topology.dims == ref.topology.dims ||
        throw(DimensionMismatch("$what field `$label` has tile grid $(a.topology.dims) != $(ref.topology.dims)"))
    thread_backend(a) === thread_backend(ref) ||
        throw(ArgumentError("$what field `$label` has thread backend $(thread_backend(a)) != $(thread_backend(ref))"))
    return nothing
end

# ---- ground-truth constructor ---------------------------------------------

function MultiHaloArray(arrs::NamedTuple)
    isempty(arrs) && throw(ArgumentError("MultiHaloArray requires at least one field"))
    fields = values(arrs)
    _check_fields_compatible("MultiHaloArray", first(fields), pairs(arrs))
    ref_shape = field_shape(first(fields))
    L = all(f -> field_shape(f) == ref_shape, fields) ? Stacked : LeafAxis
    return _wrap_fields(arrs, L)
end

# Bookkeeping after validation: stacked fields put the collection's own field
# axis in front of the fields' axes; a leaf layout has one field axis over all
# leaves.
function _wrap_fields(arrays::NamedTuple, ::Type{L}) where {L}
    fields = values(arrays)
    ref = first(fields)
    T = promote_type(map(eltype, fields)...)
    S = _spatial_ndims(ref)
    D = L === Stacked ? ndims(ref) + 1 : S + 1
    return MultiHaloArray{T, D, S, typeof(arrays), L}(arrays)
end

# Rebuild a collection from a new field container (used by _map_fields, adapt).
@inline _rebuild_collection(arrs::NamedTuple) = MultiHaloArray(arrs)

# ---- methods on the field container -----------------------------------------

@inline _fields(c::MultiHaloArray)      = _field_tuple(getfield(c, :arrays))
@inline _first_field(c::MultiHaloArray) = first(_fields(c))

# LeafAxis overrides the default stacked leaf order by concatenating fields'
# leaves in declaration order. Layout-dependent methods dispatch directly on L.
@inline _leaf_field(c::MultiHaloArray{T,D,S,C,LeafAxis}, k) where {T,D,S,C} =
    _concat_leaf(Tuple(_fields(c)), k)

# Number of leaf arrays of a field.
@inline _leaf_count(::AbstractSingleHaloArray) = 1
@inline _leaf_count(c::AbstractHaloCollection) = n_field(c)
@inline _map_fields(g::G, c::MultiHaloArray) where {G} = _rebuild_collection(_static_map(g, getfield(c, :arrays)))
@inline _check_same_fields(dest::MultiHaloArray, src::MultiHaloArray) =
    keys(getfield(dest, :arrays)) == keys(getfield(src, :arrays)) ||
        throw(DimensionMismatch("collection copyto! requires matching field layout"))

# The tile storage of every field, under the field names.
@inline tile_parent(c::MultiHaloArray, tile_id::Integer) =
    _static_map(a -> tile_parent(a, tile_id), getfield(c, :arrays))

# ---- indexing: field axes first, then spatial axes --------------------------
# The collection's own field axis comes first; the rest of the indices go to
# the selected field, which recurses for a nested collection and reaches a
# cell on a leaf. One index returns the field (a NamedTuple takes an integer).

Base.getindex(c::MultiHaloArray, I...) = _getindex(c, I...)
Base.getindex(c::MultiHaloArray, I::CartesianIndex) = getindex(c, Tuple(I)...)
Base.setindex!(c::MultiHaloArray, value, I...) = (_setindex!(c, value, I...); c)

function _getindex(c::MultiHaloArray{T,D,S,C,Stacked}, I...) where {T,D,S,C}
    length(I) <= 1 && return getindex(getfield(c, :arrays), I...)
    length(I) == D || throw(BoundsError(c, I))
    return getindex(getfield(c, :arrays)[I[1]], Base.tail(I)...)
end
function _getindex(c::MultiHaloArray{T,D,S,C,LeafAxis}, I...) where {T,D,S,C}
    (length(I) == 1 || length(I) == D) && 1 <= I[1] <= n_field(c) || throw(BoundsError(c, I))
    leaf = _leaf_field(c, I[1])
    return length(I) == 1 ? leaf : getindex(leaf, Base.tail(I)...)
end

function _setindex!(c::MultiHaloArray{T,D,S,C,Stacked}, value, I...) where {T,D,S,C}
    length(I) == D || throw(BoundsError(c, I))
    setindex!(getfield(c, :arrays)[I[1]], value, Base.tail(I)...)
end
function _setindex!(c::MultiHaloArray{T,D,S,C,LeafAxis}, value, I...) where {T,D,S,C}
    length(I) == D && 1 <= I[1] <= n_field(c) || throw(BoundsError(c, I))
    setindex!(_leaf_field(c, I[1]), value, Base.tail(I)...)
end

Base.setindex!(c::MultiHaloArray, value, I::CartesianIndex) =
    setindex!(c, value, Tuple(I)...)

# ---- similar with explicit dims ----------------------------------------------
# The fields are named: `similar` cannot grow or shrink the field set.

@noinline _throw_field_count_change() = throw(DimensionMismatch(
    "cannot change the field count of a named collection (MultiHaloArray) via similar"))

function Base.similar(c::MultiHaloArray{AA,D}, ::Type{T}, dims::Dims{M}) where {AA,D,T,M}
    M == D ||
        throw(DimensionMismatch("collection similar dims must have $D dimensions"))
    return _similar(c, T, dims)
end
# The collection's own field axis comes first; the rest (inner field axes of a
# nested field, then spatial) are the dims of each field.
function _similar(c::MultiHaloArray{AA,D,S,C,Stacked}, ::Type{T}, dims) where {AA,D,S,C,T}
    Int(dims[1]) == length(_fields(c)) || _throw_field_count_change()
    field_dims = ntuple(d -> Int(dims[1 + d]), D - 1)
    return _map_fields(a -> similar(a, T, field_dims), c)
end
# The leaf count is fixed by the named fields.
function _similar(c::MultiHaloArray{AA,D,S,C,LeafAxis}, ::Type{T}, dims) where {AA,D,S,C,T}
    Int(dims[1]) == n_field(c) || _throw_field_count_change()
    spatial = ntuple(d -> Int(dims[1 + d]), D - 1)
    return _map_fields(a -> similar(a, T, (field_shape(a)..., spatial...)), c)
end

# Non-Int dims are normalized to Dims by Base's generic similar fallbacks.
Base.similar(c::MultiHaloArray, dims::Dims{M}) where {M} =
    similar(c, eltype(c), dims)
Base.similar(c::MultiHaloArray, dims::NTuple{M,<:Integer}) where {M} =
    similar(c, eltype(c), dims)

# ---- field-wise maps over the whole collection ------------------------------
# These all keep the field names: the result is a NamedTuple or a collection.

"""
    map(f, c::MultiHaloArray)

Apply `f` elementwise to every field, returning a [`MultiHaloArray`](@ref) with
the same field names.
"""
Base.map(f, c::MultiHaloArray) = _map_fields(field -> map(f, field), c)

"""
    interior_view(c::MultiHaloArray[, tile_id])

The interior (ghost-free) view of every field, as a `NamedTuple` under the
field names. Pass `tile_id` for the per-tile interior of a threaded collection.
"""
interior_view(c::MultiHaloArray) = map(interior_view, getfield(c, :arrays))
interior_view(c::MultiHaloArray, tile_id::Integer) =
    map(a -> interior_view(a, tile_id), getfield(c, :arrays))

"""
    map_over_field(f, c::MultiHaloArray)

Apply `f` to each **whole field** of `c` (not elementwise), returning a
`NamedTuple` of the results under the field names.
"""
map_over_field(f, c::MultiHaloArray) = map(f, getfield(c, :arrays))

# ---- the two unwrap levels --------------------------------------------------

"""
    parent(c::MultiHaloArray)

The collection's field container — the conventional one-level unwrap: the
`NamedTuple` of the fields of a [`MultiHaloArray`](@ref). For the raw padded
backing array of every field (e.g. to index with ghost offsets in a stencil),
use [`field_storages`](@ref).
"""
@inline Base.parent(c::MultiHaloArray) = getfield(c, :arrays)

"""
    field_storages(c::MultiHaloArray)

The raw padded backing array of every field — `parent` pushed down to the
leaves — as a `NamedTuple` under the field names. Index these
with **storage** indices (ghost-inclusive), e.g. over [`interior_range`](@ref)
or a [`FaceRanges`](@ref) sweep. Contrast `parent` (the field container) and
[`interior_view`](@ref) (ghost-free views). A nested collection gives nested
containers, one level per collection, down to the leaf storages.
"""
@inline field_storages(c::MultiHaloArray) = map(_leaf_storages, getfield(c, :arrays))
@inline _leaf_storages(a::AbstractSingleHaloArray) = parent(a)
@inline _leaf_storages(c::MultiHaloArray) = field_storages(c)

# ---- constructors by backend, named access, field shape ----------------------

# One constructor for every backend. The boundary conditions are resolved into
# a NamedTuple shaped like the fields (`fields` + one `boundary_condition`, or
# `boundary_conditions` keyed by name) and one field is built per entry with
# the backend's own constructor `FT(T, geometry, halo[, topology]; …)`. What
# follows the halo (an MPI topology) and every keyword this method does not
# consume (`dims`, `thread_backend`, `storage`, …) goes to that constructor
# unchanged, so a backend option never needs a collection method of its own.
function MultiHaloArray(FT::Type{<:AbstractSingleHaloArray}, ::Type{T},
        geometry::NTuple{N,<:Integer}, halo::_HaloSpec, topology...;
        fields::Union{NTuple{<:Any,Symbol},Nothing}=nothing,
        boundary_condition=:repeating,
        boundary_conditions::Union{NamedTuple,Nothing}=nothing,
        kwargs...) where {T,N}
    bcs = _resolve_bcs(fields, boundary_condition, boundary_conditions)
    return MultiHaloArray(map(bc -> FT(T, geometry, halo, topology...; boundary_condition=bc, kwargs...), bcs))
end

MultiHaloArray(FT::Type{<:AbstractSingleHaloArray}, geometry::NTuple{N,<:Integer}, halo::_HaloSpec,
        args...; kwargs...) where {N} =
    MultiHaloArray(FT, Float64, geometry, halo, args...; kwargs...)


Base.getindex(mha::MultiHaloArray, name::Symbol) = mha.arrays[name]

# Named-field access: `state.rho` forwards to the backing field, while
# `state.arrays` still returns the underlying NamedTuple (`arrays` is the only
# real struct field). `getfield` is used internally to avoid recursion.
@inline Base.getproperty(mha::MultiHaloArray, name::Symbol) =
    name === :arrays ? getfield(mha, :arrays) : getfield(mha, :arrays)[name]
Base.propertynames(mha::MultiHaloArray) = keys(getfield(mha, :arrays))

# eltype/ndims come from AbstractArray{T,D} through the type parameters.

# size/axes/eachindex/length, n_field, interior/global/storage size, and
# interior_axes come from AbstractHaloCollection (field_shape prefix + _spatial_*).
"""
    field_shape(c) -> Dims

The shape of the field index of a halo collection `c`: the sizes of the index
dimensions that select a field, leaving the spatial dimensions out. For a
`MultiHaloArray` of `n` named fields this is `(n,)`. For a nested collection the
number of outer fields is followed by the fields' own field shape (`(2, 4)` for
two collections of four fields each); a `MultiHaloArray` whose fields differ in
field shape has the single axis `(number of leaves,)`. `prod(field_shape(c))` is the
number of leaf fields; a single halo array has field shape `()`.
"""
@inline field_shape(c::AbstractHaloCollection) =
    (length(_fields(c)), field_shape(_first_field(c))...)
@inline field_shape(c::MultiHaloArray{T,D,S,C,LeafAxis}) where {T,D,S,C} =
    (_static_mapreduce(_leaf_count, +, _fields(c)),)
@inline field_shape(::AbstractSingleHaloArray) = ()

# ============================================================
# Helpers for the uniform-BC shorthand (fields + boundary_condition)
# ============================================================

function _make_boundary_conditions(fields::NTuple{M,Symbol}, bc) where {M}
    return NamedTuple{fields}(ntuple(_ -> bc, Val(M)))
end

function _resolve_bcs(
        fields::Union{NTuple{<:Any,Symbol},Nothing},
        bc,
        boundary_conditions::Union{NamedTuple,Nothing})
    fields !== nothing && return _make_boundary_conditions(fields, bc)
    boundary_conditions !== nothing && return boundary_conditions
    throw(ArgumentError(
        "provide either `fields` (with `boundary_condition`) or `boundary_conditions`"))
end
