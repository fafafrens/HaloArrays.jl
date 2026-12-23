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

Fields may themselves be collections (`MultiHaloArray((; c, w))`, reached as
`u.c`, `u.w`). A collection, flat or nested, has exactly one field axis over
all its leaf fields in declaration order: `size(u) == (n_leaves, spatial...)`,
`u[k]` is leaf `k` and `u[k, I...]` a cell of it. Site access
([`siteview`](@ref), [`sitevector`](@ref)) takes one level of fields: pass the
sub-collection, `sitevector(u.c, I)`.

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
struct MultiHaloArray{T,D,S,C<:NamedTuple} <: AbstractHaloCollection{T,D,S}
    arrays::C
end

# ---- field-compatibility checks ------------------------------------------
# Every field must match the first in spatial dimensionality, interior size,
# halo width and backend. Fields that are collections may have any number of
# fields of their own: the collection lists all leaves along its one field axis.
# `labeled_fields` is an iterable of (name, field) pairs (the name only
# colours the error message).
# A collection adds one axis of fields in front of the grid; a field that has
# field axes of its own is not laid out like that.
_check_no_field_axes(what, label, a) = _check_no_field_axes(what, label, a, field_axes(a))
_check_no_field_axes(what, label, a, ::Tuple{Tuple{},Tuple{}}) = nothing
_check_no_field_axes(what, label, a, axes) = throw(ArgumentError(
    "$what field `$label` has field axes $axes: a collection takes fields without field axes"))

function _check_fields_compatible(what::AbstractString, ref, labeled_fields)
    ref_ndims   = _spatial_ndims(ref)
    ref_size    = _spatial_interior_size(ref)
    ref_halo    = halo_width(ref)
    ref_backend = halo_backend(ref)
    for (label, a) in labeled_fields
        _check_no_field_axes(what, label, a)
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
# operations (site access on tile storage, a block loop over the collection)
# address different global cells in different fields, and one loop runs on
# one backend. A nested collection is compared through
# its geometry leaf: its own fields were checked against it when it was built.
@inline _check_same_layout(what, label, a, ref) =
    _check_same_tiling(what, label, _geometry_field(a), _geometry_field(ref))
@inline _check_same_tiling(what, label, a, ref) = nothing
function _check_same_tiling(what, label, a::_SingleBlock, ref::_SingleBlock)
    a.loop === ref.loop || throw(ArgumentError("$what field `$label` runs its loops in $(a.loop) != $(ref.loop)"))
    return nothing
end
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

# A collection is a tuple of arrays, and Julia stops specialising tuples above
# 32 elements (walks over the fields would stop being inferred and allocate).
# So that is the limit, counting the arrays of fields that are collections.
const MAX_FIELDS = 32
_check_field_limit(n) = n <= MAX_FIELDS || throw(ArgumentError(
    "a MultiHaloArray holds at most $MAX_FIELDS arrays, and this one would hold $n. A state of many " *
    "components is one array: with a component dimension of halo width 0, " *
    "`LocalHaloArray(T, ($n, nx, ny), (0, 1, 1))`, or with static cells, `LocalHaloArray(SVector{$n,T}, (nx, ny), 1)`."))

# One field axis over all leaves, then the spatial axes: D == S + 1, whatever
# the nesting.
function MultiHaloArray(arrs::NamedTuple)
    isempty(arrs) && throw(ArgumentError("MultiHaloArray requires at least one field"))
    fields = values(arrs)
    ref = first(fields)
    _check_fields_compatible("MultiHaloArray", ref, pairs(arrs))
    _check_field_limit(sum(_leaf_count, fields))
    T = promote_type(map(eltype, fields)...)
    S = _spatial_ndims(ref)
    return MultiHaloArray{T, S + 1, S, typeof(arrs)}(arrs)
end

# Rebuild a collection from a new field container (used by _map_fields, adapt).
@inline _rebuild_collection(arrs::NamedTuple) = MultiHaloArray(arrs)

# ---- methods on the field container -----------------------------------------

@inline _fields(c::MultiHaloArray)      = _field_tuple(getfield(c, :arrays))
@inline _first_field(c::MultiHaloArray) = first(_fields(c))

@inline _map_fields(g::G, c::MultiHaloArray) where {G} = _rebuild_collection(_static_map(g, getfield(c, :arrays)))
@inline _check_same_fields(dest::MultiHaloArray, src::MultiHaloArray) =
    keys(getfield(dest, :arrays)) == keys(getfield(src, :arrays)) ||
        throw(DimensionMismatch("collection copyto! requires matching field layout"))

# The tile storage of every field, under the field names; a field that is a
# collection gives the named tuple of its own fields. The nesting is walked on
# the TYPE, while the method is generated: a method that calls itself on its
# sub-collections is not always inferred (Julia 1.10, depending on what was
# compiled before) and then allocates in every loop built on it.
_tile_storage_expr(::Type, field, tile_id) = :(tile_parent($field, $tile_id))
function _tile_storage_expr(::Type{<:MultiHaloArray{T,D,S,C}}, collection, tile_id) where {T,D,S,C}
    fields = [_tile_storage_expr(fieldtype(C, i), :(getfield(getfield($collection, :arrays), $i)), tile_id) for i in 1:fieldcount(C)]
    return :(NamedTuple{$(fieldnames(C))}(($(fields...),)))
end
@generated function tile_parent(c::MultiHaloArray, tile_id::Integer)
    return :(Base.@_inline_meta; $(_tile_storage_expr(c, :c, :tile_id)))
end

# ---- indexing: the field axis first, then spatial axes -----------------------
# The first index selects a leaf field (`_leaf_field`: declaration order, down
# through nested collections); the rest go to that leaf. One index returns the
# leaf itself.

function Base.getindex(c::MultiHaloArray{T,D}, I...) where {T,D}
    (length(I) == 1 || length(I) == D) && 1 <= I[1] <= n_field(c) || throw(BoundsError(c, I))
    leaf = _leaf_field(c, I[1])
    return length(I) == 1 ? leaf : getindex(leaf, Base.tail(I)...)
end
Base.getindex(c::MultiHaloArray, I::CartesianIndex) = getindex(c, Tuple(I)...)

function Base.setindex!(c::MultiHaloArray{T,D}, value, I...) where {T,D}
    length(I) == D && 1 <= I[1] <= n_field(c) || throw(BoundsError(c, I))
    setindex!(_leaf_field(c, I[1]), value, Base.tail(I)...)
    return c
end
Base.setindex!(c::MultiHaloArray, value, I::CartesianIndex) =
    setindex!(c, value, Tuple(I)...)

# ---- similar with explicit dims ----------------------------------------------
# The fields are named: `similar` cannot grow or shrink the field set.

@noinline _throw_field_count_change() = throw(DimensionMismatch(
    "cannot change the field count of a named collection (MultiHaloArray) via similar"))

# The leaf count is fixed by the named fields; the spatial dims go to every
# field, a nested one putting its own leaf count in front.
function Base.similar(c::MultiHaloArray{AA,D}, ::Type{T}, dims::Dims{M}) where {AA,D,T,M}
    M == D ||
        throw(DimensionMismatch("collection similar dims must have $D dimensions"))
    dims[1] == n_field(c) || _throw_field_count_change()
    spatial = Base.tail(dims)
    return _map_fields(a -> _similar_field(a, T, spatial), c)
end
@inline _similar_field(a::AbstractSingleHaloArray, ::Type{T}, spatial::Dims) where {T} = similar(a, T, spatial)
@inline _similar_field(c::AbstractHaloCollection, ::Type{T}, spatial::Dims) where {T} =
    similar(c, T, (n_field(c), spatial...))

# ---- field-wise maps over the whole collection ------------------------------
# These all keep the field names: the result is a NamedTuple or a collection.

"""
    map(f, c::MultiHaloArray)

Apply `f` elementwise to every field, returning a [`MultiHaloArray`](@ref) with
the same field names.
"""
Base.map(f, c::MultiHaloArray) = map!(f, similar(c), c)

"""
    interior_view(c::MultiHaloArray[, tile_id])

The interior (ghost-free) view of every field, as a `NamedTuple` under the
field names. Pass `tile_id` for the per-tile interior of a threaded collection.
"""
interior_view(c::MultiHaloArray) = map(interior_view, getfield(c, :arrays))
interior_view(c::MultiHaloArray, tile_id::Integer) =
    map(a -> interior_view(a, tile_id), getfield(c, :arrays))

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

# ---- constructors by backend, named access -----------------------------------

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
