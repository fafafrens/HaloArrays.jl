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

`Backend` is the field type: [`LocalHaloArray`](@ref) or [`HaloArray`](@ref) (MPI, with a
`topology`). `boundary_conditions` is a `NamedTuple` mapping each field name to
its boundary condition, the field names being its keys; `fields=(:rho, :p)` with
one `boundary_condition` for all of them is the shorthand. Every other keyword
(`chunks`, `thread_backend`, `storage`, …) goes to the field constructor, so
`storage=CUDA.zeros` places every field on the device. Or pass a `NamedTuple`
of pre-built arrays, which must share geometry, halo width and backend.

Use this when a solver evolves several fields on one grid (e.g. `rho`, `u`, `v`,
`p`). A field is also reached by position, `state[k]`, and
`fields=ntuple(k -> Symbol(:f, k), n)` names any number of them.

Fields may themselves be collections (`MultiHaloArray((; c, w))`, reached as
`u.c`, `u.w`). A collection, flat or nested, has exactly one field axis over
all its leaf fields in declaration order: `size(u) == (n_leaves, spatial...)`,
`u[k]` is leaf `k` and `u[k, I...]` a cell of it. Site access
([`siteview`](@ref), [`sitevector`](@ref)) takes one level of fields: pass the
sub-collection, `sitevector(u.c, I)`.

A field may have field axes of its own (`leading_axes=`, `trailing_axes=`):
several objects on one grid, each with its own components per cell.

```julia
c = LocalHaloArray(Float64, (64, 64), 1; leading_axes=4, boundary_condition=:periodic)
w = LocalHaloArray(Float64, (64, 64), 1; leading_axes=6, boundary_condition=:periodic)
u = MultiHaloArray((; c, w))
size(u)              # (10, 64, 64): the components of every field, then the grid
foreach_block(du, u) do d, s
    for I in interior_cells(s)
        siteview(d.c, I) .= flux(sitevector(s.c, I), sitevector(s.w, I))   # 4 and 6 numbers
    end
end
```

The first axis of the collection then lists the components, those of a field in
array order: `u[5, i, j]` is `w[1, i, j]`. A cell of ONE field is a site, so
`sitevector` and a kernel window take the field (`s.c`), not the collection;
[`field_axes`](@ref) of the collection gives the axes of every field by name.

# Examples
```julia
state = MultiHaloArray(LocalHaloArray, Float64, (64, 64), 1; boundary_conditions=(
    rho = ((Periodic(), Periodic()), (Periodic(), Periodic())),
    p   = ((Reflecting(), Reflecting()), (Periodic(), Periodic())),
))
state.rho .= 1.0
synchronize_halo!(state)   # refreshes every field
q = MultiHaloArray(LocalHaloArray, Float64, (32, 32), 1; chunks=4, thread_backend=ThreadsBackend(),
                   fields=(:rho, :p), boundary_condition=:periodic)
```
"""
struct MultiHaloArray{T,D,S,C<:NamedTuple} <: AbstractHaloCollection{T,D,S}
    arrays::C
end

# ---- field-compatibility checks ------------------------------------------
# Every field must match the first in spatial dimensionality, interior size,
# halo width and backend: the GRID is shared. A field may have field axes of its
# own (several components per cell), each field its own. Fields that are collections may have any number of
# fields of their own: the collection lists all leaves along its one field axis.
# `labeled_fields` is an iterable of (name, field) pairs (the name only
# colours the error message).
function _check_fields_compatible(what::AbstractString, ref, labeled_fields)
    ref_ndims   = _spatial_ndims(ref)
    ref_size    = _spatial_interior_size(ref)
    ref_halo    = halo_width(ref)
    for (label, a) in labeled_fields
        _spatial_ndims(a) == ref_ndims ||
            throw(ArgumentError("$what field `$label` has dimensionality $(_spatial_ndims(a)) != $ref_ndims"))
        _spatial_interior_size(a) == ref_size ||
            throw(DimensionMismatch("$what field `$label` has interior size $(_spatial_interior_size(a)) != $ref_size"))
        halo_width(a) == ref_halo ||
            throw(DimensionMismatch("$what field `$label` has halo width $(halo_width(a)) != $ref_halo"))
        _same_kind(_geometry_field(a), _geometry_field(ref)) || throw(ArgumentError(
            "$what field `$label` is a $(nameof(typeof(_geometry_field(a)))), the first field a $(nameof(typeof(_geometry_field(ref))))"))
    end
    return nothing
end

# The fields are arrays of one kind, all local or all on ranks.
@inline _same_kind(::LocalHaloArray, ::LocalHaloArray) = true
@inline _same_kind(::HaloArray, ::HaloArray) = true
@inline _same_kind(a, ref) = false
# A block loop over the collection is cut as its first field is (chunks,
# thread backend); a bulk operation runs field by field, each on its own.
# ---- ground-truth constructor ---------------------------------------------

# A collection is a tuple of arrays, and Base stops specialising tuples at 32
# elements (`map` over 32 fields allocates and is not inferred). The limit is
# one below, counting the arrays of fields that are collections, so that a
# plain `map` over the fields of any collection is static, also in user code.
const MAX_FIELDS = 31
_check_field_limit(n) = n <= MAX_FIELDS || throw(ArgumentError(
    "a MultiHaloArray holds at most $MAX_FIELDS arrays, and this one would hold $n. A state of many " *
    "components is one array with a field axis: `LocalHaloArray(T, (nx, ny), 1; leading_axes=$n)`."))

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

# ---- methods on the field container -----------------------------------------

@inline _fields(c::MultiHaloArray)      = Tuple(getfield(c, :arrays))

# The field axes of every field, under the field names, read from the type: the
# block of a field is built with them. Without any it is the value of a plain array.
@inline field_axes(c::MultiHaloArray) = field_axes(typeof(c))
Base.@assume_effects :foldable field_axes(::Type{<:MultiHaloArray{<:Any,<:Any,<:Any,NamedTuple{names,F}}}) where {names,F} =
    _collection_axes(NamedTuple{names}(map(field_axes, fieldtypes(F))))
@inline _collection_axes(::NamedTuple{<:Any,<:Tuple{Vararg{_NoFieldAxes}}}) = _no_field_axes
@inline _collection_axes(axes::NamedTuple) = axes

# The partner of `foreach_field!`: the collection of the results `f(field)`,
# under the same names.
@inline map_field(f::F, c::MultiHaloArray) where {F} = MultiHaloArray(_static_map(f, getfield(c, :arrays)))
@inline _check_same_fields(dest::MultiHaloArray, src::MultiHaloArray) =
    keys(getfield(dest, :arrays)) == keys(getfield(src, :arrays)) ||
        throw(DimensionMismatch("the collections must have the same fields"))

# ---- indexing: the field axis first, then spatial axes -----------------------
# One index is a leaf field (`_leaf_field`: declaration order, down through
# nested collections). With the grid indices after it, the first index is a
# COMPONENT: the leaves in the same order, a leaf with field axes giving all
# its entries (in array order) before the next one.

Base.getindex(c::MultiHaloArray, k::Integer) =
    1 <= k <= n_field(c) ? _leaf_field(c, k) : throw(BoundsError(c, k))
function Base.getindex(c::MultiHaloArray{T,D}, m::Integer, grid::Vararg{Integer}) where {T,D}
    length(grid) == D - 1 || throw(BoundsError(c, (m, grid...)))
    leaf, index = _component(c, m, grid)
    return getindex(leaf, index...)
end
Base.getindex(c::MultiHaloArray, I::CartesianIndex) = getindex(c, Tuple(I)...)

function Base.setindex!(c::MultiHaloArray{T,D}, value, m::Integer, grid::Vararg{Integer}) where {T,D}
    length(grid) == D - 1 || throw(BoundsError(c, (m, grid...)))
    leaf, index = _component(c, m, grid)
    setindex!(leaf, value, index...)
    return c
end

# Component `m` of the collection at the grid position `grid`: the leaf that
# holds it and the index in that leaf.
function _component(c::MultiHaloArray, m::Integer, grid::Tuple)
    rest = Int(m)
    rest >= 1 || throw(BoundsError(c, (m, grid...)))
    for k in 1:n_field(c)
        leaf = _leaf_field(c, k)
        n = _component_count(leaf)
        rest <= n && return leaf, _leaf_index(field_axes(leaf), rest, grid)
        rest -= n
    end
    throw(BoundsError(c, (m, grid...)))
end
function _leaf_index((leading, trailing), m, grid::Tuple)
    component = Tuple(CartesianIndices((leading..., trailing...))[m])
    return (component[1:length(leading)]..., grid..., component[length(leading)+1:end]...)
end
Base.setindex!(c::MultiHaloArray, value, I::CartesianIndex) =
    setindex!(c, value, Tuple(I)...)

# ---- similar with explicit dims ----------------------------------------------
# The fields are named: `similar` cannot grow or shrink the field set.

@noinline _throw_field_count_change() = throw(DimensionMismatch(
    "cannot change the field count of a named collection (MultiHaloArray) via similar"))

# The components are fixed by the named fields; the spatial dims go to every
# field, each putting its own components around them.
function Base.similar(c::MultiHaloArray{AA,D}, ::Type{T}, dims::Dims{M}) where {AA,D,T,M}
    M == D ||
        throw(DimensionMismatch("collection similar dims must have $D dimensions"))
    dims[1] == _component_count(c) || _throw_field_count_change()
    spatial = Base.tail(dims)
    return map_field(a -> _similar_field(a, T, spatial), c)
end
@inline _similar_field(a::AbstractSingleHaloArray, ::Type{T}, spatial::Dims) where {T} =
    similar(a, T, _with_field_axes(spatial, field_axes(a)))
@inline _similar_field(c::AbstractHaloCollection, ::Type{T}, spatial::Dims) where {T} =
    similar(c, T, (_component_count(c), spatial...))

# ---- field-wise maps over the whole collection ------------------------------
# These all keep the field names: the result is a NamedTuple or a collection.

"""
    map(f, c::MultiHaloArray)

Apply `f` elementwise to every field, returning a [`MultiHaloArray`](@ref) with
the same field names. Each field has the element type of its results.
"""
Base.map(f, c::MultiHaloArray) = map_field(field -> map(f, field), c)

"""
    interior_view(c::MultiHaloArray)

The interior (ghost-free) view of every field, as a `NamedTuple` under the
field names.
"""
interior_view(c::MultiHaloArray) = map(interior_view, getfield(c, :arrays))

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
    field_storages(u)

The raw padded backing array of every field — `parent` pushed down to the
leaves — as a `NamedTuple` under the field names. Index these
with **storage** indices (ghost-inclusive), e.g. over [`interior_range`](@ref)
or a [`CellRanges`](@ref) sweep. Contrast `parent` (the field container) and
[`interior_view`](@ref) (ghost-free views). A nested collection gives nested
containers, one level per collection, down to the leaf storages.
A single array gives its `parent`. This is the storage a block holds:
`parent(s) === field_storages(state)` inside [`foreach_block`](@ref).
"""
@generated function field_storages(c::MultiHaloArray)
    return :(Base.@_inline_meta; $(_field_storages_expr(c, :c)))
end
@inline field_storages(u::AbstractSingleHaloArray) = parent(u)
# The nesting is walked on the TYPE, while the method is generated: a method
# that calls itself on its sub-collections is not always inferred (Julia 1.10,
# depending on what was compiled before) and then allocates in every loop
# built on it.
_field_storages_expr(::Type, field) = :(parent($field))
function _field_storages_expr(::Type{<:MultiHaloArray{T,D,S,C}}, collection) where {T,D,S,C}
    fields = [_field_storages_expr(fieldtype(C, i), :(getfield(getfield($collection, :arrays), $i))) for i in 1:fieldcount(C)]
    return :(NamedTuple{$(fieldnames(C))}(($(fields...),)))
end

# ---- constructors by backend, named access -----------------------------------

# One constructor for every backend. The boundary conditions are resolved into
# a NamedTuple shaped like the fields (`fields` + one `boundary_condition`, or
# `boundary_conditions` keyed by name) and one field is built per entry with
# the backend's own constructor `FT(T, geometry, halo[, topology]; …)`. What
# follows the halo (an MPI topology) and every keyword this method does not
# consume (`chunks`, `thread_backend`, `storage`, …) goes to that constructor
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

function _resolve_bcs(
        fields::Union{NTuple{<:Any,Symbol},Nothing},
        bc,
        boundary_conditions::Union{NamedTuple,Nothing})
    fields !== nothing && return NamedTuple{fields}(map(_ -> bc, fields))
    boundary_conditions !== nothing && return boundary_conditions
    throw(ArgumentError(
        "provide either `fields` (with `boundary_condition`) or `boundary_conditions`"))
end
