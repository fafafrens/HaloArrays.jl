# Local storage access: no halo exchange or intermediate field-container map.
@inline _cell_storage(field::_SingleBlock, ::Nothing) = parent(field)
@inline _cell_storage(field::ThreadedHaloArray, ::Nothing) =
    throw(ArgumentError("threaded field access requires an explicit tile id"))
Base.@propagate_inbounds function _cell_storage(field::AbstractSingleHaloArray, tile::Integer)
    @boundscheck 1 <= tile <= tile_count(field) || throw(BoundsError(field, tile))
    return tile_parent(field, tile)
end

"""
    siteview(state, I::CartesianIndex[, tile])
    siteview(tile_parent(state, tile), I::CartesianIndex)

Return a lazy, writable array of all fields at local padded-storage index `I`,
shaped like the collection's fields, without copying component values. An
`ArrayOfHaloArray` of size `(2, 2, nx, ny, nz)` gives a 2×2 matrix whose entry
`q[a, b]` is field `(a, b)` at the site. A `MultiHaloArray` gives a vector in
declaration order, and a single `LocalHaloArray`, `HaloArray`, or
`ThreadedHaloArray` a one-element vector. Site access takes **one level of
fields**: a collection whose fields are themselves collections is refused with
an `ArgumentError`; take the sub-collection first, `siteview(state.c, I)`.
`size(q) == field_shape(state)` for
collections; the number of dimensions is part of the view's type, the extents of
an `ArrayOfHaloArray` are not. Linear indexing `q[k]` follows the column-major
field order, and `vec(q)` gives a flat view. Array-valued cell elements are
preserved as one component, not flattened.

`I` uses the storage coordinates of `interior_cells(CellRanges(state))`, including
allocated halo cells. Threaded arrays and collections require an explicit tile id;
Local/MPI collections access local storage and optionally accept tile id `1`.
No communication occurs. Synchronize halos before reading ghost cells and
refresh them after modifying interior values when subsequent stencils need them.
These scalar accessors are intended for CPU storage, not GPU kernel launches.

Writes immediately modify the underlying fields. Use `copy(q)` for an independent
snapshot; `similar(q)` creates an ordinary uninitialized array of the same
shape. Copying and
broadcasting use Julia's standard implementations and checks: `copyto!` copies
in linear (column-major) order and checks destination capacity, and broadcast
checks compatible shapes with singleton expansion, so broadcasting into a 2×2
site needs a 2×2 (or broadcastable) operand; use `vec(q)` with flat buffers. No additional component-length or shape checks are defined here.
Operations requiring an automatic alias-protection copy of a site view throw
`ArgumentError`; copy the source explicitly, e.g. `q .= copy(view(q, 4:-1:1))`.
Alias detection is conservative: separate views sharing field storage may require
an explicit copy even at distinct sites. Direct self-broadcast such as `q .*= 2`
and operations with independent buffers are supported.
Scalar reads convert to the view's element type: the state's element type,
promoted for collections, so `q[k] isa eltype(q)` holds for mixed field types.
Read a field directly for its native type. Allocated outputs such as `copy(q)` and
`similar(q)` use the same element type. Writes convert to the individual
destination field's element type. The view is not contiguous storage.
Do not resize or replace the collection's fields while using a view. Concurrent
writes must target disjoint storage or be externally synchronized.

Construction performs no validation. The caller must supply a single array or flat collection,
a storage index of the correct dimension and within bounds, and a valid tile
(explicit for threaded storage). Ordinary scalar indexing remains bounds-checked;
`@inbounds` may elide those checks. Alias detection remains enabled.

In a tile loop that also writes, resolve the tile once and index its storage:
`siteview(tile_parent(state, t), I)` accepts what [`tile_parent`](@ref) returns
(a padded array, or a tuple or `NamedTuple` of them; for a nested state take
the sub-collection's entry, `tile_parent(state, t).c`) and gives a vector of
the fields in the same order. On
threaded storage `siteview(state, I, t)` looks the tile up at every access,
which the compiler cannot hoist out of a loop that stores into the fields.

```julia
q = siteview(state, I)          # pass a final tile id for threaded storage
copyto!(buffer, q)             # gather (any buffer of length(q), column-major)
copyto!(q, buffer)             # scatter
q .+= 0.5 .* buffer            # accumulate; buffer shaped like q
U = ArrayOfHaloArray(LocalHaloArray, Float64, (2, 2), (nx, ny, nz), 1)
m = siteview(U, I)             # lazy 2×2 matrix: m[a, b] is field (a, b)
```
"""
@inline function siteview(state::AbstractSingleHaloArray{T}, I::CartesianIndex,
        tile::Union{Nothing,Integer}=nothing) where {T}
    return SiteView{T,1,typeof(state),typeof(I),typeof(tile)}(state, I, tile)
end

# A collection's first D - S dimensions select the field.
@inline function siteview(state::AbstractHaloCollection{T,D,S}, I::CartesianIndex,
        tile::Union{Nothing,Integer}=nothing) where {T,D,S}
    _check_one_level(_fields(state))
    return SiteView{T,D - S,typeof(state),typeof(I),typeof(tile)}(state, I, tile)
end

struct SiteView{T,N,C,I,K} <: AbstractArray{T,N}
    state::C
    index::I
    tile::K
end

# Site access takes one level of fields (see "The arrays of a site" below).
@inline _check_one_level(::Tuple{Vararg{AbstractSingleHaloArray}}) = nothing
@inline _check_one_level(::AbstractArray) = nothing
_check_one_level(::AbstractArray{<:AbstractHaloCollection}) = _throw_nested_site()
_check_one_level(fields) = _throw_nested_site()

Base.parent(q::SiteView) = q.state
Base.size(q::SiteView) = _site_size(q.state)
@inline _site_size(::AbstractSingleHaloArray) = (1,)
@inline _site_size(state::AbstractHaloCollection) = field_shape(state)
Base.IndexStyle(::Type{<:SiteView}) = IndexLinear()

Base.@propagate_inbounds function Base.getindex(q::SiteView{T}, k::Int) where {T}
    @boundscheck checkbounds(q, k)
    return convert(T, _site_get(q.state, k, q.tile, q.index))
end

Base.@propagate_inbounds function Base.setindex!(q::SiteView, value, k::Int)
    @boundscheck checkbounds(q, k)
    _site_set!(q.state, value, k, q.tile, q.index)
    return q
end

# `_site_get` / `_site_set!` read and write component `k` at the site; see
# "The arrays of a site" at the end of this file.

Base.similar(::SiteView, ::Type{T}, dims::Dims) where {T} = Array{T}(undef, dims)
Base.copy(q::SiteView) = copyto!(similar(q), q)
Base.unaliascopy(::SiteView) = throw(ArgumentError(
    "overlapping site-view operations require an explicit copy of the source; use copy(source)"))

# Expose backing storage identity to Julia's alias handling, including SubArrays
# of site views and collections that share fields in different orders.
# `Base.dataids(::SiteView)` and `_storage_mightalias` are defined with "The
# arrays of a site" at the end of this file.
Base.mightalias(q::SiteView, a::AbstractArray) = _storage_mightalias(q.state, q.tile, a)
Base.mightalias(a::AbstractArray, q::SiteView) = Base.mightalias(q, a)
Base.mightalias(q::SiteView, r::SiteView) = _storage_mightalias(q.state, q.tile, r)

# ─── Static site vectors ─────────────────────────────────────────────────────
# `sitevector` needs the number of fields in the type of the state: a field
# container that is a tuple or a NamedTuple of single arrays. A collection with
# an Array-backed container has a runtime field count and is refused with the
# explicit form to use instead.
@noinline _throw_runtime_field_count(::Type{S}) where {S} = throw(ArgumentError(
    "sitevector needs the field count in the type: `$(nameof(S))` with field container " *
    "`$(nameof(fieldtype(S, :arrays)))` has a runtime number of fields (an Array-backed " *
    "ArrayOfHaloArray). Use " *
    "`SVector{N}(siteview(state, I))` with an explicit N."))

"""
    sitevector(state, I::CartesianIndex[, tile]) -> SVector{N}
    sitevector(tile_parent(state, tile), I::CartesianIndex) -> SVector{N}

The `N` fields of `state` at local padded-storage index `I` as a **static
vector**, in field order. `N` is read off the type of `state`, so it is a
compile-time constant: a `MultiHaloArray` with fields `(:E, :Mx, :My, :D)`
gives an `SVector{4}` and a single halo array an `SVector{1}`. The result is a
copy of the values, not a view; write back through `siteview(state, I) .= v`.

Supported: single halo arrays, and collections whose field container is a
tuple or a `NamedTuple` of single arrays. Site access takes one level of
fields: for a nested state `u = MultiHaloArray((; c, w))` read each
sub-collection, `sitevector(u.c, I)` and `sitevector(u.w, I)`; `sitevector(u, I)`
throws an `ArgumentError` saying so. An `ArrayOfHaloArray` backed by an `Array`
has a runtime field count and is refused too; `SVector{N}(siteview(state, I))`
with an explicit `N` is the form to use there.

Compiles to one load per field, no allocation, the same code as writing
`SVector{N}(siteview(state, I))` by hand. Index and tile conventions are those
of [`siteview`](@ref); `@inbounds` at the call site elides the storage bounds
checks.

```julia
q = sitevector(u, I)           # SVector{4,Float64} for a four-field u
F = flux(q)                    # static-array arithmetic, no allocation
siteview(du, I) .-= F          # write back through the view
```

The second form reads from the storage of one tile, resolved once with
[`tile_parent`](@ref): the form for a tile loop that reads and writes, on every
backend (see [`siteview`](@ref)).

```julia
tile_foreach(u) do t
    s, d = tile_parent(u, t), tile_parent(du, t)       # the tile, looked up once
    @inbounds for I in interior_cells(CellRanges(u, t))
        siteview(d, I) .= rhs(sitevector(s, I))
    end
end
```

On tile storage `I` may also be a linear storage index, as
[`cell_linear_index`](@ref) returns it, for both `sitevector` and `siteview`:
one offset per cell serves every field, and a neighbour is at `i ± stride`
([`cell_strides`](@ref)). This is the form for a GPU kernel over a
[`LinearCellWindow`](@ref); with a `CartesianIndex` each field computes its
own offset.

```julia
i, s = cell_linear_index(w, J), cell_strides(w)
σ = sum(map(sμ -> sitevector(ϕ, i + sμ) + sitevector(ϕ, i - sμ), s))
siteview(ϕ, i) .= update(sitevector(ϕ, i), σ)
```
"""
Base.@propagate_inbounds sitevector(state::AbstractHaloArray{T}, I::CartesianIndex,
        tile::Union{Nothing,Integer}=nothing) where {T} =
    _static_site(T, _site_values(state, tile, I))
@inline _static_site(::Type{T}, values::NTuple{N,Any}) where {T,N} = SVector{N,T}(values)

# ─── Site access on the storage of one tile ──────────────────────────────────
# `tile_parent(state, t)` resolves the tile once: a padded array for a single
# field, a tuple or NamedTuple of them for a collection (nested like the
# collection: site access takes one level, `tile_parent(state, t).c`). The accessors below read and write a site of that storage, so a
# tile loop looks the tile up once instead of at every access. On threaded
# storage the lookup is a load from the tile vector, which the compiler cannot
# hoist out of a loop that also stores into field arrays.
const _TileFields = Union{Tuple,NamedTuple}
const _TileStorage = Union{DenseArray,_TileFields}

# Wrapper that marks resolved tile storage as the `state` of a SiteView.
struct _TileSite{S<:_TileStorage}
    storage::S
end

@noinline _throw_array_of_storages() = throw(ArgumentError(
    "site access on tile storage needs a padded array or a tuple/NamedTuple of them; " *
    "an array of arrays (the tile storage of an Array-backed ArrayOfHaloArray) has a " *
    "runtime number of fields. Use `siteview(state, I, tile)` on the collection."))

Base.parent(q::SiteView{T,N,<:_TileSite}) where {T,N} = q.state.storage

# `I` is a storage cell or a linear storage index (`cell_linear_index`): the
# linear form computes one offset per site instead of one per field, which is
# what a GPU kernel over a `LinearCellWindow` wants.
const _SiteIndex = Union{CartesianIndex,Integer}

@inline siteview(storage::_TileStorage, I::_SiteIndex) =
    SiteView{_leaf_eltype(storage),1,_TileSite{typeof(storage)},typeof(I),Nothing}(
        _TileSite(storage), I, nothing)

Base.@propagate_inbounds sitevector(storage::_TileStorage, I::_SiteIndex) =
    SVector(_site_values(_TileSite(storage), nothing, I))

# ─── The arrays of a site ────────────────────────────────────────────────────
# A site has one component per array of its state: a single array has one, a
# collection one per field, tile storage one per array. `_leaf_arrays` gives
# those arrays as a tuple, in field order; reading a component, writing one,
# `sitevector`, the broadcast assignment and alias detection are ordinary code
# on that tuple.
#
# Site access takes ONE level of fields. A state whose fields are themselves
# collections is refused: take the sub-collection first,
# `sitevector(state.c, I)`. One level has one possible component order (the
# order of the fields) and needs no flattening; nested states would need a
# rule for interleaving their leaves and code generated per state type.
#
# A collection that holds its fields in an `Array` has a run-time number of
# components: `_leaf_arrays` is `nothing` for it and the accessors go through
# the field container, by dispatch on `::Nothing`.
@inline _leaf_arrays(state::AbstractSingleHaloArray, tile) = (_cell_storage(state, tile),)
@inline _leaf_arrays(state::AbstractHaloCollection, tile) = _field_arrays(_fields(state), tile)
@inline _leaf_arrays(state::_TileSite, tile) = _storage_arrays(state.storage)

@inline _field_arrays(fields::Tuple{Vararg{AbstractSingleHaloArray}}, tile) =
    _static_map(field -> _cell_storage(field, tile), fields)
@inline _field_arrays(::AbstractArray, tile) = nothing
_field_arrays(fields, tile) = _throw_nested_site()

@inline _storage_arrays(array::DenseArray) = (array,)
@inline _storage_arrays(::DenseArray{<:DenseArray}) = nothing
@inline _storage_arrays(arrays::Tuple) = _static_map(_leaf_storage, arrays)
@inline _storage_arrays(arrays::NamedTuple) = _storage_arrays(_field_tuple(arrays))
@inline _leaf_storage(array::DenseArray) = array
_leaf_storage(storage) = _throw_nested_site()               # the storage of a sub-collection
_leaf_storage(::DenseArray{<:DenseArray}) = _throw_nested_site()

@noinline _throw_nested_site() = throw(ArgumentError(
    "site access takes one level of fields, and this state has fields that are themselves " *
    "collections. Take the sub-collection first: `sitevector(state.c, I)`, `siteview(state.c, I)`."))

@inline _site_arrays(q::SiteView) = _leaf_arrays(q.state, q.tile)

# One component. A state without static leaves goes through its field container.
Base.@propagate_inbounds _component(arrays::Tuple, state, k, tile) = arrays[k]
Base.@propagate_inbounds _component(::Nothing, state, k, tile) = _cell_storage(_nth_field(_fields(state), k), tile)
Base.@propagate_inbounds _site_get(state, k::Int, tile, I) =
    _component(_leaf_arrays(state, tile), state, k, tile)[I]
Base.@propagate_inbounds _site_set!(state, v, k::Int, tile, I) =
    (_component(_leaf_arrays(state, tile), state, k, tile)[I] = v; nothing)

# Every component, as a tuple in site order.
struct _CellAt{I}
    index::I
end
Base.@propagate_inbounds (at::_CellAt)(array) = array[at.index]
Base.@propagate_inbounds _site_values(state, tile, I) = _values_at(_leaf_arrays(state, tile), state, I)
Base.@propagate_inbounds _values_at(arrays::Tuple, state, I) = _static_map(_CellAt(I), arrays)
_values_at(::Nothing, state::_TileSite, I) = _throw_array_of_storages()
_values_at(::Nothing, state, I) = _throw_runtime_field_count(typeof(state))

# Number and common element type of the leaves of tile storage.
@inline _n_leaves(storage::_TileStorage) = _leaf_count_of(_leaf_arrays(_TileSite(storage), nothing))
@inline _leaf_count_of(::Tuple{Vararg{Any,N}}) where {N} = N
_leaf_count_of(::Nothing) = _throw_array_of_storages()
@inline _leaf_eltype(storage::_TileStorage) = _leaf_eltype_of(_leaf_arrays(_TileSite(storage), nothing))
@inline _leaf_eltype_of(arrays::Tuple) = _static_mapreduce(eltype, promote_type, arrays)
_leaf_eltype_of(::Nothing) = _throw_array_of_storages()
@inline _site_size(s::_TileSite) = (_n_leaves(s.storage),)

# Alias detection, for Base's broadcast: does any leaf share memory with `a`?
@inline _storage_mightalias(state, tile, a) = _any_leaf_aliases(_leaf_arrays(state, tile), state, tile, a)
@inline _any_leaf_aliases(arrays::Tuple, state, tile, a) = _static_mapreduce(array -> Base.mightalias(array, a), |, arrays)
_any_leaf_aliases(::Nothing, state::_TileSite, tile, a) = _throw_array_of_storages()
_any_leaf_aliases(::Nothing, state, tile, a) = any(field -> Base.mightalias(_cell_storage(field, tile), a), _fields(state))
Base.dataids(q::SiteView) = _leaf_dataids(_site_arrays(q), q)
_leaf_dataids(arrays::Tuple, q) = _static_mapreduce(Base.dataids, (ids, more) -> (ids..., more...), arrays)
_leaf_dataids(::Nothing, q) = Tuple(id for field in _fields(q.state) for id in Base.dataids(_cell_storage(field, q.tile)))

# ─── Static writes into a site ───────────────────────────────────────────────
# `siteview(d, I) .-= F` is, in Base, the loop `q[k] = q[k] - F[k]` over a
# run-time `k`. Here it is one store per leaf array, each paired with its
# position. Shape checks and alias handling are Base's (`preprocess`); a site
# with a run-time field count, and a matrix-shaped site, keep Base's loop.
struct _StoreAt{S,I}
    source::S
    index::I
end
@inline (store::_StoreAt)(array, k) = (@inbounds array[store.index] = store.source[k]; nothing)
@inline _leaf_positions(::Tuple{Vararg{Any,N}}) where {N} = ntuple(identity, Val(N))

@inline Base.copyto!(q::SiteView{T,1}, bc::Base.Broadcast.Broadcasted{Nothing}) where {T} =
    _site_assign!(_site_arrays(q), q, bc)
_site_assign!(::Nothing, q::SiteView, bc) =
    invoke(copyto!, Tuple{AbstractArray,Base.Broadcast.Broadcasted{Nothing}}, q, bc)
@inline function _site_assign!(arrays::Tuple, q::SiteView, bc)
    axes(q) == axes(bc) || Base.Broadcast.throwdm(axes(q), axes(bc))
    _static_map(_StoreAt(Base.Broadcast.preprocess(q, bc), q.index), arrays, _leaf_positions(arrays))
    return q
end
