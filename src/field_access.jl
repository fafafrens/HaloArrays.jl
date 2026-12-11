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
`ThreadedHaloArray` a one-element vector. `size(q) == field_shape(state)` for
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
(a padded array, or a tuple or `NamedTuple` of them, nested like the
collection) and gives a vector of the leaf fields in the same order. On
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
    return SiteView{T,D - S,typeof(state),typeof(I),typeof(tile)}(state, I, tile)
end

struct SiteView{T,N,C,I,K} <: AbstractArray{T,N}
    state::C
    index::I
    tile::K
end

# A single field uses a one-element tuple, without constructing a collection.
@inline _site_fields(state::AbstractSingleHaloArray) = (state,)
@inline _site_fields(state::AbstractHaloCollection) = eachfield(state)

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

# `_site_get` / `_site_set!` read and write leaf `k` at the site; they are
# generated per state type at the end of this file ("Leaves of a site").

Base.similar(::SiteView, ::Type{T}, dims::Dims) where {T} = Array{T}(undef, dims)
Base.copy(q::SiteView) = copyto!(similar(q), q)
Base.unaliascopy(::SiteView) = throw(ArgumentError(
    "overlapping site-view operations require an explicit copy of the source; use copy(source)"))

# Expose backing storage identity to Julia's alias handling, including SubArrays
# of site views and collections that share fields in different orders.
# `Base.dataids(::SiteView)` and `_storage_mightalias` are generated per state
# type at the end of this file ("Leaves of a site").
Base.mightalias(q::SiteView, a::AbstractArray) = _storage_mightalias(q.state, q.tile, a)
Base.mightalias(a::AbstractArray, q::SiteView) = Base.mightalias(q, a)
Base.mightalias(q::SiteView, r::SiteView) = _storage_mightalias(q.state, q.tile, r)

# ─── Static site vectors ─────────────────────────────────────────────────────
# `sitevector` needs the number of leaves in the type of the state: field
# containers that are tuples or NamedTuples down to the single arrays. A
# collection with an Array-backed container anywhere in the tree has a runtime
# field count and is refused with the explicit form to use instead.
@noinline _throw_runtime_field_count(::Type{S}) where {S} = throw(ArgumentError(
    "sitevector needs the field count in the type: `$(nameof(S))` with field container " *
    "`$(nameof(fieldtype(S, :arrays)))` has a runtime number of fields (an Array-backed " *
    "ArrayOfHaloArray, possibly nested inside a MultiHaloArray). Use " *
    "`SVector{N}(siteview(state, I))` with an explicit N."))

"""
    sitevector(state, I::CartesianIndex[, tile]) -> SVector{N}
    sitevector(tile_parent(state, tile), I::CartesianIndex) -> SVector{N}

The `N` leaf fields of `state` at local padded-storage index `I` as a **static
vector**, in the order of [`siteview`](@ref). `N` is read off the type of
`state`, so it is a compile-time constant: a `MultiHaloArray` with fields
`(:E, :Mx, :My, :D)` gives an `SVector{4}`, a nested `MultiHaloArray((; c, w))`
of two such collections with 4 + 6 fields an `SVector{10}`, and a single halo
array an `SVector{1}`. The result is a copy of the values, not a view; write
back through `siteview(state, I) .= v`.

Supported: single halo arrays, and collections whose field containers are
tuples or `NamedTuple`s down to the single arrays, i.e. a `MultiHaloArray`
whose fields are single arrays or again such collections. An `ArrayOfHaloArray`
backed by an `Array` has a runtime field count, so it is not supported, whether
on its own or nested inside a `MultiHaloArray`; the call throws an
`ArgumentError` saying so, and `SVector{N}(siteview(state, I))` with an
explicit `N` is the form to use there.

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
# field, a tuple or NamedTuple of them for a collection, nested like the
# collection. The accessors below read and write a site of that storage, so a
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

# ─── Leaves of a site ────────────────────────────────────────────────────────
# A site has one component per leaf array of its state: a single array has one,
# a collection one per field, a nested collection those of its fields, tile
# storage one per array. Everything that touches the components (reading one,
# writing one, reading them all, the broadcast assignment, alias detection) is
# generated from the list of leaves of the state's TYPE: one line per leaf,
# each reaching its array through literal field positions.
#
# The alternatives all fail somewhere. Indexing the field tuple with a run-time
# component number is type-unstable when the fields differ in type (boundary
# conditions are type parameters). Walking it with `first`/`Base.tail` costs n²
# comparisons per site in a broadcast and, from 33 fields on, falls off a
# cliff: Base stops specialising tuple operations above 32 elements, and a
# site access became thousands of times slower and allocated per cell. Leaving
# a field count to constant folding does not compile in a GPU kernel.
#
# `_leaves(S, ex)` is called while a method is generated. It returns, in site
# order, `(expression of the leaf array, element type)` for a state of type `S`
# reached by the expression `ex`, with `tile` naming the tile; or `nothing`
# when the number of leaves is not in the type (an `Array` of fields).
_leaves(::Type{A}, ex) where {A<:AbstractSingleHaloArray} = Any[(:(_cell_storage($ex, tile)), eltype(A))]
_leaves(::Type{A}, ex) where {A<:DenseArray} = Any[(ex, eltype(A))]
_leaves(::Type{<:DenseArray{<:DenseArray}}, ex) = nothing
_leaves(::Type{_TileSite{S}}, ex) where {S} = _leaves(S, :(getfield($ex, :storage)))
_leaves(::Type{C}, ex) where {C<:_TileFields} =
    _concat_leaves(Any[_leaves(fieldtype(C, i), :(getfield($ex, $i))) for i in 1:fieldcount(C)])
_leaves(::Type{<:FieldCollection{T,D,S,C,L}}, ex) where {T,D,S,C<:_TileFields,L} =
    _order_leaves(L, Any[_leaves(fieldtype(C, i), :(getfield(getfield($ex, :arrays), $i))) for i in 1:fieldcount(C)])
_leaves(::Type, ex) = nothing

_concat_leaves(per_field) = any(isnothing, per_field) ? nothing : reduce(vcat, per_field; init = Any[])
# A collection with a leaf axis lists its fields' leaves one field after the
# other; a stacked one takes leaf 1 of every field, then leaf 2, and so on
# (`_leaf_in`): its fields all have the same number of leaves.
_order_leaves(::Type{LeafAxis}, per_field) = _concat_leaves(per_field)
function _order_leaves(::Type{Stacked}, per_field)
    any(isnothing, per_field) && return nothing
    isempty(per_field) && return Any[]
    return Any[field[j] for j in 1:length(first(per_field)) for field in per_field]
end

# The site of a state whose leaves are not in its type goes through the field
# container at run time.
Base.@propagate_inbounds _dynamic_site_get(state, k, tile, I) = _cell_storage(_leaf_field(state, k), tile)[I]
Base.@propagate_inbounds _dynamic_site_set!(state, v, k, tile, I) = (_cell_storage(_leaf_field(state, k), tile)[I] = v; nothing)
_dynamic_site_values(state::_TileSite, tile, I) = _throw_array_of_storages()
_dynamic_site_values(state, tile, I) = _throw_runtime_field_count(typeof(state))
_dynamic_mightalias(state::_TileSite, tile, a) = _throw_array_of_storages()
_dynamic_mightalias(state, tile, a) = any(field -> _storage_mightalias(field, tile, a), _site_fields(state))
_dynamic_dataids(state, tile) = Tuple(id for field in _site_fields(state) for id in _field_dataids(field, tile))
_field_dataids(field::AbstractSingleHaloArray, tile) = Base.dataids(_cell_storage(field, tile))
_field_dataids(field::AbstractHaloCollection, tile) = _site_dataids(field, tile)

const _site_meta = Expr(:meta, :inline, :propagate_inbounds)

# Leaf `k` at the site: a chain of comparisons against literal positions. With
# a literal `k`, as in the generated assignment below, it folds to one access.
@generated function _site_get(state, k::Int, tile, I)
    leaves = _leaves(state, :state)
    leaves === nothing && return :($_site_meta; _dynamic_site_get(state, k, tile, I))
    chain = :(throw(BoundsError(state, k)))
    for j in length(leaves):-1:1
        chain = :(k == $j ? $(leaves[j][1])[I] : $chain)
    end
    return :($_site_meta; $chain)
end
@generated function _site_set!(state, v, k::Int, tile, I)
    leaves = _leaves(state, :state)
    leaves === nothing && return :($_site_meta; _dynamic_site_set!(state, v, k, tile, I))
    chain = :(throw(BoundsError(state, k)))
    for j in length(leaves):-1:1
        chain = :(k == $j ? ($(leaves[j][1])[I] = v; nothing) : $chain)
    end
    return :($_site_meta; $chain)
end

# Every leaf at the site, as one tuple in site order.
@generated function _site_values(state, tile, I)
    leaves = _leaves(state, :state)
    leaves === nothing && return :(_dynamic_site_values(state, tile, I))
    return :($_site_meta; tuple($((:($(arr)[I]) for (arr, _) in leaves)...)))
end

# Number and common element type of the leaves of tile storage.
@generated function _n_leaves(storage::_TileStorage)
    leaves = _leaves(storage, :storage)
    return leaves === nothing ? :(_throw_array_of_storages()) : length(leaves)
end
@generated function _leaf_eltype(storage::_TileStorage)
    leaves = _leaves(storage, :storage)
    return leaves === nothing ? :(_throw_array_of_storages()) : promote_type(map(last, leaves)...)
end
@inline _site_size(s::_TileSite) = (_n_leaves(s.storage),)

# Alias detection, for Base's broadcast: does any leaf share memory with `a`?
@generated function _storage_mightalias(state, tile, a)
    leaves = _leaves(state, :state)
    leaves === nothing && return :(_dynamic_mightalias(state, tile, a))
    any_leaf = false
    for (arr, _) in reverse(leaves)
        any_leaf = :(Base.mightalias($arr, a) || $any_leaf)
    end
    return any_leaf
end
@generated function _site_dataids(state, tile)
    leaves = _leaves(state, :state)
    leaves === nothing && return :(_dynamic_dataids(state, tile))
    return :(tuple($((:(Base.dataids($arr)...) for (arr, _) in leaves)...)))
end
Base.dataids(q::SiteView) = _site_dataids(q.state, q.tile)

# ─── Static writes into a site ───────────────────────────────────────────────
# `siteview(d, I) .-= F` is, in Base, the loop `q[k] = q[k] - F[k]` over a
# run-time `k`. Here the assignment is written out as one store per leaf, each
# straight into its array. Shape checks and alias handling are Base's
# (`preprocess`); a site with a run-time field count, and a matrix-shaped
# site, keep Base's loop.
@generated function Base.copyto!(q::SiteView{T,1,S}, bc::Base.Broadcast.Broadcasted{Nothing}) where {T,S}
    leaves = _leaves(S, :state)
    leaves === nothing && return :(invoke(copyto!, Tuple{AbstractArray,Base.Broadcast.Broadcasted{Nothing}}, q, bc))
    stores = (:($(leaves[k][1])[I] = src[$k]) for k in 1:length(leaves))
    return quote
        $(Expr(:meta, :inline))
        axes(q) == axes(bc) || Base.Broadcast.throwdm(axes(q), axes(bc))
        src = Base.Broadcast.preprocess(q, bc)
        state, tile, I = q.state, q.tile, q.index
        @inbounds begin
            $(stores...)
        end
        return q
    end
end
