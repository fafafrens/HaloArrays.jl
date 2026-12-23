# Local storage access: no halo exchange or intermediate field-container map.
# `tile` selects the storage of the boundary fills and of `edge_view` /
# `ghost_view`: nothing for the whole block, a tile id otherwise.
@inline _cell_storage(field::_SingleBlock, ::Nothing) = parent(field)
@inline _cell_storage(field::ThreadedHaloArray, ::Nothing) =
    throw(ArgumentError("threaded field access requires an explicit tile id"))
Base.@propagate_inbounds function _cell_storage(field::AbstractSingleHaloArray, tile::Integer)
    @boundscheck 1 <= tile <= tile_count(field) || throw(BoundsError(field, tile))
    return tile_parent(field, tile)
end

# A halo array is, for site access, its storage: the entry converts once and
# everything below is written on storage (see "The arrays of a site").
"""
    siteview(state, I::CartesianIndex)
    siteview(tile_parent(state, tile), I)
    siteview(block::HaloBlock, I)

Return a lazy, writable vector of all fields at local padded-storage index `I`,
without copying component values. A `MultiHaloArray` gives a vector in
declaration order, and a single `LocalHaloArray` or `HaloArray` a one-element
vector. Site access takes **one level of fields**: a collection whose fields
are themselves collections is refused with an `ArgumentError`; take the
sub-collection first, `siteview(state.c, I)`.
`length(q)` is the number of fields, and `q[k]` is field `k`.
On an array with field axes ([`field_axes`](@ref)) the view holds the
components of the cell and has the shape of those axes, leading then trailing.
Array-valued cell elements are preserved as one component, not flattened.

There are three forms, and they give the same vector:

- on the state, `siteview(state, I)`: a single-block array (`LocalHaloArray`,
  MPI `HaloArray`) or a collection of them. A [`ThreadedHaloArray`](@ref) has
  one storage per tile and no site without a tile: it is refused with an
  `ArgumentError`; use one of the next two forms;
- on the storage of one tile, `siteview(tile_parent(state, t), I)`: what
  [`tile_parent`](@ref) returns (a padded array, or a tuple or `NamedTuple` of
  them; for a nested state take the sub-collection's entry,
  `tile_parent(state, t).c`). The tile is looked up once, outside the loop;
  this is the form for a tile loop on every backend;
- on a block, `siteview(s, I)` inside [`foreach_block`](@ref).

`I` uses the storage coordinates of `interior_cells(CellRanges(state))`, including
allocated halo cells. No communication occurs. Synchronize halos before reading
ghost cells and refresh them after modifying interior values when subsequent
stencils need them. On tile storage and on a block `I` may also be a linear
storage index (see [`sitevector`](@ref)).

Writes immediately modify the underlying fields. Use `copy(q)` for an independent
snapshot; `similar(q)` creates an ordinary uninitialized vector of the same
length. Copying and
broadcasting use Julia's standard checks: `copyto!` copies in field order and
checks destination capacity, and broadcast checks compatible shapes with
singleton expansion. No additional component-length or shape checks are defined here.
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

Construction does not validate the index. The caller must supply a storage
index of the correct dimension and within bounds. Ordinary scalar indexing
remains bounds-checked; `@inbounds` may elide those checks. Alias detection
remains enabled.

```julia
q = siteview(state, I)         # or siteview(tile_parent(state, t), I)
copyto!(buffer, q)             # gather (any buffer of length(q))
copyto!(q, buffer)             # scatter
q .+= 0.5 .* buffer            # accumulate; buffer shaped like q
```
"""
@inline siteview(state::AbstractHaloArray, I::CartesianIndex) = siteview(_site_storage(state), I)

struct SiteView{T,N,S,I} <: AbstractArray{T,N}
    state::S       # a tuple of arrays (one component each), or an `_AxisSite`
    index::I
end

Base.parent(q::SiteView) = _site_arrays(q.state)
Base.size(q::SiteView) = _site_size(q.state)
Base.IndexStyle(::Type{<:SiteView}) = IndexLinear()

Base.@propagate_inbounds function Base.getindex(q::SiteView{T}, k::Int) where {T}
    @boundscheck checkbounds(q, k)
    return convert(T, _site_get(q.state, k, q.index))
end

Base.@propagate_inbounds function Base.setindex!(q::SiteView, value, k::Int)
    @boundscheck checkbounds(q, k)
    _site_set!(q.state, value, k, q.index)
    return q
end

Base.similar(::SiteView, ::Type{T}, dims::Dims) where {T} = Array{T}(undef, dims)
Base.copy(q::SiteView) = copyto!(similar(q), q)
Base.unaliascopy(::SiteView) = throw(ArgumentError(
    "overlapping site-view operations require an explicit copy of the source; use copy(source)"))

# Expose backing storage identity to Julia's alias handling, including SubArrays
# of site views and collections that share fields in different orders.
Base.mightalias(q::SiteView, a::AbstractArray) = _site_mightalias(q, a)
Base.mightalias(a::AbstractArray, q::SiteView) = _site_mightalias(q, a)
Base.mightalias(q::SiteView, r::SiteView) = _site_mightalias(q, r)
@inline _site_mightalias(q::SiteView, a) =
    _static_mapreduce(array -> Base.mightalias(array, a), |, _site_arrays(q.state))
Base.dataids(q::SiteView) =
    _static_mapreduce(Base.dataids, (ids, more) -> (ids..., more...), _site_arrays(q.state))

# ─── Static site vectors ─────────────────────────────────────────────────────
# `sitevector` reads the number of fields off the type of the state: a single
# array, or a collection of single arrays.

"""
    sitevector(state, I::CartesianIndex) -> SVector{N}
    sitevector(tile_parent(state, tile), I) -> SVector{N}
    sitevector(block::HaloBlock, I) -> SVector{N}

The `N` fields of `state` at local padded-storage index `I` as a **static
vector**, in field order. `N` is read off the type of `state`, so it is a
compile-time constant: a `MultiHaloArray` with fields `(:E, :Mx, :My, :D)`
gives an `SVector{4}` and a single halo array an `SVector{1}`. The result is a
copy of the values, not a view; write back through `siteview(state, I) .= v`.
On an array with field axes ([`field_axes`](@ref)) the result is the static
array of the components of the cell, shaped like those axes, leading then
trailing: an `SVector` for one axis, an `SMatrix` for two.

Supported: single halo arrays, and collections of single arrays. Site access
takes one level of fields: for a nested state `u = MultiHaloArray((; c, w))`
read each sub-collection, `sitevector(u.c, I)` and `sitevector(u.w, I)`;
`sitevector(u, I)` throws an `ArgumentError` saying so.

Compiles to one load per field, no allocation, the same code as writing
`SVector{N}(siteview(state, I))` by hand. The index convention and the three
forms are those of [`siteview`](@ref): the state form takes single-block
arrays and collections of them, and refuses a [`ThreadedHaloArray`](@ref),
which has no site without a tile. `@inbounds` at the call site elides the
storage bounds checks.

```julia
q = sitevector(u, I)           # SVector{4,Float64} for a four-field u
F = flux(q)                    # static-array arithmetic, no allocation
siteview(du, I) .-= F          # write back through the view
```

The second form reads from the storage of one tile, resolved once with
[`tile_parent`](@ref): the form for a tile loop that reads and writes, on every
backend.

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
Base.@propagate_inbounds sitevector(state::AbstractHaloArray, I::CartesianIndex) = sitevector(_site_storage(state), I)

# ─── The arrays of a site ────────────────────────────────────────────────────
# Site access is written on storage, in two forms:
#
#   - a tuple of arrays, one component per array: a single array, the fields of
#     a collection, what `tile_parent(state, t)` and a block give;
#   - one array with field axes, one component per entry along them (`_AxisSite`,
#     at the end of this file).
#
# A halo array is converted at the entry (`_site_storage`): a single block is
# its padded array, a collection the padded arrays of its fields. A threaded
# field has one storage per tile and is refused: the loop takes the tile once,
# `tile_parent(state, t)` or a block, since the compiler cannot hoist that
# lookup out of a loop that also stores into field arrays.
#
# Site access takes ONE level of fields. A state whose fields are themselves
# collections is refused: take the sub-collection first,
# `sitevector(state.c, I)`. One level has one possible component order, the
# order of the fields.
@inline _site_storage(u::_SingleBlock) = _site_state(parent(u), field_axes(u))
_site_storage(::ThreadedHaloArray) = _throw_threaded_site()
@inline _site_storage(c::AbstractHaloCollection) = _static_map(_field_storage, _fields(c))
@inline _field_storage(field::_SingleBlock) = parent(field)
_field_storage(::ThreadedHaloArray) = _throw_threaded_site()
_field_storage(field) = _throw_nested_site()

# With field axes the storage carries them (`_AxisSite`); without, it is the array.
@inline _site_state(storage, ::_NoFieldAxes) = storage
@inline _site_state(storage, axes) = _AxisSite(storage, axes)

const _TileFields = Union{Tuple,NamedTuple}
const _TileStorage = Union{DenseArray,_TileFields}

# The arrays of storage, as a tuple in field order.
@inline _site_arrays(array::DenseArray) = (array,)
@inline _site_arrays(arrays::Tuple) = _static_map(_leaf_storage, arrays)
@inline _site_arrays(arrays::NamedTuple) = _site_arrays(_field_tuple(arrays))
@inline _leaf_storage(array::DenseArray) = array
_leaf_storage(storage) = _throw_nested_site()               # the storage of a sub-collection

@noinline _throw_nested_site() = throw(ArgumentError(
    "site access takes one level of fields, and this state has fields that are themselves " *
    "collections. Take the sub-collection first: `sitevector(state.c, I)`, `siteview(state.c, I)`."))

@noinline _throw_threaded_site() = throw(ArgumentError(
    "a ThreadedHaloArray has one storage per tile, so a site needs its tile. Read and write " *
    "through the storage of one tile, `sitevector(tile_parent(state, t), I)` and " *
    "`siteview(tile_parent(state, t), I)`, or through a block: " *
    "`foreach_block(du, u) do d, s ... sitevector(s, I) ... end`."))

# `I` is a storage cell or a linear storage index (`cell_linear_index`): the
# linear form computes one offset per site instead of one per field, which is
# what a GPU kernel over a `LinearCellWindow` wants.
const _SiteIndex = Union{CartesianIndex,Integer}

@inline siteview(storage::_TileStorage, I::_SiteIndex) = _arrays_siteview(_site_arrays(storage), I)
@inline _arrays_siteview(arrays::Tuple, I) =
    SiteView{_static_mapreduce(eltype, promote_type, arrays),1,typeof(arrays),typeof(I)}(arrays, I)

Base.@propagate_inbounds sitevector(storage::_TileStorage, I::_SiteIndex) =
    SVector(_static_map(Base.@propagate_inbounds(array -> array[I]), _site_arrays(storage)))

# One component per array.
@inline _site_size(arrays::Tuple) = (length(arrays),)
Base.@propagate_inbounds _site_get(arrays::Tuple, k::Int, I) = arrays[k][I]
Base.@propagate_inbounds _site_set!(arrays::Tuple, v, k::Int, I) = (arrays[k][I] = v; nothing)

# `siteview(d, I) .-= F` is, in Base, the loop `q[k] = q[k] - F[k]` over a
# run-time `k`. Here it is one store per array, each paired with its position.
# Shape checks and alias handling are Base's (`preprocess`).
@inline _positions(::Tuple{Vararg{Any,N}}) where {N} = ntuple(identity, Val(N))

@inline function Base.copyto!(q::SiteView{T}, bc::Base.Broadcast.Broadcasted{Nothing}) where {T}
    axes(q) == axes(bc) || Base.Broadcast.throwdm(axes(q), axes(bc))
    source, arrays, I = Base.Broadcast.preprocess(q, bc), q.state, q.index
    _static_map((array, k) -> (@inbounds array[I] = source[k]; nothing), arrays, _positions(arrays))
    return q
end

# ─── The site of an array with field axes ────────────────────────────────────
# With field axes the components of a cell are the entries of ONE array along
# those axes: `sitevector(s, I)` reads them as one static array and
# `siteview(d, I)` writes them, with `I` the cell on the grid. The site has the
# shape of the field axes, leading then trailing: a vector for one axis, a
# matrix for two (`leading_axes = (3, 4)`, or one leading and one trailing).

# The storage of such an array, its axes in the type.
struct _AxisSite{A<:DenseArray,Axes}
    storage::A
end
@inline _AxisSite(storage, axes::Tuple{Tuple,Tuple}) = _AxisSite{typeof(storage),axes}(storage)
@inline _site_arrays(site::_AxisSite) = (site.storage,)

# The entries of one cell, as `(leading indices, trailing indices)`, in array
# order: a constant of the array type.
@generated function _site_entries(::_AxisSite{A,Axes}) where {A,Axes}
    leading, trailing = Axes
    nl = length(leading)
    return Tuple((Tuple(c)[1:nl], Tuple(c)[nl+1:end]) for c in CartesianIndices((leading..., trailing...)))
end
Base.@propagate_inbounds _entry(site::_AxisSite, (leading, trailing), I::CartesianIndex) = site.storage[leading..., I, trailing...]
Base.@propagate_inbounds _set_entry!(site::_AxisSite, v, (leading, trailing), I::CartesianIndex) =
    (site.storage[leading..., I, trailing...] = v; nothing)

# The shape of a site: the field axes, leading then trailing.
@inline _site_size(::_AxisSite{A,Axes}) where {A,Axes} = (Axes[1]..., Axes[2]...)
@inline _static_site_type(::_AxisSite{A,Axes}) where {A,Axes} = SArray{Tuple{Axes[1]...,Axes[2]...},eltype(A)}

# With a linear storage index `i` (`cell_linear_index` of a window built from
# the array or the block) the site is addressed from the first entry of the
# cell: a leading entry is a constant offset away, a trailing one a multiple of
# the stride of the first trailing axis, in the type of `i`.
@generated function _linear_entries(::_AxisSite{A,Axes}) where {A,Axes}
    leading, trailing = Axes
    return Tuple((Tuple(c)[1] - 1, Tuple(c)[2] - 1) for c in CartesianIndices((prod(leading), prod(trailing))))
end
@generated _dims_before_trailing(::_AxisSite{A,Axes}) where {A,Axes} = Val(ndims(A) - length(Axes[2]))
@inline _trailing_stride(site::_AxisSite, ::Type{T}) where {T} =
    foldl(*, ntuple(d -> size(site.storage, d) % T, _dims_before_trailing(site)))
@inline _linear_entry(site::_AxisSite, (leading, trailing), i::T) where {T<:Integer} =
    i + (leading % T) + (trailing % T) * _trailing_stride(site, T)

@inline siteview(site::_AxisSite, I::_SiteIndex) =
    SiteView{eltype(site.storage),length(_site_size(site)),typeof(site),typeof(I)}(site, I)
Base.@propagate_inbounds function sitevector(site::_AxisSite, I::CartesianIndex)
    entries = _site_entries(site)
    return _static_site_type(site)(_static_map(Base.@propagate_inbounds(entry -> _entry(site, entry, I)), entries))
end
Base.@propagate_inbounds function sitevector(site::_AxisSite, i::Integer)
    entries = _linear_entries(site)
    return _static_site_type(site)(_static_map(Base.@propagate_inbounds(entry -> site.storage[_linear_entry(site, entry, i)]), entries))
end

# One component per entry.
Base.@propagate_inbounds _site_get(site::_AxisSite, k::Int, I::CartesianIndex) = _entry(site, _site_entries(site)[k], I)
Base.@propagate_inbounds _site_set!(site::_AxisSite, v, k::Int, I::CartesianIndex) = _set_entry!(site, v, _site_entries(site)[k], I)
Base.@propagate_inbounds _site_get(site::_AxisSite, k::Int, i::Integer) = site.storage[_linear_entry(site, _linear_entries(site)[k], i)]
Base.@propagate_inbounds _site_set!(site::_AxisSite, v, k::Int, i::Integer) =
    (site.storage[_linear_entry(site, _linear_entries(site)[k], i)] = v; nothing)

# One store per entry; the source is read at the position of the entry in the site.
@inline function Base.copyto!(q::SiteView{T,N,<:_AxisSite}, bc::Base.Broadcast.Broadcasted{Nothing}) where {T,N}
    axes(q) == axes(bc) || Base.Broadcast.throwdm(axes(q), axes(bc))
    source, site, I = Base.Broadcast.preprocess(q, bc), q.state, q.index
    _static_map(_site_entries(site), _positions(_site_entries(site))) do (leading, trailing), k
        @inbounds _site_set!(site, source[CartesianIndex(leading..., trailing...)], k, I)
        nothing
    end
    return q
end
