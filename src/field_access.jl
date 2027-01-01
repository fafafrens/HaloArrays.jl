# A halo array is, for cell access, its storage: the entry converts once and
# everything below is written on storage (see "The arrays of a cell").
"""
    siteview(state, I::CartesianIndex)
    siteview(storage, I)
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
  MPI `HaloArray`) or a collection of them;
- on a block, `siteview(s, I)` inside [`foreach_block`](@ref): the form for
  a kernel;
- on storage, `siteview(parent(s), I)`: the padded array of a block, or the
  tuple or `NamedTuple` of the arrays of its fields
  ([`field_storages`](@ref)`(state)`, the same object). This is what a
  launched (GPU) kernel receives.

`I` uses the storage coordinates of `interior_cells(CellRanges(state))`, including
allocated halo cells. No communication occurs. Synchronize halos before reading
ghost cells and refresh them after modifying interior values when subsequent
stencils need them. On storage and on a block `I` may also be a linear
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
q = siteview(state, I)         # or siteview(s, I) on a block
copyto!(buffer, q)             # gather (any buffer of length(q))
copyto!(q, buffer)             # scatter
q .+= 0.5 .* buffer            # accumulate; buffer shaped like q
```
"""
@inline siteview(state::AbstractHaloArray, I::CartesianIndex) = siteview(_cell_storage(state), I)

struct SiteView{T,N,S,I} <: AbstractArray{T,N}
    state::S       # a tuple of arrays (one component each), or an `_AxisCell`
    index::I
end

Base.parent(q::SiteView) = _cell_arrays(q.state)
Base.size(q::SiteView) = _component_size(q.state)
Base.IndexStyle(::Type{<:SiteView}) = IndexLinear()

Base.@propagate_inbounds function Base.getindex(q::SiteView{T}, k::Int) where {T}
    @boundscheck checkbounds(q, k)
    return convert(T, _cell_get(q.state, k, q.index))
end

Base.@propagate_inbounds function Base.setindex!(q::SiteView, value, k::Int)
    @boundscheck checkbounds(q, k)
    _cell_set!(q.state, value, k, q.index)
    return q
end

Base.unaliascopy(::SiteView) = throw(ArgumentError(
    "overlapping site-view operations require an explicit copy of the source; use copy(source)"))

# Expose backing storage identity to Julia's alias handling, including SubArrays
# of cell views and collections that share fields in different orders. (Base's
# `mightalias` on the `dataids` alone gives the same answers but allocates.)
Base.mightalias(q::SiteView, a::AbstractArray) = _cell_mightalias(q, a)
Base.mightalias(a::AbstractArray, q::SiteView) = _cell_mightalias(q, a)
Base.mightalias(q::SiteView, r::SiteView) = _cell_mightalias(q, r)
@inline _cell_mightalias(q::SiteView, a) =
    _static_mapreduce(array -> Base.mightalias(array, a), |, _cell_arrays(q.state))
Base.dataids(q::SiteView) =
    _static_mapreduce(Base.dataids, (ids, more) -> (ids..., more...), _cell_arrays(q.state))

# ─── Static cell vectors ─────────────────────────────────────────────────────
# `sitevector` reads the number of fields off the type of the state: a single
# array, or a collection of single arrays.

"""
    sitevector(state, I::CartesianIndex) -> SVector{N}
    sitevector(storage, I) -> SVector{N}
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
forms are those of [`siteview`](@ref). `@inbounds` at the call site elides the
storage bounds checks.

```julia
q = sitevector(u, I)           # SVector{4,Float64} for a four-field u
F = flux(q)                    # static-array arithmetic, no allocation
siteview(du, I) .-= F          # write back through the view
```

A kernel reads and writes on its blocks:

```julia
foreach_block(du, u) do d, s
    @inbounds for I in interior_cells(s)
        siteview(d, I) .= rhs(sitevector(s, I))
    end
end
```

On storage and on a block `I` may also be a linear storage index, as
[`cell_linear_index`](@ref) returns it, for both `sitevector` and `siteview`:
one offset per cell serves every field, and a neighbour is at `i ± stride`
([`cell_strides`](@ref)). This is the form for a GPU kernel over the ranges of
[`interior_cell_window`](@ref); with a `CartesianIndex` each field computes its
own offset.

```julia
i, s = cell_linear_index(w, J), cell_strides(w)
σ = sum(map(@inline(sμ -> sitevector(ϕ, i + sμ) + sitevector(ϕ, i - sμ)), s))    # the 2N neighbours, all fields
siteview(ϕ, i) .= update(sitevector(ϕ, i), σ)
```
"""
Base.@propagate_inbounds sitevector(state::AbstractHaloArray, I::CartesianIndex) = sitevector(_cell_storage(state), I)

# ─── The arrays of a cell ────────────────────────────────────────────────────
# Cell access is written on storage, in two forms:
#
#   - a tuple of arrays, one component per array: a single array, the fields of
#     a collection, what a block holds;
#   - one array with field axes, one component per entry along them (`_AxisCell`,
#     at the end of this file).
#
# A halo array is converted at the entry (`_cell_storage`): a single block is
# its padded array, a collection the padded arrays of its fields.
#
# Cell access takes ONE level of fields. A state whose fields are themselves
# collections is refused: take the sub-collection first,
# `sitevector(state.c, I)`. One level has one possible component order, the
# order of the fields.
@inline _cell_storage(u::AbstractSingleHaloArray) = _cell_state(parent(u), field_axes(u))
@inline _cell_storage(c::AbstractHaloCollection) = _cell_state(field_storages(c), field_axes(c))

# With field axes the storage carries them (`_AxisCell`); without, it is the array.
@inline _cell_state(storage, ::_NoFieldAxes) = storage
@inline _cell_state(storage, axes) = _AxisCell(storage, axes)
# A collection whose fields have field axes: the components are read per field.
_cell_state(storage, axes::NamedTuple) = throw(ArgumentError(
    "the fields of this collection have field axes $axes: take the field first, `sitevector(s.name, I)`"))

const _FieldStorages = Union{Tuple,NamedTuple}
const _BlockStorage = Union{DenseArray,_FieldStorages}

# The arrays of storage, as a tuple in field order.
@inline _cell_arrays(array::DenseArray) = (array,)
@inline _cell_arrays(arrays::Tuple) = _static_map(_leaf_storage, arrays)
@inline _cell_arrays(arrays::NamedTuple) = _cell_arrays(Tuple(arrays))
@inline _leaf_storage(array::DenseArray) = array
_leaf_storage(storage) = _throw_nested_cell()               # the storage of a sub-collection

@noinline _throw_nested_cell() = throw(ArgumentError(
    "site access takes one level of fields, and this state has fields that are themselves " *
    "collections. Take the sub-collection first: `sitevector(state.c, I)`, `siteview(state.c, I)`."))

# `I` is a storage cell or a linear storage index (`cell_linear_index`): the
# linear form computes one offset per cell instead of one per field, which is
# what a GPU kernel over `interior_cell_window` wants.
const _CellIndex = Union{CartesianIndex,Integer}

@inline siteview(storage::_BlockStorage, I::_CellIndex) = _arrays_siteview(_cell_arrays(storage), I)
@inline _arrays_siteview(arrays::Tuple, I) =
    SiteView{_static_mapreduce(eltype, promote_type, arrays),1,typeof(arrays),typeof(I)}(arrays, I)

Base.@propagate_inbounds sitevector(storage::_BlockStorage, I::_CellIndex) =
    SVector(_static_map(Base.@propagate_inbounds(array -> array[I]), _cell_arrays(storage)))

# One component per array.
@inline _component_size(arrays::Tuple) = (length(arrays),)
Base.@propagate_inbounds _cell_get(arrays::Tuple, k::Int, I) = arrays[k][I]
Base.@propagate_inbounds _cell_set!(arrays::Tuple, v, k::Int, I) = (arrays[k][I] = v; nothing)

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

# ─── The cell of an array with field axes ────────────────────────────────────
# With field axes the components of a cell are the numbers of ONE array along
# those axes: `sitevector(s, I)` reads them as one static array and
# `siteview(d, I)` writes them, with `I` the cell on the grid. The cell has the
# shape of the field axes, leading then trailing: a vector for one axis, a
# matrix for two (`leading_axes = (3, 4)`, or one leading and one trailing).

# The storage of such an array, its axes in the type.
struct _AxisCell{A<:DenseArray,Axes}
    storage::A
end
@inline _AxisCell(storage, axes::Tuple{Tuple,Tuple}) = _AxisCell{typeof(storage),axes}(storage)
@inline _cell_arrays(cell::_AxisCell) = (cell.storage,)

# The components of one cell, as `(leading indices, trailing indices)`, in array
# order: a constant of the array type.
@generated function _component_indices(::_AxisCell{A,Axes}) where {A,Axes}
    leading, trailing = Axes
    nl = length(leading)
    return Tuple((Tuple(c)[1:nl], Tuple(c)[nl+1:end]) for c in CartesianIndices((leading..., trailing...)))
end
# The shape of a cell: the field axes, leading then trailing.
@inline _component_size(::_AxisCell{A,Axes}) where {A,Axes} = _component_size(Axes)
@inline _static_cell_type(::_AxisCell{A,Axes}) where {A,Axes} = SArray{Tuple{_component_size(Axes)...},eltype(A)}

# With a linear storage index `i` (`cell_linear_index` of a window built from
# the array or the block) the cell is addressed from the first component of the
# cell: a leading component is a constant offset away, a trailing one a multiple of
# the stride of the first trailing axis, in the type of `i`.
@generated function _component_offsets(::_AxisCell{A,Axes}) where {A,Axes}
    leading, trailing = Axes
    return Tuple((Tuple(c)[1] - 1, Tuple(c)[2] - 1) for c in CartesianIndices((prod(leading), prod(trailing))))
end
@generated _dims_before_trailing(::_AxisCell{A,Axes}) where {A,Axes} = Val(ndims(A) - length(Axes[2]))
@inline _trailing_stride(cell::_AxisCell, ::Type{T}) where {T} =
    foldl(*, ntuple(d -> size(cell.storage, d) % T, _dims_before_trailing(cell)))
@inline _component_linear_index(cell::_AxisCell, (leading, trailing), i::T) where {T<:Integer} =
    i + (leading % T) + (trailing % T) * _trailing_stride(cell, T)

# The components of the cell `I`, and one of them read or written: `I` is a cell of
# the grid or a linear storage index.
@inline _cell_components(cell::_AxisCell, ::CartesianIndex) = _component_indices(cell)
@inline _cell_components(cell::_AxisCell, ::Integer) = _component_offsets(cell)
Base.@propagate_inbounds _get_component(cell::_AxisCell, (leading, trailing), I::CartesianIndex) = cell.storage[leading..., I, trailing...]
Base.@propagate_inbounds _get_component(cell::_AxisCell, component, i::Integer) = cell.storage[_component_linear_index(cell, component, i)]
Base.@propagate_inbounds _set_component!(cell::_AxisCell, v, (leading, trailing), I::CartesianIndex) =
    (cell.storage[leading..., I, trailing...] = v; nothing)
Base.@propagate_inbounds _set_component!(cell::_AxisCell, v, component, i::Integer) =
    (cell.storage[_component_linear_index(cell, component, i)] = v; nothing)

@inline siteview(cell::_AxisCell, I::_CellIndex) =
    SiteView{eltype(cell.storage),length(_component_size(cell)),typeof(cell),typeof(I)}(cell, I)
Base.@propagate_inbounds sitevector(cell::_AxisCell, I::_CellIndex) =
    _static_cell_type(cell)(_static_map(Base.@propagate_inbounds(component -> _get_component(cell, component, I)), _cell_components(cell, I)))

# One component at a time.
Base.@propagate_inbounds _cell_get(cell::_AxisCell, k::Int, I) = _get_component(cell, _cell_components(cell, I)[k], I)
Base.@propagate_inbounds _cell_set!(cell::_AxisCell, v, k::Int, I) = _set_component!(cell, v, _cell_components(cell, I)[k], I)

# One store per component; the source is read at the position of the component in the cell.
@inline function Base.copyto!(q::SiteView{T,N,<:_AxisCell}, bc::Base.Broadcast.Broadcasted{Nothing}) where {T,N}
    axes(q) == axes(bc) || Base.Broadcast.throwdm(axes(q), axes(bc))
    source, cell, I = Base.Broadcast.preprocess(q, bc), q.state, q.index
    _static_map(_component_indices(cell), _positions(_component_indices(cell))) do (leading, trailing), k
        @inbounds _cell_set!(cell, source[CartesianIndex(leading..., trailing...)], k, I)
        nothing
    end
    return q
end
