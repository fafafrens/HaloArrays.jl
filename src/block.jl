# ─── Block loops ─────────────────────────────────────────────────────────────
# A kernel is written for ONE block: a padded array (or a tuple of them, one
# per field) and the index ranges of the cells it owns. `foreach_block` runs
# it on every block of the arrays it is given: once on a Local or MPI array,
# once per chunk of its cells, on the array's thread backend, with `chunks=`.

"""
    HaloBlock

One block of a halo array, as [`foreach_block`](@ref) hands it to a kernel: the
block's padded storage together with the ranges of the cells it owns. For a
single array the storage is one array; for a collection it holds one array per
field, nested like the collection.

Inside the kernel, with `I` a storage index from the block's own ranges:

| call | meaning |
|---|---|
| `interior_cells(b)`, `interior_cells(b, color)` | the cells this block owns |
| `face_pairs(b, dim)` | the faces along `dim`, as the two cells on either side |
| `interior_faces(b, dim)`, `unit_vector(b, dim)` | the same faces by their lower cell, and the step across one |
| `b[I]`, `b[I] = v` | one cell of a single-field block |
| `sitevector(b, I)`, `siteview(b, I)` | all fields at one cell |
| `b.name`, `eachfield(b)` | the block of one field of a collection |
| `global_index(b, I)` | the global position of a cell |
| `eltype(b)` | the element type of the cells (the common type of the fields of a collection) |
| `field_axes(b)` | the lengths of the field axes of the array, `(leading, trailing)`; a component is then `b[m, I]` or `b[I, m]`. A field of a collection has its own: `field_axes(b.name)` |
| `grid_size(b)`, `component_size(b)` | the cells of the whole domain per direction, and the shape of the components of a cell (the size of `sitevector(b, I)`) |
| `parent(b)` | the storage itself |
| `interior_cell_window(b[, color])` | the ranges of the block set up for a launched (GPU) kernel; the ranges above are indexed there, `face_pairs(b, dim)[J]` |
| `CellRanges(b)` | the ranges themselves |

Blocks of the arrays passed to one `foreach_block` call share their ranges, so
an index taken from one block addresses the same cell in the others.

A [`CellGeometry`](@ref) passed with the arrays arrives as the geometry of the
block: `cell_volume(g, I)`, `face_area(g, d, I)`, `cell_center(g, I)`,
`g.x[I]`, with the same storage index. It also gives the
loop regions of its block (`interior_cells(g)`, `interior_faces(g, d)`,
`unit_vector(g, d)`, `global_index(g, I)`).
"""
struct HaloBlock{S,C<:CellRanges,Axes}
    storage::S
    cells::C
end
# `Axes` are the field axes of the array, `(leading, trailing)` lengths: the
# ranges are those of the grid, the storage has these dimensions around them.
# The block of a collection whose fields have field axes holds one such pair
# per field, under the field names, and hands each field its own.
HaloBlock(storage, cells::CellRanges, field_axes=((), ())) = HaloBlock{typeof(storage),typeof(cells),field_axes}(storage, cells)
@inline field_axes(::HaloBlock{S,C,Axes}) where {S,C,Axes} = Axes
@inline grid_size(b::HaloBlock) = grid_size(_cells(b))
# One array: the lengths of its field axes. A collection: the components of
# all its fields, counted.
@inline component_size(b::HaloBlock{<:DenseArray}) = _component_size(field_axes(b))
@inline component_size(b::HaloBlock{<:_FieldStorages}) = (_stored_components(_storage(b), field_axes(b)),)
@inline _stored_components(::DenseArray, axes::Tuple{Tuple,Tuple}) = prod(_component_size(axes))
@inline _stored_components(fields::_FieldStorages, axes) =
    sum(map(_stored_components, Tuple(fields), _axes_per_field(fields, axes)))
@inline _axes_per_field(fields, axes::Tuple) = map(_ -> axes, Tuple(fields))      # no field has field axes
@inline _axes_per_field(fields, axes::NamedTuple) = Tuple(axes)
# the block of other storage laid out like `b`
@inline _like(b::HaloBlock, storage) = HaloBlock(storage, _cells(b), field_axes(b))

@inline _storage(b::HaloBlock) = getfield(b, :storage)
@inline _cells(b::HaloBlock) = getfield(b, :cells)

Base.parent(b::HaloBlock) = _storage(b)
CellRanges(b::HaloBlock) = _cells(b)

# The element type of the cells: of the one array, or the common type of the
# fields of a collection. Computed from the storage type while the method is
# generated, so it is a constant for any number of fields.
# (`_storage_eltype` is called by the generator, so it is defined first: a
# generator only sees the methods that exist when the generated function is defined.)
_storage_eltype(::Type{A}) where {A<:DenseArray} = eltype(A)
_storage_eltype(::Type{F}) where {F<:_FieldStorages} = promote_type(map(_storage_eltype, fieldtypes(F))...)
@generated _block_eltype(::Type{S}) where {S} = _storage_eltype(S)
Base.eltype(::Type{<:HaloBlock{S}}) where {S} = _block_eltype(S)

# (`color...` is no colour or one)
interior_cells(b::HaloBlock, color::Integer...) = interior_cells(_cells(b), color...)
interior_faces(b::HaloBlock, dim::Union{Int,Dim}, color::Integer...) = interior_faces(_cells(b), dim, color...)

# The interior of a single-array block as one array: for work that is not cell
# by cell (a broadcast, a BLAS call, a reduction of Base).
# (per storage dimension: the whole of a field axis, the owned cells of the grid)
@inline _interior_range(b::HaloBlock) = _with_field_axes(_owned_cells(_cells(b)).indices, map(l -> map(Base.OneTo, l), field_axes(b)))
@inline _with_field_axes(spatial::Tuple, (leading, trailing)::Tuple{Tuple,Tuple}) = (leading..., spatial..., trailing...)
# How many leading field axes the storage has, as a constant of the block type.
@inline _leading_dims(b::HaloBlock) = Val(length(field_axes(b)[1]))
@inline interior_view(b::HaloBlock{<:AbstractArray}) = view(_storage(b), _interior_range(b)...)

# The cell window of the block, for a launched kernel.
@inline interior_cell_window(b::HaloBlock, color::Integer...; kwargs...) =
    interior_cell_window(_cells(b), _first_array(_storage(b)), color...; field_axes=_one_layout(field_axes(b)), kwargs...)
# A window addresses storage laid out in one way: with field axes per field, that of one field.
@inline _one_layout(axes::Tuple) = axes
_one_layout(axes::NamedTuple) = throw(ArgumentError(
    "the fields of this block have field axes $axes: take the window of one field, `interior_cell_window(s.name)`"))
@inline _first_array(a::DenseArray) = a
@inline _first_array(fields::_FieldStorages) = _first_array(first(fields))

# The number of spatial dimensions is in the type of the block's ranges.
@inline _spatial_ndims(::HaloBlock{S,<:CellRanges{N}}) where {S,N} = N
@inline unit_vector(b::HaloBlock, dim::Int) = unit_vector(Val(_spatial_ndims(b)), dim)

"""
    global_index(b::HaloBlock, I) -> CartesianIndex

The global position of the cell at storage index `I` of block `b`.
"""
@inline global_index(b::HaloBlock, I::CartesianIndex) = CartesianIndex(map(+, Tuple(I), _cells(b).global_offset))

# One cell of a single-field block.
Base.@propagate_inbounds Base.getindex(b::HaloBlock{<:DenseArray}, I...) = _storage(b)[I...]
Base.@propagate_inbounds Base.setindex!(b::HaloBlock{<:DenseArray}, v, I...) = (_storage(b)[I...] = v)

# All fields at one cell: the storage accessors (field_access.jl).
Base.@propagate_inbounds sitevector(b::HaloBlock, I::_CellIndex) = sitevector(_cell_state(_storage(b), field_axes(b)), I)
@inline siteview(b::HaloBlock, I::_CellIndex) = siteview(_cell_state(_storage(b), field_axes(b)), I)

# The block of one field of a collection, with the field axes of that field.
@inline eachfield(b::HaloBlock{<:_FieldStorages}) = _field_blocks(_cells(b), _storage(b), field_axes(b))
@inline Base.getproperty(b::HaloBlock{<:NamedTuple}, name::Symbol) =
    HaloBlock(getproperty(_storage(b), name), _cells(b), _axes_of_field(field_axes(b), name))
Base.propertynames(b::HaloBlock{<:NamedTuple}) = propertynames(_storage(b))
@inline _axes_of_field(axes::Tuple, name) = axes                           # no field has field axes
@inline _axes_of_field(axes::NamedTuple, name) = getproperty(axes, name)
@inline _field_blocks(cells, storage, axes::_NoFieldAxes) = map(s -> HaloBlock(s, cells, axes), storage)
@inline _field_blocks(cells, storage::NamedTuple{names}, axes::NamedTuple) where {names} =
    NamedTuple{names}(_each_field_block(cells, Tuple(storage), Tuple(axes)))
@inline _each_field_block(cells, ::Tuple{}, ::Tuple{}) = ()
@inline _each_field_block(cells, storage::Tuple, axes::Tuple) =
    (HaloBlock(first(storage), cells, first(axes)), _each_field_block(cells, Base.tail(storage), Base.tail(axes))...)

# Into a GPU kernel: the storage is converted, the ranges are plain integers.
Adapt.adapt_structure(to, b::HaloBlock) = _like(b, Adapt.adapt(to, _storage(b)))

function Base.show(io::IO, b::HaloBlock)
    print(io, "HaloBlock(", size(interior_cells(b)), " cells, halo width ", _cells(b).halo, ", storage ",
          nameof(typeof(_storage(b))), ")")
end

# The arrays of one block loop are indexed with the same storage index, so they
# must place their cells alike: the same owned range (same block size and halo
# width). The first argument says how the loop is cut into chunks and on which
# thread backend it runs.
@inline _check_block_layout(u, ::Tuple{}, k) = nothing
@inline function _check_block_layout(u, others::Tuple, k)
    a = first(others)
    _spatial_interior_range(a) == _spatial_interior_range(u) || throw(DimensionMismatch(
        "block loop: argument $k owns storage cells $(_spatial_interior_range(a)), the first argument " *
        "$(_spatial_interior_range(u)); a storage index would address different cells in the two"))
    return _check_block_layout(u, Base.tail(others), k + 1)
end
@inline _check_block_argument(ref, ::Tuple{}, k) = nothing
@inline function _check_block_argument(ref, others::Tuple, k)
    _check_one_block_argument(ref, first(others), k)
    return _check_block_argument(ref, Base.tail(others), k + 1)
end
@inline _check_one_block_argument(ref, a, k) = _check_block_layout(ref, (_block_fields(a),), k)

"""
    PerBlock(f, u)
    PerBlock(values::AbstractVector)

One value for each block of a block loop: the state a kernel must not share
with the kernels of the other blocks, which run at the same time. A random
number generator and a scratch buffer are the two usual cases.

`PerBlock(f, u)` calls `f(b)` once for each block `b = 1, 2, …` of `u` (an
array, a collection or a [`CellGeometry`](@ref)) and keeps the results;
`PerBlock(values)` wraps values you built. Pass it to [`foreach_block`](@ref)
or [`mapreduce_block`](@ref) after the arrays, and the kernel receives the
value of its block in that position:

```julia
rngs = PerBlock(b -> MersenneTwister(seed + b), phi)
work = PerBlock(b -> zeros(16), phi)

foreach_block(phi, rngs, work) do s, rng, w       # the generator and the buffer of this block
    for I in interior_cells(s)
        s[I] += randn(rng)
    end
end
```

A `LocalHaloArray` and each rank of an MPI `HaloArray` have one block per
chunk (one by default); the count must match the arrays of the
loop, else the loop is refused before the kernel runs. The kernel gets the
value itself, so state it replaces (a counter, not a buffer it fills) goes in
a `Ref`. The values live as long as the `PerBlock`: build it once and a
generator continues its stream, a buffer keeps its memory, from one loop to
the next. `parent(p)` is the vector of values.
"""
struct PerBlock{V<:AbstractVector}
    values::V
end
Base.parent(p::PerBlock) = p.values
Base.length(p::PerBlock) = length(p.values)
Base.show(io::IO, p::PerBlock) = print(io, "PerBlock of ", length(p), " ", eltype(p.values))
@inline _block(p::PerBlock, cells::CellRanges, b) = @inbounds p.values[b]

# What a block loop accepts: arrays, collections and the geometry of their
# grid, which give blocks, and per-block values after the first of them.
const _BlockArgument = Union{AbstractHaloArray,CellGeometry}
const _LoopArgument = Union{_BlockArgument,PerBlock}
@inline _block_fields(a::AbstractHaloArray) = a
@inline _block_fields(g::CellGeometry) = parent(g)
# Block `b` of an argument: its storage and the cells `cells`.
@inline _block(a::AbstractHaloArray, cells::CellRanges, b) = HaloBlock(a, cells)       # `b` is for `PerBlock`
HaloBlock(a::AbstractHaloArray, cells::CellRanges) = HaloBlock(field_storages(a), cells, field_axes(a))

# The number of blocks: the chunks of the array that cuts the loop (the first argument, or its first field).
@inline _block_count(u) = _block_count(_geometry_field(_block_fields(u)))
@inline _block_count(u::AbstractSingleHaloArray) = u.loop.count
PerBlock(f, u::_BlockArgument) = PerBlock(map(f, 1:_block_count(u)))
_check_one_block_argument(ref, p::PerBlock, k) = length(p) == _block_count(ref) || throw(DimensionMismatch(
    "block loop: argument $k holds $(length(p)) values, the first argument has $(_block_count(ref)) blocks"))
# The geometry of one block: the same type and the same metric helpers, on the
# storage of the block, so a kernel writes `cell_volume(g, I)` on every backend.
@inline _block(g::CellGeometry, cells::CellRanges, b) =
    CellGeometry(coordinate_system(g), _block(parent(g), cells, b))
@inline _blocks(arrays::Tuple, cells::CellRanges, b) = map(a -> _block(a, cells, b), arrays)

# Block `b` of every argument: chunk `b` of the cells of `ref`, the array that cuts the loop.
@inline _blocks(arrays::Tuple, ref::AbstractSingleHaloArray, b) = _blocks(arrays, _cell_chunk(CellRanges(ref), b, ref.loop.count), b)

Base.eltype(::Type{<:CellGeometry{Sys,F}}) where {Sys,F} = eltype(F)
# The geometry of a block answers the loop questions of the block it lies on,
# so a kernel that only needs the geometry does not unwrap it.
const _GeometryBlock = CellGeometry{<:CoordinateSystem,<:HaloBlock}
@inline interior_cells(g::_GeometryBlock, color::Integer...) = interior_cells(parent(g), color...)
@inline interior_faces(g::_GeometryBlock, dim::Union{Int,Dim}, color::Integer...) = interior_faces(parent(g), dim, color...)
@inline unit_vector(g::_GeometryBlock) = unit_vector(parent(g))
@inline unit_vector(g::_GeometryBlock, dim::Int) = unit_vector(parent(g), dim)
@inline unit_vector(g::_GeometryBlock, dim::Dim) = unit_vector(parent(g), dim)
@inline global_index(g::_GeometryBlock, I::CartesianIndex) = global_index(parent(g), I)
function Base.show(io::IO, g::_GeometryBlock)
    print(io, "CellGeometry{", nameof(typeof(coordinate_system(g))), "} of one block, ", parent(g))
end

# ---- block loops inside the package -------------------------------------------
# The bulk operations (BLAS-1, `fill!`, `copyto!`, `map!`, the local part of the
# reductions) are block loops too: one kernel per block, on the storage and the
# ranges the block carries, and nothing else.

"""
    foreach_block(f, arrays...)

Run the kernel `f` once per block, on the arrays' thread backend, passing one
[`HaloBlock`](@ref) per array in the order the arrays were given. A Local or
MPI array is one block, or one block per chunk of its cells (`chunks=`). Chunks
run concurrently and share their storage: a kernel that writes to cells
other than the ones it loops over runs colour by colour.

The kernel is the same on every backend:

```julia
foreach_block(du, u) do d, s                       # blocks of du and of u
    e1, e2 = unit_vector(s, 1), unit_vector(s, 2)
    @inbounds for I in interior_cells(s)
        d[I] = (s[I + e1] + s[I - e1] + s[I + e2] + s[I - e2] - 4s[I]) * inv_h2
    end
end
```

and for a multi-field state, a conservative face update:

```julia
foreach_block(dstate, state) do d, s
    @inbounds for (IL, IR) in face_pairs(s, dim)
        F = scale * flux(sitevector(s, IL), sitevector(s, IR))
        siteview(d, IL) .-= F
        siteview(d, IR) .+= F
    end
end
```

The arrays must lay out their cells alike (same block size and halo width), since one storage index
addresses all of them; anything else is refused. Fill the ghost cells with
[`synchronize_halo!`](@ref) before the loop, as always.

State that each block needs for itself, a random number generator or a scratch
buffer, goes in a [`PerBlock`](@ref) after the arrays; a
[`CellGeometry`](@ref) among the arguments arrives as the geometry of the block.
"""
function foreach_block(f::F, u::_BlockArgument, others::Vararg{_LoopArgument,N}) where {F,N}
    arrays = (u, others...)
    ref = _geometry_field(_checked_block_reference(arrays))
    _foreach_chunk(b -> (f(_blocks(arrays, ref, b)...); nothing), ref.loop)
    return nothing
end

# The array whose layout the loop follows (the first argument), after checking
# that the others lay out their cells like it.
@inline function _checked_block_reference(arrays::Tuple)
    ref = _block_fields(first(arrays))
    _check_block_argument(ref, Base.tail(arrays), 2)
    return ref
end

"""
    mapreduce_block(f, op, arrays...)

Apply `f` to the blocks of `arrays` and reduce the results with `op` over the
whole domain; the block-level counterpart of [`foreach_block`](@ref). Like
`sum` and `mapreduce` it is global: the per-block results are combined over the
chunks on the arrays' thread backend and, on an MPI array, over the ranks, so
every rank must call it and every rank gets the same value.

Use it for what a cell-wise `mapreduce(f, op, u)` cannot express: a reduction
that reads neighbours or several fields of a cell, depends on the position, or
writes while it accumulates.

`f` returns a number, a tuple or other plain-data value, or an array (reduced
elementwise with `+`). On MPI, `op` should be associative and commutative.

```julia
total = mapreduce_block(+, u) do b
    s = zero(eltype(u))
    @inbounds for I in interior_cells(b)
        s += b[I]^2
    end
    s
end
```
"""
function mapreduce_block(f::F, op::OP, u::_BlockArgument, others::Vararg{_LoopArgument,N}) where {F,OP,N}
    return _global(_local_mapreduce_block(f, op, u, others...), op, communicator(_block_fields(u)))
end

# The part of the reduction this process does: over its blocks, not over the
# ranks. The reductions of the package (`sum`, `dot`, ...) end in `_global` themselves.
@inline function _local_mapreduce_block(f::F, op::OP, u::_BlockArgument, others::Vararg{_LoopArgument,N}) where {F,OP,N}
    arrays = (u, others...)
    ref = _geometry_field(_checked_block_reference(arrays))
    return _mapreduce_chunk(b -> f(_blocks(arrays, ref, b)...), op, ref.loop)
end
