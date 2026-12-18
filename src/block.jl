# ─── Block loops ─────────────────────────────────────────────────────────────
# A kernel is written for ONE block: a padded array (or a tuple of them, one
# per field) and the index ranges of the cells it owns. `foreach_block` runs
# it on every block of the arrays it is given: once on a Local or MPI array,
# once per tile, on the array's thread backend, on a threaded one.
#
# The block is resolved once, before the kernel's loop starts. That is what
# makes the loop fast on threaded storage (a tile looked up inside a loop that
# also stores into the fields is reloaded at every access), and it is why the
# kernel never sees a tile number.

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
| `parent(b)` | the storage itself |
| `interior_cell_window(b[, color])`, `interior_face_window(b, dim[, color])`, `linear_cell_window(b[, color])` | launch regions for GPU kernels: [`CellWindow`](@ref), [`CellCheckerboard`](@ref), [`FaceWindow`](@ref), [`FaceCheckerboard`](@ref), [`LinearCellWindow`](@ref) |
| `CellRanges(b)`, `FaceRanges(b)` | the ranges themselves |

Blocks of the arrays passed to one `foreach_block` call share their ranges, so
an index taken from one block addresses the same cell in the others.

A [`CellGeometry`](@ref) passed with the arrays arrives as the geometry of the
block: `cell_volume(g, I)`, `face_area(g, d, I)`, `cell_center(g, I)`,
`g.x[I]`, with the same storage index and no tile number. It also gives the
loop regions of its block (`interior_cells(g)`, `interior_faces(g, d)`,
`unit_vector(g, d)`, `global_index(g, I)`).
"""
struct HaloBlock{S,C<:CellRanges}
    storage::S
    cells::C
end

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
_storage_eltype(::Type{F}) where {F<:_TileFields} = promote_type(map(_storage_eltype, fieldtypes(F))...)
@generated _block_eltype(::Type{S}) where {S} = _storage_eltype(S)
Base.eltype(::Type{<:HaloBlock{S}}) where {S} = _block_eltype(S)

# The faces of a block follow from its cells: along `dim` the lower cells run
# from one before the first owned cell to the last one.
function FaceRanges(cells::CellRanges)
    owned = cells.owned_cells.indices
    return FaceRanges(_face_ranges(owned, cells.halo), unit_vector(Val(length(owned))), cells.halo)
end
FaceRanges(b::HaloBlock) = FaceRanges(_cells(b))

interior_cells(b::HaloBlock) = interior_cells(_cells(b))
interior_cells(b::HaloBlock, color::Integer) = interior_cells(_cells(b), color)
interior_faces(b::HaloBlock, dim::Int) = interior_faces(FaceRanges(b), dim)
interior_faces(b::HaloBlock, ::Dim{D}) where {D} = interior_faces(b, D)
interior_faces(b::HaloBlock, dim::Int, color::Integer) = interior_faces(FaceRanges(b), dim, color)
interior_faces(b::HaloBlock, ::Dim{D}, color::Integer) where {D} = interior_faces(b, D, color)

# The interior of a single-array block as one array: for work that is not cell
# by cell (a broadcast, a BLAS call, a reduction of Base).
@inline _interior_range(b::HaloBlock) = _cells(b).owned_cells.indices
@inline interior_view(b::HaloBlock{<:AbstractArray}) = view(_storage(b), _interior_range(b)...)

# Kernel windows and checkerboards of the block: the same launch metadata the
# ranges give, so one object hands out every kind of loop region.
@inline interior_cell_window(b::HaloBlock, args...; kwargs...) = interior_cell_window(_cells(b), args...; kwargs...)
@inline interior_face_window(b::HaloBlock, args...) = interior_face_window(FaceRanges(b), args...)
@inline linear_cell_window(b::HaloBlock, args...; kwargs...) =
    linear_cell_window(_cells(b), _first_array(_storage(b)), args...; kwargs...)
@inline _first_array(a::DenseArray) = a
@inline _first_array(fields::_TileFields) = _first_array(first(fields))

# The number of spatial dimensions is in the type of the block's ranges.
@inline _geo_ndims(::HaloBlock{S,<:CellRanges{<:CartesianIndices{N}}}) where {S,N} = N
@inline _block_ndims(b::HaloBlock) = Val(_geo_ndims(b))
@inline unit_vector(b::HaloBlock) = unit_vector(_block_ndims(b))
@inline unit_vector(b::HaloBlock, dim::Int) = unit_vector(_block_ndims(b), dim)
@inline unit_vector(b::HaloBlock, ::Dim{D}) where {D} = unit_vector(b, D)

"""
    global_index(b::HaloBlock, I) -> CartesianIndex

The global position of the cell at storage index `I` of block `b`.
"""
@inline global_index(b::HaloBlock, I::CartesianIndex) = CartesianIndex(map(+, Tuple(I), _cells(b).global_offset))

# One cell of a single-field block.
Base.@propagate_inbounds Base.getindex(b::HaloBlock{<:DenseArray}, I...) = _storage(b)[I...]
Base.@propagate_inbounds Base.setindex!(b::HaloBlock{<:DenseArray}, v, I...) = (_storage(b)[I...] = v)

# All fields at one cell: the tile-storage accessors (field_access.jl).
Base.@propagate_inbounds sitevector(b::HaloBlock, I::_SiteIndex) = sitevector(_storage(b), I)
@inline siteview(b::HaloBlock, I::_SiteIndex) = siteview(_storage(b), I)

# The block of one field of a collection.
@inline eachfield(b::HaloBlock{<:_TileFields}) = map(s -> HaloBlock(s, _cells(b)), _storage(b))
# The same as a plain tuple, unrolled for any number of fields: for the package's own field walks.
struct _FieldBlock{C}
    cells::C
end
@inline (fb::_FieldBlock)(storage) = HaloBlock(storage, fb.cells)
@inline _field_blocks(b::HaloBlock{<:_TileFields}) = _static_map(_FieldBlock(_cells(b)), _field_tuple(_storage(b)))
@inline Base.getproperty(b::HaloBlock{<:NamedTuple}, name::Symbol) = HaloBlock(getproperty(_storage(b), name), _cells(b))
Base.propertynames(b::HaloBlock{<:NamedTuple}) = propertynames(_storage(b))

# Into a GPU kernel: the storage is converted, the ranges are plain integers.
Adapt.adapt_structure(to, b::HaloBlock) = HaloBlock(Adapt.adapt(to, _storage(b)), _cells(b))

function Base.show(io::IO, b::HaloBlock)
    print(io, "HaloBlock(", size(interior_cells(b)), " cells, halo width ", _cells(b).halo, ", storage ",
          nameof(typeof(_storage(b))), ")")
end

# The arrays of one block loop are indexed with the same storage index, so they
# must place their cells alike: the same owned range (same block size and halo
# width) and, when threaded, the same tiling and thread backend.
@inline _check_block_layout(u, ::Tuple{}, k) = nothing
@inline function _check_block_layout(u, others::Tuple, k)
    a = first(others)
    _spatial_interior_range(a) == _spatial_interior_range(u) || throw(DimensionMismatch(
        "block loop: argument $k owns storage cells $(_spatial_interior_range(a)), the first argument " *
        "$(_spatial_interior_range(u)); a storage index would address different cells in the two"))
    _check_block_tiling(_geometry_field(a), _geometry_field(u), k)
    return _check_block_layout(u, Base.tail(others), k + 1)
end
@inline _check_block_argument(ref, ::Tuple{}, k) = nothing
@inline function _check_block_argument(ref, others::Tuple, k)
    _check_one_block_argument(ref, first(others), k)
    return _check_block_argument(ref, Base.tail(others), k + 1)
end
@inline _check_one_block_argument(ref, a, k) = _check_block_layout(ref, (_block_fields(a),), k)
@inline _check_block_tiling(a, ref, k) = nothing
function _check_block_tiling(a::ThreadedHaloArray, ref::ThreadedHaloArray, k)
    a.topology.dims == ref.topology.dims || throw(DimensionMismatch(
        "block loop: argument $k has tile grid $(a.topology.dims), the first argument $(ref.topology.dims)"))
    thread_backend(a) === thread_backend(ref) || throw(ArgumentError(
        "block loop: argument $k has thread backend $(thread_backend(a)), the first argument $(thread_backend(ref))"))
    return nothing
end

# What a block loop accepts: arrays, collections, and the geometry of their grid.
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

A `LocalHaloArray` and each rank of an MPI `HaloArray` are one block, a
`ThreadedHaloArray` has one per tile; the count must match the arrays of the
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
@inline _block(p::PerBlock, cells::CellRanges, t) = @inbounds p.values[t]

# What a block loop accepts: arrays, collections and the geometry of their
# grid, which give blocks, and per-block values after the first of them.
const _BlockArgument = Union{HaloArrayField,CellGeometry}
const _LoopArgument = Union{_BlockArgument,PerBlock}
@inline _block_fields(a::HaloArrayField) = a
@inline _block_fields(g::CellGeometry) = parent(g)
@inline _block(a::HaloArrayField, cells::CellRanges, t) = HaloBlock(tile_parent(a, t), cells)
# The number of blocks a loop over `u` runs: the one place that says a block is a tile.
@inline _block_count(u) = tile_count(_block_fields(u))
PerBlock(f, u::_BlockArgument) = PerBlock(map(f, 1:_block_count(u)))
_check_one_block_argument(ref, p::PerBlock, k) = length(p) == _block_count(ref) || throw(DimensionMismatch(
    "block loop: argument $k holds $(length(p)) values, the first argument has $(_block_count(ref)) blocks"))
# The geometry of one block: the same type and the same metric helpers, on the
# storage of the block, so a kernel writes `cell_volume(g, I)` on every backend.
@inline _block(g::CellGeometry, cells::CellRanges, t) =
    CellGeometry(coordinate_system(g), _block(parent(g), cells, t))
@inline _blocks(arrays::Tuple, cells::CellRanges, t) = map(a -> _block(a, cells, t), arrays)

Base.eltype(::Type{<:CellGeometry{Sys,F}}) where {Sys,F} = eltype(F)
# The geometry of a block answers the loop questions of the block it lies on,
# so a kernel that only needs the geometry does not unwrap it.
const _GeometryBlock = CellGeometry{<:CoordinateSystem,<:HaloBlock}
@inline interior_cells(g::_GeometryBlock) = interior_cells(parent(g))
@inline interior_cells(g::_GeometryBlock, color::Integer) = interior_cells(parent(g), color)
@inline interior_faces(g::_GeometryBlock, dim::Union{Int,Dim}) = interior_faces(parent(g), dim)
@inline interior_faces(g::_GeometryBlock, dim::Union{Int,Dim}, color::Integer) = interior_faces(parent(g), dim, color)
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
# ranges the block carries, so nothing below the drivers names a tile.

# `foreach_block` gives every array the ranges of the first one, because a
# stencil uses one index in all of them, and so refuses different halo widths.
# `map!`, the reductions over several arrays and `==` match arrays by their
# INTERIORS only and accept different widths: there each array gets a block
# with its own ranges (the callers check the interiors, `_check_interiors`).
@inline _interior_blocks(arrays::Tuple, t) = map(a -> _block(a, CellRanges(a, t), t), arrays)
@inline _foreach_interior_block(f::F, arrays::Tuple) where {F} =
    (_foreach_tile(t -> (f(_interior_blocks(arrays, t)...); nothing), first(arrays)); nothing)
@inline _mapreduce_interior_block(f::F, op::OP, arrays::Tuple) where {F,OP} =
    _mapreduce_tile(t -> f(_interior_blocks(arrays, t)...), op, first(arrays))

# The fields of a block, one after the other: `f` gets the single-array block of
# each field from every argument. A plain array is its own only field; a field
# that is a collection contributes its own fields, in declaration order, so `f`
# always receives single arrays.
@inline _foreach_field(f::F, b::HaloBlock, others::Vararg{HaloBlock,N}) where {F,N} =
    (_static_map(f, _leaf_blocks(b), map(_leaf_blocks, others)...); nothing)
@inline _leaf_blocks(b::HaloBlock{<:AbstractArray}) = (b,)
@inline _leaf_blocks(b::HaloBlock) = _static_map(_FieldBlock(_cells(b)), _leaf_storages(_storage(b)))

# The arrays of a block's storage as one flat tuple, whatever the nesting. The
# walk over the nesting is done on the TYPE, while the method is generated, and
# leaves one `getfield` chain per array: a walk that recurses at run time (a
# collection calling itself on its sub-collections) is not inferred with two or
# more arguments in step, and allocated.
_leaf_paths(::Type, path) = Any[path]
function _leaf_paths(::Type{S}, path) where {S<:_TileFields}
    paths = Any[]
    for i in 1:fieldcount(S)
        append!(paths, _leaf_paths(fieldtype(S, i), :(getfield($path, $i))))
    end
    return paths
end
@generated function _leaf_storages(storage::_TileFields)
    return :(Base.@_inline_meta; tuple($(_leaf_paths(storage, :storage)...)))
end

# The field walk as the kernel of a block loop: `foreach_block(_EachField(f), arrays...)`.
# A callable type, not a closure around `_foreach_field`: that closure was
# inlined or not depending on what had been compiled before (352 B per block
# when not). The kernel `f` itself may be a closure.
struct _EachField{F}
    f::F
end
@inline (each::_EachField)(b, others::Vararg{Any,N}) where {N} = _foreach_field(each.f, b, others...)

# The kernels of `fill!` and `map!` on the interior of one field (callable types
# for the same reason).
struct _FillInterior{V}
    value::V
end
@inline (k::_FillInterior)(b) = (fill!(interior_view(b), k.value); nothing)
struct _MapInterior{F}
    f::F
end
@inline (k::_MapInterior)(dest, src::Vararg{Any,N}) where {N} = (map!(k.f, interior_view(dest), map(interior_view, src)...); nothing)

"""
    foreach_block(f, arrays...)

Run the kernel `f` once per block, on the arrays' thread backend, passing one
[`HaloBlock`](@ref) per array in the order the arrays were given. A Local or
MPI array is one block; a threaded array has one block per tile, and they run
concurrently, so `f` must only write to the blocks it receives.

The kernel is the same on every backend and never handles a tile number:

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

The arrays must lay out their cells alike (same block size and halo width, and
on threaded arrays the same tiling and thread backend), since one storage index
addresses all of them; anything else is refused. Fill the ghost cells with
[`synchronize_halo!`](@ref) before the loop, as always.

State that each block needs for itself, a random number generator or a scratch
buffer, goes in a [`PerBlock`](@ref) after the arrays; a
[`CellGeometry`](@ref) among the arguments arrives as the geometry of the block.
"""
function foreach_block(f::F, u::_BlockArgument, others::Vararg{_LoopArgument,N}) where {F,N}
    arrays = (u, others...)
    ref = _checked_block_reference(arrays)
    _foreach_tile(t -> (f(_blocks(arrays, CellRanges(ref, t), t)...); nothing), ref)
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
tiles on the arrays' thread backend and, on an MPI array, over the ranks, so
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
    ref = _checked_block_reference(arrays)
    return _mapreduce_tile(t -> f(_blocks(arrays, CellRanges(ref, t), t)...), op, ref)
end
