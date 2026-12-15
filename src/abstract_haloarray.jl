"""
    AbstractCartesianTopology{N}

Common supertype for N-dimensional Cartesian decomposition topologies.

Concrete subtypes:
- `CartesianTopology{N,C}` — MPI-backed distributed topology
- `ThreadedCartesianTopology{N}` — shared-memory tiled topology

Shared interface (all subtypes must implement):
- `Base.ndims(::AbstractCartesianTopology{N})` → N
- `is_active(topology)` → Bool
- `is_root(topology; root=0)` → Bool
- `topology.dims` → NTuple{N,Int}
- `topology.periodic_boundary_condition` → NTuple{N,Bool}
"""
abstract type AbstractCartesianTopology{N} end

"""
    AbstractHaloArray{T,N} <: AbstractArray{T,N}

Root of the halo-array type hierarchy: an `N`-dimensional array of `T` whose
storage carries ghost (halo) cells around an interior region. All halo arrays —
single backends and field collections alike — subtype this and present the
ghost-free interior through the standard `AbstractArray` interface, so generic
code (`broadcast`, `sum`, `similar`, …) sees only the owned data.

Hierarchy:
- [`AbstractSingleHaloArray`](@ref) — one field per array
  - [`AbstractDistributedHaloArray`](@ref) — MPI-backed (`HaloArray`)
  - [`AbstractSerialHaloArray`](@ref) — single-process (`LocalHaloArray`, `ThreadedHaloArray`)
- [`AbstractHaloCollection`](@ref) — a bundle of same-geometry fields
"""
abstract type AbstractHaloArray{T,N} <: AbstractArray{T,N} end

"""
    AbstractSingleHaloArray{T,N} <: AbstractHaloArray{T,N}

A halo array holding a single field in one backing `data` array (accessible via
`parent`). Supertype of the serial ([`AbstractSerialHaloArray`](@ref)) and
distributed ([`AbstractDistributedHaloArray`](@ref)) backends, as opposed to the
multi-field [`AbstractHaloCollection`](@ref).
"""
abstract type AbstractSingleHaloArray{T,N} <: AbstractHaloArray{T,N} end

"""
    AbstractDistributedHaloArray{T,N} <: AbstractSingleHaloArray{T,N}

A halo array whose interior is distributed across MPI ranks via a Cartesian
topology; each rank owns a local block and exchanges ghost cells with its
neighbors during [`synchronize_halo!`](@ref). The concrete subtype is
`HaloArray`.
"""
abstract type AbstractDistributedHaloArray{T,N} <: AbstractSingleHaloArray{T,N} end

"""
    AbstractSerialHaloArray{T,N} <: AbstractSingleHaloArray{T,N}

A halo array living entirely in one process: `LocalHaloArray` (a single padded
block) or `ThreadedHaloArray` (a shared-memory tiling). Serial backends are
always [`is_active`](@ref) and have no communicator (`communicator` returns
`nothing`).
"""
abstract type AbstractSerialHaloArray{T,N} <: AbstractSingleHaloArray{T,N} end

"""
    AbstractHaloCollection{T,N,S} <: AbstractHaloArray{T,N}

A bundle of same-geometry halo fields exposed as one `N`-dimensional array over
`S` spatial dimensions (so `N - S` index dimensions select the field). The
concrete type is `FieldCollection`, with the exported aliases `MultiHaloArray`
(fields in a `NamedTuple`, accessed by name) and `ArrayOfHaloArray` (fields in
an `AbstractArray`, accessed by index).
"""
abstract type AbstractHaloCollection{T,N,S} <: AbstractHaloArray{T,N} end

# A field of a collection: a single halo array, or (nested) another collection.
# These are the kinds that have tiles.
const HaloArrayField = Union{AbstractSingleHaloArray,AbstractHaloCollection}

# Field layouts carried by FieldCollection's L parameter: stacked field axes,
# or one leaf axis over all leaves.
struct Stacked end
struct LeafAxis end

"""
    AbstractHaloBackend

Supertype of the singleton backend traits returned by [`halo_backend`](@ref):
[`MPIHaloBackend`](@ref), [`LocalHaloBackend`](@ref), and
[`ThreadedHaloBackend`](@ref). Dispatch on these to provide MPI-, local-, or
threaded-specific implementations while still accepting collection wrappers.
"""
abstract type AbstractHaloBackend end

"""
    MPIHaloBackend() <: AbstractHaloBackend

Backend trait for distributed `HaloArray`s. Returned by
[`halo_backend`](@ref) for MPI-backed storage.
"""
struct MPIHaloBackend <: AbstractHaloBackend end

"""
    LocalHaloBackend() <: AbstractHaloBackend

Backend trait for single-process `LocalHaloArray` storage. Returned by
[`halo_backend`](@ref).
"""
struct LocalHaloBackend <: AbstractHaloBackend end

"""
    ThreadedHaloBackend() <: AbstractHaloBackend

Backend trait for shared-memory, tiled `ThreadedHaloArray` storage. Returned by
[`halo_backend`](@ref).
"""
struct ThreadedHaloBackend <: AbstractHaloBackend end

"""
    halo_backend(x) -> AbstractHaloBackend

Return a singleton trait describing the storage/execution backend of a halo
array or halo collection. Use this for dispatch when code needs separate MPI,
local, or threaded implementations while still accepting collection wrappers.
"""
function halo_backend end

@inline halo_backend(halo::AbstractSingleHaloArray) = halo_backend(typeof(halo))

# Single halo arrays all store their backing array in a `data` field.
# (eltype/ndims come from AbstractArray{T,N}.)
@inline Base.parent(halo::AbstractSingleHaloArray) = halo.data

# Serial backends (local + threaded) are always active and have no communicator.
"""
    is_active(x) -> Bool

Whether this rank participates in the halo array / collection `x`. Always `true`
for serial backends; for a distributed `HaloArray` it is `false` on ranks that
fall outside the Cartesian topology (e.g. when the communicator has more ranks
than the decomposition uses), letting collective code skip inactive ranks.
"""
@inline is_active(::AbstractSerialHaloArray) = true

"""
    communicator(x) -> MPI.Comm or nothing

The MPI communicator backing `x`, or `nothing` for serial (local/threaded)
backends. For a distributed `HaloArray` this is the Cartesian communicator of
its topology.
"""
@inline communicator(::AbstractSerialHaloArray) = nothing

# Storage geometry for contiguous single arrays (one padded `data` array).
# ThreadedHaloArray is tiled and overrides all three with per-tile versions.
"""
    storage_size(u[, i]) -> dims

Size of the backing storage **including** ghost padding (`interior + 2*halo` in
each dimension, with that dimension's width); for [`ThreadedHaloArray`](@ref) this is the per-tile storage.
Contrast with [`interior_size`](@ref) (ghost-free) and `size` (the whole domain).
"""
@inline storage_size(halo::AbstractSingleHaloArray)         = size(parent(halo))
@inline storage_size(halo::AbstractSingleHaloArray, i::Int) = size(parent(halo), i)

@inline function interior_size(halo::AbstractSingleHaloArray)
    hw = halo_width(halo)
    return ntuple(i -> size(parent(halo), i) - 2hw[i], Val(ndims(halo)))
end

"""
    interior_range(u) -> NTuple of UnitRanges

The index ranges of the interior cells **within the padded storage** (`(halo+1) :
(size-halo)` per dimension). Use it to index `parent(u)` in a stencil with
ghost-safe offsets, e.g. `for I in CartesianIndices(interior_range(u))`. For
[`ThreadedHaloArray`](@ref) the range is the same for every tile.
See also [`interior_view`](@ref).
"""
@inline function interior_range(halo::AbstractSingleHaloArray)
    hw = halo_width(halo)
    return ntuple(i -> (hw[i] + 1):(size(parent(halo), i) - hw[i]), Val(ndims(halo)))
end

# Padded-storage index (ghosts included) → owned/interior-local index (1-based,
# ghost-free): the inverse of the `+halo` shift `interior_range` encodes.
@inline storage_to_owned_index(I::CartesianIndex{N}, hw::NTuple{N,Int}) where {N} =
    ntuple(d -> I[d] - hw[d], Val(N))

"""
    interior_size(halo[, i])

Size of the interior (ghost-free) region local to this process. For `HaloArray`
this is the local MPI subdomain size, not the global distributed size; for
serial containers it equals the full logical size.
"""
@inline interior_size(halo::AbstractHaloArray, i::Int) = interior_size(halo)[i]

"""
    interior_axes(halo[, i])

Axes of the interior (ghost-free) region local to this process. Use `axes(halo)`
for the global logical axes and `interior_axes(halo)` when looping over data
this process can update directly.
"""
@inline interior_axes(halo::AbstractHaloArray) = map(Base.OneTo, interior_size(halo))
@inline interior_axes(halo::AbstractHaloArray, i::Int) = interior_axes(halo)[i]

function storage_size end

"""
    interior_to_global_index(u, I) -> NTuple
    interior_to_global_index(u, tile_id, I) -> NTuple

Map an **interior** index tuple `I` — 1-based over the cells this block owns,
ghosts excluded — to the **global** index of that cell in the whole domain. On a
[`LocalHaloArray`](@ref) the two coincide; on an MPI [`HaloArray`](@ref) the
rank's block offset is added; on a [`ThreadedHaloArray`](@ref) pass the tile,
whose interior is per tile. The offset is constant per block, so take it once:
`interior_to_global_index(u, ntuple(_ -> 1, ndims(u)))` is the global index of
the block's first owned cell. See the *Index spaces* page of the manual.
"""
function interior_to_global_index end

# Per-tile form: single-block backends are a one-tile decomposition, so the
# tile id is irrelevant (ThreadedHaloArray provides the real per-tile method).
@inline interior_to_global_index(halo::AbstractSingleHaloArray, ::Integer,
    owned_idx::NTuple{N,<:Integer}) where {N} = interior_to_global_index(halo, owned_idx)

"""
    fill_from_global_indices!(f, u)

Set each interior cell from `f(I)`, where `I` is the **global** grid index tuple
(1-based over the whole domain). Each rank/tile fills only the cells it owns, so
the same `f` produces a consistent global field across MPI ranks and threads —
the idiomatic way to set an initial condition. Returns `u`.

For a collection, `f(I)` gives the values of all fields at the site: a scalar
(the same for every field) or a tuple / `SVector` / array with one entry per
leaf field, in the order of the field axes (column-major [`field_shape`](@ref)
order; declaration order for a `MultiHaloArray` whose fields differ in field
shape).

# Example
```julia
fill_from_global_indices!(u) do I
    exp(-((I[1] - nx/2)^2 + (I[2] - ny/2)^2) / 50)
end
fill_from_global_indices!(I -> (1.0, 0.0, 2.5), state)   # ρ, ρu, E of a (3,) collection
```
"""
function fill_from_global_indices!(f, halo::AbstractSingleHaloArray{T,N}) where {T,N}
    hw  = halo_width(halo)
    rng = interior_range(halo)          # same padded range for every tile
    for t in 1:tile_count(halo)         # Local/MPI: one tile (= parent)
        data = tile_parent(halo, t)
        for I in CartesianIndices(rng)
            data[I] = f(interior_to_global_index(halo, t, storage_to_owned_index(I, hw)))
        end
    end
    return halo
end

# A collection: `f(I)` gives every field's value at the site — a scalar for all
# fields alike, or anything indexable by the linear field index (a tuple,
# SVector or array in column-major `field_shape` order, e.g. `(ρ, ρu, E)` for a
# `(3,)` collection). Each leaf field is filled in turn, so `f` runs once per
# field per cell — fine for an initial condition, not a kernel.
function fill_from_global_indices!(f, c::AbstractHaloCollection)
    for k in 1:n_field(c)
        fill_from_global_indices!(I -> _field_value(f(I), k), _leaf_field(c, k))
    end
    return c
end
@inline _field_value(v::Number, k) = v
@inline _field_value(v, k) = v[k]

# Leaf `k` of a collection — the one leaf lookup of the package (site views,
# scalar indexing, fill_from_global_indices!, field_storages!). Two orders:
#   - stacked fields (equal field shapes): column-major over `field_shape`, the
#     outer container index fastest; flat collections take one direct lookup
#     (the path Julia 1.10 keeps allocation-free);
#   - a leaf axis (named fields of different field shapes): every field's
#     leaves concatenated in declaration order (method in field_collection.jl).
@inline _leaf_field(a::AbstractSingleHaloArray, k) = a
@inline _leaf_field(c::AbstractHaloCollection, k) = _leaf_in(_fields(c), k)
@inline _leaf_in(fields::Tuple{Vararg{AbstractSingleHaloArray}}, k) = _nth_field(fields, k)
@inline _leaf_in(fields::AbstractArray{<:AbstractSingleHaloArray}, k) = _nth_field(fields, k)
@inline function _leaf_in(fields, k)
    n = length(fields)
    return _leaf_field(_nth_field(fields, (k - 1) % n + 1), (k - 1) ÷ n + 1)
end
_concat_leaf(::Tuple{}, k) = throw(BoundsError((), k))
@inline function _concat_leaf(fields::Tuple, k)
    n = _leaf_count(first(fields))
    return k <= n ? _leaf_field(first(fields), k) : _concat_leaf(Base.tail(fields), k - n)
end

# Field `k` of a field container in column-major order. Ordinary arrays and
# tuples index directly; the general path also handles containers whose axes
# do not start at 1.
@inline _nth_field(fields::Tuple, k::Int) = fields[k]
@inline _nth_field(fields::Array, k::Int) = fields[k]
@inline function _nth_field(fields::AbstractArray, k::Int)
    ordinal = CartesianIndices(size(fields))[k]
    index = CartesianIndex(ntuple(d -> ordinal[d] + first(axes(fields, d)) - 1,
        Val(ndims(fields))))
    return fields[index]
end
function global_to_storage_index end
function is_root end

# A non-tiled single array is a 1-tile decomposition: its sole "tile" is the
# whole padded storage (for a distributed HaloArray, this rank's local block).
# This makes per-tile kernels backend-agnostic — the same `for t in 1:tile_count(u);
# s = tile_parent(u, t); …` loop runs on a LocalHaloArray/HaloArray (one tile) and
# a ThreadedHaloArray (many tiles, which overrides these two methods).
@inline tile_count(::AbstractSingleHaloArray) = 1
@inline tile_parent(halo::AbstractSingleHaloArray, ::Integer) = parent(halo)
# the halo widths are a type parameter of every single kind: one instance method
@inline halo_width(halo::AbstractSingleHaloArray) = halo_width(typeof(halo))
# one dimension's width, for anything that has widths (arrays, collections, types)
@inline halo_width(u, d::Integer) = halo_width(u)[d]

# The widths as given to a constructor: one number for every dimension, or one
# per dimension. A tuple of the wrong length has no method.
const _HaloSpec = Union{Integer,Tuple{Vararg{Integer}}}
@inline _halo_widths(halo::Integer, ::Val{N}) where {N} = ntuple(_ -> Int(halo), Val(N))
@inline _halo_widths(halo::NTuple{N,Integer}, ::Val{N}) where {N} = map(Int, halo)

@inline function _require_nonnegative_widths(halo::NTuple{N,Int}) where {N}
    all(>=(0), halo) || _throw_negative_widths(halo)
    return halo
end
@noinline _throw_negative_widths(halo) =
    throw(ArgumentError("halo widths must be non-negative, got $halo"))

# Until every backend handles a different width per dimension, the widths of
# an array are equal. Inlined, with the error out of line: the widths go into
# the type of the array, and a constant must stay one through this check on
# Julia 1.10.
@inline function _require_equal_widths(halo::NTuple{N,Int}) where {N}
    halo === ntuple(_ -> halo[1], Val(N)) || _throw_unequal_widths(halo)
    return halo
end
@noinline _throw_unequal_widths(halo) = throw(ArgumentError(
    "halo widths $halo differ between dimensions; this is not supported yet"))
@inline interior_range(halo::AbstractSingleHaloArray, ::Integer) = interior_range(halo)
@inline interior_view(halo::AbstractSingleHaloArray, ::Integer) = interior_view(halo)

# One padded storage block: an `owned` interior with `halo[d]` ghost cells on
# each side of dimension `d`, allocated by `storage(T, sizes...)`. Every single-kind
# constructor takes `storage=` (default `zeros`) and allocates through this,
# so `storage=CUDA.zeros` / `Metal.zeros` is the one way to say where an
# array's memory lives, and the collection constructors pass it down.
@inline _padded_storage(storage, ::Type{T}, owned::NTuple{N,<:Integer}, halo::NTuple{N,Int}) where {T,N} =
    storage(T, ntuple(d -> Int(owned[d]) + 2 * halo[d], Val(N))...)

# The two drivers over that decomposition. A single-block array runs the
# per-tile kernel inline on its lone tile; a ThreadedHaloArray (methods with its
# type, threaded_haloarray.jl) splits its tiles across the thread backend. Every
# per-tile operation (BLAS-1, fill!, copyto!, the reductions' local parts) is
# written once against these instead of once per backend. `f::F` forces closure
# specialization. NOTE: tiles may run concurrently — `f` must only touch its own
# tile. `_mapreduce_tile` combines the per-tile results with `op` (≥1 tile).
# (`f(1)`: a single-block array IS one tile — tile id 1, the whole padded
# parent; ThreadedHaloArray overrides these to run its tiles in parallel.)
@inline _foreach_tile(f::F, ::AbstractSingleHaloArray) where {F} = (f(1); nothing)
@inline _mapreduce_tile(f::F, op, ::AbstractSingleHaloArray) where {F} = f(1)
# A collection's fields share one decomposition and one thread backend, so its
# tiles are any field's: the kernel `f(tile_id)` runs once per tile and visits
# the fields itself.
@inline _foreach_tile(f::F, c::AbstractHaloCollection) where {F} = _foreach_tile(f, _first_field(c))
@inline _mapreduce_tile(f::F, op, c::AbstractHaloCollection) where {F} = _mapreduce_tile(f, op, _first_field(c))

@inline halo_width(arr::AbstractArray{<:AbstractSingleHaloArray}) = halo_width(first(arr))
@inline tile_count(arr::AbstractArray{<:AbstractSingleHaloArray}) = tile_count(first(arr))
@inline tile_size(arr::AbstractArray{<:AbstractSingleHaloArray}) = tile_size(first(arr))
@inline tile_coordinates(arr::AbstractArray{<:AbstractSingleHaloArray}, tile_id::Integer) =
    tile_coordinates(first(arr), tile_id)
@inline neighbor_tile_id(arr::AbstractArray{<:AbstractSingleHaloArray}, tile_id::Integer,
        dim::Integer, side::Integer) =
    neighbor_tile_id(first(arr), tile_id, dim, side)

is_active(::AbstractCartesianTopology) = true   # default: subtypes may override

function validate_boundary_condition(topology::AbstractCartesianTopology, boundary_condition)
    is_active(topology) || return true
    N = ndims(topology)
    for d in 1:N
        left, right = boundary_condition[d]
        (left isa AbstractBoundaryCondition && right isa AbstractBoundaryCondition) ||
            error("boundary_condition[$d] must be a tuple of AbstractBoundaryCondition (got $(left), $(right))")
        # NoBoundaryCondition opts out of automatic BC; skip periodicity consistency check.
        (left isa NoBoundaryCondition || right isa NoBoundaryCondition) && continue
        topo_is_periodic = topology.periodic_boundary_condition[d]
        both_periodic = (left isa Periodic) && (right isa Periodic)
        any_periodic  = (left isa Periodic) || (right isa Periodic)
        if topo_is_periodic && !both_periodic
            error("Topology is periodic in dimension $d but boundary_condition[$d] is not (both sides must be Periodic).")
        elseif !topo_is_periodic && any_periodic
            error("Boundary condition in dimension $d uses Periodic but topology is not periodic.")
        end
    end
    return true
end

# ---- AbstractSingleHaloArray defaults ---------------------------------
# ThreadedHaloArray overrides fill!, copyto!,
# and Base.foreach with tforeach variants.

# `size` is the one primitive: `size(u, i)`, `axes`, `length` (and the
# trailing-dimension rule `axes(u, ndims + 1) == OneTo(1)`) are Base's defaults.
@inline Base.size(halo::AbstractSingleHaloArray) = _global_size(halo)

# Scalar `*`/`/`, `norm`, `dot`, and the in-place BLAS-1 updates (the
# vector-space / Hilbert-space interface) live in vector_space.jl.

function Base.foreach(f, halo::AbstractSingleHaloArray)
    foreach(f, interior_view(halo))
    return nothing
end

"""
    fill!(u, value)

Set every interior (ghost-free) cell of `u` to `value` — consistent with the
interior-only semantics of broadcast and reductions. Ghosts are left untouched;
call [`synchronize_halo!`](@ref) before a stencil reads them. Use
`fill!(parent(u), value)` to overwrite the raw storage including ghosts.
"""
function Base.fill!(halo::HaloArrayField, value)
    _foreach_tile(t -> _fill_tile!(halo, t, value), halo)
    return halo
end
# One tile of the fill: an array fills its interior, a collection each of its
# fields (which may be collections). A collection is thus ONE tile sweep with
# the fields inside it, not one sweep per field.
@inline _fill_tile!(halo::AbstractSingleHaloArray, t, value) =
    (fill!(interior_view(halo, t), value); nothing)
@inline _fill_tile!(c::AbstractHaloCollection, t, value) =
    _foreach_unrolled(field -> _fill_tile!(field, t, value), _fields(c))

# One uniform geometry guard for every backend: global shape, decomposition
# layout, and per-tile padded storage (storage_size covers tile size AND halo
# width — equal interiors with different ghosts would silently misalign a raw
# sweep). Every two-array kernel that indexes both parents with ONE array's
# range under @inbounds (copyto!, the BLAS-1 updates, dot, the multi-array
# reductions) MUST call this: an unchecked mismatch is an out-of-bounds
# read/write. Cost is a few integer tuple compares (~50 ns, no allocation) —
# noise next to any interior sweep.
@inline function _check_same_geometry(x, y, what::String)
    (size(x) == size(y) && tile_count(x) == tile_count(y) &&
     storage_size(x) == storage_size(y)) ||
        throw(DimensionMismatch(
            "$what requires matching global size, tile layout, and halo width"))
    return nothing
end

# Relaxed variant for kernels that only touch INTERIOR VIEWS (multi-array
# mapreduce/folds, map!): halo widths may differ — the views still align —
# but the global size and per-tile interior extents must match (equal extents
# with equal global size pins the tile layout too). Kernels that index the
# padded parents (copyto!, BLAS-1, dot) need the strict storage check above.
# Check every array of a tuple against `ref`. A plain recursion, not
# `foreach(closure, tuple)`: on Julia 1.12 Base runs `foreach` on a tuple
# through a shared `foldl` instance, and inference reaching it through a deep
# recursion (a `mapreduce` over fields of different collection types) caches
# a less precise version that later plain calls reuse — measured as 16 bytes
# per `mapreduce` on a single array. A single array hits the empty method.
@inline _check_interiors(ref, ::Tuple{}, what::String) = nothing
@inline _check_interiors(ref, rest::Tuple, what::String) =
    (_check_same_interior(ref, first(rest), what); _check_interiors(ref, Base.tail(rest), what))

@inline function _check_same_interior(x, y, what::String)
    (size(x) == size(y) && tile_count(x) == tile_count(y) &&
     map(length, interior_range(x)) == map(length, interior_range(y))) ||
        throw(DimensionMismatch(
            "$what requires matching interior geometry (global size and tile layout)"))
    return nothing
end

function Base.copyto!(dest::AbstractSingleHaloArray, src::AbstractSingleHaloArray)
    _check_same_geometry(dest, src, "copyto!")
    _foreach_tile(t -> copyto!(tile_parent(dest, t), tile_parent(src, t)), dest)
    return dest
end

function Base.copy(src::AbstractSingleHaloArray)
    dest = similar(src)
    copyto!(dest, src)
    return dest
end

function Base.zero(halo::AbstractSingleHaloArray)
    z = similar(halo)
    fill!(z, zero(eltype(halo)))
    return z
end


@inline interior_axes(halo::AbstractSingleHaloArray)         = axes(interior_view(halo))
@inline interior_axes(halo::AbstractSingleHaloArray, i::Int) = axes(interior_view(halo), i)

@inline versors(::AbstractSingleHaloArray{<:Any,N}) where {N} = versors(Val(N))

@inline Base.eachindex(halo::AbstractSingleHaloArray)             = eachindex(interior_view(halo))
@inline Base.iterate(halo::AbstractSingleHaloArray)               = iterate(interior_view(halo))
@inline Base.iterate(halo::AbstractSingleHaloArray, state)        = iterate(interior_view(halo), state)

Base.similar(halo::AbstractSingleHaloArray)                    = similar(halo, eltype(halo), size(halo))
Base.similar(halo::AbstractSingleHaloArray, ::Type{AA}) where {AA} = similar(halo, AA, size(halo))
Base.similar(halo::AbstractSingleHaloArray, dims::Dims{M}) where {M} = similar(halo, eltype(halo), dims)
Base.similar(halo::AbstractSingleHaloArray, dims::NTuple{M,<:Integer}) where {M} =
    similar(halo, eltype(halo), dims)

"""
    vec(halo::AbstractHaloArray) -> halo

Return the halo array itself — a single halo array of any dimensionality, a
field collection (`MultiHaloArray`, `ArrayOfHaloArray`, …) or a `MaybeHaloArray`.
Base already returns `halo` for a 1-D array; a collection is never 1-D to Base,
since its `size` is `(fields..., spatial...)`.

A halo array has no 1-D form: `Base.vec` would wrap it in a `ReshapedArray` that
scalar-indexes the interior and knows nothing of halos, boundary conditions,
tiles, fields or MPI, and that cannot be `similar`ed back into a
geometry-carrying array. The only callers that flatten the state are
matrix-oriented ones — the SciML implicit integrators `vec` the state around
every `mul!` with the Jacobian-free `W` operator and reshape it back for the
Jacobian-vector product. Everything those callers then do with the result
(`mul!`, broadcast, `dot`, `norm`, `axpy!`) a halo array already supports as a
vector-space element, so the identity is the behaviour that keeps a halo-array
state working in an implicit `OrdinaryDiffEq` solve with a matrix-free
`linsolve` ([`HaloCG`](@ref), [`HaloGMRES`](@ref), …). Without it, an N-D array
or any collection state fails while the `W` operator is built, before any
linear solver runs. LinearSolve's stock `KrylovJL_*` solvers remain 1-D only
regardless: Krylov.jl slices its work vectors, and OrdinaryDiffEq wraps their
error weights in a `Diagonal`, which needs a true vector.
"""
Base.vec(halo::AbstractHaloArray) = halo
# Explicit intersection with Base's `vec(::AbstractVector)`, so the 1-D case can
# never become ambiguous whatever Base does with its own method.
Base.vec(halo::AbstractHaloArray{<:Any,1}) = halo

# permutedims/reverse have no meaningful generic behaviour on a halo array: the
# Base fallbacks (similar + scalar indexing) would permute/flip the DATA but copy
# the boundary condition verbatim — leaving it attached to the original axes and
# sides, so the next synchronize_halo! fills the ghosts wrong. (Under MPI they
# would also only touch this rank's block.) Rather than return a silently
# mislabelled array, refuse with the escape hatch.
const _NO_AXES_REORDER_MSG =
    "on a halo array would keep the boundary condition attached to the " *
    "original axes/sides (wrong ghost fill after synchronize_halo!). Apply it " *
    "to `collect(interior_view(u))` and build a new halo array with the " *
    "intended boundary condition instead."
# N-specific 1-arg methods: a single `::AbstractSingleHaloArray` method would be
# dispatch-ambiguous with Base's `permutedims(::AbstractVector/::AbstractMatrix)`.
Base.permutedims(::AbstractSingleHaloArray{<:Any,1}) =
    throw(ArgumentError("permutedims " * _NO_AXES_REORDER_MSG))
Base.permutedims(::AbstractSingleHaloArray{<:Any,2}) =
    throw(ArgumentError("permutedims " * _NO_AXES_REORDER_MSG))
Base.permutedims(::AbstractSingleHaloArray, perm) =
    throw(ArgumentError("permutedims " * _NO_AXES_REORDER_MSG))
Base.reverse(::AbstractSingleHaloArray; dims=:) =
    throw(ArgumentError("reverse " * _NO_AXES_REORDER_MSG))
Base.reverse!(::AbstractSingleHaloArray; dims=:) =
    throw(ArgumentError("reverse! " * _NO_AXES_REORDER_MSG))

function Base.map!(f, dest::AbstractSingleHaloArray, src::Vararg{AbstractSingleHaloArray,Nsrc}) where {Nsrc}
    # Base's map! zips the views and silently stops at the shortest — guard
    # like the other multi-array kernels (interior check: halo widths may differ).
    _check_interiors(dest, src, "map!")
    @views map!(f, interior_view(dest), map(interior_view, src)...)
    return dest
end

function Base.map(f, src::Vararg{AbstractSingleHaloArray,Nsrc}) where {Nsrc}
    dest = similar(src[1])
    map!(f, dest, src...)
    return dest
end

# ---- AbstractHaloCollection helpers (Group 3) -------------------------
# _first_field: the reference field used for geometry queries
# _fields:      all fields as an iterable (for operations like is_active)
# Concrete methods are defined in ArrayOfHaloArray.jl and multihaloarray.jl
# (those types don't exist at this point in the load order).
function _first_field end
function _fields end

# ---- spatial geometry of the fields -----------------------------------
# Uniform across single halo arrays, collections, and raw AbstractArrays of
# fields: `_geometry_field` picks the reference field, and the `_spatial_*`
# accessors forward to it. Collections read their spatial dimension straight
# from the type parameter (AbstractHaloCollection{T,N,S}).
@inline _geometry_field(a::AbstractSingleHaloArray) = a
@inline _geometry_field(c::AbstractHaloCollection) = _geometry_field(_first_field(c))   # down to a leaf
@inline _geometry_field(arr::AbstractArray{<:AbstractSingleHaloArray}) = first(arr)

@inline _spatial_ndims(x) = ndims(_geometry_field(x))
@inline _spatial_ndims(::AbstractHaloCollection{T,N,S}) where {T,N,S} = S
@inline _spatial_interior_range(x) = interior_range(_geometry_field(x))
@inline _spatial_interior_size(x)  = interior_size(_geometry_field(x))
@inline _spatial_global_size(x)    = _global_size(_geometry_field(x))
@inline _spatial_storage_size(x)   = storage_size(_geometry_field(x))
@inline _spatial_axes(x)           = axes(_geometry_field(x))
@inline _spatial_interior_axes(x)     = interior_axes(_geometry_field(x))

# ---- collection shape / axes -------------------------------------------
# Every size/axes query on a collection is the field-axes prefix (field_shape:
# (n_field,) for named collections, the container Shape for indexed ones)
# followed by the shared spatial geometry of the fields. interior_size falls back
# to the generic interior_size = interior_size alias above.
@inline n_field(c::AbstractHaloCollection) = prod(field_shape(c))
@inline interior_size(c::AbstractHaloCollection) = (field_shape(c)..., _spatial_interior_size(c)...)
@inline _global_size(c::AbstractHaloCollection)  = (field_shape(c)..., _spatial_global_size(c)...)
@inline storage_size(c::AbstractHaloCollection)  = (field_shape(c)..., _spatial_storage_size(c)...)
@inline storage_size(c::AbstractHaloCollection, i::Int) = storage_size(c)[i]
@inline Base.size(c::AbstractHaloCollection) = _global_size(c)
@inline Base.axes(c::AbstractHaloCollection) = (map(Base.OneTo, field_shape(c))..., _spatial_axes(c)...)
@inline Base.eachindex(c::AbstractHaloCollection) = CartesianIndices(axes(c))
@inline interior_axes(c::AbstractHaloCollection) = (map(Base.OneTo, field_shape(c))..., _spatial_interior_axes(c)...)
@inline interior_axes(c::AbstractHaloCollection, i::Int) = interior_axes(c)[i]

# ---- whole-collection data ops via the field container -------------------
# _map_fields(g, c): apply g to every field and rebuild the same kind of
# collection (concrete hooks live next to each type's constructor).
# _check_same_fields(dest, src): layout compatibility for copyto!.
function _map_fields end
function _check_same_fields end

Base.copy(c::AbstractHaloCollection)    = _map_fields(copy, c)
Base.similar(c::AbstractHaloCollection) = _map_fields(similar, c)
Base.similar(c::AbstractHaloCollection, ::Type{T}) where {T} = _map_fields(a -> similar(a, T), c)

function Base.zero(c::AbstractHaloCollection)
    z = similar(c)
    fill!(z, zero(eltype(c)))
    return z
end

# Any pair of collections (a Float32 copy of a Float64 state included): with
# identical types required, a mixed pair fell to Base's cell-by-cell fallback.
function Base.copyto!(dest::AbstractHaloCollection, src::AbstractHaloCollection)
    _check_same_fields(dest, src)
    for (d, s) in zip(_fields(dest), _fields(src))
        copyto!(d, s)
    end
    return dest
end

@inline halo_backend(mha::AbstractHaloCollection) = halo_backend(_first_field(mha))
@inline halo_width(mha::AbstractHaloCollection)   = halo_width(_first_field(mha))
@inline tile_count(mha::AbstractHaloCollection)   = tile_count(_first_field(mha))
@inline tile_size(mha::AbstractHaloCollection)    = tile_size(_first_field(mha))
@inline tile_coordinates(mha::AbstractHaloCollection, tile_id::Integer) =
    tile_coordinates(_first_field(mha), tile_id)
@inline neighbor_tile_id(mha::AbstractHaloCollection, tile_id::Integer,
        dim::Integer, side::Integer) =
    neighbor_tile_id(_first_field(mha), tile_id, dim, side)
@inline is_root(mha::AbstractHaloCollection; root::Integer=0) =
    is_root(_first_field(mha); root=root)
@inline is_active(mha::AbstractHaloCollection) = _static_mapreduce(is_active, &, _fields(mha))
# One topology per collection: the communicator is any field's.
@inline communicator(mha::AbstractHaloCollection) = communicator(first(_fields(mha)))

# `f!` is only passed on, so Julia would not specialise on it without the explicit
# `where {F}`. Unspecialised, whether the halo refresh allocates depended on how it was
# first compiled: once inference had widened the call (e.g. after a first call from inside
# a two-argument `foreach` closure), every `synchronize_halo!` went through a dynamic
# `foreach(f!::Function, fields)` that boxed the collection and its field tuple (384 bytes
# for ten fields). A field tuple gets one static call per field, written out by a
# generated method (for any number of fields); field arrays (`ArrayOfHaloArray`) keep
# the plain loop.
function foreach_field!(f!::F, mha::AbstractHaloCollection) where {F}
    _foreach_unrolled(f!, _fields(mha))
    return nothing
end
@inline _foreach_unrolled(f!::F, fields) where {F} = foreach(f!, fields)
@inline _foreach_unrolled(f!::F, fields::Tuple) where {F} = (_static_map(f!, fields); nothing)

# ---- field containers of any length ---------------------------------------
# A field tuple is heterogeneous (boundary conditions are type parameters) and
# can be long. Base stops specialising `map`, `Base.tail`, splatting and the
# reductions on tuples of more than 32 elements: results stop being inferred,
# and code that was allocation-free starts dispatching at run time (with 33
# fields `tile_parent` of a collection returned an abstract type, so every loop
# on it was dynamic). The three generated helpers below write one call per
# field, with the position as a literal, for a tuple of any length; all other
# code that visits the fields is ordinary code built on them. A field array
# (`ArrayOfHaloArray`) is homogeneous and keeps Base's functions.

# The values of a field container as a tuple (`values(::NamedTuple)` splats,
# which allocates above 32 fields); a tuple or an array is returned as it is.
@inline _field_tuple(fields) = fields
@generated function _field_tuple(nt::NamedTuple)
    N = fieldcount(nt)
    return :(Base.@_inline_meta; Base.Cartesian.@ntuple $N i -> getfield(nt, i))
end

# `(f(a[1], b[1], ...), f(a[2], b[2], ...), ...)` for tuples of one length.
@generated function _static_map(f::F, a::Tuple{Vararg{Any,N}}, others::Vararg{Tuple{Vararg{Any,N}},M}) where {F,N,M}
    return quote
        Base.@_inline_meta
        Base.@_propagate_inbounds_meta
        Base.Cartesian.@ntuple $N i -> f(a[i], (Base.Cartesian.@ntuple $M m -> others[m][i])...)
    end
end
@inline _static_map(f::F, nt::NamedTuple{names}) where {F,names} = NamedTuple{names}(_static_map(f, _field_tuple(nt)))
@inline _static_map(f::F, fields::AbstractArray) where {F} = map(f, fields)
# anything else (two field arrays, or two containers that do not match): the
# broadcast rejects a length mismatch
@inline _static_map(f::F, a, b) where {F} = f.(a, b)

# `op(op(f(t[1]), f(t[2])), ...)`, left to right.
@inline _static_mapreduce(f::F, op::OP, fields) where {F,OP} = mapreduce(f, op, fields)
@generated function _static_mapreduce(f::F, op::OP, t::Tuple{Vararg{Any,N}}) where {F,OP,N}
    N == 0 && return :(throw(ArgumentError("reducing over an empty field tuple")))
    return quote
        Base.@_inline_meta
        acc = f(t[1])
        Base.Cartesian.@nexprs $(N - 1) i -> acc = op(acc, f(t[i + 1]))
        return acc
    end
end

@inline function _check_global_scalar_indices(halo::AbstractHaloArray{T,N}, I::Tuple) where {T,N}
    # Fewer indices than dimensions is a LINEAR-indexing attempt (`u[3]` on a
    # 2-D array) — unsupported by design (see the guide's Indexing section):
    # it would route generic code through the slow scalar path, and is
    # ill-defined across ranks. Name the alternative instead of BoundsError.
    length(I) >= N || throw(ArgumentError(
        "linear indexing is not supported on a $N-dimensional halo array " *
        "(got $(length(I)) index/indices); give all $N global indices, or " *
        "index the interior view: `interior_view(u)[...]`."))
    # Trailing indices beyond ndims must be 1, per the AbstractArray contract:
    # `A[i, 1]` is valid for a vector. Generic LinearAlgebra code relies on this
    # (e.g. Diagonal's ldiv!, used as a preconditioner, indexes `B[i, 1]`).
    # `split` rather than an `ntuple` closure over `I`: in a function that also
    # throws, Julia 1.10 allocates the closure's environment on every call.
    idx, trailing = Base.IteratorsMD.split(I, Val(N))
    all(isone, trailing) || throw(BoundsError(halo, I))
    @inbounds for d in 1:N
        first(axes(halo, d)) <= idx[d] <= last(axes(halo, d)) || throw(BoundsError(halo, I))
    end
    return idx
end

# Slice indexing (`u[:]`, `u[:, 1]`, ranges, index vectors) is unsupported by
# design — Base's generic materialization would either fail obscurely or crawl
# cell by cell (and cannot assemble cross-rank data) — so refuse with the fast
# alternative named. All-Integer scalar calls never land here: each backend's
# `Vararg{Integer}` method is strictly more specific. Kept off the collection
# types (their untyped field-indexing getindex would be ambiguous with this).
const _SLICE_INDEX_MSG =
    "slice indexing (`:`/ranges/index vectors) is not supported on a halo " *
    "array; slice the interior view instead — `interior_view(u)[...]` — or " *
    "use `gather_haloarray(u)` for the assembled global array (MPI, root-only)."
Base.getindex(::AbstractSingleHaloArray,
        ::Vararg{Union{Colon,AbstractRange,AbstractVector,Integer}}) =
    throw(ArgumentError(_SLICE_INDEX_MSG))
Base.setindex!(::AbstractSingleHaloArray, _,
        ::Vararg{Union{Colon,AbstractRange,AbstractVector,Integer}}) =
    throw(ArgumentError(_SLICE_INDEX_MSG))

# `isassigned(u, I...)` answers "would `u[I...]` return a value?" — which for
# a reference eltype (`Any`, abstract, …) includes whether the slot actually
# holds one (`Vector{Any}(undef, n)` slots are null until written). Attempt
# the read and map every no-value outcome to `false`: UndefRefError (null
# slot), BoundsError (out of range), and our instructive ArgumentErrors
# (linear indexing; non-owned MPI cells) — Base's own isassigned only swallows
# the first two, so on Julia 1.10 the ArgumentError would escape and crash
# generic callers.
function Base.isassigned(halo::AbstractSingleHaloArray, I::Integer...)
    try
        getindex(halo, I...)
        return true
    catch e
        e isa Union{ArgumentError,BoundsError,UndefRefError} && return false
        rethrow()
    end
end

Base.getindex(halo::AbstractHaloArray, I::CartesianIndex) = getindex(halo, Tuple(I)...)
Base.setindex!(halo::AbstractHaloArray, value, I::CartesianIndex) =
    setindex!(halo, value, Tuple(I)...)

