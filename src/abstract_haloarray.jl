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
concrete type is [`MultiHaloArray`](@ref): fields in a `NamedTuple`, accessed
by name or by position.
"""
abstract type AbstractHaloCollection{T,N,S} <: AbstractHaloArray{T,N} end

# A field of a collection: a single halo array, or (nested) another collection.
# These are the kinds that have tiles.
const HaloArrayField = Union{AbstractSingleHaloArray,AbstractHaloCollection}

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
@inline storage_size(halo::AbstractSingleHaloArray) = size(parent(halo))
@inline storage_size(halo::HaloArrayField, i::Int)  = storage_size(halo)[i]

@inline function interior_size(halo::AbstractSingleHaloArray)
    hw = _storage_halo_width(halo)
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
    hw = _storage_halo_width(halo)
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

# The block origin (`_block_origin`, haloarray.jl) plus the bounds check. A
# single-block array ignores the tile; a ThreadedHaloArray requires it.
@inline function interior_to_global_index(halo::AbstractSingleHaloArray{T,N}, tile,
        owned_idx::NTuple{N,<:Integer}) where {T,N}
    owned = map(length, interior_range(halo))
    all(d -> 1 <= owned_idx[d] <= owned[d], 1:N) || throw(BoundsError(halo, owned_idx))
    return _block_origin(halo, tile) .+ owned_idx .- 1
end
@inline interior_to_global_index(halo::AbstractSingleHaloArray, owned_idx::Tuple) =
    interior_to_global_index(halo, nothing, owned_idx)

"""
    fill_from_global_indices!(f, u)

Set each interior cell from `f(I)`, where `I` is the **global** grid index tuple
(1-based over the whole domain). Each rank/tile fills only the cells it owns, so
the same `f` produces a consistent global field across MPI ranks and threads —
the idiomatic way to set an initial condition. Returns `u`.

For a collection, `f(I)` gives the values of all fields at the site: a scalar
(the same for every field) or a tuple / `SVector` / array with one entry per
leaf field, in declaration order (the order of the collection's field axis).

# Example
```julia
fill_from_global_indices!(u) do I
    exp(-((I[1] - nx/2)^2 + (I[2] - ny/2)^2) / 50)
end
fill_from_global_indices!(I -> (1.0, 0.0, 2.5), state)   # ρ, ρu, E of a (3,) collection
```
"""
function fill_from_global_indices!(f, halo::AbstractSingleHaloArray{T,N}) where {T,N}
    for t in 1:tile_count(halo)         # one block after the other: `f` need not be thread-safe
        b = _block(halo, CellRanges(halo, t), t)
        offset = _with_field_axes(_cells(b).global_offset, field_axes(halo), 0)   # global minus storage index, per storage dimension
        for I in CartesianIndices(_interior_range(b))                             # every entry, along the field axes too
            b[I] = f(Tuple(I) .+ offset)
        end
    end
    return halo
end

# A collection: `f(I)` gives every field's value at the site — a scalar for all
# fields alike, or anything indexable by the linear field index (a tuple,
# SVector or array in declaration order, e.g. `(ρ, ρu, E)` for a collection of
# three fields). Each leaf field is filled in turn, so `f` runs once per
# field per cell — fine for an initial condition, not a kernel.
function fill_from_global_indices!(f, c::AbstractHaloCollection)
    for k in 1:n_field(c)
        fill_from_global_indices!(I -> _field_value(f(I), k), _leaf_field(c, k))
    end
    return c
end
@inline _field_value(v::Number, k) = v
@inline _field_value(v, k) = v[k]

# Leaf `k` of a collection, the one leaf lookup of the package (site views,
# scalar indexing, fill_from_global_indices!): the leaves of every field in
# declaration order. A flat collection takes one direct lookup (the path
# Julia 1.10 keeps allocation-free); a nested one walks its fields.
@inline _leaf_field(a::AbstractSingleHaloArray, k) = a
@inline _leaf_field(c::AbstractHaloCollection, k) = _leaf_in(_fields(c), k)
@inline _leaf_in(fields::Tuple{Vararg{AbstractSingleHaloArray}}, k) = fields[k]
_leaf_in(::Tuple{}, k) = throw(BoundsError((), k))
@inline function _leaf_in(fields::Tuple, k)
    n = _leaf_count(first(fields))
    return k <= n ? _leaf_field(first(fields), k) : _leaf_in(Base.tail(fields), k - n)
end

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

"""
    field_axes(u) -> (leading, trailing)

The lengths of the field axes of `u`: the dimensions that index the components
of a cell, not positions on the grid. `leading` are the first dimensions of the
array, `trailing` the last ones, the grid dimensions lie between them; both are
empty tuples for an array without field axes. They are declared at construction
(`leading_axes=`, `trailing_axes=`) and are part of the array type.

A field axis has no ghost cells, no boundary condition and is never split into
tiles or over MPI ranks: [`halo_width`](@ref) and `boundary_condition=` list the
grid dimensions only.

```julia
u = LocalHaloArray(Float64, (64, 64), 1; leading_axes=(16,))   # 16 numbers per cell
size(u)          # (16, 64, 64)
field_axes(u)    # ((16,), ())
halo_width(u)    # (1, 1)
```
"""
@inline field_axes(halo::AbstractSingleHaloArray) = field_axes(typeof(halo))

# the value of `field_axes` without any, for dispatch
const _NoFieldAxes = Tuple{Tuple{},Tuple{}}
const _no_field_axes = ((), ())
# for `show`: nothing to say without field axes
_field_axes_note(u) = _field_axes_note(field_axes(u)...)
_field_axes_note(::Tuple{}, ::Tuple{}) = ""
_field_axes_note(leading::Tuple, trailing::Tuple) = ", field axes: leading $leading, trailing $trailing"

# The lengths as given to a constructor: one number or a tuple.
@inline _axis_lengths(n::Integer) = (Int(n),)
@inline _axis_lengths(n::Tuple{Vararg{Integer}}) = map(Int, n)
function _require_positive_lengths(lengths::Tuple)
    all(>(0), lengths) || throw(ArgumentError("field axis lengths must be positive, got $lengths"))
    return lengths
end

# One value per STORAGE dimension out of one per grid dimension: `value` along
# the field axes, the given entries between them.
@inline _with_field_axes(spatial::Tuple, (leading, trailing)::Tuple{Tuple,Tuple}, value) =
    (map(_ -> value, leading)..., spatial..., map(_ -> value, trailing)...)
# The entries of the grid dimensions out of one per storage dimension.
@inline _grid_part(t::NTuple{N,Any}, (leading, trailing)::Tuple{NTuple{NL,Int},NTuple{NT,Int}}) where {N,NL,NT} =
    ntuple(i -> t[i + NL], Val(N - NL - NT))
# The halo widths per storage dimension: 0 along a field axis. Everything that
# indexes the padded storage (ranges, exchange, boundary fill) reads these.
@inline _storage_halo_width(halo::AbstractSingleHaloArray) = _storage_halo_width(typeof(halo))
@inline _storage_halo_width(::Type{H}) where {H<:AbstractSingleHaloArray} = _with_field_axes(halo_width(H), field_axes(H), 0)
@inline _storage_halo_width(u, d::Integer) = _storage_halo_width(u)[d]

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

is_active(::AbstractCartesianTopology) = true   # default: subtypes may override

function validate_boundary_condition(topology::AbstractCartesianTopology, boundary_condition)
    is_active(topology) || return true
    N = ndims(topology)
    for d in 1:N
        left, right = boundary_condition[d]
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

# `size` is the one primitive: `size(u, i)`, `axes`, `length` (and the
# trailing-dimension rule `axes(u, ndims + 1) == OneTo(1)`) are Base's defaults.
@inline Base.size(halo::AbstractSingleHaloArray) = _global_size(halo)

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
function Base.fill!(halo::AbstractSingleHaloArray, value)
    foreach_block(halo) do b
        fill!(interior_view(b), value)
    end
    return halo
end
# A collection: the fill of each of its fields (which may be collections).
Base.fill!(c::AbstractHaloCollection, value) = (foreach_field!(field -> fill!(field, value), c); c)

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

# Every array of a tuple against `ref`. A plain recursion, not
# `foreach(closure, tuple)`: on Julia 1.12 Base runs `foreach` on a tuple
# through a shared `foldl` instance, and inference reaching it through a deep
# recursion (a `mapreduce` over fields of different collection types) caches
# a less precise version that later plain calls reuse (measured as 16 bytes
# per `mapreduce` on a single array). A single array hits the empty method.
@inline _check_same_geometry(ref, ::Tuple{}, what::String) = nothing
@inline _check_same_geometry(ref, rest::Tuple, what::String) =
    (_check_same_geometry(ref, first(rest), what); _check_same_geometry(ref, Base.tail(rest), what))

function Base.copyto!(dest::AbstractSingleHaloArray, src::AbstractSingleHaloArray)
    _check_same_geometry(dest, src, "copyto!")
    foreach_block((d, s) -> copyto!(parent(d), parent(s)), dest, src)    # the padded storage, ghosts included
    return dest
end

function Base.zero(halo::HaloArrayField)
    z = similar(halo)
    fill!(z, zero(eltype(halo)))
    return z
end

@inline Base.eachindex(halo::AbstractSingleHaloArray)             = eachindex(interior_view(halo))
@inline Base.iterate(halo::AbstractSingleHaloArray)               = iterate(interior_view(halo))
@inline Base.iterate(halo::AbstractSingleHaloArray, state)        = iterate(interior_view(halo), state)

"""
    vec(halo::AbstractHaloArray) -> halo

Return the halo array itself — a single halo array of any dimensionality or a
field collection (`MultiHaloArray`).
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

# `map!` is one block loop. Base's map! zips the views and silently stops at
# the shortest: the arrays must match, like for the other multi-array kernels.
# (The kernel takes the blocks as one tuple: a closure with a splatted
# argument allocates.)
function Base.map!(f::F, dest::AbstractSingleHaloArray, src::Vararg{AbstractSingleHaloArray,Nsrc}) where {F,Nsrc}
    _check_same_geometry(dest, src, "map!")
    dest .= f.(src...)
    return dest
end
function Base.map!(f::F, dest::AbstractHaloCollection, src::Vararg{AbstractHaloCollection,Nsrc}) where {F,Nsrc}
    foreach(s -> _check_same_fields(dest, s), src)
    foreach_field!(dest, src...) do fields                               # (dest, sources...) of one field
        map!(f, fields...)
    end
    return dest
end

function Base.map(f, src::Vararg{AbstractSingleHaloArray,Nsrc}) where {Nsrc}
    dest = similar(src[1])
    map!(f, dest, src...)
    return dest
end

# ---- AbstractHaloCollection helpers -----------------------------------
# _first_field(c): the reference field used for geometry queries
# _fields(c):      all fields as a tuple

# ---- spatial geometry of the fields -----------------------------------
# Uniform across single halo arrays and collections: `_geometry_field` picks
# the reference field, and the `_spatial_*` accessors forward to it.
# Collections read their spatial dimension straight
# from the type parameter (AbstractHaloCollection{T,N,S}).
@inline _geometry_field(a::AbstractSingleHaloArray) = a
@inline _geometry_field(c::AbstractHaloCollection) = _geometry_field(_first_field(c))   # down to a leaf

@inline _spatial_ndims(x) = ndims(_geometry_field(x))
# A single array: its grid dimensions, the field axes left out. The cell loops
# (ranges, colours, faces, windows) are built from these.
@inline _spatial_ndims(x::AbstractSingleHaloArray) = length(halo_width(x))
@inline _spatial_interior_range(x::AbstractSingleHaloArray) = _grid_part(interior_range(x), field_axes(x))
@inline _spatial_block_origin(x::AbstractSingleHaloArray, tile) = _grid_part(_block_origin(x, tile), field_axes(x))
@inline _spatial_block_origin(x, tile) = _spatial_block_origin(_geometry_field(x), tile)
@inline _spatial_ndims(::AbstractHaloCollection{T,N,S}) where {T,N,S} = S
@inline _spatial_interior_range(x) = interior_range(_geometry_field(x))
@inline _spatial_interior_size(x)  = interior_size(_geometry_field(x))
@inline _spatial_global_size(x)    = _global_size(_geometry_field(x))
@inline _spatial_storage_size(x)   = storage_size(_geometry_field(x))
@inline _spatial_axes(x)           = axes(_geometry_field(x))

# ---- collection shape / axes -------------------------------------------
# Every size/axes query on a collection is its one field axis (all leaf fields,
# `n_field`) followed by the shared spatial geometry of the fields.
@inline n_field(c::AbstractHaloCollection) = _count_leaves(_fields(c))
@inline _count_leaves(::Tuple{Vararg{AbstractSingleHaloArray,N}}) where {N} = N
@inline _count_leaves(fields::Tuple) = _static_mapreduce(_leaf_count, +, fields)
@inline _leaf_count(::AbstractSingleHaloArray) = 1
@inline _leaf_count(c::AbstractHaloCollection) = n_field(c)
@inline interior_size(c::AbstractHaloCollection) = (n_field(c), _spatial_interior_size(c)...)
@inline _global_size(c::AbstractHaloCollection)  = (n_field(c), _spatial_global_size(c)...)
@inline storage_size(c::AbstractHaloCollection)  = (n_field(c), _spatial_storage_size(c)...)
@inline Base.size(c::AbstractHaloCollection) = _global_size(c)
@inline Base.axes(c::AbstractHaloCollection) = (Base.OneTo(n_field(c)), _spatial_axes(c)...)
@inline Base.eachindex(c::AbstractHaloCollection) = CartesianIndices(axes(c))

# ---- whole-collection data ops via the field container -------------------
# _map_fields(g, c): apply g to every field and rebuild the same kind of
# collection.
# _check_same_fields(dest, src): layout compatibility for copyto!.

Base.copy(c::AbstractHaloCollection)    = _map_fields(copy, c)
Base.similar(c::AbstractHaloCollection) = _map_fields(similar, c)
Base.similar(c::AbstractHaloCollection, ::Type{T}) where {T} = _map_fields(a -> similar(a, T), c)

# Any pair of collections (a Float32 copy of a Float64 state included).
function Base.copyto!(dest::AbstractHaloCollection, src::AbstractHaloCollection)
    _check_same_fields(dest, src)
    _static_map(copyto!, _fields(dest), _fields(src))    # (a loop over fields of different types allocates)
    return dest
end

@inline halo_backend(mha::AbstractHaloCollection) = halo_backend(_first_field(mha))
@inline halo_width(mha::AbstractHaloCollection)   = halo_width(_first_field(mha))
@inline _storage_halo_width(mha::AbstractHaloCollection) = _storage_halo_width(_first_field(mha))
@inline field_axes(mha::AbstractHaloCollection) = field_axes(_first_field(mha))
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
# generated method (for any number of fields).
function foreach_field!(f!::F, mha::AbstractHaloCollection) where {F}
    _foreach_unrolled(f!, _fields(mha))
    return nothing
end
# Several collections in step: `f!` gets the tuple of their fields at one position.
function foreach_field!(f!::F, mha::AbstractHaloCollection, others::Vararg{AbstractHaloCollection,N}) where {F,N}
    _static_map(_AsTuple(f!), _fields(mha), map(_fields, others)...)
    return nothing
end
@inline _foreach_unrolled(f!::F, fields::Tuple) where {F} = (_static_map(f!, fields); nothing)

# ---- walks over the fields --------------------------------------------------
# A field tuple is heterogeneous (boundary conditions and element types are
# type parameters) and holds up to `MAX_FIELDS` = 32 arrays. Base's `map` on a
# tuple is specialised only below 32 elements (at 32 a broadcast on a collection
# allocates 36 kB), and `ntuple(i -> f(a[i]), Val(N))` allocates or not
# depending on what was compiled before (16 B per field in `fill!`). So the map
# over the fields is the one generated function here: one call per field, with
# the position as a literal. The reduction is a plain recursion on the tail.

# The values of a field container as a tuple.
@inline _field_tuple(nt::NamedTuple) = Tuple(nt)

# `(f(a[1], b[1], ...), f(a[2], b[2], ...), ...)` for tuples of one length.
@generated function _static_map(f::F, a::Tuple{Vararg{Any,N}}, others::Vararg{Tuple{Vararg{Any,N}},M}) where {F,N,M}
    return quote
        Base.@_inline_meta
        Base.@_propagate_inbounds_meta
        Base.Cartesian.@ntuple $N i -> f(a[i], (Base.Cartesian.@ntuple $M m -> others[m][i])...)
    end
end
@inline _static_map(f::F, nt::NamedTuple{names}) where {F,names} = NamedTuple{names}(_static_map(f, _field_tuple(nt)))
# two field tuples that do not match: the broadcast rejects a length mismatch
@inline _static_map(f::F, a, b) where {F} = f.(a, b)

# `op(op(f(t[1]), f(t[2])), ...)`, left to right.
@inline _static_mapreduce(f::F, op::OP, t::Tuple) where {F,OP} = _fold(f, op, f(first(t)), Base.tail(t))
_static_mapreduce(f, op, ::Tuple{}) = throw(ArgumentError("reducing over an empty field tuple"))
@inline _fold(f::F, op::OP, acc, ::Tuple{}) where {F,OP} = acc
@inline _fold(f::F, op::OP, acc, t::Tuple) where {F,OP} = _fold(f, op, op(acc, f(first(t))), Base.tail(t))

# One step of a walk over several collections at once: `f` gets the tuple of
# their fields at one position (a closure with a splatted argument allocates).
struct _AsTuple{F}
    f::F
end
@inline (g::_AsTuple)(xs::Vararg{Any,N}) where {N} = g.f(xs)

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

