# ------------------------------------------------------------------------------
# Thread-execution backends
#
# A `ThreadBackend` selects *how* per-tile work is dispatched across threads.
# This is orthogonal to `halo_backend` (which describes the storage and
# communication layout): a single `ThreadedHaloArray` carries both.
#
# The entire interface is two operations over the tile index range:
#   tile_foreach(backend, f, itr)            — parallel `foreach`
#   tile_mapreduce(backend, f, op, itr)      — parallel `mapreduce`
#
# Users can add a backend simply by defining these two methods for a new
# `<:ThreadBackend`; nothing else in the package needs to change.
# ------------------------------------------------------------------------------

"""
    ThreadBackend

Supertype for the thread-execution backends of a [`ThreadedHaloArray`](@ref) —
*how* per-tile work is dispatched across threads (orthogonal to `halo_backend`,
which is *where* data lives). Built-ins: [`ThreadsBackend`](@ref) (Base tasks, the
default), [`SerialBackend`](@ref) and [`PolyesterBackend`](@ref) (needs `using
Polyester`). Add your own by defining `tile_foreach(backend, f, itr)` and
`tile_mapreduce(backend, f, op, itr)` ([`tile_foreach`](@ref),
[`tile_mapreduce`](@ref)) for a new subtype.
"""
abstract type ThreadBackend end

"""
    ThreadsBackend()

Dispatch per-tile work as Base tasks (`Threads.@spawn`); no extra package. The
default backend. The tiles are split into one contiguous chunk per thread; all
chunks but the first are spawned and the calling thread works on the first one
meanwhile, so every chunk runs at once. Tasks compose with other Julia tasks,
so it is safe inside other parallel code (unlike [`PolyesterBackend`](@ref)).
"""
struct ThreadsBackend <: ThreadBackend end

"""
    SerialBackend()

Run per-tile work serially, on the calling thread. Useful for debugging data
races and for deterministic, single-threaded runs.
"""
struct SerialBackend <: ThreadBackend end

"""
    PolyesterBackend()

Dispatch per-tile work with Polyester's `@batch` (low task-spawn overhead).
Requires `using Polyester`; the methods live in the `HaloArraysPolyesterExt`
package extension.
"""
struct PolyesterBackend <: ThreadBackend end

"""
    tile_foreach(f, u)
    tile_foreach(backend, f, itr)

Apply the per-tile kernel `f(tile_id)` to every tile of `u`, using `u`'s own
tile driver: inline on a single-block array (Local/MPI: one tile), across
`thread_backend(u)` on a [`ThreadedHaloArray`](@ref):

```julia
tile_foreach(u) do tile
    s = tile_parent(u, tile)
    # per-tile work; touch only this tile — tiles may run concurrently
end
```

`u` may be a collection ([`MultiHaloArray`](@ref)):
its fields share one decomposition, so the kernel runs once per tile and reads
every field of that tile through `tile_parent(u, tile)`.

The backend form applies `f` to every element of `itr` in parallel, according
to `backend`. It is the method a new [`ThreadBackend`](@ref) defines.
"""
function tile_foreach end

"""
    tile_mapreduce(f, op, u)
    tile_mapreduce(backend, f, op, itr)

Reduce `f(tile_id)` over the tiles of `u` with `op`, using `u`'s own tile
driver: `tile_mapreduce(+, u) do tile … end`.

The backend form is a parallel `mapreduce(f, op, itr)` according to `backend`,
and the method a new [`ThreadBackend`](@ref) defines. `itr` must be non-empty
(in this package there is always at least one tile).
"""
function tile_mapreduce end

# Array-level forms: public face of the `_foreach_tile`/`_mapreduce_tile` tile
# drivers (abstract_haloarray.jl), so user kernels get the same dispatch as the
# package's own per-tile operations without naming the backend.
@inline tile_foreach(f::Function, u::HaloArrayField) = _foreach_tile(f, u)
@inline tile_mapreduce(f::Function, op, u::HaloArrayField) = _mapreduce_tile(f, op, u)

# --- chunking shared by the task-based backends (Base here, Polyester ext) -----
# At most one contiguous chunk of tiles per thread, every chunk non-empty.
@inline _single_thread(itr) = min(length(itr), Threads.nthreads()) <= 1
@inline function _chunking(itr)
    n   = length(itr)
    len = cld(n, min(n, Threads.nthreads()))
    return len, cld(n, len)
end
# Chunk `c` of an indexable `itr`; a view of a range is a range, so this
# allocates nothing for the `1:tile_count` the package passes.
@inline function _chunk(itr, c::Int, len::Int)
    lo = first(eachindex(itr)) + (c - 1) * len
    hi = min(lo + len - 1, last(eachindex(itr)))
    return view(itr, lo:hi)
end
@inline _reduce_chunk(f::F, op::OP, itr, c::Int, len::Int) where {F,OP} =
    mapreduce(f, op, _chunk(itr, c, len))

# --- Base threads (default) -------------------------------------------------------
# Chunks 2..n are spawned (held in a tuple: no vector to allocate), the calling
# thread works on chunk 1 meanwhile, then waits; reductions combine the chunk
# results in order, so a non-commutative `op` sees the tiles in order. The
# remaining allocations are the tasks themselves (≈6 per spawned task).
# `f::F, op::OP` force specialisation: `f` is only passed on here, never called.
function tile_foreach(::ThreadsBackend, f::F, itr::AbstractVector) where {F}
    _single_thread(itr) && (foreach(f, itr); return nothing)
    len, nchunks = _chunking(itr)
    tasks = ntuple(nchunks - 1) do c
        Threads.@spawn foreach(f, _chunk(itr, c + 1, len))
    end
    foreach(f, _chunk(itr, 1, len))
    foreach(wait, tasks)
    return nothing
end
function tile_mapreduce(::ThreadsBackend, f::F, op::OP, itr::AbstractVector) where {F,OP}
    _single_thread(itr) && return mapreduce(f, op, itr)
    len, nchunks = _chunking(itr)
    R = Base.promote_op(_reduce_chunk, F, OP, typeof(itr), Int, Int)
    tasks = ntuple(nchunks - 1) do c
        Threads.@spawn _reduce_chunk(f, op, itr, c + 1, len)
    end
    acc = _reduce_chunk(f, op, itr, 1, len)
    for t in tasks
        acc = op(acc, _fetch_as(t, R))
    end
    return acc
end
# `fetch` returns `Any`; assert the inferred chunk type when it is concrete, so
# sum/norm/dot stay type-stable (a union-typed result is combined as is).
@inline _fetch_as(t, ::Type{R}) where {R} = isconcretetype(R) ? fetch(t)::R : fetch(t)
# Tiles that cannot be indexed: collect them first.
tile_foreach(b::ThreadsBackend, f::F, itr) where {F} =
    tile_foreach(b, f, collect(itr))
tile_mapreduce(b::ThreadsBackend, f::F, op::OP, itr) where {F,OP} =
    tile_mapreduce(b, f, op, collect(itr))

# --- Serial -------------------------------------------------------------------
@inline tile_foreach(::SerialBackend, f, itr) = (foreach(f, itr); nothing)
@inline tile_mapreduce(::SerialBackend, f, op, itr) = mapreduce(f, op, itr)

# --- availability check (used at construction for a friendly early error) -----
_require_thread_backend(::ThreadBackend) = nothing
function _require_thread_backend(::PolyesterBackend)
    if isnothing(Base.get_extension(@__MODULE__, :HaloArraysPolyesterExt))
        throw(ArgumentError(
            "PolyesterBackend requires loading Polyester first (`using Polyester`); " *
            "its tile_foreach/tile_mapreduce methods live in the " *
            "HaloArraysPolyesterExt package extension."))
    end
    return nothing
end

# How the loops over one storage (a `LocalHaloArray`, the block of one MPI rank)
# are run: its cells in `count` chunks along the last grid dimension, on
# `backend`. One chunk is the whole block, run on the calling thread.
struct _LoopChunks{B<:ThreadBackend}
    count::Int
    backend::B
    function _LoopChunks(count::Integer, backend::B) where {B<:ThreadBackend}
        count >= 1 || throw(ArgumentError("chunks must be at least 1, got $count"))
        _require_thread_backend(backend)
        return new{B}(Int(count), backend)
    end
end
_LoopChunks() = _LoopChunks(1, ThreadsBackend())
Base.show(io::IO, loop::_LoopChunks) = print(io, loop.count, " chunks on ", loop.backend)
