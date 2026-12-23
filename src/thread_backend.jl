# ------------------------------------------------------------------------------
# Thread-execution backends
#
# A `ThreadBackend` selects *how* the chunks of a block are dispatched across
# threads, whatever the kind of array (local or on MPI ranks).
#
# The entire interface is two operations over an index range:
#   foreach_chunk(backend, f, itr)            — parallel `foreach`
#   mapreduce_chunk(backend, f, op, itr)      — parallel `mapreduce`
#
# Users can add a backend simply by defining these two methods for a new
# `<:ThreadBackend`; nothing else in the package needs to change.
# ------------------------------------------------------------------------------

"""
    ThreadBackend

Supertype for the thread-execution backends of an array built with `chunks=`:
*how* the chunks are dispatched across threads. Built-ins: [`SerialBackend`](@ref) (the default),
[`ThreadsBackend`](@ref) (Base tasks) and [`PolyesterBackend`](@ref) (needs `using
Polyester`). Add your own by defining
[`HaloArrays.foreach_chunk`](@ref)`(backend, f, itr)` and
[`HaloArrays.mapreduce_chunk`](@ref)`(backend, f, op, itr)` for a new subtype.
"""
abstract type ThreadBackend end

"""
    ThreadsBackend()

Run the chunks of an array as Base tasks (`Threads.@spawn`); no extra package.
They are split into one contiguous group per thread; all groups but the first
are spawned and the calling thread works on the first one meanwhile, so every
group runs at once. Tasks compose with other Julia tasks,
so it is safe inside other parallel code (unlike [`PolyesterBackend`](@ref)).
"""
struct ThreadsBackend <: ThreadBackend end

"""
    SerialBackend()

Run the chunks of an array one after the other, on the calling thread: the
default. Also useful for debugging data races and for deterministic runs.
"""
struct SerialBackend <: ThreadBackend end

"""
    PolyesterBackend()

Run the chunks of an array with Polyester's `@batch` (low task-spawn overhead).
Requires `using Polyester`; the methods live in the `HaloArraysPolyesterExt`
package extension.
"""
struct PolyesterBackend <: ThreadBackend end

"""
    HaloArrays.foreach_chunk(backend, f, itr)

Apply `f` to every element of `itr`, the chunk numbers `1:n` of a block, in
parallel according to `backend`. With [`mapreduce_chunk`](@ref HaloArrays.mapreduce_chunk)
it is the whole interface of a [`ThreadBackend`](@ref): a new backend defines
these two methods. Not exported.
"""
function foreach_chunk end

"""
    HaloArrays.mapreduce_chunk(backend, f, op, itr)

A parallel `mapreduce(f, op, itr)` over the chunk numbers `itr = 1:n`,
according to `backend`; the partial results are combined in order, and `n ≥ 1`.
The second method a new [`ThreadBackend`](@ref) defines. Not exported.
"""
function mapreduce_chunk end

# --- grouping shared by the task-based backends (Base here, Polyester ext) -----
# The chunk numbers are split into at most one contiguous group per thread,
# every group non-empty.
@inline _single_thread(itr) = min(length(itr), Threads.nthreads()) <= 1
@inline function _grouping(itr)
    n   = length(itr)
    len = cld(n, min(n, Threads.nthreads()))
    return len, cld(n, len)
end
# Group `c` of `itr`; a view of a range is a range, so this
# allocates nothing for the `1:count` the package passes.
@inline function _group(itr, c::Int, len::Int)
    lo = first(eachindex(itr)) + (c - 1) * len
    hi = min(lo + len - 1, last(eachindex(itr)))
    return view(itr, lo:hi)
end
@inline _reduce_group(f::F, op::OP, itr, c::Int, len::Int) where {F,OP} =
    mapreduce(f, op, _group(itr, c, len))

# --- Base threads --------------------------------------------------------------
# Groups 2..n are spawned (held in a tuple: no vector to allocate), the calling
# thread works on group 1 meanwhile, then waits; reductions combine the group
# results in order, so a non-commutative `op` sees the items in order. The
# remaining allocations are the tasks themselves (≈6 per spawned task).
# `f::F, op::OP` force specialisation: `f` is only passed on here, never called.
function foreach_chunk(::ThreadsBackend, f::F, itr::AbstractVector) where {F}
    _single_thread(itr) && (foreach(f, itr); return nothing)
    len, ngroups = _grouping(itr)
    tasks = ntuple(ngroups - 1) do c
        Threads.@spawn foreach(f, _group(itr, c + 1, len))
    end
    foreach(f, _group(itr, 1, len))
    foreach(wait, tasks)
    return nothing
end
function mapreduce_chunk(::ThreadsBackend, f::F, op::OP, itr::AbstractVector) where {F,OP}
    _single_thread(itr) && return mapreduce(f, op, itr)
    len, ngroups = _grouping(itr)
    R = Base.promote_op(_reduce_group, F, OP, typeof(itr), Int, Int)
    tasks = ntuple(ngroups - 1) do c
        Threads.@spawn _reduce_group(f, op, itr, c + 1, len)
    end
    acc = _reduce_group(f, op, itr, 1, len)
    for t in tasks
        acc = op(acc, _fetch_as(t, R))
    end
    return acc
end
# `fetch` returns `Any`; assert the inferred chunk type when it is concrete, so
# sum/norm/dot stay type-stable (a union-typed result is combined as is).
@inline _fetch_as(t, ::Type{R}) where {R} = isconcretetype(R) ? fetch(t)::R : fetch(t)

# --- Serial -------------------------------------------------------------------
@inline foreach_chunk(::SerialBackend, f, itr) = (foreach(f, itr); nothing)
@inline mapreduce_chunk(::SerialBackend, f, op, itr) = mapreduce(f, op, itr)

# --- availability check (used at construction for a friendly early error) -----
_require_thread_backend(::ThreadBackend) = nothing
function _require_thread_backend(::PolyesterBackend)
    if isnothing(Base.get_extension(@__MODULE__, :HaloArraysPolyesterExt))
        throw(ArgumentError(
            "PolyesterBackend requires loading Polyester first (`using Polyester`); " *
            "its foreach_chunk/mapreduce_chunk methods live in the " *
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
_LoopChunks() = _LoopChunks(1, SerialBackend())
# The one place the chunks are run: `f(b)` for each chunk number `b`.
@inline _foreach_chunk(f::F, loop::_LoopChunks) where {F} = foreach_chunk(loop.backend, f, 1:loop.count)
@inline _mapreduce_chunk(f::F, op::OP, loop::_LoopChunks) where {F,OP} = mapreduce_chunk(loop.backend, f, op, 1:loop.count)
# The chunks a storage can run. Host memory: as asked. A device array (the
# KernelAbstractions extension) is one chunk: a chunk there is one more kernel
# launch, not a thread, and launches from several tasks are not ordered.
@inline _storage_loop(data, loop::_LoopChunks) = loop
_check_chunk_storage(loop::_LoopChunks, data) = _storage_loop(data, loop).count == loop.count || throw(ArgumentError(
    "chunks = $(loop.count) on $(nameof(typeof(data))) storage: a device array runs as one chunk"))
Base.show(io::IO, loop::_LoopChunks) = print(io, loop.count, " chunks on ", loop.backend)
