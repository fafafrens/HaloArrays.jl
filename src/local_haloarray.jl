"""
    LocalHaloArray(T, owned_dims, halo; boundary_condition=:repeating, storage=zeros,
                   leading_axes=(), trailing_axes=(), chunks=1, thread_backend=SerialBackend())
    LocalHaloArray(data::AbstractArray, halo, boundary_condition; leading_axes=(), trailing_axes=(),
                   chunks=1, thread_backend=SerialBackend())

A single-process halo array: a plain array padded with `halo` ghost cells on
every side of the `owned_dims` interior, carrying the boundary condition to
apply when the halo is refreshed.

This is the simplest backend: one block of storage, no MPI. Logical indexing, `axes`,
and `eachindex` address the interior cells only; the ghost padding is hidden.

# Arguments
- `T`: element type (defaults to `Float64` if omitted).
- `owned_dims::NTuple{N,Int}`: size of the interior region.
- `halo`: ghost-cell width on each side: one number for every dimension, or a
  tuple with one width per dimension, `(2, 1, 0)`. A dimension of width 0 has
  no ghost cells: nothing is filled along it and its boundary condition is
  not used.
- `boundary_condition`: how ghosts are filled by [`synchronize_halo!`](@ref) /
  [`boundary_condition!`](@ref). A symbol (`:periodic`, `:repeating`,
  `:reflecting`, `:antireflecting`), a boundary-condition instance, or a
  per-dimension tuple of `(left, right)` pairs. See [`Periodic`](@ref) etc.
- `storage`: the allocator for the padded block, called as
  `storage(T, sizes...)`. `zeros` by default; `CUDA.zeros` / `Metal.zeros`
  places the array on a device.
- `chunks`: in how many pieces the loops over the block run, 1 by default (the
  calling thread). With `chunks = n` the cells are cut into `n` contiguous
  pieces along the last grid dimension and [`foreach_block`](@ref),
  [`mapreduce_block`](@ref), the reductions and the bulk operations run one
  piece per block, on `thread_backend`. The storage, the ghosts and
  [`synchronize_halo!`](@ref) are those of one block. The chunks share that
  storage: a kernel that writes cells other than the one it visits (a face
  scatter), or that reads cells it also writes (an in-place stencil), must run
  colour by colour. At most one chunk per row of cells along that dimension.
- `thread_backend`: the [`ThreadBackend`](@ref) the chunks run on.
  `SerialBackend()` by default, the chunks one after the other on the calling
  thread: pass `ThreadsBackend()` or `PolyesterBackend()` to run them on threads.

# Examples
```julia
u = LocalHaloArray(Float64, (64, 64), 1; boundary_condition=:periodic)
t = LocalHaloArray(Float64, (512, 512), 1; boundary_condition=:periodic,
                   chunks=Threads.nthreads(), thread_backend=ThreadsBackend())
interior_view(u) .= 1.0      # write the interior cells
synchronize_halo!(u)         # fill ghost cells from the boundary condition
g = LocalHaloArray(Float32, (64, 64), 1; boundary_condition=:periodic, storage=Metal.zeros)
```

See also [`HaloArray`](@ref) (MPI),
[`interior_view`](@ref), [`interior_range`](@ref).
"""
mutable struct LocalHaloArray{T,N,A,Halo,Axes,BCondition,L} <: AbstractSingleHaloArray{T,N}
    data::A
    boundary_condition::BCondition   # one pair per storage dimension (none along a field axis)
    loop::L                          # how loops over the block are run: chunks of its cells, thread backend
end

# One process: always active, no communicator.
@inline is_active(::LocalHaloArray) = true
@inline communicator(::LocalHaloArray) = nothing

# `halo` and `boundary_condition` list the grid dimensions; the field axes
# are the first `NL` and the last `NT` dimensions of `data`.
function LocalHaloArray(data::AbstractArray, halo::_HaloSpec, boundary_condition;
        leading_axes=(), trailing_axes=(), chunks::Integer=1, thread_backend::ThreadBackend=SerialBackend())
    return _local_haloarray(data, halo, boundary_condition, _axis_lengths(leading_axes), _axis_lengths(trailing_axes),
                            _LoopChunks(chunks, thread_backend))
end
function _local_haloarray(data::AbstractArray{T,N}, halo::_HaloSpec, boundary_condition,
        leading::NTuple{NL,Int}, trailing::NTuple{NT,Int}, loop=_LoopChunks()) where {T,N,NL,NT}
    field_axes = (leading, trailing)
    widths = _require_nonnegative_widths(_halo_widths(halo, Val(N - NL - NT)))
    _check_field_axes(size(data), field_axes)
    bc = _with_field_axes(normalize_boundary_condition(boundary_condition, N - NL - NT), field_axes, (NoBoundaryCondition(), NoBoundaryCondition()))
    _check_periodic_extent(size(data), _with_field_axes(widths, field_axes, 0), bc)
    _check_chunk_rows(loop, size(data), widths, field_axes)
    _check_chunk_storage(loop, data)
    return LocalHaloArray{T,N,typeof(data),widths,field_axes,typeof(bc),typeof(loop)}(data, bc, loop)
end

# Every chunk holds at least one row of cells along the last grid dimension
# (a reduction without a neutral element has nothing to return on an empty one).
function _check_chunk_rows(loop::_LoopChunks, storage_size::Tuple, widths::Tuple, field_axes)
    rows = last(_grid_part(storage_size, field_axes)) - 2 * last(widths)
    loop.count <= max(rows, 1) || throw(ArgumentError(   # one chunk is the whole block, also an empty one
        "chunks = $(loop.count) exceeds the $rows cells along the last grid dimension, where the block is cut"))
    return nothing
end

# The storage must have the declared lengths along its field axes.
function _check_field_axes(fullsize::NTuple{N,Int}, (leading, trailing)::Tuple{NTuple{NL,Int},NTuple{NT,Int}}) where {N,NL,NT}
    _require_positive_lengths(leading); _require_positive_lengths(trailing)
    (fullsize[1:NL] == leading && fullsize[N-NT+1:N] == trailing) || throw(DimensionMismatch(
        "storage of size $fullsize does not have the field axes leading $leading, trailing $trailing"))
    return nothing
end

# A periodic ghost slab is a copy of the opposite interior edge, `halo[d]` wide:
# with fewer interior cells than that the "edge" reaches into the ghosts and
# the fill reads what it writes. Reject the geometry rather than fill garbage.
function _check_periodic_extent(fullsize::NTuple{N,Int}, halo::NTuple{N,Int}, bc) where {N}
    for d in 1:N
        (bc[d][1] isa Periodic || bc[d][2] isa Periodic) || continue
        interior = fullsize[d] - 2halo[d]
        interior >= halo[d] || throw(ArgumentError(
            "periodic dimension $d has $interior interior cells, fewer than the halo width $(halo[d])"))
    end
    return nothing
end

function LocalHaloArray(::Type{T}, owned_dims::NTuple{N,<:Integer}, halo::_HaloSpec;
        boundary_condition=:repeating, storage=zeros, leading_axes=(), trailing_axes=(),
        chunks::Integer=1, thread_backend::ThreadBackend=SerialBackend()) where {T,N}
    field_axes = (_require_positive_lengths(_axis_lengths(leading_axes)), _require_positive_lengths(_axis_lengths(trailing_axes)))
    widths = _halo_widths(halo, Val(N))
    data = _padded_storage(storage, T, (field_axes[1]..., map(Int, owned_dims)..., field_axes[2]...), _with_field_axes(widths, field_axes, 0))
    return _local_haloarray(data, widths, boundary_condition, field_axes..., _LoopChunks(chunks, thread_backend))
end

LocalHaloArray(owned_dims::NTuple{N,<:Integer}, halo::_HaloSpec; kwargs...) where {N} =
    LocalHaloArray(Float64, owned_dims, halo; kwargs...)

is_root(::LocalHaloArray; root::Integer=0) = (root == 0)

@inline halo_width(::Type{<:LocalHaloArray{T,N,A,Halo}}) where {T,N,A,Halo} = Halo
@inline field_axes(::Type{<:LocalHaloArray{T,N,A,Halo,Axes}}) where {T,N,A,Halo,Axes} = Axes

# ---- the single-block kinds: one storage block per process ------------
# LocalHaloArray and HaloArray differ in their topology (none / MPI) and in
# nothing else about the block they hold: the view accessors, scalar indexing
# and `show` are written once on their supertype, `AbstractSingleHaloArray`
# (the broadcast styles likewise).

# One storage is copied once, ghosts included (not once per chunk).
function Base.copyto!(dest::AbstractSingleHaloArray, src::AbstractSingleHaloArray)
    _check_same_geometry(dest, src, "copyto!")
    copyto!(parent(dest), parent(src))
    return dest
end

"""
    thread_backend(u) -> ThreadBackend

The thread-execution backend that runs the chunks of a [`LocalHaloArray`](@ref)
or a [`HaloArray`](@ref) (`chunks=`, `thread_backend=` at construction;
`SerialBackend()` by default). A collection has that of its fields (they share one).
"""
@inline thread_backend(u::AbstractSingleHaloArray) = u.loop.backend
@inline thread_backend(c::AbstractHaloCollection) = thread_backend(_first_field(c))

# the block origin of a LocalHaloArray is the global origin (haloarray.jl)
@inline _block_origin(::LocalHaloArray{T,N}) where {T,N} = ntuple(_ -> 1, Val(N))

"""
    interior_view(u) -> view

A mutable view of `u`'s interior (ghost-free) cells. The usual way to read/write
initial data: `interior_view(u) .= ...`. See also [`interior_range`](@ref).
"""
@inline interior_view(halo::AbstractSingleHaloArray) = @views halo.data[interior_range(halo)...]

function Base.similar(halo::LocalHaloArray{T,N,A,Halo,Axes,BCondition}, ::Type{AA},
        dims::Dims{M}) where {T,N,A,Halo,Axes,BCondition,AA,M}
    M == N || throw(DimensionMismatch("LocalHaloArray similar dims must have $N dimensions"))
    fullsize = ntuple(i -> Int(dims[i]) + 2 * _storage_halo_width(halo, i), Val(N))
    data = similar(parent(halo), AA, fullsize)
    return _like(halo, data, halo.boundary_condition)
end
# Another array with the layout of `halo` (halo widths, field axes) on the given
# storage; the boundary conditions are per storage dimension, as stored.
function _like(halo::LocalHaloArray{T,N,A,Halo,Axes}, data::AbstractArray{S,N}, bc, loop=halo.loop) where {T,N,A,Halo,Axes,S}
    _check_field_axes(size(data), Axes)
    _check_periodic_extent(size(data), _storage_halo_width(halo), bc)
    _check_chunk_storage(loop, data)
    return LocalHaloArray{S,N,typeof(data),Halo,Axes,typeof(bc),typeof(loop)}(data, bc, loop)
end

global_to_storage_index(halo::LocalHaloArray, global_idx::NTuple{N,<:Integer}) where {N} =
    all(i -> 1 <= global_idx[i] <= interior_size(halo, i), 1:N) ? ntuple(i -> global_idx[i] + _storage_halo_width(halo, i), Val(N)) : nothing
Base.size(halo::LocalHaloArray) = interior_size(halo)   # one block: the whole grid

# Scalar indexing by GLOBAL index on the single-block kinds. The explicit
# `nothing` check narrows the Union return before the splat (without it every
# access allocated 80 bytes through a boxed splat). An index this process does
# not hold is a BoundsError on a LocalHaloArray; on an MPI HaloArray, whose
# scalar indexing is for diagnostics only (a global index is held by one rank),
# an ArgumentError naming the rank-local semantics.
@inline function _storage_index(halo::AbstractSingleHaloArray, I)
    idx = _check_global_scalar_indices(halo, I)
    storage_idx = global_to_storage_index(halo, idx)
    storage_idx === nothing && _not_owned(halo, idx)
    return storage_idx
end
_not_owned(halo::LocalHaloArray, idx) = throw(BoundsError(halo, idx))
_not_owned(::HaloArray, idx) = throw(ArgumentError(
    "Global index $idx is not in this MPI rank's interior region; HaloArray scalar indexing is local-only."))
# One `@warn` site per operation: `maxlog` counts per source location, so a
# shared site would warn for the first of the two and never for the other.
_index_note(::LocalHaloArray, ::Val) = nothing
_index_note(::HaloArray, ::Val{:getindex}) =
    @warn "Global scalar getindex on HaloArray is local-only (diagnostics only, not for hot loops)." maxlog=1
_index_note(::HaloArray, ::Val{:setindex!}) =
    @warn "Global scalar setindex! on HaloArray is local-only (diagnostics only, not for hot loops)." maxlog=1

function Base.getindex(halo::AbstractSingleHaloArray, I::Vararg{Integer})
    _index_note(halo, Val(:getindex))
    @inbounds return parent(halo)[_storage_index(halo, I)...]
end

function Base.setindex!(halo::AbstractSingleHaloArray, value, I::Vararg{Integer})
    _index_note(halo, Val(:setindex!))
    @inbounds parent(halo)[_storage_index(halo, I)...] = value
    return halo
end

_show_topology(io::IO, ::LocalHaloArray) = nothing
_show_topology(io::IO, u::HaloArray) = println(io, "  topology: ", u.topology)

function Base.show(io::IO, u::AbstractSingleHaloArray)
    println(io, nameof(typeof(u)), " of global size ", size(u), " (interior size: ", interior_size(u),
            ", storage size: ", storage_size(u), "), halo width: ", halo_width(u), _field_axes_note(u))
    println(io, "  eltype: ", eltype(u))
    _show_topology(io, u)
    println(io, "  boundary_condition: ", u.boundary_condition)
end

function Base.show(io::IO, mime::MIME"text/plain", u::AbstractSingleHaloArray)
    println(io, nameof(typeof(u)), " (storage size: ", storage_size(u), ", halo width: ", halo_width(u), _field_axes_note(u), ")")
    println(io, "  eltype: ", eltype(u))
    _show_topology(io, u)
    println(io, "  boundary_condition: ", u.boundary_condition)
    println(io, "  interior data preview:")
    show(io, mime, interior_view(u))
end
