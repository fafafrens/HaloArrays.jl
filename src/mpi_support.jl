# MPI-backed types and functions for HaloArray.
# Included from HaloArrays.jl after using MPI.

# ============================================================
# HaloCommState — MPI request bookkeeping
# ============================================================

# One `UnsafeMultiRequest` per direction, slot `tag_send(D, S)` per face: no
# per-request Julia object, so posting and waiting allocate nothing. The
# blocking exchange waits on all slots at once; the split exchange waits on
# one face's slot (an item of a multi-request is itself a waitable request),
# unpacking each face as it arrives. Both share the slots, since the blocking
# exchange completes before it returns. The buffers and requests are fields
# of the HaloArray, pinned with `GC.@preserve halo` around each MPI call.
struct HaloCommState
    recv_reqs::MPI.UnsafeMultiRequest
    send_reqs::MPI.UnsafeMultiRequest
end
HaloCommState(N::Int) = HaloCommState(MPI.UnsafeMultiRequest(2N), MPI.UnsafeMultiRequest(2N))

# ============================================================
# CartesianTopology constructors
# ============================================================

function inactive_cartesian_topology(dims::NTuple{N,<:Integer}) where {N}
    dims_int = ntuple(i -> Int(dims[i]), Val(N))
    neighbors = ntuple(_ -> (MPI.PROC_NULL, MPI.PROC_NULL), Val(N))
    cart_coords = ntuple(_ -> MPI.PROC_NULL, Val(N))
    CartesianTopology{N,MPI.Comm}(0, dims_int, MPI.PROC_NULL, cart_coords,
        neighbors, MPI.COMM_NULL, MPI.COMM_NULL,
        ntuple(_ -> false, Val(N)), false)
end

inactive_cartesian_topology(::Val{N}) where {N} =
    inactive_cartesian_topology(ntuple(_ -> 0, Val(N)))

function CartesianTopology(comm::MPI.Comm, dims::NTuple{N,<:Integer};
        periodic=ntuple(_ -> true, Val(N)), active::Bool=true) where {N}
    dims_int = ntuple(i -> Int(dims[i]), Val(N))
    (comm == MPI.COMM_NULL || !active) &&
        return inactive_cartesian_topology(dims_int)

    nprocs      = MPI.Comm_size(comm)
    dims_int    = MPI.Dims_create(nprocs, dims_int) |> Tuple
    cart_comm   = MPI.Cart_create(comm, dims_int; periodic=periodic, reorder=false)
    global_rank = MPI.Comm_rank(cart_comm)
    cart_coords = MPI.Cart_coords(cart_comm, global_rank) |> Tuple
    neighbors   = ntuple(Val(N)) do dim
        MPI.Cart_shift(cart_comm, dim-1, 1)
    end
    CartesianTopology{N,MPI.Comm}(nprocs, dims_int, global_rank, cart_coords,
        neighbors, comm, cart_comm, Tuple(periodic), true)
end

function CartesianTopology(comm::MPI.Comm, n_dimension::Integer;
        periodic=ntuple(_ -> true, Int(n_dimension)), active::Bool=true)
    CartesianTopology(comm, ntuple(_ -> 0, Int(n_dimension)); periodic=periodic, active=active)
end

# ============================================================
# HaloArray construction
# ============================================================

# `halo`, `topology` and the boundary conditions are those of the GRID; with
# field axes the storage has more dimensions, and the array keeps a topology
# and boundary conditions per storage dimension: along a field axis one rank,
# no neighbour, no ghosts and no boundary condition.
function build_haloarray_from_data(data::AbstractArray, halo::NTuple{G,Int},
        topology::CartesianTopology{G}, boundary_condition_raw;
        leading_axes=(), trailing_axes=(), chunks::Integer=1, thread_backend::ThreadBackend=SerialBackend()) where {G}
    field_axes = (_axis_lengths(leading_axes), _axis_lengths(trailing_axes))
    _require_nonnegative_widths(halo)
    _check_field_axes(size(data), field_axes)
    bc = _storage_boundary_condition(boundary_condition_raw, G, field_axes)
    return _haloarray(data, halo, field_axes, _storage_topology(topology, field_axes), bc, _LoopChunks(chunks, thread_backend))
end

# Everything per storage dimension but `halo`, the widths of the grid.
function _haloarray(data::AbstractArray{T,N}, halo::Tuple, field_axes, topology::CartesianTopology{N}, bc, loop=_LoopChunks()) where {T,N}
    storage_widths = _with_field_axes(halo, field_axes, 0)
    recv_bufs = make_face_buffers(ghost_view, data, storage_widths)
    send_bufs = make_face_buffers(edge_view, data, storage_widths)
    validate_boundary_condition(topology, bc)
    _check_exchange_extent(_grid_part(size(data), field_axes), halo, _grid_part(topology.neighbors, field_axes))
    _check_chunk_rows(loop, size(data), halo, field_axes)
    _check_chunk_storage(loop, data)
    comm_state = HaloCommState(N)
    HaloArray{T,N,typeof(data),halo,field_axes,typeof(recv_bufs),typeof(bc),
              typeof(topology),typeof(comm_state),typeof(loop)}(
        data, topology, comm_state, recv_bufs, send_bufs, bc, loop)
end

# A ghost slab filled by the exchange is a copy of the neighbour's interior
# edge, as wide as the halo: a block with fewer cells than that along an
# exchanged dimension would send its own ghosts. Refused here, as
# `_check_periodic_extent` does on one block.
function _check_exchange_extent(fullsize::NTuple{G,Int}, widths::NTuple{G,Int}, neighbors::NTuple{G,Any}) where {G}
    for d in 1:G
        any(!=(MPI.PROC_NULL), neighbors[d]) || continue
        interior = fullsize[d] - 2widths[d]
        interior >= widths[d] || throw(ArgumentError(
            "the block has $interior cells along dimension $d, fewer than the halo width $(widths[d]) " *
            "its neighbour reads: use larger blocks or fewer ranks along that dimension"))
    end
    return nothing
end

# Same layout, topology and widths as `u`, around other storage.
_like(u::HaloArray, data, bc, loop=u.loop) = _haloarray(data, halo_width(u), field_axes(u), u.topology, bc, loop)

_storage_topology(topology::CartesianTopology, ::Tuple{Tuple{},Tuple{}}) = topology
_storage_topology(t::CartesianTopology{G,C}, axes) where {G,C} =
    CartesianTopology{G + length(axes[1]) + length(axes[2]),C}(
        t.nprocs, _with_field_axes(t.dims, axes, 1), t.global_rank, _with_field_axes(t.cart_coords, axes, 0),
        _with_field_axes(t.neighbors, axes, (MPI.PROC_NULL, MPI.PROC_NULL)), t.comm, t.cart_comm,
        _with_field_axes(t.periodic_boundary_condition, axes, false), t.active)

# The topology of the grid again, for a field on the grid of such an array.
_grid_topology(topology::CartesianTopology, ::_NoFieldAxes) = topology
_grid_topology(t::CartesianTopology{N,C}, axes) where {N,C} =
    CartesianTopology{N - length(axes[1]) - length(axes[2]),C}(
        t.nprocs, _grid_part(t.dims, axes), t.global_rank, _grid_part(t.cart_coords, axes),
        _grid_part(t.neighbors, axes), t.comm, t.cart_comm,
        _grid_part(t.periodic_boundary_condition, axes), t.active)

# Three forms, like the other single kinds: wrap existing storage, allocate on
# a given topology, or allocate on a topology built over COMM_WORLD (periodic
# where the boundary condition is). `Float64` when the element type is omitted.
function HaloArray(data::AbstractArray, halo::_HaloSpec,
        topology::CartesianTopology{G}, boundary_condition; kwargs...) where {G}
    build_haloarray_from_data(data, _halo_widths(halo, Val(G)), topology, boundary_condition; kwargs...)
end

function HaloArray(::Type{T}, owned_dims::NTuple{N,<:Integer}, halo::_HaloSpec,
        topology::CartesianTopology{N};
        boundary_condition=:repeating, storage=zeros, leading_axes=(), trailing_axes=(), kwargs...) where {T,N}
    widths = _halo_widths(halo, Val(N))
    field_axes = (_require_positive_lengths(_axis_lengths(leading_axes)), _require_positive_lengths(_axis_lengths(trailing_axes)))
    data = _padded_storage(storage, T, (field_axes[1]..., map(Int, owned_dims)..., field_axes[2]...), _with_field_axes(widths, field_axes, 0))
    build_haloarray_from_data(data, widths, topology, boundary_condition; leading_axes, trailing_axes, kwargs...)
end

function HaloArray(::Type{T}, owned_dims::NTuple{N,<:Integer}, halo::_HaloSpec;
        boundary_condition=:repeating, kwargs...) where {T,N}
    MPI.Initialized() || MPI.Init()
    bc       = normalize_boundary_condition(boundary_condition, N)
    topology = CartesianTopology(MPI.COMM_WORLD, ntuple(_ -> 0, Val(N)); periodic=infer_periodicity(bc))
    HaloArray(T, owned_dims, halo, topology; boundary_condition=bc, kwargs...)
end

HaloArray(owned_dims::NTuple{N,<:Integer}, halo::_HaloSpec, args...; kwargs...) where {N} =
    HaloArray(Float64, owned_dims, halo, args...; kwargs...)

function HaloArray{T,N,arraytype,Halo}(::UndefInitializer,
        boundary_condition) where {T,N,arraytype<:AbstractArray{T,N},Halo}
    data       = arraytype(undef, ntuple(d -> 2*Halo[d], Val(N))...)
    topology   = inactive_cartesian_topology(Val(N))
    comm_state = HaloCommState(N)
    recv_bufs  = make_face_buffers(ghost_view, data, Halo)
    send_bufs  = make_face_buffers(edge_view, data, Halo)
    bc = normalize_boundary_condition(boundary_condition, N)
    loop = _LoopChunks()
    HaloArray{T,N,typeof(data),Halo,((), ()),typeof(recv_bufs),typeof(bc),
              typeof(topology),typeof(comm_state),typeof(loop)}(
        data, topology, comm_state, recv_bufs, send_bufs, bc, loop)
end

# The global size is shared out over the ranks.
function _owned_dims(halo::HaloArray{T,N}, dims::Dims{N}) where {T,N}
    grid = is_active(halo) ? halo.topology.dims : ntuple(_ -> 1, Val(N))
    all(iszero, dims .% grid) ||
        throw(DimensionMismatch("HaloArray global similar dims $dims are not divisible by topology dims $grid"))
    return dims .÷ grid
end


# ============================================================
# Halo exchange
#
# Four per-face steps, each a `(halo, Side, Dim)` method that `_foreach_face`
# (haloarray.jl: a compile-time-unrolled, closure-free recursion) applies to
# every face, so Side/Dim are static and the views specialise. Messages are
# tagged by the sender's face, `tag_send(D, S)`, which is also the face's
# request slot; the receive tag is the neighbour's send tag. The pack pass
# runs before any post: on GPU storage the sends read device memory
# directly, and only an explicit device synchronization orders them after
# the pack kernels (`_device_synchronize`, a no-op on CPU).
# ============================================================

# Whether face (s, d) has a neighbour rank (periodic faces do: the topology
# wraps them); the complement is a physical boundary.
@inline _has_neighbor(halo::HaloArray, ::Side{S}, ::Dim{D}) where {S,D} =
    halo.topology.neighbors[D][S] != MPI.PROC_NULL

# Whether face (s, d) takes part in the exchange: it has a neighbour rank and
# ghost cells to fill. A dimension of halo width 0 has none, so its faces post
# no message at all (the width is a constant of the array type: the four steps
# below compile to nothing for such a face).
@inline _exchanges_face(halo::HaloArray, s::Side, d::Dim{D}) where {D} =
    _storage_halo_width(halo, D) > 0 && _has_neighbor(halo, s, d)

# edge slab → send buffer / recv buffer → ghost slab (`_copy_slab!`: a kernel
# on GPU storage)
@inline function _pack_face!(halo, s::Side{S}, d::Dim{D}) where {S,D}
    _exchanges_face(halo, s, d) || return nothing
    _copy_slab!(halo.send_bufs[D][S], edge_view(parent(halo), s, d, _storage_halo_width(halo)))
    return nothing
end
@inline function _unpack_face!(halo, s::Side{S}, d::Dim{D}) where {S,D}
    _exchanges_face(halo, s, d) || return nothing
    _copy_slab!(ghost_view(parent(halo), s, d, _storage_halo_width(halo)), halo.receive_bufs[D][S])
    return nothing
end

# post the face's receive and send on its slot
@inline function _post_face!(halo, s::Side{S}, d::Dim{D}) where {S,D}
    _exchanges_face(halo, s, d) || return nothing
    nbrank = halo.topology.neighbors[D][S]
    comm = halo.topology.cart_comm
    slot = tag_send(Val(D), Val(S))
    GC.@preserve halo begin
        MPI.Irecv!(halo.receive_bufs[D][S], comm, halo.comm_state.recv_reqs[slot];
            source=nbrank, tag=tag_recv(Val(D), Val(S)))
        MPI.Isend(halo.send_bufs[D][S], comm, halo.comm_state.send_reqs[slot];
            dest=nbrank, tag=tag_send(Val(D), Val(S)))
    end
    return nothing
end

# wait for the face's receive, unpack it, wait for its send (split finish)
@inline function _finish_face!(halo, s::Side{S}, d::Dim{D}) where {S,D}
    _exchanges_face(halo, s, d) || return nothing
    slot = tag_send(Val(D), Val(S))
    GC.@preserve halo begin
        MPI.Wait(halo.comm_state.recv_reqs[slot])
        _unpack_face!(halo, s, d)
        MPI.Wait(halo.comm_state.send_reqs[slot])
    end
    return nothing
end

# The blocking and the split exchange share the request slots, so a slot still
# holding a live request means a split exchange was started and not finished.
# Both drivers check this BEFORE packing: the outstanding sends may still be
# reading `send_bufs`, and a second pack would overwrite them under MPI; posting
# over the slots would leak the handles and leave an unmatched receive for a
# later exchange to pick up. An error, with the in-flight exchange untouched.
# (Read on the raw handle vectors: `MPI.isnull` per item converts through a
# preserved pointer and cost ~80 ns per exchange on a 1-rank 3-D block.)
function _check_idle(halo::HaloArray)
    cs = halo.comm_state
    null = MPI.API.MPI_REQUEST_NULL[]
    idle = all(==(null), cs.recv_reqs.vals) && all(==(null), cs.send_reqs.vals)
    idle || throw(ArgumentError("a halo exchange is already in progress on this HaloArray; " *
                                "call finish_halo_exchange! before starting another"))
    return nothing
end

# The other way round: a face that exchanges holds a live receive request from
# `start_halo_exchange!` until it is finished. Without one, the receive buffer
# is that of an earlier exchange and unpacking it would write stale ghosts.
function _check_posted(halo, s::Side{S}, d::Dim{D}) where {S,D}
    _exchanges_face(halo, s, d) || return nothing
    posted = halo.comm_state.recv_reqs.vals[tag_send(Val(D), Val(S))] != MPI.API.MPI_REQUEST_NULL[]
    posted || throw(ArgumentError("no halo exchange is in progress on this HaloArray; " *
                                  "call start_halo_exchange! before finish_halo_exchange!"))
    return nothing
end

# ---- public exchange API ----------------------------------------------
# All return `halo`, like every other backend's mutating driver.

function halo_exchange!(halo::HaloArray{T,N}) where {T,N}
    start_halo_exchange!(halo)
    GC.@preserve halo begin
        MPI.Waitall(halo.comm_state.recv_reqs)
        _foreach_face(_unpack_face!, halo, Val(N))
        MPI.Waitall(halo.comm_state.send_reqs)
    end
    return halo
end

function start_halo_exchange!(halo::HaloArray{T,N}) where {T,N}
    _check_idle(halo)
    _foreach_face(_pack_face!, halo, Val(N))
    _device_synchronize(parent(halo))
    _foreach_face(_post_face!, halo, Val(N))
    return halo
end

function finish_halo_exchange!(halo::HaloArray{T,N}) where {T,N}
    _foreach_face(_check_posted, halo, Val(N))
    _foreach_face(_finish_face!, halo, Val(N))
    return halo
end

# ============================================================
# Reductions
# ============================================================

# Every reduction (`mapreduce` and through it `sum`/`maximum`/…, the folds,
# `any`/`all`/`==`, `dot`/`norm`/`dots!`) is written once in reduction.jl /
# vector_space.jl on the local part plus `_global`, which on a HaloArray is
# the `_allreduce` below.
#
# The op is normalized AFTER the local part (add_sum's integer widening has
# happened): the builtin MPI_SUM/MPI_PROD then applies — required on
# non-Intel, where MPI.jl cannot register custom reduction ops.

# MPI.jl sends an AbstractArray value down its strided-buffer path, which a
# static array cannot serve (`strides(::SVector)` is undefined), so `sum` of
# SVector cells failed on this backend while `norm`/`dot` (scalar results)
# worked. Reduce a static value inside an isbits wrapper with a named `+`:
# MPI.jl then takes its scalar path with its statically registered `+`, which
# works on non-Intel too (a closure as the reduction op does not). Only `+` is
# defined on the wrapper; no other reduction op is defined on static arrays.
struct _MPICell{T}
    x::T
end
Base.:+(a::_MPICell, b::_MPICell) = _MPICell(a.x + b.x)

# The operators MPI.jl maps to an MPI operator on every architecture. Any other
# function has to be registered at run time as a user-defined operator, which
# MPI.jl cannot do on ARM and PowerPC (JuliaParallel/MPI.jl#404).
const _MPIOperator = Union{typeof(+),typeof(*),typeof(min),typeof(max),typeof(&),typeof(|),typeof(xor)}
const _USER_MPI_OPERATORS = !(Sys.ARCH in (:aarch64, :ppc64le, :powerpc64le) ||
                              startswith(lowercase(String(Sys.ARCH)), "arm"))
@inline _has_mpi_operator(::_MPIOperator, x) = Val(true)
@inline _has_mpi_operator(op, x) = Val(_USER_MPI_OPERATORS)
# An array goes to MPI entry by entry, which is what a built-in operator means;
# an own operator combines whole arrays, so it is never handed to MPI.
@inline _has_mpi_operator(::_MPIOperator, x::Array) = Val(true)
@inline _has_mpi_operator(op, x::Array) = Val(false)

@inline _allreduce(x, op, comm; iscommutative) =
    _allreduce(_has_mpi_operator(op, x), x, op, comm; iscommutative)
@inline _allreduce(::Val{true}, x, op, comm; iscommutative) =
    MPI.Allreduce(x, MPI.Op(op, typeof(x); iscommutative), comm)
# No operator to hand to MPI: every rank receives the partial results of all
# ranks and folds them in rank order, so all ranks compute the same value.
@inline _allreduce(::Val{false}, x, op, comm; iscommutative) = foldl(op, MPI.Allgather(x, comm))
# An array as partial result: `Allgather` returns the entries of all ranks one
# after the other, so the array of each rank is cut out again before the fold.
function _allreduce(::Val{false}, x::Array, op, comm; iscommutative)
    isempty(x) && return x
    entries = MPI.Allgather(vec(x), comm)
    parts = Iterators.partition(entries, length(x))
    return foldl(op, (reshape(collect(part), size(x)) for part in parts))
end
# A contiguous vector of partial results (e.g. the `j` coefficients of `dots!`):
# reduced in place, elementwise, with MPI's built-in `+` — no custom op, no
# allocation. `StridedVector` (not `AbstractVector`) so a static vector keeps
# taking the cell path below.
@inline _allreduce(x::StridedVector, ::typeof(+), comm; iscommutative) =
    MPI.Allreduce!(x, +, comm)
function _allreduce(x::StaticArray, op, comm; iscommutative)
    _normalize_reduction_op(op) === (+) || throw(ArgumentError(
        "only `+` reductions of static-array cells are supported over MPI (got `$op`)"))
    return MPI.Allreduce(_MPICell(x), MPI.Op(+, _MPICell{typeof(x)}; iscommutative=true), comm).x
end

# Base's reduction kwargs arrive as its internal wrappers; unwrap them so
# MPI.Op resolves to the builtin MPI_SUM/MPI_PROD instead of registering a
# custom callback op on every call.
@inline _normalize_reduction_op(op) = op
@inline _normalize_reduction_op(::typeof(Base.add_sum)) = +
@inline _normalize_reduction_op(::typeof(Base.mul_prod)) = *

