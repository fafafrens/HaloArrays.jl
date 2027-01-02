module HaloArraysKernelAbstractionsExt

# GPU implementations of the face-copy seams of src/boundary.jl and
# src/mpi_support.jl (see the "GPU seams" block in boundary.jl). Loads with
# KernelAbstractions and GPUArraysCore, i.e. with any GPU array package; only
# `AbstractGPUArray` storage takes the kernels, everything else keeps the
# broadcast path.

import HaloArrays
using HaloArrays: LocalHaloArray, HaloArray, Periodic, NoBoundaryCondition, halo_width, Side, Dim, prepare_boundary
using KernelAbstractions
using GPUArraysCore: AbstractGPUArray
const KA = KernelAbstractions

# ---- chunks ---------------------------------------------------------------
# A device array runs as one chunk: the constructors refuse more, `adapt` drops them.
HaloArrays._storage_loop(::AbstractGPUArray, loop::HaloArrays._LoopChunks) = HaloArrays._LoopChunks(1, loop.backend)

# ---- fill from the global index -----------------------------------------
# `fill_from_global_indices!` on device storage: one launch over the entries
# the block owns, each set from `f` of its global index.
@kernel function _fill_global_kernel!(x, f, first::NTuple{N,Int}, offset::NTuple{N,Int}) where {N}
    J = @index(Global, NTuple)
    I = ntuple(d -> first[d] + J[d] - 1, Val(N))
    @inbounds x[I...] = f(map(+, I, offset))
end

function HaloArrays._fill_entries!(f::F, x::AbstractGPUArray, range, offset) where {F}
    backend = KA.get_backend(x)
    _fill_global_kernel!(backend)(x, f, map(first, range), offset; ndrange=map(length, range))
    return x
end

# ---- which queue writes this storage ------------------------------------
# The kernels index the storage array by offsets, so a view qualifies only
# when every index is a contiguous range over a dense parent (every HaloArrays
# face view is one). Anything else — stepped views, host arrays, storage that
# is not a GPU array (`BitArray`, ...) — keeps the broadcast path.

_storage(x::SubArray) = parent(x)
_storage(x::DenseArray) = x
_offset(x::SubArray) = map(r -> first(r) - 1, x.indices)
_offset(x::DenseArray) = ntuple(_ -> 0, ndims(x))

_unit_indexed(x::DenseArray) = true
_unit_indexed(x::SubArray) = parent(x) isa DenseArray && all(r -> r isa AbstractUnitRange, x.indices)

_ka_backend(x::AbstractGPUArray) = KA.get_backend(x)
_ka_backend(x::SubArray) = _ka_backend(parent(x))              # view storage, e.g. a stepped view of a GPU array
_ka_backend(::AbstractArray) = nothing                         # host storage: broadcast path of src/

HaloArrays._slab_backend(dest::Union{DenseArray,SubArray}, src::Union{DenseArray,SubArray}) =
    _unit_indexed(dest) && _unit_indexed(src) ? _ka_backend(_storage(dest)) : nothing

# ---- one slab copy = one kernel ------------------------------------------

HaloArrays._copy_slab!(::KA.CPU, dest, src) = (dest .= src; nothing)

# No `@Const` on `src`: a periodic ghost fill copies between two slabs of the
# same storage array, so `dest` and `src` may be the same object (disjoint
# ranges, but `@Const` promises no aliasing at all).
@kernel function _slab_copy_kernel!(dest, d0, src, s0)
    J = @index(Global, NTuple)
    @inbounds dest[(J .+ d0)...] = src[(J .+ s0)...]
end

function HaloArrays._copy_slab!(backend::KA.Backend, dest, src)
    size(dest) == size(src) || throw(DimensionMismatch(
        "slab copy: destination $(size(dest)), source $(size(src))"))
    isempty(dest) && return nothing
    _slab_copy_kernel!(backend)(_storage(dest), _offset(dest), _storage(src), _offset(src);
                                ndrange=size(dest))
    return nothing
end

# The MPI sends read device memory directly: the pack kernels must have run.
# A backend without `synchronize` (JLArrays' reference backend) executes eagerly.
HaloArrays._device_synchronize(x::AbstractArray) = _synchronize(_ka_backend(x))
_synchronize(::Nothing) = nothing                              # host storage: nothing is pending
_synchronize(backend) = (applicable(KA.synchronize, backend) && KA.synchronize(backend); nothing)

# ---- the rule faces of a block in one launch -----------------------------
# One kernel for any set of prepared faces: the per-face fill passes one face,
# `_fused_fill!` every rule face of the block. Work item i → (face f, cell j
# in the face) from the cumulative face sizes, then the face's prepared rule
# on that ghost cell — the same `_fill_cell!` as the CPU loop. The faces are
# disjoint (corner ghosts belong to no face), so the order is free. The face
# selection is a recursion on the tuple's tail — one `f == q` branch per face,
# each with a concrete (geometry, rule) type; the tuple shrinks at every call,
# so inference terminates and it inlines to straight-line code (a closure
# over the scan variables would be boxed, a recursion on Val{q} is widened by
# inference; neither compiles on a GPU). The branch is uniform within a face.
# The scan and the unravelling are Int32: N integer divisions per cell, which
# GPUs emulate in 64-bit. (A dedicated all-periodic kernel with Int32 index
# tuples measured 0.062 vs 0.057 ms for this one at 48⁴ on Metal, so there is
# only this one.)

HaloArrays._face_backend(a::AbstractArray) = _ka_backend(a)

@inline function _unravel(j::Int32, ext::NTuple{N,Int32}) where {N}
    c = ntuple(_ -> Int32(0), Val(N))
    r = j
    for μ in 1:N
        c = Base.setindex(c, r % ext[μ], μ)
        r ÷= ext[μ]
    end
    return c
end

@inline _apply_face!(a, ::Tuple{}, f, j, q) = nothing
@inline function _apply_face!(a, faces::Tuple, f, j, q)
    if f == q
        g, rule, ext = first(faces)
        c = _unravel(j, ext)
        HaloArrays._fill_cell!(a, rule, g, first(g.ghosts) + CartesianIndex(map(Int, c)))
    end
    return _apply_face!(a, Base.tail(faces), f, j, q + Int32(1))
end

@kernel function _faces_kernel!(a, faces, counts, ::Val{F}) where {F}
    i = Int32(@index(Global, Linear)) - Int32(1)
    # cumulative scan: advance to face k+1 only while still at face k (the faces
    # have different sizes on a non-cubic block, so a later count may be smaller)
    f = Int32(1)
    base = Int32(0)
    for k in 1:F-1
        @inbounds if f == k && i >= base + counts[k]
            base += counts[k]
            f = Int32(k + 1)
        end
    end
    _apply_face!(a, faces, f, i - base, Int32(1))
end

# `faces`: a tuple of prepared faces `(geometry, rule)`; a face with nothing to
# fill has an empty geometry (zero cells, so the scan never selects it) rather
# than a different type, so the tuple is concrete whatever the face list is.
# Each face is handed to the kernel with its Int32 extent (computed once here:
# in the kernel it would be Int64 arithmetic per cell).
function _launch_faces!(backend::KA.Backend, a, faces::NTuple{F,Any}) where {F}
    counts = map(face -> Int32(length(face[1].ghosts)), faces)
    total = Int(sum(counts))
    total == 0 && return nothing
    device_faces = map(face -> (face[1], face[2], Int32.(size(face[1].ghosts))), faces)
    _faces_kernel!(backend)(a, device_faces, counts, Val(F); ndrange=total)
    return nothing
end

# one face (the per-face fill on GPU storage)
HaloArrays._traverse!(backend::KA.Backend, a, rule, g::HaloArrays.FaceGeometry) =
    _launch_faces!(backend, a, ((g, rule),))

# The prepared face (geometry, rule) for face f of `halo`; a face the fill does
# not own (an exchange face, a NoBoundaryCondition face) gets the empty
# geometry. `f` is a type parameter so Side/Dim are static.
@inline function _prepared_face(halo, ::Val{f}) where {f}
    d = (f + 1) ÷ 2
    s = f - 2(d - 1)
    bc = halo.boundary_condition[d][s]
    g = HaloArrays._face_geometry(halo, Side(s), Dim(d), bc)
    owned = HaloArrays._rule_owns(halo, Side(s), Dim(d)) && !(bc isa NoBoundaryCondition)
    return (owned ? g : HaloArrays._empty_face(g), _face_rule(bc, g))
end

# The rule of a face. A face of halo width 0 (the width is in the geometry's
# type) has no ghost layer: the per-face fill returns before `prepare_boundary`
# there, so the fused one does not call the condition's hook either.
@inline _face_rule(bc, g::HaloArrays.FaceGeometry) = prepare_boundary(bc, g)
@inline _face_rule(bc, ::HaloArrays.FaceGeometry{N,D,S,0}) where {N,D,S} = NoBoundaryCondition()

# every rule face of the block
function HaloArrays._fused_fill!(halo::HaloArrays.AbstractSingleHaloArray{T,N}) where {T,N}
    a = parent(halo)
    backend = _ka_backend(a)
    (backend === nothing || backend isa KA.CPU) && return false
    length(a) <= typemax(Int32) || return false            # larger blocks take the per-face kernels
    _launch_faces!(backend, a, ntuple(f -> _prepared_face(halo, Val(f)), Val(2N)))
    return true
end

# ---- reductions over slices ----------------------------------------------
# `mapreduce_slices` on device storage: one launch per block reduces the cells
# along one of the removed directions (the loop inside the kernel), the device
# folds what is left of the removed directions, and only the kept directions
# of the block come to the host. So a `Float32` accumulator adds one line of
# cells, and the last sums are done in the element type of the result.
@kernel function _slices_kernel!(plane, f, op, start, blocks, first::NTuple{N,Int}, count::Int, ::Val{R}, kept) where {N,R}
    J = @index(Global, NTuple)
    acc = start
    for k in 1:count
        I = CartesianIndex(ntuple(d -> first[d] + (d == R ? k : J[d]) - 1, Val(N)))
        @inbounds acc = op(acc, f(blocks..., I))
    end
    _store!(plane, J, acc, kept)
end
# A plane on the way keeps the values as they are; the result of
# `mapreduce_local_slices!` takes the numbers of a value along its first
# dimensions and the kept directions after them.
@inline _store!(plane, J, acc, ::Nothing) = (@inbounds plane[J...] = acc; nothing)
@inline _store!(out, J, acc, kept::Tuple) = HaloArrays._store_slice!(out, map(d -> J[d], kept), acc)

# What is left of the removed directions is folded by the same launch, one
# direction at a time, reading the plane in place of the cells. Not the device's
# own `reduce(op, x; dims)`: Metal.jl before 1.13 returns wrong sums for
# elements above 256 bytes (65 `Float32`).
function _fold_direction(x::AbstractGPUArray{T,N}, op::OP, start::T, R::Int) where {T,N,OP}
    folded = similar(x, T, ntuple(d -> d == R ? 1 : size(x, d), N))
    _slices_kernel!(KA.get_backend(x))(folded, getindex, op, start, (x,), ntuple(one, N), size(x, R), Val(R), nothing;
                                       ndrange=size(folded))
    return folded
end

function HaloArrays._reduce_slices!(out, f::F, op::OP, arrays, ref, kept, init, storage::AbstractGPUArray) where {F,OP}
    blocks = HaloArrays._blocks(arrays, ref, 1)
    block = first(blocks)
    cells = HaloArrays.interior_cells(block)
    N = ndims(cells)
    T = HaloArrays._slice_eltype(op, init, HaloArrays._slice_value_type(f, blocks))    # the accumulator on the device
    first_value = HaloArrays._slice_init(init, op, T)
    removed = filter(d -> !(d in kept), ntuple(identity, N))
    R = isempty(removed) ? 0 : last(removed)                          # the direction the kernel loops over
    plane = similar(storage, T, ntuple(d -> d == R ? 1 : size(cells, d), N))
    backend = KA.get_backend(storage)
    _slices_kernel!(backend)(plane, f, op, first_value, blocks, Tuple(first(cells)), R == 0 ? 1 : size(cells, R), Val(R), nothing;
                             ndrange=size(plane))
    slices = Array(foldl((x, d) -> _fold_direction(x, op, first_value, d), filter(!=(R), removed); init=plane))
    origin = first(cells)
    for J in CartesianIndices(slices)                                 # size 1 along the removed directions
        G = HaloArrays._slice_of(block, origin + J - oneunit(J), kept)
        @inbounds out[G] = op(out[G], slices[J])
    end
    return out
end

# `mapreduce_local_slices!` on device storage: the result is a device array and
# nothing comes to the host. One launch reduces the cells along the last
# removed direction; with more than one removed, the planes in between are
# device arrays of the values and the last launch stores into `out`.
function HaloArrays._local_slices!(out::AbstractGPUArray, f::F, op::OP, arrays, ref, kept, start, storage::AbstractGPUArray) where {F,OP}
    blocks = HaloArrays._blocks(arrays, ref, 1)                       # a device array is one chunk
    cells = HaloArrays.interior_cells(first(blocks))
    removed = filter(d -> !(d in kept), ntuple(identity, ndims(cells)))
    backend = KA.get_backend(storage)
    _reduce_along!(out, f, op, start, blocks, Tuple(first(cells)), size(cells), removed, kept, backend)
    _synchronize(backend)                                             # the call returns when the device has finished
    return out
end
HaloArrays._local_slices!(out::AbstractGPUArray, f, op, arrays, ref, kept, start, storage::Array) =
    throw(ArgumentError("mapreduce_local_slices!: the result is a device array and the storage a host array; both live on the host or both on the device"))

# Nothing removed: every cell is its own slice.
_reduce_along!(out, f, op, start, blocks, first, extent, ::Tuple{}, kept, backend) =
    _slices_kernel!(backend)(out, f, op, start, blocks, first, 1, Val(0), kept; ndrange=extent)
function _reduce_along!(out, f::F, op::OP, start, blocks, first, extent, removed::Tuple, kept, backend) where {F,OP}
    R = last(removed)
    reduced = Base.setindex(extent, 1, R)
    launch = _slices_kernel!(backend)
    length(removed) == 1 && return launch(out, f, op, start, blocks, first, extent[R], Val(R), kept; ndrange=reduced)
    plane = similar(out, typeof(start), reduced)
    launch(plane, f, op, start, blocks, first, extent[R], Val(R), nothing; ndrange=reduced)
    return _reduce_along!(out, getindex, op, start, (plane,), map(one, first), reduced, Base.front(removed), kept, backend)
end

end
