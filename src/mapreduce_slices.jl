# A reduction that keeps some directions of the grid: one value per slice.
# The result is a plain array of the GLOBAL size along the kept directions,
# the same on every rank; it is not a halo array, so nothing is distributed.

struct _NoInit end

# The value a slice starts from: it must leave `op` unchanged.
_slice_init(::_NoInit, ::typeof(+), ::Type{T}) where {T} = zero(T)
_slice_init(::_NoInit, op, ::Type) = throw(ArgumentError(
    "mapreduce_slices with `$op` needs `init`, the value that leaves a slice unchanged " *
    "(`init = -Inf` for `max`); only `+` has a default."))
_slice_init(init, op, ::Type{T}) where {T} = convert(T, init)

# The kept directions as a tuple, checked against the grid.
_kept_dims(dims::Integer, n) = _kept_dims((dims,), n)
function _kept_dims(dims::Tuple{Vararg{Integer}}, n)
    all(d -> 1 <= d <= n, dims) && allunique(dims) || throw(ArgumentError(
        "dims = $dims: the kept directions are distinct grid dimensions, 1 to $n"))
    return map(Int, dims)
end

@inline _kept(t::Tuple, kept::Tuple) = map(d -> t[d], kept)
# The slice a cell belongs to: its global index along the kept directions.
@inline _slice_of(s, I, kept) = CartesianIndex(_kept(Tuple(global_index(s, I)), kept))

"""
    mapreduce_slices(f, op, arrays...; dims, init)
    mapreduce_slices!(out, f, op, arrays...; dims, init)

Reduce `f` over the cells of every slice of the grid, keeping the directions
`dims` (a number or a tuple): `out[x]` combines, with `op`, the values
`f(s, I)` of all cells whose global index along `dims` is `x`. The result is a
plain `Array` of the **global** size along `dims`, the same on every rank, so
a profile or a plane does not need the whole field gathered.

`f` is the body of a block kernel: it receives one block per array, as in
[`foreach_block`](@ref), and a cell `I` of [`interior_cells`](@ref). It may
read several fields (`sitevector(s, I)`), neighbours (`s[I + e]`, after
[`synchronize_halo!`](@ref)) and the position (`global_index(s, I)`), and
returns a number or a static array of several observables.

```julia
profile = mapreduce_slices(+, u; dims=1) do s, I       # along x: sum of u and of u²
    SVector(s[I], s[I]^2)
end
plane = mapreduce_slices((s, I) -> s[I], +, u; dims=(1, 2))        # summed over z
hottest = mapreduce_slices((s, I) -> s[I], max, u; dims=1, init=-Inf)
```

`+` starts every slice from zero; any other `op` needs `init`, the value that
leaves it unchanged. `mapreduce_slices!` writes into `out`, made once with the
global size along `dims`, and allocates nothing on one chunk and on chunks
when the last grid dimension is kept (chunks are cut along it); otherwise each
chunk fills an array of its own. The element type of the allocating form is
that of `f` (and of `init`); accumulate in a wider type by passing `out`.

On MPI every rank calls it and gets the same array. On device storage the
cells are reduced in one launch per block and only the result, of the size of
the kept directions of the block, is copied to the host; `f` must then be a
kernel function (no host arrays in its closure). Its values are accumulated on
the device in their own type, widened by `init` when one is given (so pass an
`init` the device has, `-Inf32` on a GPU without `Float64`), and in
`eltype(out)` on the host.
"""
function mapreduce_slices end

"""
    mapreduce_slices!(out, f, op, arrays...; dims, init)

[`mapreduce_slices`](@ref) into `out`, an `Array` of the global size along
`dims`: the form for a loop of measurements, and for sums in a wider type
than the cells (`out = zeros(Float64, n)` for `Float32` fields).
"""
function mapreduce_slices!(out::Array, f::F, op::OP, u::_BlockArgument, others::Vararg{_LoopArgument,M};
                           dims, init=_NoInit()) where {F,OP,M}
    arrays = (u, others...)
    ref = _geometry_field(_checked_block_reference(arrays))
    kept = _kept_dims(dims, _spatial_ndims(ref))
    size(out) == _kept(grid_size(ref), kept) || throw(DimensionMismatch(
        "mapreduce_slices!: the result has size $(size(out)), the grid has $(_kept(grid_size(ref), kept)) along dims = $kept"))
    fill!(out, _slice_init(init, op, eltype(out)))
    _reduce_slices!(out, f, op, arrays, ref, kept, init, parent(ref))
    return _global_slices!(out, op, communicator(ref))
end

function mapreduce_slices(f::F, op::OP, u::_BlockArgument, others::Vararg{_LoopArgument,M};
                          dims, init=_NoInit()) where {F,OP,M}
    arrays = (u, others...)
    ref = _geometry_field(_checked_block_reference(arrays))
    kept = _kept_dims(dims, _spatial_ndims(ref))
    T = _slice_eltype(op, init, _slice_value_type(f, _blocks(arrays, ref, 1)))
    out = Array{T}(undef, _kept(grid_size(ref), kept))
    return mapreduce_slices!(out, f, op, u, others...; dims=kept, init)
end

# The type of `f(blocks..., I)`, from inference: on device storage no cell can
# be read on the host to find out.
function _slice_value_type(f::F, blocks::Tuple) where {F}
    N = ndims(interior_cells(first(blocks)))
    T = Base.promote_op(f, map(typeof, blocks)..., CartesianIndex{N})
    isconcretetype(T) || throw(ArgumentError(
        "mapreduce_slices: the type of `f(s, I)` is not inferred (got $T); make `f` type-stable " *
        "(on host storage, passing the result array to `mapreduce_slices!` is enough)"))
    return T
end
# The type the values accumulate in: what `op` makes of them (`Bool + Bool` is
# an `Int`, so a predicate counts), and of `init` when there is one.
_slice_eltype(op, ::_NoInit, ::Type{T}) where {T} = Base.promote_op(op, T, T)
_slice_eltype(op, init, ::Type{T}) where {T} = Base.promote_op(op, typeof(init), _slice_eltype(op, _NoInit(), T))

# One block: every cell goes to the slice of its global index.
function _accumulate_slices!(out, f::F, op::OP, blocks::Tuple, kept) where {F,OP}
    s = first(blocks)
    @inbounds for I in interior_cells(s)
        J = _slice_of(s, I, kept)
        out[J] = op(out[J], f(blocks..., I))
    end
    return out
end

# Host storage. Chunks are cut along the last grid dimension: when it is kept
# they own different slices and share `out`; when it is not, each fills its
# own array and the arrays are combined.
function _reduce_slices!(out, f::F, op::OP, arrays, ref, kept, init, ::AbstractArray) where {F,OP}
    loop = ref.loop
    start = _slice_init(init, op, eltype(out))
    if loop.count == 1 || _spatial_ndims(ref) in kept
        _foreach_chunk(b -> (_accumulate_slices!(out, f, op, _blocks(arrays, ref, b), kept); nothing), loop)
    else
        partial = _mapreduce_chunk(b -> _accumulate_slices!(fill!(similar(out), start), f, op, _blocks(arrays, ref, b), kept),
                                   (a, b) -> (a .= op.(a, b)), loop)
        out .= op.(out, partial)
    end
    return out
end

# Across the ranks: numbers with an operator of MPI are reduced in place, and
# so is a sum of static arrays of such numbers, which is the sum of their
# numbers (`min`/`max` of two static arrays compare them whole, so they are
# not). Any other element type or operator is gathered and folded in rank
# order (`map`, not a broadcast: the result of one slice, `dims=()`, stays an
# array).
_global_slices!(out, op, ::Nothing) = out
_global_slices!(out::Array{T}, op, comm::MPI.Comm) where {T} = _global_slices!(Val(isbitstype(T)), out, op, comm)
_global_slices!(::Val{true}, out::Array{<:Number}, op::_MPIOperator, comm::MPI.Comm) = MPI.Allreduce!(out, op, comm)
function _global_slices!(::Val{true}, out::Array{<:StaticArray{<:Tuple,T}}, ::typeof(+), comm::MPI.Comm) where {T<:Number}
    numbers = unsafe_wrap(Array, Ptr{T}(pointer(out)), length(out) * length(eltype(out)))   # the same memory
    GC.@preserve out MPI.Allreduce!(numbers, +, comm)
    return out
end
_global_slices!(::Val{true}, out::Array, op, comm::MPI.Comm) =
    copyto!(out, _allreduce(Val(false), out, (a, b) -> map(op, a, b), comm; iscommutative=true))
_global_slices!(::Val{false}, out::Array, op, comm::MPI.Comm) = throw(ArgumentError(
    "on an MPI array the slices must have a bits element type to cross the ranks, got $(eltype(out))"))
