using Base.Broadcast: Broadcasted, broadcastable, BroadcastStyle, AbstractArrayStyle, DefaultArrayStyle

# Broadcasting over a MultiHaloArray: the style, its shared precedence rules
# and the execution (`_broadcast!`) live in interior_broadcast.jl. This file
# adds what a collection needs: the walk over its arrays and the selection of
# the matching field of every collection operand.

Broadcast.BroadcastStyle(::Type{<:MultiHaloArray{T,D}}) where {T,D} = MultiHaloArrayStyle{D}()
# A single halo array mixed with a collection: the single-array style wins
# (both argument orders, or Base reports conflicting rules) and the broadcast
# runs field by field with the array applied to every field.
Broadcast.BroadcastStyle(::HaloArrayStyle{M}, ::MultiHaloArrayStyle{Ndim}) where {Ndim,M} =
    HaloArrayStyle(Val(max(M, Ndim)))
Broadcast.BroadcastStyle(::ThreadedHaloArrayStyle{M}, ::MultiHaloArrayStyle{Ndim}) where {Ndim,M} =
    ThreadedHaloArrayStyle(Val(max(M, Ndim)))

Broadcast.broadcastable(x::MultiHaloArray) = x

# The broadcast into a collection is the broadcast into each of its fields:
# every collection operand is replaced by its field at the same position (it
# must have as many fields as the destination), and anything else, a single
# halo array, a plain array or a scalar, applies to every field. A field that
# is itself a collection does the same one level down.
function _broadcast!(op!::F, dest::MultiHaloArray, bc::Broadcasted) where {F}
    bc_flat = Broadcast.flatten(bc)
    _check_field_counts(dest, bc_flat)               # at every level, before anything is written
    fields = _fields(dest)
    _static_map(fields, _field_positions(fields)) do field, position
        op!(field, _field_tree(bc_flat, position))
    end
    return dest
end

# Each field goes with its position as a type (`Val(1)`, `Val(2)`, ...), so the
# matching field of every operand is picked statically from a tuple of mixed types.
@inline _field_positions(::Tuple{Vararg{Any,N}}) where {N} = ntuple(Val, Val(N))
@inline _field_tree(bc_flat::Broadcasted, position) =
    _map_operands(x -> _field_at(x, position), bc_flat, MultiHaloArrayStyle)
@inline _field_at(x::MultiHaloArray, ::Val{i}) where {i} = _fields(x)[i]
@inline _field_at(x, position) = x

# Every collection operand must have the destination's number of fields, and
# the same again for the fields that are collections.
function _check_field_counts(dest::MultiHaloArray, bc_flat::Broadcasted)
    fields = _fields(dest)
    foreach(x -> _check_field_count(x, length(fields)), bc_flat.args)
    _static_map(fields, _field_positions(fields)) do field, position
        _check_field_counts(field, _field_tree(bc_flat, position))
    end
    return nothing
end
_check_field_counts(dest, bc) = nothing
function _check_field_count(x::MultiHaloArray, n)
    nf = length(_fields(x))
    nf == n || throw(DimensionMismatch("collection broadcast: operand has $nf fields, destination has $n"))
    return nothing
end
_check_field_count(x, n) = nothing

@inline Base.copyto!(dest::MultiHaloArray, bc::Broadcasted{<:MultiHaloArrayStyle}) = _broadcast!(copyto!, dest, bc)
@inline Base.copy(bc::Broadcasted{<:MultiHaloArrayStyle}) = copyto!(similar(bc, Broadcast.combine_eltypes(bc.f, bc.args)), bc)
Broadcast.materialize!(dest::MultiHaloArray, bc::Broadcasted) = _broadcast!(Broadcast.materialize!, dest, bc)

Base.similar(bc::Broadcasted{<:MultiHaloArrayStyle}, ::Type{T}) where {T} =
    similar(_find_operand(MultiHaloArray, bc), T)
