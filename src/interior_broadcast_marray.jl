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

# One step into a collection: field `i` out of `n`, both in the type.
struct _FieldAt{i,n} end

# Every array of a collection, with the path of steps that leads to it: the
# nesting is read from the type (`_leaves`), so the walk is one call per array
# for any number of fields, any mix of field types and any depth.
@generated function _foreach_leaf(f::F, c::MultiHaloArray) where {F}
    calls = [:(f($array, ($((:(_FieldAt{$i,$n}()) for (i, n) in path)...),))) for (array, path) in _leaves(c, :c, ())]
    return quote
        Base.@_inline_meta
        $(calls...)
        nothing
    end
end

# The broadcast for the array at `path`: every collection operand follows the
# path as far as it is a collection (so a collection of plain fields pairs
# with the sub-collections of a nested destination, and a single halo array,
# a plain array or a scalar applies to every array), and must have the
# destination's number of fields at each step.
@inline _leaf_tree(bc_flat::Broadcasted, path::Tuple{_FieldAt,Vararg{_FieldAt}}) =
    _map_operands(x -> _operand_at(x, path), bc_flat, MultiHaloArrayStyle)
@inline _operand_at(x, path) = x
@inline _operand_at(x::MultiHaloArray, ::Tuple{}) = x
@inline function _operand_at(x::MultiHaloArray, path::Tuple{_FieldAt{i,n},Vararg{_FieldAt}}) where {i,n}
    fields = _fields(x)
    length(fields) == n || throw(DimensionMismatch(
        "collection broadcast: operand has $(length(fields)) fields, destination has $n"))
    return _operand_at(fields[i], Base.tail(path))
end

# The broadcast into a collection: the broadcast of each of its arrays.
function _broadcast!(op!::F, dest::MultiHaloArray, bc::Broadcasted) where {F}
    bc_flat = Broadcast.flatten(bc)
    _foreach_leaf((array, path) -> _leaf_tree(bc_flat, path), dest)      # field counts, before anything is written
    _foreach_leaf(dest) do array, path
        op!(array, _leaf_tree(bc_flat, path))
    end
    return dest
end

@inline Base.copyto!(dest::MultiHaloArray, bc::Broadcasted{<:MultiHaloArrayStyle}) = _broadcast!(copyto!, dest, bc)
@inline Base.copy(bc::Broadcasted{<:MultiHaloArrayStyle}) = copyto!(similar(bc, Broadcast.combine_eltypes(bc.f, bc.args)), bc)
Broadcast.materialize!(dest::MultiHaloArray, bc::Broadcasted) = _broadcast!(Broadcast.materialize!, dest, bc)

Base.similar(bc::Broadcasted{<:MultiHaloArrayStyle}, ::Type{T}) where {T} =
    similar(_find_operand(MultiHaloArray, bc), T)
