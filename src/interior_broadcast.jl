using Base.Broadcast: Broadcasted, broadcastable, BroadcastStyle, AbstractArrayStyle, DefaultArrayStyle

# ------------------------------------------------------------------------------
# The halo broadcast styles
#
# One style per container kind. The precedence rules are shared by all of
# them: a scalar keeps the halo style; a plain array turns the broadcast into
# plain-array semantics (DefaultArrayStyle); any other AbstractArrayStyle
# wins; two of the same kind keep the larger dimensionality. Cross-kind pairs
# are ruled on individually (below, and in the collection file).
# ------------------------------------------------------------------------------

struct HaloArrayStyle{N}         <: AbstractArrayStyle{N} end   # HaloArray, LocalHaloArray
struct MultiHaloArrayStyle{N}    <: AbstractArrayStyle{N} end   # MultiHaloArray

const _HaloStyle{N} = Union{HaloArrayStyle{N},MultiHaloArrayStyle{N}}

for S in (:HaloArrayStyle, :MultiHaloArrayStyle)
    @eval begin
        $S(::Val{N}) where {N} = $S{N}()
        $S{M}(::Val{N}) where {M,N} = $S{N}()   # Base's convention: Style{M}(Val(N)) is Style{N}
        Broadcast.BroadcastStyle(::$S{N}, ::$S{M}) where {N,M} = $S(Val(max(N, M)))
    end
end
Broadcast.BroadcastStyle(s::_HaloStyle, ::DefaultArrayStyle{0}) = s
Broadcast.BroadcastStyle(::_HaloStyle{N}, ::DefaultArrayStyle{M}) where {N,M} =
    DefaultArrayStyle(Val(max(M, N)))
Broadcast.BroadcastStyle(::_HaloStyle{N}, a::AbstractArrayStyle{M}) where {N,M} =
    typeof(a)(Val(max(M, N)))

# HaloArray and LocalHaloArray hold one storage block per process and share
# every broadcast method below, written on `AbstractSingleHaloArray`.
Broadcast.BroadcastStyle(::Type{<:AbstractSingleHaloArray{T,N}}) where {T,N} = HaloArrayStyle{N}()


# ------------------------------------------------------------------------------
# Broadcast setup
# ------------------------------------------------------------------------------

Broadcast.broadcastable(x::AbstractSingleHaloArray) = x   # used as is, never collected

# ---- Shared tree walkers -----------------------------------------------------
# First operand of type `T` in a broadcast tree: the prototype `similar` builds
# the destination from. A subtree without one (`1 .- a` in `(1 .- a) .* u`, `a` a number)
# answers `nothing` and the search goes on with the operands after it.
_find_operand(::Type{T}, bc::Broadcasted) where {T} = _find_operand(T, bc.args)
_find_operand(::Type{T}, args::Tuple) where {T} =
    _find_operand(T, _find_operand(T, args[1]), Base.tail(args))
_find_operand(::Type{T}, ::Tuple{}) where {T} = nothing
_find_operand(::Type{T}, x) where {T} = x
_find_operand(::Type{T}, x::T, rest) where {T} = x
_find_operand(::Type{T}, x, rest) where {T} = _find_operand(T, rest)

# Rebuild a broadcast tree with `leaf` applied to every operand. Nodes whose
# style is a `Drop` lose it (it is recomputed from the unpacked operands);
# other nodes keep theirs.
@inline _map_operands(leaf::F, bc::Broadcasted{S}, ::Type{Drop}) where {F,S,Drop} =
    Broadcasted{S}(bc.f, _map_args(leaf, bc.args, Drop))
@inline _map_operands(leaf::F, bc::Broadcasted{<:Drop}, ::Type{Drop}) where {F,Drop} =
    Broadcasted(bc.f, _map_args(leaf, bc.args, Drop))
@inline _map_operands(leaf::F, x, ::Type{Drop}) where {F,Drop} = leaf(x)
@inline _map_args(leaf::F, args::Tuple, ::Type{Drop}) where {F,Drop} =
    (_map_operands(leaf, args[1], Drop), _map_args(leaf, Base.tail(args), Drop)...)
_map_args(::F, ::Tuple{}, ::Type{Drop}) where {F,Drop} = ()

# Single-block arrays broadcast over their interior views.
_interior_leaf(x::AbstractSingleHaloArray) = interior_view(x)
_interior_leaf(x) = x


# ------------------------------------------------------------------------------
# Broadcast execution
# ------------------------------------------------------------------------------
# In place: the tree with every halo array replaced by its interior view,
# assigned to the interior of the destination. `copyto!` arrives with our
# style, `materialize!` with whatever style the operands combined to (the
# destination decides how to run it). A collection does this for each of its
# arrays (interior_broadcast_marray.jl).
#
# One storage assigns chunk by chunk: each chunk the rows it owns along the last
# grid dimension, of the destination and of every operand that spans that dimension.
function _broadcast!(dest::AbstractSingleHaloArray, bc::Broadcasted)
    views = _map_operands(_interior_leaf, Broadcast.flatten(bc), HaloArrayStyle)
    interior = interior_view(dest)
    Broadcast.instantiate(Broadcasted{Nothing}(views.f, views.args, axes(interior)))   # the shapes, once, before any chunk is written
    # An operand that overlaps the destination without being it (a shifted view
    # of its storage) is copied here, against the whole interior: chunk by
    # chunk it would read rows another chunk has already written.
    tree = _map_operands(x -> Broadcast.broadcast_unalias(interior, x), views, HaloArrayStyle)
    dim = _storage_dim(dest, Dim(_spatial_ndims(dest)))                   # the last direction of the grid: the chunks cut it
    loop = dest.loop
    function assign_chunk(b)
        rows = _chunk_rows(axes(interior, _value(dim)), b, loop.count)
        _assign!(_rows(interior, rows, dim), _map_operands(x -> _rows(x, rows, dim), tree, HaloArrayStyle))
        return nothing
    end
    _foreach_chunk(assign_chunk, loop)
    return dest
end
@inline _value(::Dim{D}) where {D} = D
@inline _rows(x, rows, dim) = x
@inline function _rows(x::AbstractArray{<:Any,N}, rows, ::Dim{D}) where {N,D}
    N < D && return x                                                    # does not span the cut dimension
    along = size(x, D) == 1 ? (firstindex(x, D):firstindex(x, D)) : rows    # a size-1 dimension is expanded, not cut
    return view(x, ntuple(d -> d == D ? along : Colon(), Val(N))...)
end

# `dest .= bc` on the interior of one block. Device storage: Base's broadcast,
# which launches the kernel of the array type.
@inline _assign!(dest::AbstractArray, bc::Broadcasted) = Broadcast.materialize!(dest, bc)
# A dense CPU array: the loop of Base's `copyto!`, with `ivdep`. In an update
# in place (`u .= u .+ dt .* du`) the destination is also an operand; here,
# behind the block loop, the compiler sees two pointers to the same memory, its
# run-time overlap check fails and Base's loop runs unvectorised (256²: 16.8
# against 12.6 µs). The iterations are independent: `preprocess` copies every
# operand that overlaps the destination without being the destination itself.
@inline function _assign!(dest::SubArray{<:Any,<:Any,<:Array}, bc::Broadcasted)
    on_dest = Broadcast.instantiate(Broadcasted{Nothing}(bc.f, bc.args, axes(dest)))   # checks the shapes
    values = Broadcast.preprocess(dest, on_dest)
    @inbounds @simd ivdep for I in eachindex(values)
        dest[I] = values[I]
    end
    return dest
end

@inline Base.copyto!(dest::AbstractSingleHaloArray, bc::Broadcasted{<:HaloArrayStyle}) = _broadcast!(dest, bc)
Broadcast.materialize!(dest::AbstractSingleHaloArray, bc::Broadcasted) = _broadcast!(dest, bc)

# Out of place: allocate, then run in place. The destination has the result
# element type combined from `f` and the operands, as in Base (`Float32.(u)`,
# `u .> v`, `u .+ 1im` give Float32, Bool, ComplexF64 arrays); a function whose
# result type inference cannot pin down gives the inferred union or `Any`, as
# a comprehension would. The same expression serves every container kind.
@inline Base.copy(bc::Broadcasted{<:_HaloStyle}) =
    copyto!(similar(bc, Broadcast.combine_eltypes(bc.f, bc.args)), bc)

# ------------------------------------------------------------------------------
# Allocation
# ------------------------------------------------------------------------------

function Base.similar(bc::Broadcasted{<:HaloArrayStyle}, ::Type{T}) where {T}
    return similar(_find_operand(AbstractSingleHaloArray, bc), T)
end

