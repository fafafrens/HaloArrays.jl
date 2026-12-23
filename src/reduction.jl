# Every reduction, on every kind: the local part per tile, then `_global` (the
# cross-rank combine; `_allreduce` in mpi_support.jl on an MPI HaloArray).

# Reduce over one or more already-resolved interior views. With a single view we
# forward straight to Base's (efficient) reduction; with two or more we reduce
# over a lazy `zip` rather than `reducer(f, op, A, B)` — Base's multi-iterator
# `mapreduce` materializes `map(f, A, B)` into a full interior-sized array
# (O(N) allocation per call). `reducer` is `mapreduce`/`mapfoldl`/`mapfoldr`.
@inline function _reduce_views(reducer::R, f::F, op::OP, views::Tuple; kws...) where {R,F,OP}
    return length(views) == 1 ? reducer(f, op, views[1]; kws...) :
                                reducer(t -> f(t...), op, zip(views...); kws...)
end

# ---- contiguous-aware interior sum-reductions (the Krylov hot path) ----------
# `interior_view` is a *strided* SubArray (halo padding separates columns), and
# Base's `mapreduce`/`dot` don't SIMD strided arrays — they fall to per-element
# cartesian iteration, ~5–9× slower than contiguous. These kernels reduce over the
# raw `parent` directly: loop the trailing cartesian indices, `@simd` the
# contiguous leading dimension. Used by `sum`/`norm`/`dot` on every backend (the
# per-rank/per-tile local reduction); MPI/threaded wrap them with Allreduce / tile
# combine. Only the `+`-accumulating ops live here — `@simd` reassociates, which
# matches `sum`/`norm`/`dot` semantics but not order-sensitive folds or max/min.
# Accumulator zero of the type Base's `sum` reduces in — the `add_sum`-promoted
# type, NOT the element type. This widens `Bool`/`Int8`/… to `Int` so a sum of
# narrow integers doesn't overflow (matching `sum(::Array)`), while `Float64`
# stays `Float64` (the hot path is byte-for-byte unchanged). `norm` sums `abs2`
# through the same path, so it widens too.
@inline _acc_zero(f::F, ::Type{T}) where {F,T} =
    (S = typeof(f(zero(T))); zero(Base.promote_op(Base.add_sum, S, S)))

# Element-wise ‖·‖² and ⟨·,·⟩ so `norm`/`dot` work for any cell type, like Base:
# numbers inline to `abs2` / `conj(x)*y` (the numeric hot path and its `@simd`
# are byte-for-byte unchanged); array-valued cells recurse one level per nesting
# (an `SVector` of `SMatrix` links reaches its scalars); any other cell type
# supplies its own `abs2` / `dot` (a struct that acts as a scalar). Static cells
# go through `sum(map(…))`: `sum(f, nested_svector)` infers `Any` and allocates,
# `sum(map(f, x))` stays type-stable.
@inline _elt_abs2(x::Number)        = abs2(x)
@inline _elt_abs2(x::StaticArray)   = sum(map(_elt_abs2, x))
@inline _elt_abs2(x::AbstractArray) = sum(_elt_abs2, x)
@inline _elt_abs2(x)                = abs2(x)
@inline _elt_dot(x::Number, y::Number)               = conj(x) * y
@inline _elt_dot(x::StaticArray, y::StaticArray)     = sum(map(_elt_dot, x, y))
@inline _elt_dot(x, y)                               = LinearAlgebra.dot(x, y)   # array cells too: `dot` recurses, allocation-free
# Scalar accumulator zero of ‖·‖² / ⟨·,·⟩ for a (possibly vector-valued) element
# type — `Float64` for an `SVector{N,Float64}`, unchanged for numeric elements.
@inline _sqnorm_zero(::Type{T}) where {T} = zero(Base.promote_op(_elt_abs2, T))
@inline _dot_zero(::Type{X}, ::Type{Y}) where {X,Y} = zero(Base.promote_op(_elt_dot, X, Y))

# Fast CPU path, a dense `Array` parent: @simd over the contiguous run of each
# column. The run is the first grid dimension together with the leading field
# axes ahead of it, which the interior spans whole: with a short leading axis
# (3 components) the run is still as long as the row of cells, not 3 entries.
# `head` are the ranges of the run, `outer` the indices of the other dimensions.
@inline _contiguous_run(rng::Tuple, ::Val{0}) = (rng[1],), Base.tail(rng)
@inline function _contiguous_run(rng::Tuple, ::Val{L}) where {L}
    head, rest = _contiguous_run(Base.tail(rng), Val(L - 1))
    return (rng[1], head...), rest
end
@inline function _runs(p::Array, rng::Tuple, leading::Val)
    head, rest = _contiguous_run(rng, leading)
    return map(first, head), prod(map(length, head)), CartesianIndices(rest), LinearIndices(p)
end

@inline function _interior_acc(f::F, p::Array, rng::Tuple, leading::Val) where {F}
    run_start, n, outer, lin = _runs(p, rng, leading)
    s = _acc_zero(f, eltype(p))
    @inbounds for J in outer
        k0 = lin[run_start..., J]
        @simd for k in k0:k0+n-1
            s += f(p[k])
        end
    end
    return s
end
@inline function _interior_dot(px::Array, py::Array, rng::Tuple, leading::Val)
    run_start, n, outer, lin = _runs(px, rng, leading)
    s = _dot_zero(eltype(px), eltype(py))   # scalar; matches Base's `dot` accumulator
    @inbounds for J in outer
        k0 = lin[run_start..., J]
        @simd for k in k0:k0+n-1
            s += _elt_dot(px[k], py[k])
        end
    end
    return s
end
# Generic fallback — GPU (CuArray/MtlArray/…) or any non-dense parent: reduce over
# the interior *view* so the array type's own (GPU) kernels run. The scalar-indexed
# @simd loop above would throw under `allowscalar(false)` or crawl on a GPUArray;
# this preserves the original, device-agnostic behaviour for those parents.
@inline _interior_acc(f::F, p::AbstractArray, rng::Tuple, leading::Val) where {F} =
    sum(f, @view p[rng...])   # `sum` widens narrow ints like Base (not `mapreduce(f,+)`)
# (not `LinearAlgebra.dot` of the two views: on device arrays it falls back to a
# scalar loop, which a GPU array refuses)
@inline _interior_dot(px::AbstractArray, py::AbstractArray, rng::Tuple, leading::Val) =
    mapreduce(_elt_dot, +, @view(px[rng...]), @view(py[rng...]))

# ---- local parts, written once over the tile drivers -------------------------
# The "local part" of every reduction — this array's own cells, reduced per
# block and combined with `op` across blocks (`_local_mapreduce_block`, block.jl:
# a single block inline, the tiles of a threaded array on its thread backend). `_global`
# below wraps these SAME local parts in the cross-rank combine, so each
# reduction's local math exists in exactly one place.
# `kws` here is only ever `init` (`dims` is refused earlier). For the
# COMMUTATIVE `mapreduce` path the caller passes NO kws and seeds with `init`
# once via `_apply_init` — forwarding it into every tile counted it per tile.
# The order-sensitive folds still forward it (it must seed one end of the fold,
# which is only well-defined on a single tile; see the fold methods).
function _local_mapreduce(reducer::R, f::F, op::OP, arrays::Tuple; kws...) where {R,F,OP}
    # Multi-array reductions zip the interior views, and `zip` silently
    # truncates to the shortest — a mismatched pair would return a partial
    # result instead of Base's DimensionMismatch. Guard once, up front.
    _check_same_geometry(first(arrays), Base.tail(arrays), "multi-array reduction")
    # the reduction of one block: over the interiors of its arrays, in step
    reduce_block(blocks) = _reduce_views(reducer, f, op, map(interior_view, blocks); kws...)
    return _local_mapreduce_block(_AsTuple(reduce_block), op, arrays...)
end

# Seed a commutative reduction with `init` exactly ONCE, after the tiles (and,
# on MPI, the ranks) have been combined. `haskey` is compile-time constant (the
# kw names are in the Pairs type), so this is type-stable and free without `init`.
@inline _apply_init(op::OP, r, kws) where {OP} =
    haskey(kws, :init) ? op(kws[:init], r) : r
_local_sum(f::F, u) where {F} =
    _local_mapreduce_block(b -> _interior_acc(f, parent(b), _interior_range(b), _leading_dims(b)), +, u)
# A collection's local sum is the sum over its fields (recursively: a field
# may itself be a collection), so `norm` on a state combines across ranks once.
_local_sum(f::F, c::AbstractHaloCollection) where {F} = _static_mapreduce(field -> _local_sum(f, field), +, eachfield(c))
# `_interior_dot` indexes BOTH parents with x's range under @inbounds/@simd —
# guard first (a mismatch would be an out-of-bounds read / silently partial dot,
# where Base's `dot` throws). Covers `dot` on every backend (MPI included).
function _local_dot(x, y)
    _check_same_geometry(x, y, "dot")
    return _local_mapreduce_block((bx, by) -> _interior_dot(parent(bx), parent(by), _interior_range(bx), _leading_dims(bx)), +, x, y)
end
# A collection's local product is the sum over fields; the tuple broadcast
# rejects a field-count mismatch, as `dot` on collections does.
_local_dot(x::AbstractHaloCollection, y::AbstractHaloCollection) =
    _static_mapreduce(identity, +, _static_map(_local_dot, eachfield(x), eachfield(y)))
_local_any(f::F, u) where {F} = _local_mapreduce_block(b -> any(f, interior_view(b)), |, u)
_local_all(f::F, u) where {F} = _local_mapreduce_block(b -> all(f, interior_view(b)), &, u)
# Equal interiors are equal whatever the halo widths, so `==` compares the
# interior views of the arrays themselves. What is compared depends on how the
# two arrays hold their cells:
#
# one storage each: the two interiors;
_local_equal(x::_SingleBlock, y::_SingleBlock) = interior_view(x) == interior_view(y)
# tiles cut alike: tile against tile, on the thread backend; cut differently: the assembled interiors;
_local_equal(x::ThreadedHaloArray, y::ThreadedHaloArray) =
    x.topology.dims == y.topology.dims ? _mapreduce_tile(t -> interior_view(x, t) == interior_view(y, t), &, x) :
                                         gather_haloarray(x) == gather_haloarray(y)
# one storage against tiles: the interior against the assembled tiles;
_local_equal(x::LocalHaloArray, y::ThreadedHaloArray) = interior_view(x) == gather_haloarray(y)
_local_equal(x::ThreadedHaloArray, y::LocalHaloArray) = _local_equal(y, x)
# tiles against the block of an MPI rank: no common cells to compare.
_local_equal(x::ThreadedHaloArray, y::HaloArray) = _throw_tiles_against_ranks()
_local_equal(x::HaloArray, y::ThreadedHaloArray) = _throw_tiles_against_ranks()
@noinline _throw_tiles_against_ranks() = throw(ArgumentError(
    "`==` between a ThreadedHaloArray and an MPI HaloArray is not defined: compare `gather_haloarray` of both on the root rank"))

# ---- the global combine: one seam for every backend -----------------------
# A reduction is the local part (per tile, contiguous-aware, above) followed by
# the combine across ranks: nothing on the serial backends (`communicator` is
# `nothing`), one Allreduce on an MPI `HaloArray` (`_allreduce`,
# mpi_support.jl, which also handles static-array cells and in-place vectors).
# Every reduction below is written once, on `AbstractSingleHaloArray`, in
# terms of `_global`; the op is normalized for MPI (`add_sum` → `+`) after the
# local part, so Base's integer widening has already happened.
@inline _global(r, op, ::Nothing; iscommutative::Bool=true) = r
@inline _global(r, op, comm::MPI.Comm; iscommutative::Bool=true) =
    _allreduce(r, _normalize_reduction_op(op), comm; iscommutative)

# Reductions along dimensions were removed in 0.19. `sum(u; dims=1)` and its
# relatives reach the halo `mapreduce`/fold methods through Base's keyword
# methods, so this one check refuses all of them; without it the keyword was
# either a MethodError or a Base fallback that scalar-indexes one block.
# The keyword names are in the type of `kws`, so the check folds away.
@inline _refuse_dims(kws) = haskey(kws, :dims) ? _throw_dims_removed() : nothing
@noinline _throw_dims_removed() = throw(ArgumentError(
    "reductions along dimensions (`dims=`) of a halo array were removed: " *
    "reduce the gathered array instead (`sum(gather_haloarray(u); dims=1)`, " *
    "collective on MPI, the array is on the root), or accumulate the profile " *
    "in a small array per block with `mapreduce_block`."))

# Reduce each tile (serially), combine the per-tile results with `op` across
# tiles, then across ranks.
function Base.mapreduce(
        f::F, op::OP, halo::AbstractSingleHaloArray, etc::Vararg{AbstractSingleHaloArray}; kws...,
    ) where {F, OP}
    _refuse_dims(kws)
    r = _global(_local_mapreduce(mapreduce, f, op, (halo, etc...)), op, communicator(halo))
    return _apply_init(op, r, kws)                            # seed once, after the combine
end

for func in (:mapfoldl, :mapfoldr)
    @eval function Base.$func(
            f::F, op::OP, halo::AbstractSingleHaloArray, etc::Vararg{AbstractSingleHaloArray}; kws...,
        ) where {F, OP}
        _refuse_dims(kws)
        # Folds forward `init` into the local fold (it seeds one end): exact Base
        # on one storage; on a tiled or distributed array the cross-tile /
        # cross-rank order is unspecified regardless — use `mapreduce` for a
        # commutative reduction.
        r = _local_fold($func, f, op, (halo, etc...); kws...)
        return _global(r, op, communicator(halo); iscommutative=false)
    end
end

# An ordered fold of one storage runs over its whole interior, in order, on the
# calling thread: chunks would each fold their part and each take the seed.
function _local_fold(fold::R, f::F, op::OP, arrays::Tuple{_SingleBlock,Vararg{_SingleBlock}}; kws...) where {R,F,OP}
    _check_same_geometry(first(arrays), Base.tail(arrays), "multi-array reduction")
    return _reduce_views(fold, f, op, map(interior_view, arrays); kws...)
end
# Tiles fold one by one and are combined with `op`.
_local_fold(fold::R, f::F, op::OP, arrays::Tuple; kws...) where {R,F,OP} = _local_mapreduce(fold, f, op, arrays; kws...)

# `mapreduce(f, op, zip(u, v))` is `mapreduce(f ∘ tuple, op, u, v)`: one method
# for every kind (single, collection), the multi-array methods dispatch.
# A mixed pair (a single array with a collection) has no multi-array method
# and is an error here, like `dot`: without this it reached Base's
# `mapreduce(f, op, A, B)`, which materializes `map(f, A, B)` — an error on a
# distributed HaloArray, rank-/tile-local scalar indexing on the serial kinds.
for func in (:mapreduce, :mapfoldl, :mapfoldr)
    @eval function Base.$func(
            f::F, op::OP, z::Iterators.Zip{<:Tuple{AbstractHaloArray,Vararg{AbstractHaloArray}}}; kws...,
        ) where {F, OP}
        g(args...) = f(args)
        return $func(g, op, z.is...; kws...)
    end
    @eval Base.$func(f, op, x::AbstractHaloArray, y::AbstractHaloArray, etc::Vararg{AbstractHaloArray}; kws...) =
        throw(ArgumentError("$($(string(func))) over a $(nameof(typeof(x))) together with a " *
                            "$(nameof(typeof(y))) is not defined: reduce arrays of one kind"))
end

Base.any(f::F, u::AbstractSingleHaloArray) where {F} = _global(_local_any(f, u), |, communicator(u))
Base.all(f::F, u::AbstractSingleHaloArray) where {F} = _global(_local_all(f, u), &, communicator(u))

# The reducer `f` is untyped above so a callable struct reaches the halo-aware
# reductions too (with `F<:Function` it fell to Base's generic, rank-local
# version). Base has `any(f::Function, ::AbstractArray; dims)`, so a plain
# function needs these to resolve the ambiguity; they forward to the untyped
# methods.
for T in (:AbstractSingleHaloArray, :MultiHaloArray)
    @eval begin
        Base.any(f::Function, u::$T) = invoke(Base.any, Tuple{Any,$T}, f, u)
        Base.all(f::Function, u::$T) = invoke(Base.all, Tuple{Any,$T}, f, u)
    end
end

# `==` compares the interiors (ghosts excluded, like every reduction). Without
# this method Base's generic AbstractArray `==` iterates the arrays — which is
# interior-LOCAL, so under MPI each rank would compare only its own subdomain
# and ranks could silently disagree; the `&` combine makes every rank agree.
function Base.:(==)(x::AbstractSingleHaloArray, y::AbstractSingleHaloArray)
    size(x) == size(y) || return false
    return _global(_local_equal(x, y), &, communicator(x))
end

function Base.:(==)(x::AbstractHaloCollection, y::AbstractHaloCollection)
    length(eachfield(x)) == length(eachfield(y)) || return false
    return all(fxy -> fxy[1] == fxy[2], zip(eachfield(x), eachfield(y)))
end

# mapreduce/mapfoldl/mapfoldr over a multi-field container reduce each field
# across the inputs, then reduce the per-field results. One definition covers any
# AbstractHaloCollection via `eachfield`.
# Single collection (the common case: sum/maximum/minimum/norm/…): fold over
# the fields directly, with no intermediate results container. The
# field-combine op is `op` itself; `kws` (e.g. `init`) apply at that combine.
function Base.mapreduce(f::F, op::OP, c::AbstractHaloCollection; kws...) where {F, OP}
    _refuse_dims(kws)
    r = _static_mapreduce(field -> mapreduce(f, op, field), op, eachfield(c))
    return _apply_init(op, r, kws)
end

for func in (:mapfoldl, :mapfoldr)
    @eval function Base.$func(f::F, op::OP, halo::AbstractHaloCollection; kws...) where {F, OP}
        _refuse_dims(kws)
        return $func(field -> $func(f, op, field), op, eachfield(halo); kws...)
    end
end

for func in (:mapreduce, :mapfoldl, :mapfoldr)

    # Two or more collections: combine the i-th field across inputs, then reduce.
    # `map` over the field tuples is allocation-free (a `zip` of tuples would be
    # type-unstable).
    @eval function Base.$func(
            f::F, op::OP, halo::AbstractHaloCollection, etc::Vararg{AbstractHaloCollection}; kws...,
        ) where {F, OP}
        _refuse_dims(kws)
        per_field_results = map((fields...) -> $func(f, op, fields...),
                                map(eachfield, (halo, etc...))...)
        return reduce(op, per_field_results; kws...)
    end
end


# Field-wise all/any for a collection:
# reduce over fields, each field reducing over its own interior.
Base.all(f::F, c::MultiHaloArray) where {F} =
    _static_mapreduce(field -> all(f, field), &, _fields(c))
Base.any(f::F, c::MultiHaloArray) where {F} =
    _static_mapreduce(field -> any(f, field), |, _fields(c))

Base.sum(halo::AbstractHaloArray) = mapreduce(identity, +, halo)
Base.sum(f::F, halo::AbstractHaloArray) where {F} = mapreduce(f, +, halo)
Base.maximum(halo::AbstractHaloArray) = mapreduce(identity, max, halo)
Base.minimum(halo::AbstractHaloArray) = mapreduce(identity, min, halo)

# Fast `sum` (no-arg): contiguous-aware interior reduction (see `_interior_acc`).
# `sum(f, ...)` and max/min keep the generic mapreduce path above.
Base.sum(u::AbstractSingleHaloArray) = _global(_local_sum(identity, u), +, communicator(u))
