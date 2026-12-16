module HaloArraysDiffEqBaseExt

using DiffEqBase
using HaloArrays

# The kinds that can be an ODE state. Narrow on purpose: a method on
# `AbstractHaloArray` would be ambiguous with DiffEqBase's own.
const _State = Union{AbstractSingleHaloArray,MultiHaloArray}

DiffEqBase.recursive_length(halo::_State) = prod(size(halo))
DiffEqBase.NAN_CHECK(halo::_State) = any(DiffEqBase.NAN_CHECK, halo)

function DiffEqBase.ODE_DEFAULT_UNSTABLE_CHECK(dt, halo::AbstractHaloArray, p, t)
    return DiffEqBase.NAN_CHECK(halo)
end

# DiffEqBase rejects a non-Number state element type up front, but only for a
# plain `Array` state; a halo array of SVector/struct cells slipped past that
# check and then failed deep in the solver's initialization (or hung). Apply the
# same rule here so the caller gets SciML's own message immediately.
function DiffEqBase.solve_call(prob::DiffEqBase.SciMLBase.AbstractODEProblem{<:AbstractHaloArray},
        args...; kwargs...)
    T = eltype(prob.u0)
    T <: Number || throw(DiffEqBase.NonNumberEltypeError(T))
    return invoke(DiffEqBase.solve_call, Tuple{Any,Vararg{Any}}, prob, args...; kwargs...)
end

end
