# ============================================================
# 1-D Special Relativistic Hydrodynamics — coupled outflow BC
#
#   julia --project=examples examples/finite_volume/relativistic_hydro_1d.jl
#
# Relativistic Sod shock tube with a *coupled* characteristic outflow
# boundary: the x-ghosts are filled by recovering the primitive state at the
# edge, clamping the velocity against inflow, and converting back to conserved
# form — all three components written together because the primitive recovery
# couples them.  This is the use case for AbstractCoupledBoundaryCondition.
#
# The physics/numerics (EOS, Rusanov flux, face-loop FV update, SSP-RK2) live
# in relativistic_common.jl.  See relativistic_hydro_repeating_1d.jl for the
# simpler per-component :repeating outflow.
# ============================================================

include("relativistic_common.jl")

# Coupled outflow: recover primitives at the boundary cell, clamp the velocity
# so there is no inflow, convert back to conserved form, fill all three ghosts.
# The BC carries the EOS, since the recovery/conversion are thermodynamic.
struct RelativisticOutflow{E<:AbstractEOS} <: AbstractCoupledBoundaryCondition
    eos::E
end

function HaloArrays.apply_coupled_bc!(bc::RelativisticOutflow, state, side::Side{Sd}, ::Dim{1}) where {Sd}
    edge  = edge_view(state, side, Dim(1))       # (component, layer) of the cells at the wall
    ghost = ghost_view(state, side, Dim(1))
    ρ, v, p = prim_from_cons(bc.eos, SVector(edge[1, 1], edge[2, 1], edge[3, 1]))
    v = Sd == 1 ? max(v, 0.0) : min(v, 0.0)   # no supersonic inflow
    ghost .= cons_from_prim(bc.eos, ρ, v, p)     # the three components of every ghost cell
    return nothing
end

# x-boundaries opt out of the per-component BC so the coupled hook can fill them.
make_state(nx) = LocalHaloArray(Float64, (nx,), 1; leading_axes=(3,), boundary_condition=:noboundary)

eos = IdealGas(5.0 / 3.0)
run_relativistic_sod(make_state, u -> apply_coupled_bc!(RelativisticOutflow(eos), u);
    eos=eos, label="coupled characteristic outflow")
