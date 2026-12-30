# Adapt.jl integration — move a halo array between host and device, e.g.
# `cu(halo)`, `adapt(CuArray, halo)`, `adapt(MtlArray, halo)`.
#
# The critical point: the MPI send/recv buffers that live inside a `HaloArray`
# MUST end up on the same device as `data`. If they stayed on the host, every
# exchange would copy device↔host across the PCIe/NVLink boundary and hand *host*
# pointers to MPI — exactly what a GPU-aware-MPI, one-rank-per-GPU run is meant to
# avoid. Rather than adapt the existing buffers piecewise, we adapt `data` and then
# REBUILD the buffers from it: `make_*_buffers` does `similar(data-view, …)`, so a
# device parent yields device buffers automatically. This reuses the exact
# construction path, so the result is indistinguishable from a natively
# device-constructed `HaloArray`. The topology is device-agnostic metadata and
# passes through unchanged; the transient `comm_state` is recreated.
#
# The boundary conditions move too: a rule runs inside the fill kernel on GPU
# storage, so an array it captures (a lookup table, an inflow profile) has to
# be a device array. `adapt` rebuilds a closure with adapted captures, and the
# `FunctionBC` method below passes that through; the built-in conditions hold
# no arrays and come back unchanged. A custom rule type with array fields
# defines its own `Adapt.adapt_structure` method, like any other struct.

Adapt.adapt_structure(to, bc::FunctionBC) = FunctionBC(Adapt.adapt(to, bc.f))
function Adapt.adapt_structure(to, bc::PerComponent)
    rules = map(rule -> Adapt.adapt(to, rule), bc.rules)
    return PerComponent{typeof(rules)}(rules)
end

# The chunks follow the storage: a device array runs as one (`_storage_loop`).
function Adapt.adapt_structure(to, h::AbstractSingleHaloArray)
    data = Adapt.adapt(to, h.data)
    return _like(h, data, Adapt.adapt(to, h.boundary_condition), _storage_loop(data, h.loop))
end

# Collections: without this, Adapt's generic AbstractArray
# recursion strips the wrapper and returns a bare device array — losing the halo
# metadata (BCs, topology, field names). Adapt each field/inner array through
# the methods above and rebuild the same wrapper.
Adapt.adapt_structure(to, c::MultiHaloArray) =
    map_field(a -> Adapt.adapt(to, a), c)

# A cell geometry moves with its coordinate system: adapt the fields (through
# the collection rule above) and rewrap. Without this, Adapt's generic fallback
# returns the wrapper unchanged — still on host arrays, with no error.
Adapt.adapt_structure(to, g::CellGeometry) =
    CellGeometry(coordinate_system(g), Adapt.adapt(to, parent(g)))
