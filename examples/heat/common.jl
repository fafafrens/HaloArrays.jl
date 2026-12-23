using HaloArrays

# Shared pieces of the heat examples. Everything here is written once and runs
# on a LocalHaloArray (in one block or in chunks on threads) and an MPI HaloArray alike.

_as_tuple(x::Number, ::Val{N}) where {N} = ntuple(_ -> x, Val(N))
_as_tuple(x, ::Val{N}) where {N} = Tuple(x)

_spacings(dx::Number) = (dx,)
_spacings(dx) = Tuple(dx)

# Explicit Euler is stable for  α Δt Σ_d 1/Δx_d² ≤ 1/2;  cfl is that product.
stable_heat_dt(alpha, cfl, dx) = cfl / (alpha * sum(d -> inv(abs2(d)), _spacings(dx)))

_gaussian_widths(::Nothing, gsize) = map(n -> n / 10, gsize)
_gaussian_widths(widths, gsize) = Tuple(widths)

# A Gaussian centred in the global domain, with ghosts filled.
function fill_centered_gaussian!(u; baseline=1.0, amplitude=1.0, widths=nothing)
    N = ndims(u)
    gsize = size(u)
    center = map(n -> (n + 1) / 2, gsize)
    widths_tuple = _gaussian_widths(widths, gsize)

    fill_from_global_indices!(u) do I
        exponent = sum(((I[d] - center[d]) / widths_tuple[d])^2 for d in 1:N)
        return baseline + amplitude * exp(-exponent)
    end
    synchronize_halo!(u)
    return u
end

# One explicit Euler step,  u_next = u_old + α Δt ∇²u_old,  with the centred
# second difference along every dimension. The ghosts of u_old must be current.
function heat_step!(u_next, u_old, alpha, dt, dx)
    dxs = _as_tuple(dx, Val(ndims(u_old)))
    foreach_block(u_next, u_old) do next, old
        offsets = unit_vector(old)
        @inbounds for I in interior_cells(old)
            laplacian = zero(old[I])
            for dim in eachindex(dxs)
                offset = offsets[dim]
                laplacian += (old[I + offset] - 2 * old[I] + old[I - offset]) / dxs[dim]^2
            end
            next[I] = old[I] + alpha * dt * laplacian
        end
    end
    return u_next
end

function solve_heat!(u; alpha, dt, dx, nt)
    current = u
    next = similar(u)

    for _ in 1:nt
        synchronize_halo!(current)
        heat_step!(next, current, alpha, dt, dx)
        current, next = next, current
    end

    synchronize_halo!(current)
    if current !== u
        copyto!(u, current)
        synchronize_halo!(u)
    end
    return u
end

# Right-hand side for an ODE solver: du = α ∇²u, from a unit Euler step,
# (u + α ∇²u) - u.
function heat_rhs!(du, u, p, t)
    alpha, dx = p
    synchronize_halo!(u)
    heat_step!(du, u, alpha, one(eltype(u)), dx)
    du .-= u
    return du
end

# `sum` is global on every backend (one Allreduce on MPI) and `length` is the
# global cell count.
interior_mean(u) = sum(u) / length(u)
