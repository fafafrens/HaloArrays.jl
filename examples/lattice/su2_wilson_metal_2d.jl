# su2_wilson_metal_2d.jl
#
# 2D pure SU(2) Wilson plaquette Metropolis simulation using:
#   - HaloArrays.jl
#   - Metal.jl
#   - KernelAbstractions.jl
#   - PhiloxRNG.jl
#   - checkerboard colored link updates
#
# Representation:
#   U = a0 I + i a1 σ1 + i a2 σ2 + i a3 σ3
#
# A link is ONE cell, the unit quaternion `SVector{4,Float32}(a0, a1, a2, a3)`.
# The state is a `MultiHaloArray` with a field per link direction, `U.x` and
# `U.y`, each on an `MtlArray` of such cells: the kernel reads a link with one
# load and writes it with one store.

using HaloArrays
using KernelAbstractions
using Metal
using PhiloxRNG
using Printf
using StaticArrays

const KA = KernelAbstractions

const SU2{T} = SVector{4,T}

Base.@kwdef struct SU2WilsonParams{T}
    β::T
    ϵ::T
end

# ─── SU(2) algebra on unit quaternions (CPU and GPU) ─────────────────────────

@inline su2_one(::Type{T}) where {T} = SU2{T}(one(T), zero(T), zero(T), zero(T))

# U†: the conjugate quaternion.
@inline su2_adj(a::SU2) = SU2(a[1], -a[2], -a[3], -a[4])

@inline function su2_mul(a::SU2{T}, b::SU2{T}) where {T}
    return SU2{T}(
        a[1] * b[1] - a[2] * b[2] - a[3] * b[3] - a[4] * b[4],
        a[1] * b[2] + b[1] * a[2] - (a[3] * b[4] - a[4] * b[3]),
        a[1] * b[3] + b[1] * a[3] - (a[4] * b[2] - a[2] * b[4]),
        a[1] * b[4] + b[1] * a[4] - (a[2] * b[3] - a[3] * b[2]),
    )
end

# Re tr(a b), without forming the product.
@inline su2_retr_prod(a::SU2{T}, b::SU2{T}) where {T} =
    2 * (a[1] * b[1] - a[2] * b[2] - a[3] * b[3] - a[4] * b[4])

@inline su2_normalize(a::SU2) = a * inv(sqrt(a[1] * a[1] + a[2] * a[2] + a[3] * a[3] + a[4] * a[4]))

# exp(i α·σ / 2)
@inline function su2_exp_algebra(α::SVector{3,T}) where {T}
    r = sqrt(α[1] * α[1] + α[2] * α[2] + α[3] * α[3])
    iszero(r) && return su2_one(T)
    half = r / 2
    s_over_r = sin(half) / r
    return SU2{T}(cos(half), s_over_r * α[1], s_over_r * α[2], s_over_r * α[3])
end

# ─── State ───────────────────────────────────────────────────────────────────

# Cold start: every link is the identity.
function initialize_su2_links_2d(n::NTuple{2, Int}, halo)
    U = MultiHaloArray(
        LocalHaloArray, SU2{Float32}, n, halo;
        fields = (:x, :y),
        boundary_condition = :periodic,
        storage = Metal.zeros,
    )
    fill!(U, su2_one(Float32))
    synchronize_halo!(U)
    return U
end

# ─── Metropolis update ───────────────────────────────────────────────────────

@inline function su2_counter_2d(
        region::CellCheckerboard{2},
        I::NTuple{2, <:Integer},
        sweep::UInt32,
        color::UInt32,
        dir::UInt32,
    )
    # Global position of the site (1-based, in the whole lattice): its random
    # numbers then do not depend on the halo width, nor on how the lattice is
    # split into tiles or MPI ranks.
    g = global_cell_index(region, I)

    # Lattice extent along x. This example runs on one block, where it is the
    # block's own extent; on several blocks pass `size(U, 1)` to the kernel.
    nx = UInt64(region.full_size[1])

    ctr0 = UInt64(g[1] - 1) + nx * UInt64(g[2] - 1)
    ctr1 = UInt64(sweep) |
        (UInt64(color & 0x0000ffff) << 32) |
        (UInt64(dir & 0x0000ffff) << 48)

    return ctr0, ctr1
end

# The staple Σ of the link U_μ(I): the two paths that close a plaquette with
# it, one on each side along ν (in 2D the only other direction).
# Known limit: the backward path reads the diagonal neighbour I + eμ - eν. At a
# corner of a block or tile that is a corner ghost cell, which the halo refresh
# does not fill (it exchanges faces only), so one link per block corner sees a
# zero link there.
Base.@propagate_inbounds function staple(Uμ, Uν, I, eμ, eν)
    forward = su2_mul(su2_mul(Uν[I + eμ], su2_adj(Uμ[I + eν])), su2_adj(Uν[I]))
    backward = su2_mul(su2_mul(su2_adj(Uν[I + eμ - eν]), su2_adj(Uμ[I - eν])), Uν[I - eν])
    return forward + backward
end

# One colour of the links along μ (`dir`); `Uν` are the links along the other
# direction, `eμ` and `eν` the steps to the neighbouring cells.
@kernel function su2_metropolis_kernel!(
        Uμ, Uν,
        region::CellCheckerboard{2},
        eμ::CartesianIndex{2}, eν::CartesianIndex{2},
        params::SU2WilsonParams{Float32},
        key::UInt64,
        sweep::UInt32,
        color::UInt32,
        dir::UInt32,
    )
    J = @index(Global, NTuple)
    cell = cell_index(region, J)

    if is_cell_index_inbounds(region, cell)
        I = CartesianIndex(cell)

        @inbounds begin
            ctr0, ctr1 = su2_counter_2d(region, cell, sweep, color, dir)
            r1, r2, r3, r4 = randu01_f32(ctr0, ctr1, key)

            α1 = params.ϵ * (2.0f0 * r1 - 1.0f0)
            α2 = params.ϵ * (2.0f0 * r2 - 1.0f0)
            α3 = params.ϵ * (2.0f0 * r3 - 1.0f0)
            R = su2_exp_algebra(SVector(α1, α2, α3))

            U = Uμ[I]
            Unew = su2_normalize(su2_mul(R, U))                   # U' = R U
            Σ = staple(Uμ, Uν, I, eμ, eν)
            ΔS = -0.5f0 * params.β * (su2_retr_prod(Unew, Σ) - su2_retr_prod(U, Σ))

            if ΔS <= 0.0f0 || r4 < exp(-ΔS)
                Uμ[I] = Unew
            end
        end
    end
end

function su2_wilson_sweep!(
        kernel!,
        U,
        params::SU2WilsonParams{Float32},
        key::UInt64,
        sweep::Integer,
    )
    # Ghost-fill broadcasts and kernels share the backend queue, so each color's
    # halo refresh is ordered before its kernel without a host sync in between.
    for μ in 1:2, color in 0:1
        synchronize_halo!(U)

        ν = 3 - μ
        foreach_block(U) do s
            links = (s.x, s.y)                                    # blocks, indexed by direction
            region = interior_cell_window(s, color; compressed_dim = 2)
            any(iszero, region.size) || kernel!(
                links[μ], links[ν],
                region,
                unit_vector(s, μ), unit_vector(s, ν),
                params,
                key,
                UInt32(sweep),
                UInt32(color),
                UInt32(μ);
                ndrange = region.size,
            )
        end
    end

    # No sync at the end of the sweep: the next sweep refreshes halos itself, and
    # host reads such as `Array(...)` wait for the queued device work.
    return U
end

# ─── Measurement (on the host) ───────────────────────────────────────────────

# (1/2) Re tr of the plaquette at I.
Base.@propagate_inbounds plaquette(Ux, Uy, I, e1, e2) =
    su2_mul(su2_mul(su2_mul(Ux[I], Uy[I + e1]), su2_adj(Ux[I + e2])), su2_adj(Uy[I]))[1]

function average_plaquette(U)
    synchronize_halo!(U)

    Ux, Uy = Array(parent(U.x)), Array(parent(U.y))               # the padded links, on the host
    e1, e2 = unit_vector(U, 1), unit_vector(U, 2)
    cells = CartesianIndices(interior_range(U.x))

    s = 0.0
    @inbounds for I in cells
        s += Float64(plaquette(Ux, Uy, I, e1, e2))
    end

    return s / length(cells)
end

function run_su2_wilson_metal_haloarray_2d(;
        n = (64, 64),
        nsweeps = 2_000,
        measure_every = 100,
        β = 2.0f0,
        ϵ = 0.35f0,
        groupsize = (16, 16),
        key = UInt64(0x123456789abcdef0),
    )
    halo = 1

    U = initialize_su2_links_2d(n, halo)

    backend = KA.get_backend(parent(U.x))
    @show backend

    kernel! = su2_metropolis_kernel!(backend, groupsize)

    params = SU2WilsonParams(β = Float32(β), ϵ = Float32(ϵ))

    @printf("2D pure SU(2) Wilson Metropolis with Metal + HaloArrays + PhiloxRNG\n")
    @printf(" lattice: %d x %d\n", n[1], n[2])
    @printf(" groupsize: %s\n", string(groupsize))
    @printf(" β = %.4f, ϵ = %.4f\n", params.β, params.ϵ)
    @printf(" Philox key: 0x%016x\n", key)

    for sweep in 1:nsweeps
        su2_wilson_sweep!(kernel!, U, params, key, sweep)

        if sweep % measure_every == 0
            plaq = average_plaquette(U)
            @printf(" sweep %6d | <P> = %.8f\n", sweep, plaq)
        end
    end

    synchronize_halo!(U)   # sweeps leave ghost cells stale; return a synced field
    return U
end

function main()
    run_su2_wilson_metal_haloarray_2d()
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
