# su2_wilson_local_threaded_2d.jl
#
# 2D pure SU(2) Wilson plaquette action, checkerboard Metropolis, on a
# LocalHaloArray and on a ThreadedHaloArray with the same kernel.
#
# A link is a unit quaternion, U = a0 I + i a1 σ1 + i a2 σ2 + i a3 σ3, stored
# as ONE cell: an `SVector{4,Float32}`. The state is a `MultiHaloArray` with a
# field per link direction, `U.x` and `U.y`, so a kernel reads a whole link
# with one load, `Ux[I]`, and a neighbour with `Uy[I + e1]`.

using HaloArrays
using Printf
using Random
using StaticArrays

const SU2{T} = SVector{4,T}

Base.@kwdef struct SU2WilsonCPUParams{T}
    beta::T
    proposal_eps::T
end

# ─── SU(2) algebra on unit quaternions ───────────────────────────────────────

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
function cold_su2_links(FT, block_size::NTuple{2,Int}, halo; kwargs...)
    U = MultiHaloArray(FT, SU2{Float32}, block_size, halo;
        fields=(:x, :y), boundary_condition=:periodic, kwargs...)
    fill!(U, su2_one(Float32))
    synchronize_halo!(U)
    return U
end

initialize_su2_links_2d(::Type{LocalHaloArray}, n::NTuple{2,Int}, halo) =
    cold_su2_links(LocalHaloArray, n, halo)

# The tiles need not match the thread count: the array's thread backend
# spreads them over the threads there are.
function initialize_su2_links_2d(::Type{ThreadedHaloArray}, n::NTuple{2,Int}, halo;
        tile_dims=(1, Base.Threads.nthreads()))
    all(iszero, n .% tile_dims) ||
        throw(ArgumentError("problem size $n is not divisible by tile_dims $tile_dims"))
    return cold_su2_links(ThreadedHaloArray, n .÷ tile_dims, halo; dims=tile_dims)
end

# ─── Metropolis update ───────────────────────────────────────────────────────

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

# A random group element near the identity and the acceptance number.
@inline function random_su2_left_step(rng, eps::T) where {T}
    α1 = eps * (2 * rand(rng, T) - 1)
    α2 = eps * (2 * rand(rng, T) - 1)
    α3 = eps * (2 * rand(rng, T) - 1)
    return su2_exp_algebra(SVector(α1, α2, α3)), rand(rng, T)
end

Base.@propagate_inbounds function metropolis_link!(Uμ, Uν, I, eμ, eν, params, rng)
    R, accept = random_su2_left_step(rng, params.proposal_eps)

    U = Uμ[I]
    Unew = su2_normalize(su2_mul(R, U))                           # U' = R U
    Σ = staple(Uμ, Uν, I, eμ, eν)
    ΔS = -(params.beta / 2) * (su2_retr_prod(Unew, Σ) - su2_retr_prod(U, Σ))

    if ΔS <= 0 || accept < exp(-ΔS)
        Uμ[I] = Unew
    end
    return nothing
end

# One colour of the links along μ, every block with its own random stream. The
# colour is the parity of the global index, so blocks agree at their seams and
# links of one colour and direction do not enter each other's staples.
function update_links!(U, rngs::PerBlock, params, μ::Int, color::Int)
    ν = 3 - μ

    foreach_block(U, rngs) do s, rng                      # the generator of this block
        links = eachfield(s)                              # (x, y): indexed by direction
        Uμ, Uν = links[μ], links[ν]
        eμ, eν = unit_vector(s, μ), unit_vector(s, ν)
        for cells in interior_cells(s, color)
            @inbounds for I in cells
                metropolis_link!(Uμ, Uν, I, eμ, eν, params, rng)
            end
        end
    end

    return U
end

# `rngs` holds one generator per block (one in all for a LocalHaloArray).
function su2_wilson_sweep!(U, rngs, params)
    for μ in 1:2, color in 0:1
        update_links!(U, rngs, params, μ, color)
        synchronize_halo!(U)
    end
    return U
end

# ─── Measurement ─────────────────────────────────────────────────────────────

# (1/2) Re tr of the plaquette at I.
Base.@propagate_inbounds plaquette(Ux, Uy, I, e1, e2) =
    su2_mul(su2_mul(su2_mul(Ux[I], Uy[I + e1]), su2_adj(Ux[I + e2])), su2_adj(Uy[I]))[1]

function average_plaquette(U)
    synchronize_halo!(U)
    total = mapreduce_block(+, U) do b
        Ux, Uy = b.x, b.y
        e1, e2 = unit_vector(b, 1), unit_vector(b, 2)
        s = 0.0
        @inbounds for I in interior_cells(b)
            s += Float64(plaquette(Ux, Uy, I, e1, e2))
        end
        s
    end
    return total / length(U.x)
end

# ─── Drivers ─────────────────────────────────────────────────────────────────

function run_sweeps!(label, U, rngs, params; nsweeps, measure_every)
    for sweep in 1:nsweeps
        su2_wilson_sweep!(U, rngs, params)
        sweep % measure_every == 0 &&
            @printf(" %-8s sweep %6d | <P> = %.8f\n", label, sweep, average_plaquette(U))
    end
    return U
end

function run_local_su2_wilson_2d(; n=(32, 32), nsweeps=100, measure_every=20,
        beta=2.0f0, proposal_eps=0.35f0, seed=1234)
    U = initialize_su2_links_2d(LocalHaloArray, n, 1)
    rngs = PerBlock(_ -> MersenneTwister(seed), U)
    params = SU2WilsonCPUParams(beta=Float32(beta), proposal_eps=Float32(proposal_eps))

    @printf("2D pure SU(2) Wilson Metropolis with LocalHaloArray\n")
    @printf(" lattice: %d x %d beta=%.4f eps=%.4f\n", n[1], n[2], params.beta, params.proposal_eps)

    return run_sweeps!("local", U, rngs, params; nsweeps, measure_every)
end

# The Markov chain depends on the tiling: tile `t` draws from its own stream,
# seeded `seed + t`, so another `tile_dims` (or thread count, through the
# default) gives other numbers with the same statistics. For a fixed
# `tile_dims` the run is reproducible whatever the number of threads.
function run_threaded_su2_wilson_2d(; n=(32, 32), nsweeps=100, measure_every=20,
        beta=2.0f0, proposal_eps=0.35f0, seed=1234,
        tile_dims=(1, Base.Threads.nthreads()))
    U = initialize_su2_links_2d(ThreadedHaloArray, n, 1; tile_dims)
    rngs = PerBlock(t -> MersenneTwister(seed + t), U)
    params = SU2WilsonCPUParams(beta=Float32(beta), proposal_eps=Float32(proposal_eps))

    @printf("2D pure SU(2) Wilson Metropolis with ThreadedHaloArray\n")
    @printf(" lattice: %d x %d tile_dims=%s threads=%d beta=%.4f eps=%.4f\n",
        n[1], n[2], string(tile_dims), Base.Threads.nthreads(), params.beta, params.proposal_eps)

    return run_sweeps!("threaded", U, rngs, params; nsweeps, measure_every)
end

function main(; n=(32, 32), nsweeps=100, measure_every=20, kwargs...)
    local_U = run_local_su2_wilson_2d(; n, nsweeps, measure_every)
    threaded_U = run_threaded_su2_wilson_2d(; n, nsweeps, measure_every, kwargs...)

    @printf("\nfinal local plaquette:    %.8f\n", average_plaquette(local_U))
    @printf("final threaded plaquette: %.8f\n", average_plaquette(threaded_U))
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
