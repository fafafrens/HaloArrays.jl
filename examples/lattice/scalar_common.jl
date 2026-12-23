using HaloArrays
using MPI
using Printf
using Random

if !MPI.Initialized()
    MPI.Init()
end

heatbath_parameters(; mass2=1.0, kappa=1.0) = (;
    mass2,
    kappa,
    denom=mass2 + 4 * kappa,
    sigma=sqrt(inv(mass2 + 4 * kappa)),
)

# The four neighbours in the lattice plane (dimensions 1 and 2). A further
# dimension, if the array has one, is a replica index: nothing couples across it.
@inline neighbor_sum_2d(data, I, e1, e2) = data[I - e1] + data[I + e1] + data[I - e2] + data[I + e2]

# One colour of one field: the same kernel on a LocalHaloArray, on its chunks
# when it is built with `chunks=`, and on each rank of an MPI HaloArray.
# `interior_cells(s, color)` is the global checkerboard (parity of the global
# index): a cell of one colour reads only cells of the other, so the blocks may
# update one colour at the same time, also when they share their storage. `rngs` is a PerBlock:
# the kernel receives the generator of its block.
function update_color!(phi::HaloArrays.AbstractSingleHaloArray, rngs::PerBlock, color::Integer, p)
    foreach_block(phi, rngs) do s, rng
        e1, e2 = unit_vector(s, 1), unit_vector(s, 2)
        @inbounds for cells in interior_cells(s, color), I in cells
            mean = p.kappa * neighbor_sum_2d(s, I, e1, e2) / p.denom
            s[I] = mean + p.sigma * randn(rng)
        end
    end
    return phi
end

# Named fields: each field has its own generators.
function update_color!(fields::MultiHaloArray, rngs::NamedTuple, color::Integer, p)
    foreach((phi, rng) -> update_color!(phi, rng, color, p), eachfield(fields), values(rngs))
    return fields
end

function heatbath_sweep!(phi, rng, p)
    synchronize_halo!(phi)
    update_color!(phi, rng, 0, p)
    synchronize_halo!(phi)
    update_color!(phi, rng, 1, p)
    synchronize_halo!(phi)
    return phi
end

function record_magnetization!(history, phi)
    isnothing(history) || push!(history, observables(phi).mean)
    return history
end

function run_heatbath!(phi, rng, p; sweeps=50, history=nothing)
    fill!(phi, zero(eltype(phi)))
    synchronize_halo!(phi)
    record_magnetization!(history, phi)

    for _ in 1:sweeps
        heatbath_sweep!(phi, rng, p)
        record_magnetization!(history, phi)
    end

    return phi
end

observables(phi) = (; mean=sum(phi) / length(phi), phi2=sum(abs2, phi) / length(phi))

function exact_free_scalar_phi2(n::NTuple{2,<:Integer}, p)
    total = 0.0

    for j in 0:(n[2] - 1), i in 0:(n[1] - 1)
        kx = 2 * pi * i / n[1]
        ky = 2 * pi * j / n[2]
        denom = p.mass2 + 4 * p.kappa - 2 * p.kappa * (cos(kx) + cos(ky))
        total += inv(denom)
    end

    return total / prod(n)
end

# One generator per block of the field: a LocalHaloArray has one block per
# chunk (one by default), and so has each rank of an MPI HaloArray. The stream
# is seeded with the whole (seed, field, rank, block) tuple, so no two blocks
# of any field on any rank share one.
heatbath_stream(seed, field, rank, block) = MersenneTwister(UInt32[seed, field, rank, block])
heatbath_rng(phi::LocalHaloArray, seed, field=0) = PerBlock(b -> heatbath_stream(seed, field, 0, b), phi)
function heatbath_rng(phi::HaloArray, seed, field=0)
    rank = MPI.Comm_rank(communicator(phi))
    return PerBlock(b -> heatbath_stream(seed, field, rank, b), phi)
end

function heatbath_rng(fields::MultiHaloArray, seed)
    names = keys(field_storages(fields))
    rngs = ntuple(i -> heatbath_rng(fields[names[i]], seed, i), Val(length(names)))
    return NamedTuple{names}(rngs)
end

function print_observables(label, phi, obs)
    @printf("%-22s size=%s mean=% .6e phi2=%.6e\n", label, string(size(phi)), obs.mean, obs.phi2)
    return nothing
end

function print_free_scalar_check(label, phi, obs, p)
    exact = exact_free_scalar_phi2(size(phi), p)
    relerr = abs(obs.phi2 - exact) / exact
    @printf("%-22s exact_phi2=%.6e relerr=%.3e\n", label, exact, relerr)
    return nothing
end

function print_magnetization_trace(label, history; width=48)
    isempty(history) && return nothing

    min_m = minimum(history)
    max_m = maximum(history)
    span = max(max_m - min_m, eps(Float64))
    stride = max(1, cld(length(history), width))

    @printf("\n%s magnetization trace\n", label)
    @printf("  min=% .3e max=% .3e final=% .3e\n", min_m, max_m, last(history))

    for i in 1:stride:length(history)
        value = history[i]
        pos = 1 + floor(Int, (value - min_m) / span * (width - 1))
        @printf("%4d |%s*\n", i - 1, repeat(" ", pos - 1))
    end

    return nothing
end
