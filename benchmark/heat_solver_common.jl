_as_tuple(x::Number, n::Int) = ntuple(_ -> x, n)
_as_tuple(x, ::Int) = Tuple(x)

function stable_heat_dt(alpha, cfl, dx)
    dxs = dx isa Number ? (dx,) : Tuple(dx)
    return cfl / (alpha * sum(inv(abs2(d)) for d in dxs))
end

function problem_size_from_topology(interior_size, topology_dims)
    return ntuple(d -> interior_size[d] * topology_dims[d], length(interior_size))
end

function heat_initial_value(I, problem_size)
    center = ntuple(d -> (problem_size[d] + 1) / 2, length(problem_size))
    widths = ntuple(d -> problem_size[d] / 10, length(problem_size))
    exponent = sum(((I[d] - center[d]) / widths[d])^2 for d in eachindex(I))
    return exp(-exponent)
end

# One kernel for every backend: `foreach_block` hands it the block of `dest` and
# of `src` (one per chunk of an array built with `chunks=`, run on its thread backend).
@inline function _heat_step_block!(d, s, alpha, dt, dxs, ::Val{N}) where {N}
    offsets = unit_vector(s)
    @inbounds for I in interior_cells(s)
        laplacian = zero(eltype(s))
        for dim in 1:N
            offset = offsets[dim]
            laplacian += (s[I + offset] - 2 * s[I] + s[I - offset]) / dxs[dim]^2
        end
        d[I] = s[I] + alpha * dt * laplacian
    end
    return d
end

function fill_heat_initial!(halo, problem_size)
    fill_from_global_indices!(halo) do I
        heat_initial_value(I, problem_size)
    end
    synchronize_halo!(halo)
    return halo
end

function heat_step!(dest, src, alpha, dt, dx)
    N = ndims(src)
    dxs = _as_tuple(dx, N)
    foreach_block(dest, src) do d, s
        _heat_step_block!(d, s, alpha, dt, dxs, Val(N))
    end
    return dest
end

function copy_halo_storage!(dest, src)
    foreach_block(dest, src) do d, s
        copyto!(parent(d), parent(s))
    end
    return dest
end

function solve_heat_steps!(u, scratch; steps, alpha, dt, dx)
    current = u
    next = scratch

    for _ in 1:steps
        synchronize_halo!(current)
        heat_step!(next, current, alpha, dt, dx)
        current, next = next, current
    end

    synchronize_halo!(current)
    if current !== u
        copy_halo_storage!(u, current)
        synchronize_halo!(u)
    end
    return u
end

function heat_single_step!(scratch, u; alpha, dt, dx)
    synchronize_halo!(u)
    heat_step!(scratch, u, alpha, dt, dx)
    return scratch
end

snapshot_interior(halo) = gather_haloarray(halo)

function benchmark_case!(rows, benchmark, name, f, samples, warmups, metadata; comm=nothing, rank=0)
    times = benchmark_times!(f, samples, warmups; comm=comm)
    if rank == 0
        print_summary(name, times)
        push!(rows, benchmark_record(benchmark, name, times; metadata=copy(metadata)))
    end
    return times
end

function benchmark_case!(rows, benchmark, name, f, samples, warmups, metadata, timer::Symbol)
    times = benchmark_times!(f, samples, warmups, timer)
    print_summary(name, times)
    push!(rows, benchmark_record(benchmark, name, times; metadata=copy(metadata)))
    return times
end
