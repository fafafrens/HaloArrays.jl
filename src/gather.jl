"""
    gather_haloarray(u; root=0)

Assemble the global interior (ghost-free) data of `u` into an ordinary `Array`.

- MPI [`HaloArray`](@ref): every rank sends its subdomain; `root` returns the
  assembled global array and every other rank returns `nothing`. Collective.
- [`LocalHaloArray`](@ref) / [`ThreadedHaloArray`](@ref): returns the assembled
  interior directly (tiles are stitched in global order); `root` is ignored.
- [`MultiHaloArray`](@ref): a `NamedTuple` with one assembled array per field.
  Distributed collections follow the `HaloArray` rule per field.

The same code therefore works on every backend, e.g. for output:
```julia
A = gather_haloarray(u)
is_root(u) && h5write("snapshot.h5", "rho", A)   # with HDF5.jl
```
"""
function gather_haloarray(halo::HaloArray; root::Int=0)
    comm = halo.topology.cart_comm
    rank = MPI.Comm_rank(comm)
    nproc = MPI.Comm_size(comm)
    N = ndims(halo)
    T = eltype(halo)

    coords = halo.topology.cart_coords
    dims = halo.topology.dims

    local_data = interior_view(halo)

    owned_shape = size(local_data)
    local_len = prod(owned_shape)

    # Gather all buffers as flat arrays
    sendbuf = collect(vec(local_data))
    recvbuf = if rank == root
        Array{T}(undef, local_len * nproc)
    else
        nothing
    end

    MPI.Gather!(sendbuf, recvbuf, comm; root=root)

    # Reconstruct the full array at the root
    if rank == root
        gsize = ntuple(i -> dims[i] * owned_shape[i], Val(N))
        global_array = Array{T}(undef, gsize)

        for r in 0:nproc-1
            coords_r = _with_field_axes(Tuple(MPI.Cart_coords(comm, r)), field_axes(halo), 0)
            offset = ntuple(i -> coords_r[i] * owned_shape[i], Val(N))
            inds = ntuple(i -> (offset[i]+1):(offset[i]+owned_shape[i]), Val(N))

            flat_offset = r * local_len + 1
            subarray = reshape(view(recvbuf, flat_offset:flat_offset + local_len - 1), owned_shape...)
            @views global_array[inds...] .= subarray
        end

        return global_array
    else
        return nothing
    end
end

gather_haloarray(halo::LocalHaloArray; root::Int=0) = Array(interior_view(halo))

function gather_haloarray(halo::ThreadedHaloArray{T,N}; root::Int=0) where {T,N}
    data = Array{T}(undef, size(halo))
    owned = tile_size(halo)
    for tile_id in 1:tile_count(halo)
        coords = tile_coordinates(halo, tile_id)
        inds = ntuple(Val(N)) do d
            ((coords[d] - 1) * owned[d] + 1):(coords[d] * owned[d])
        end
        data[inds...] .= interior_view(halo, tile_id)
    end
    return data
end

function gather_haloarray(halo::MultiHaloArray; root::Int=0)
    fields = map(f -> gather_haloarray(f; root=root), values(halo.arrays))
    return NamedTuple{keys(halo.arrays)}(fields)
end
