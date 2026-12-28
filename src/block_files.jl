# A restart point without a library: every process writes the cells of its own
# block to its own file, as raw bytes behind a short header.
#
#   file   = magic, stamp (UInt64), number of processes (Int64), then one record per array
#   record = element type (name, bytes), number of dimensions, the global range
#            of the block along each dimension, the interior in column-major order
#
# The stamp is one number per save, the same on every process: files of two
# different saves are told apart when they are read.

const _BLOCK_MAGIC = "HaloArrays blocks 1\n"

_process_count(::Nothing) = 1
_process_count(comm::MPI.Comm) = MPI.Comm_size(comm)

_block_file(path::AbstractString, ::Nothing) = String(path)
_block_file(path::AbstractString, comm::MPI.Comm) = string(path, ".rank", MPI.Comm_rank(comm))

_shared_stamp(::Nothing) = time_ns()
_shared_stamp(comm::MPI.Comm) = MPI.bcast(time_ns(), comm)

_same_stamp(stamp::UInt64, ::Nothing) = true
_same_stamp(stamp::UInt64, comm::MPI.Comm) = MPI.Allreduce(stamp, min, comm) == MPI.Allreduce(stamp, max, comm)

_barrier(::Nothing) = nothing
_barrier(comm::MPI.Comm) = MPI.Barrier(comm)

"""
    save_blocks(path, u)

Write the interior (ghost-free) cells of `u` as a restart point, to be read
back with [`load_blocks!`](@ref). No library is needed: the file is a short
header and the raw bytes of the cells.

- A [`LocalHaloArray`](@ref) writes the one file `path`. A [`HaloArray`](@ref)
  writes one file per process, `path.rank0`, `path.rank1`, ...: every rank its
  own block, nothing is gathered. Collective.
- A [`MultiHaloArray`](@ref) writes its arrays one after the other into the
  same file, nested collections included.
- Device storage is copied to the host one array at a time.
- The new file replaces the old one only when it is complete (it is written
  under a temporary name and renamed), so a job stopped in the middle of a save
  keeps the previous restart point. On several ranks every file is complete
  before the first is replaced.

The element type must be a bits type (numbers, static arrays). The bytes are
those of the machine that writes: the file is a restart point, not an archive;
results that must be read elsewhere go to HDF5 ([`append_haloarray!`](@ref)).

```julia
save_blocks("restart.bin", state)          # every 30 minutes, same name
load_blocks!(state, "restart.bin")         # in the next job
synchronize_halo!(state)                   # ghosts are not stored
```
"""
function save_blocks(path::AbstractString, u::AbstractHaloArray)
    comm = communicator(u)
    stamp = _shared_stamp(comm)
    file = _block_file(path, comm)
    temporary = file * ".tmp"
    open(temporary, "w") do io
        write(io, _BLOCK_MAGIC)
        write(io, stamp)
        write(io, Int64(_process_count(comm)))
        _write_blocks(io, u)
    end
    _barrier(comm)
    mv(temporary, file; force=true)
    return nothing
end

"""
    load_blocks!(u, path) -> u

Fill the interior cells of `u` from a restart point written by
[`save_blocks`](@ref), bit for bit. Ghost cells are not stored: call
[`synchronize_halo!`](@ref) afterwards.

`u` must be laid out as the saved array was: same number of processes, same
block on every rank, same element type, same arrays in a collection. Anything
else is refused before a cell is written, as are files that belong to two
different saves. Halo width, chunks, boundary conditions and the storage (host
or device) are free to differ.
"""
function load_blocks!(u::AbstractHaloArray, path::AbstractString)
    comm = communicator(u)
    file = _block_file(path, comm)
    open(file, "r") do io
        String(read(io, ncodeunits(_BLOCK_MAGIC))) == _BLOCK_MAGIC ||
            throw(ArgumentError("`$file` was not written by `save_blocks`."))
        stamp = read(io, UInt64)
        saved = read(io, Int64)
        saved == _process_count(comm) || throw(ArgumentError(
            "`$file` was saved on $saved processes, the array lives on $(_process_count(comm))."))
        _same_stamp(stamp, comm) || throw(ArgumentError(
            "the files `$path.rank*` do not belong to one save."))
        data = position(io)
        _check_blocks(io, u)
        eof(io) || throw(ArgumentError("`$file` holds more arrays than the collection it is read into."))
        seek(io, data)
        _read_blocks!(io, u)
    end
    return u
end

_write_blocks(io::IO, c::AbstractHaloCollection) = foreach(field -> _write_blocks(io, field), eachfield(c))
_read_blocks!(io::IO, c::AbstractHaloCollection) = foreach(field -> _read_blocks!(io, field), eachfield(c))

function _write_blocks(io::IO, u::AbstractSingleHaloArray)
    _write_record_header(io, _record_header(u))
    write(io, _host(interior_view(u)))
    return nothing
end

# The whole file is compared with the array before a cell is written.
_check_blocks(io::IO, c::AbstractHaloCollection) = foreach(field -> _check_blocks(io, field), eachfield(c))
function _check_blocks(io::IO, u::AbstractSingleHaloArray)
    eof(io) && throw(ArgumentError("the file holds fewer arrays than the collection it is read into."))
    saved, here = _read_record_header(io), _record_header(u)
    saved == here || throw(ArgumentError(
        "the saved block (element type, bytes, global range) is $saved, the array's is $here."))
    skip(io, sizeof(eltype(u)) * length(interior_view(u)))
    return nothing
end

function _read_blocks!(io::IO, u::AbstractSingleHaloArray)
    _read_record_header(io)
    cells = interior_view(u)
    buffer = read!(io, Array{eltype(u)}(undef, size(cells)))
    cells .= _on_storage(parent(u), buffer)
    return u
end

# What must agree between the saved block and the array it is read into.
function _record_header(u::AbstractSingleHaloArray)
    T = eltype(u)
    isbitstype(T) || throw(ArgumentError("a restart file holds bits types only, got $T."))
    owned = map(r -> (Int64(first(r)), Int64(last(r))), eachindex(u).indices)
    return (_type_name(T), Int64(sizeof(T)), collect(owned))
end

# The name with its modules, whatever the session has imported.
_type_name(::Type{T}) where {T} = sprint(show, T; context=:module => nothing)

function _write_record_header(io::IO, (name, bytes, owned))
    write(io, Int64(ncodeunits(name)), name, bytes, Int64(length(owned)))
    foreach(r -> write(io, r[1], r[2]), owned)
    return nothing
end

function _read_record_header(io::IO)
    name = String(read(io, read(io, Int64)))
    bytes = read(io, Int64)
    owned = [(read(io, Int64), read(io, Int64)) for _ in 1:read(io, Int64)]
    return (name, bytes, owned)
end

# Host storage is written where it lies; a device array comes through the host.
_host(cells::SubArray{<:Any,<:Any,<:Array}) = cells
_host(cells::AbstractArray) = Array(cells)
_on_storage(::Array, buffer::Array) = buffer
_on_storage(storage::AbstractArray, buffer::Array) = copyto!(similar(storage, eltype(buffer), size(buffer)), buffer)
