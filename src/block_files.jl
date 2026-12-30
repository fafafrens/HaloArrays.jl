# A restart point without a library: every process writes the cells of its own
# block to its own file, as raw bytes behind a short header.
#
#   file   = magic, stamp (UInt64), number of processes (Int64), then one record per array
#   record = element type (name, bytes), number of dimensions, the global range
#            of the block along each dimension, the interior in column-major order
#
# The stamp is one number per save, the same on every process. One process has
# the one file `path`, replaced by a rename. Several processes cannot rename
# their files together, so each save is a generation: rank `r` writes
# `path.rank<r>.<stamp>`, and when all are complete the root writes the stamp
# into the small file `path`. That file names the restart point; a save that
# was interrupted leaves it on the previous generation, whose files are removed
# only after the new one is named.

const _BLOCK_MAGIC = "HaloArrays blocks 1\n"
const _GENERATION_MAGIC = "HaloArrays generation 1\n"

_process_count(::Nothing) = 1
_process_count(comm::MPI.Comm) = MPI.Comm_size(comm)

_shared_stamp(::Nothing) = time_ns()
_shared_stamp(comm::MPI.Comm) = MPI.bcast(time_ns(), comm)

_block_file(path::AbstractString, ::Nothing, stamp) = String(path)
_block_file(path::AbstractString, comm::MPI.Comm, stamp::UInt64) =
    string(_rank_prefix(path, comm), string(stamp; base=16))
_rank_prefix(path::AbstractString, comm::MPI.Comm) = string(path, ".rank", MPI.Comm_rank(comm), ".")

# A file appears under its name only when it is complete; a write that fails leaves nothing behind.
function _write_complete(write_to, file::AbstractString)
    temporary = file * ".tmp"
    try
        open(write_to, temporary, "w")
        mv(temporary, file; force=true)
    catch
        rm(temporary; force=true)
        rethrow()
    end
    return nothing
end

function _expect_magic(io::IO, magic::String, file::AbstractString)
    String(read(io, ncodeunits(magic))) == magic || throw(ArgumentError("`$file` was not written by `save_blocks`."))
    return nothing
end

# Naming the generation: the one step that makes a save on several processes
# the restart point. It comes after every block file is complete, and every
# process learns whether the root could write the name.
_name_generation(path::AbstractString, ::Nothing, stamp::UInt64) = nothing
function _name_generation(path::AbstractString, comm::MPI.Comm, stamp::UInt64)
    _everywhere("save_blocks", comm) do
        MPI.Comm_rank(comm) == 0 && _write_complete(path) do io
            write(io, _GENERATION_MAGIC, stamp)
        end
    end
    return nothing
end

_remove_older_generations(path::AbstractString, ::Nothing, stamp::UInt64) = nothing
function _remove_older_generations(path::AbstractString, comm::MPI.Comm, stamp::UInt64)
    directory, prefix = dirname(abspath(path)), basename(_rank_prefix(path, comm))
    current = basename(_block_file(path, comm, stamp))
    for name in readdir(directory)
        startswith(name, prefix) && name != current && rm(joinpath(directory, name); force=true)
    end
    return nothing
end

# The generation `path` names: read on the root, the same answer (or the same error) everywhere.
_named_generation(path::AbstractString, ::Nothing) = nothing
function _named_generation(path::AbstractString, comm::MPI.Comm)
    named = MPI.Comm_rank(comm) == 0 ? _attempt(() -> _read_generation(path)) : nothing
    return _result(MPI.bcast(named, comm))
end
function _read_generation(path::AbstractString)
    open(path, "r") do io
        _expect_magic(io, _GENERATION_MAGIC, path)
        read(io, UInt64)
    end
end

struct _Refused
    reason::String
end
_attempt(f) = try f() catch e; _Refused(sprint(showerror, e)) end
_result(x) = x
_is_refused(x) = false
_is_refused(::_Refused) = true
_result(r::_Refused) = throw(ArgumentError(r.reason))

_is_generation(saved::UInt64, ::Nothing) = true
_is_generation(saved::UInt64, named::UInt64) = saved == named

# A step run on every process: when it fails on one, all of them throw, so
# none is left waiting for the others.
function _everywhere(step, what::String, comm)
    outcome = _attempt(step)
    _refused_anywhere(_is_refused(outcome), comm) || return nothing
    _result(outcome)
    throw(ArgumentError("`$what` failed on another process."))
end
_refused_anywhere(refused::Bool, ::Nothing) = refused
_refused_anywhere(refused::Bool, comm::MPI.Comm) = MPI.Allreduce(Int(refused), max, comm) == 1

"""
    save_blocks(path, u)

Write the interior (ghost-free) cells of `u` as a restart point, to be read
back with [`load_blocks!`](@ref). No library is needed: a file is a short
header and the raw bytes of the cells.

- A [`LocalHaloArray`](@ref) writes the one file `path`.
- A [`HaloArray`](@ref) writes one file per process, `path.rank0.<save>`,
  `path.rank1.<save>`, ...: every rank its own block, nothing is gathered. The
  small file `path` names the save that is the restart point. Collective.
- A [`MultiHaloArray`](@ref) writes its arrays one after the other into the
  same file, nested collections included.
- Device storage is copied to the host one array at a time.
- A save that cannot write (disk full, a path one process does not see)
  throws an `ArgumentError` on every process and keeps the previous restart
  point.
- A job stopped in the middle of a save keeps the previous restart point: a
  file appears under its name only when it is complete, and on several
  processes `path` is rewritten, in one step, only when every block is on
  disk; the files of the previous save are removed after that.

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
    file = _block_file(path, comm, stamp)
    _everywhere("save_blocks", comm) do
        _write_complete(file) do io
            write(io, _BLOCK_MAGIC, stamp, Int64(_process_count(comm)))
            _write_blocks(io, u)
        end
    end
    _name_generation(path, comm, stamp)
    _remove_older_generations(path, comm, stamp)
    return nothing
end

"""
    load_blocks!(u, path) -> u

Fill the interior cells of `u` from a restart point written by
[`save_blocks`](@ref), bit for bit. Ghost cells are not stored: call
[`synchronize_halo!`](@ref) afterwards. Collective.

`u` must be laid out as the saved array was: same number of processes, same
block on every rank, same element type, same arrays in a collection. Halo
width, chunks, boundary conditions and the storage (host or device) are free to
differ. Every process compares its whole file with its block first; if one of
them refuses (a missing or shortened file included), all throw an
`ArgumentError` and no cell is written anywhere.
"""
function load_blocks!(u::AbstractHaloArray, path::AbstractString)
    comm = communicator(u)
    named = _named_generation(path, comm)
    file = _block_file(path, comm, named)
    _everywhere("load_blocks!", comm) do
        open(file, "r") do io
            _read_file_header(io, file, named, comm)
            _check_blocks(io, u)
            eof(io) || throw(ArgumentError("`$file` holds more arrays than the collection it is read into."))
        end
    end
    open(file, "r") do io
        _read_file_header(io, file, named, comm)
        _read_blocks!(io, u)
    end
    return u
end

function _read_file_header(io::IO, file::AbstractString, named, comm)
    _expect_magic(io, _BLOCK_MAGIC, file)
    _is_generation(read(io, UInt64), named) || throw(ArgumentError("`$file` is not of the save its name says."))
    saved = read(io, Int64)
    saved == _process_count(comm) || throw(ArgumentError(
        "`$file` was saved on $saved processes, the array lives on $(_process_count(comm))."))
    return nothing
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
    bytes = sizeof(eltype(u)) * length(interior_view(u))
    position(io) + bytes <= filesize(io) || throw(ArgumentError("the file ends inside the cells of an array."))
    skip(io, bytes)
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
    owned = map((first, n) -> (Int64(first), Int64(first + n - 1)), _block_origin(u), interior_size(u))   # global range, per storage dimension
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
