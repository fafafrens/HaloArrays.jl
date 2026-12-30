using Test
using MPI
using HaloArrays

@testset "save_blocks / load_blocks! on ranks" begin
    comm = MPI.COMM_WORLD
    nranks = MPI.Comm_size(comm)
    dir = MPI.bcast(MPI.Comm_rank(comm) == 0 ? mktempdir() : nothing, comm)
    path = joinpath(dir, "restart.bin")
    topo = CartesianTopology(comm, (0, 0); periodic=(true, true))
    new(T; kw...) = HaloArray(T, (6, 4), 1, topo; boundary_condition=:periodic, kw...)
    numbered!(u) = fill_from_global_indices!(I -> eltype(u)(I[1] + 100 * I[2] + 10_000 * get(I, 3, 0)), u)

    rank = MPI.Comm_rank(comm)
    listing() = (MPI.Barrier(comm); MPI.bcast(rank == 0 ? sort(readdir(dir)) : nothing, comm))
    block_files(names) = filter(name -> occursin(".rank", name), names)

    u = numbered!(new(Float64))
    save_blocks(path, u)
    names = listing()
    @test "restart.bin" in names && length(names) == nranks + 1     # the name of the save + one file per rank
    @test all(r -> count(startswith("restart.bin.rank$r."), names) == 1, 0:nranks-1)
    v = load_blocks!(new(Float64), path)
    @test interior_view(v) == interior_view(u)
    synchronize_halo!(v); synchronize_halo!(u)
    @test parent(v) == parent(u)

    # a save stopped before it was named: its files lie around, the restart point is the previous one
    rank == 0 && write(joinpath(dir, "restart.bin.rank0.ffff"), "half a block")
    @test length(listing()) == nranks + 2
    @test interior_view(load_blocks!(new(Float64), path)) == interior_view(u)
    save_blocks(path, u)                                             # the next save removes them
    @test length(listing()) == nranks + 1
    @test block_files(listing()) != block_files(names)               # a new generation

    s = MultiHaloArray((; a=numbered!(new(Float32)), b=fill!(new(Float32), 2)))
    save_blocks(path, s)
    t = load_blocks!(MultiHaloArray((; a=new(Float32), b=new(Float32))), path)
    @test sum(t.a) == sum(s.a) && interior_view(t.b) == interior_view(s.b)

    f = numbered!(new(Float64; leading_axes=(3,)))
    save_blocks(path, f)
    @test interior_view(load_blocks!(new(Float64; leading_axes=(3,)), path)) == interior_view(f)

    # refused on one rank (its file is cut short): every rank throws, no rank reads
    last_file = MPI.bcast(rank == 0 ? joinpath(dir, last(block_files(sort(readdir(dir))))) : nothing, comm)
    rank == 0 && write(last_file, read(last_file)[1:end-8])
    MPI.Barrier(comm)
    target = fill!(new(Float64; leading_axes=(3,)), 7)
    @test_throws ArgumentError load_blocks!(target, path)
    @test all(==(7), interior_view(target))
    rank == 0 && rm(last_file)
    MPI.Barrier(comm)
    @test_throws ArgumentError load_blocks!(target, path)            # a missing file
    @test_throws ArgumentError load_blocks!(target, joinpath(dir, "nothing.bin"))
    @test all(==(7), interior_view(target))

    # A save that one process cannot write: every process throws, none waits,
    # and the previous restart point is the one that loads.
    good = joinpath(dir, "again.bin")
    first_save = numbered!(new(Float64))
    save_blocks(good, first_save)
    last_rank = nranks - 1
    blocked = rank == last_rank ? joinpath(dir, "no such directory", "again.bin") : good
    @test_throws ArgumentError save_blocks(blocked, fill!(new(Float64), 3))
    MPI.Barrier(comm)                                                # all processes are here together
    @test load_blocks!(new(Float64), good) == first_save
    # the root cannot name the save
    @test_throws ArgumentError save_blocks(rank == 0 ? joinpath(dir, "no such directory", "x.bin") : joinpath(dir, "x.bin"), first_save)
    MPI.Barrier(comm)
    @test !any(endswith(".tmp"), listing())

    # one dimension
    line_topo = CartesianTopology(comm, (0,); periodic=(true,))
    line() = HaloArray(Float64, (5,), 1, line_topo; boundary_condition=:periodic)
    l = fill_from_global_indices!(I -> Float64(I[1]^2), line())
    save_blocks(joinpath(dir, "line.bin"), l)
    @test load_blocks!(line(), joinpath(dir, "line.bin")) == l
end
