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

    u = numbered!(new(Float64))
    save_blocks(path, u)
    MPI.Barrier(comm)
    if MPI.Comm_rank(comm) == 0
        @test sort(readdir(dir)) == sort(["restart.bin.rank$r" for r in 0:nranks-1])
    end
    v = load_blocks!(new(Float64), path)
    @test interior_view(v) == interior_view(u)
    synchronize_halo!(v); synchronize_halo!(u)
    @test parent(v) == parent(u)

    s = MultiHaloArray((; a=numbered!(new(Float32)), b=fill!(new(Float32), 2)))
    save_blocks(path, s)
    t = load_blocks!(MultiHaloArray((; a=new(Float32), b=new(Float32))), path)
    @test sum(t.a) == sum(s.a) && interior_view(t.b) == interior_view(s.b)

    f = numbered!(new(Float64; leading_axes=(3,)))
    save_blocks(path, f)
    @test interior_view(load_blocks!(new(Float64; leading_axes=(3,)), path)) == interior_view(f)

    # a file of another save on one rank: refused on every rank
    other = joinpath(dir, "other.bin")
    save_blocks(other, f)
    MPI.Barrier(comm)
    MPI.Comm_rank(comm) == 0 && cp(other * ".rank0", path * ".rank0"; force=true)
    MPI.Barrier(comm)
    @test_throws ArgumentError load_blocks!(new(Float64; leading_axes=(3,)), path)
end
