using MPI
using HDF5
using Test
using HaloArrays

# one name for all ranks, new at every run (two runs at once do not collide)
_h5(name, comm) = MPI.bcast(tempname() * "_$(name).h5", 0, comm)
function _rm_on_root(path, comm)
    MPI.Comm_rank(comm) == 0 && rm(path; force=true)
    MPI.Barrier(comm)
end
function _owned(halo)
    dims = HaloArrays.interior_size(halo)
    coords = halo.topology.cart_coords
    return ntuple(d -> (coords[d] * dims[d] + 1):((coords[d] + 1) * dims[d]), Val(ndims(halo)))
end
_rank_owned(topology, r, owned_dims) = (coords = Tuple(MPI.Cart_coords(topology.cart_comm, r));
    ntuple(d -> (coords[d] * owned_dims[d] + 1):((coords[d] + 1) * owned_dims[d]), Val(2)))

@testset "MPI HDF5 output" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    nranks = MPI.Comm_size(comm)
    owned_dims = (2, 3)
    boundary = ntuple(_ -> (Periodic(), Periodic()), Val(2))
    topology = CartesianTopology(comm, (0, 0); periodic=(true, true))
    mk() = HaloArray(Float64, owned_dims, 1, topology; boundary_condition=boundary)

    @testset "handle form: collective appends, every rank writes its block" begin
        halo = mk()
        path = _h5("append", comm)
        _rm_on_root(path, comm)
        h5open(path, "w", comm, MPI.Info()) do fid
            for step in 0:2
                fill!(halo, rank + step / 10)
                dset = append_haloarray!(fid, "field", halo)
                @test size(dset) == (step + 1, size(halo)...)
            end
        end
        MPI.Barrier(comm)
        h5open(path, "r", comm, MPI.Info()) do fid
            dset = fid["field"]
            @test size(dset) == (3, size(halo)...)
            for step in 1:3
                @test all(dset[step, _owned(halo)...] .== rank + (step - 1) / 10)
            end
        end
        _rm_on_root(path, comm)
    end

    @testset "filename form: opens on the array's communicator" begin
        halo = mk()
        path = _h5("append_file", comm)
        _rm_on_root(path, comm)
        for step in 0:1
            fill!(halo, rank + 1 + step)
            @test append_haloarray!(path, "field", halo) === nothing
        end
        MPI.Barrier(comm)
        h5open(path, "r", comm, MPI.Info()) do fid
            dset = fid["field"]
            @test size(dset) == (2, size(halo)...)
            @test all(dset[2, _owned(halo)...] .== rank + 2)
        end
        _rm_on_root(path, comm)
    end

    @testset "MultiHaloArray appends" begin
        u = mk(); v = mk()
        fill!(u, rank + 1); fill!(v, 100 + rank)
        path = _h5("collections", comm)
        _rm_on_root(path, comm)
        h5open(path, "w", comm, MPI.Info()) do fid
            g = append_haloarray!(fid, "named", MultiHaloArray((; rho=u, mom=v)))
            @test g isa HDF5.Group
        end
        MPI.Barrier(comm)
        h5open(path, "r", comm, MPI.Info()) do fid
            @test all(fid["named/rho"][1, _owned(u)...] .== rank + 1)
            @test size(fid["named/rho"]) == (1, size(u)...)
            @test all(fid["named/mom"][1, _owned(u)...] .== 100 + rank)
        end
        _rm_on_root(path, comm)
    end

    @testset "snapshot: gather_haloarray + plain HDF5.jl on root" begin
        u = mk(); v = mk()
        fill!(u, rank + 10); fill!(v, rank + 110)
        path = _h5("gather", comm)
        _rm_on_root(path, comm)
        nt = gather_haloarray(MultiHaloArray((; rho=u, mom=v)))
        if is_root(u)
            h5write(path, "rho", nt.rho)
            h5write(path, "mom", nt.mom)
        end
        MPI.Barrier(comm)
        if rank == 0
            rho = h5read(path, "rho")
            mom = h5read(path, "mom")
            @test size(rho) == size(mom) == size(u)
            for r in 0:(nranks - 1)
                o = _rank_owned(topology, r, owned_dims)
                @test all(rho[o...] .== r + 10)
                @test all(mom[o...] .== r + 110)
            end
        else
            @test nt.rho === nothing && nt.mom === nothing
        end
        _rm_on_root(path, comm)
    end
end
