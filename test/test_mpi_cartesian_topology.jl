using Test
using MPI
using HaloArrays

function _expected_neighbor(topology, dim, side)
    coord = topology.cart_coords[dim]
    width = topology.dims[dim]
    periodic = topology.periodic_boundary_condition[dim]

    shifted = side == 1 ? coord - 1 : coord + 1
    if shifted < 0 || shifted >= width
        periodic || return MPI.PROC_NULL
        shifted = mod(shifted, width)
    end

    neighbor_coords = ntuple(i -> i == dim ? shifted : topology.cart_coords[i], Val(length(topology.dims)))
    return MPI.Cart_rank(topology.cart_comm, neighbor_coords)
end

@testset "MPI CartesianTopology across ranks" begin
    comm = MPI.COMM_WORLD
    nranks = MPI.Comm_size(comm)
    @test nranks > 1

    topology = CartesianTopology(comm, (0, 0); periodic=(true, false))

    @test is_active(topology)
    @test prod(topology.dims) == nranks
    @test topology.periodic_boundary_condition == (true, false)
    @test all(0 <= topology.cart_coords[i] < topology.dims[i] for i in 1:2)

    for dim in 1:2, side in 1:2
        @test topology.neighbors[dim][side] == _expected_neighbor(topology, dim, side)
    end

    MPI.Barrier(comm)
end
