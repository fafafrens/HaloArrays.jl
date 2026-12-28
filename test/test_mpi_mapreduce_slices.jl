using Test
using MPI
using HaloArrays
using StaticArrays

# `mapreduce_slices` on several ranks: every rank gets the array of the whole
# domain. The reference is the LocalHaloArray of the whole domain.

@testset "mapreduce_slices (HaloArray)" begin
    comm = MPI.COMM_WORLD
    value(s, I) = s[I]
    @testset "chunks = $chunks" for chunks in (1, 2)
        topo = CartesianTopology(comm, (0, 0, 1); periodic=(true, true, true))
        local_size = (6, 4, 8)
        u = HaloArray(Float64, local_size, 1, topo; boundary_condition=:periodic, chunks, thread_backend=SerialBackend())
        ref = LocalHaloArray(Float64, size(u), 1; boundary_condition=:periodic)
        init(I) = I[1] + 10.0 * I[2] + 100.0 * I[3]
        fill_from_global_indices!(init, u); fill_from_global_indices!(init, ref)
        synchronize_halo!(u); synchronize_halo!(ref)
        for dims in (1, 2, 3, (1, 2), (3, 1))
            p = mapreduce_slices(value, +, u; dims)
            @test size(p) == map(d -> size(u)[d], Tuple(dims))             # the global size, on every rank
            @test p ≈ mapreduce_slices(value, +, ref; dims)
        end
        @test mapreduce_slices(value, max, u; dims=1, init=-Inf) == mapreduce_slices(value, max, ref; dims=1, init=-Inf)
        obs(s, I) = SVector(s[I], s[I] * s[I + unit_vector(s, 1)])         # static values, a neighbour across ranks
        @test mapreduce_slices(obs, +, u; dims=2) ≈ mapreduce_slices(obs, +, ref; dims=2)
        out = zeros(size(u, 1))
        @test mapreduce_slices!(out, value, +, u; dims=1) === out
        @test out ≈ mapreduce_slices(value, +, ref; dims=1)
    end
end
