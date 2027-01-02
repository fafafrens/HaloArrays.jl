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
        plane = mapreduce_slices(obs, +, u; dims=(1, 2))                   # reduced in place, as numbers are
        @test plane ≈ mapreduce_slices(obs, +, ref; dims=(1, 2))
        @test mapreduce_slices!(plane, obs, +, u; dims=(1, 2)) === plane
        wide(s, I) = SMatrix{2,2}(s[I], 1, 2, 3)
        @test mapreduce_slices(wide, +, u; dims=3) ≈ mapreduce_slices(wide, +, ref; dims=3)
        lexmin = mapreduce_slices(obs, min, u; dims=1, init=SVector(Inf, Inf))   # static arrays compared whole
        @test lexmin == mapreduce_slices(obs, min, ref; dims=1, init=SVector(Inf, Inf))
        out = zeros(size(u, 1))
        @test mapreduce_slices!(out, value, +, u; dims=1) === out
        @test out ≈ mapreduce_slices(value, +, ref; dims=1)
        # no direction kept: one value, also when it is not a number or the operator is one's own
        @test mapreduce_slices(value, +, u; dims=()) ≈ mapreduce_slices(value, +, ref; dims=())
        @test mapreduce_slices(obs, +, u; dims=()) ≈ mapreduce_slices(obs, +, ref; dims=())
        where_max(s, I) = (s[I], Tuple(global_index(s, I)))
        larger(a, b) = a[1] >= b[1] ? a : b
        start = (-Inf, map(_ -> 0, size(u)))
        @test mapreduce_slices(where_max, larger, u; dims=(), init=start)[][1] == mapreduce_slices(where_max, larger, ref; dims=(), init=start)[][1]
        @test first.(mapreduce_slices(where_max, larger, u; dims=1, init=start)) == first.(mapreduce_slices(where_max, larger, ref; dims=1, init=start))
        # the slices of this rank: its part of the global result when every split
        # direction is kept, a partial sum to add across the ranks otherwise
        owned = eachindex(u).indices
        part = zeros(2, length(owned[1]), length(owned[2]))
        mapreduce_local_slices!(part, obs, +, u; dims=(1, 2))              # the topology is not split along 3
        whole = reinterpret(reshape, Float64, mapreduce_slices(obs, +, ref; dims=(1, 2)))
        @test part ≈ whole[:, owned[1], owned[2]]
        partial = zeros(length(owned[3]))
        mapreduce_local_slices!(partial, value, +, u; dims=3)              # split along 1 and 2: every rank has a share
        total = zeros(size(u, 3)); total[owned[3]] .= partial
        @test MPI.Allreduce!(total, +, comm) ≈ mapreduce_slices(value, +, ref; dims=3)
        # what cannot cross the ranks is refused, the same on every rank
        @test_throws ArgumentError mapreduce_slices!(zeros(BigFloat, size(u, 1)), value, +, u; dims=1)
    end
end
