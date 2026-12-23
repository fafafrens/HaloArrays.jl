using Test
using MPI
using HaloArrays
using LinearAlgebra

# Chunks on a HaloArray: the block of every rank runs its loops in chunks.
# The reference is the LocalHaloArray of the whole domain, built on every rank.

@testset "chunks (HaloArray)" begin
    comm = MPI.COMM_WORLD
    function laplacian!(du, u)
        foreach_block(du, u) do d, s
            e1, e2 = unit_vector(s, 1), unit_vector(s, 2)
            @inbounds for I in interior_cells(s)
                d[I] = s[I + e1] + s[I - e1] + s[I + e2] + s[I - e2] - 4 * s[I]
            end
        end
        return du
    end
    function flux_difference!(du, u)
        fill!(du, 0.0)
        for dim in 1:2, color in 0:1
            foreach_block(du, u) do d, s
                @inbounds for (IL, IR) in face_pairs(s, dim, color)
                    F = 0.5 * (s[IL]^2 + s[IR]^2) - 0.3 * (s[IR] - s[IL])
                    d[IL] -= F
                    d[IR] += F
                end
            end
        end
        return du
    end
    function red_black!(u)
        for color in 0:1
            foreach_block(u) do s
                e1, e2 = unit_vector(s, 1), unit_vector(s, 2)
                @inbounds for cells in interior_cells(s, color), I in cells
                    s[I] = 0.25 * (s[I + e1] + s[I - e1] + s[I + e2] + s[I - e2])
                end
            end
            synchronize_halo!(u)
        end
        return u
    end
    f(I) = sin(0.3 * I[1]) * cos(0.2 * I[2])
    topo = CartesianTopology(comm, (0, 0); periodic=(true, true))
    domain = (24, 36)
    loc = LocalHaloArray(Float64, domain, 1; boundary_condition=:periodic)
    fill_from_global_indices!(f, loc); synchronize_halo!(loc)
    for chunks in (1, 3), thread_backend in (ThreadsBackend(), SerialBackend())
        u = HaloArray(Float64, domain .÷ topo.dims, 1, topo; boundary_condition=:periodic, chunks, thread_backend)
        fill_from_global_indices!(f, u); synchronize_halo!(u)
        @test HaloArrays.thread_backend(u) === thread_backend
        @test length(PerBlock(b -> b, similar(u))) == chunks
        @test mapreduce_block(b -> 1, +, u) == chunks * MPI.Comm_size(comm)
        @test sum(u) ≈ sum(loc) && dot(u, u) ≈ dot(loc, loc) && maximum(u) == maximum(loc)
        w = similar(u)
        w .= u .+ 2 .* u
        A, B = gather_haloarray(laplacian!(similar(u), u)), gather_haloarray(flux_difference!(similar(u), u))
        C, W = gather_haloarray(red_black!(copy(u))), gather_haloarray(w)
        if is_root(u)
            @test A == gather_haloarray(laplacian!(similar(loc), loc))
            @test maximum(abs, B .- gather_haloarray(flux_difference!(similar(loc), loc))) < 1e-13
            @test C == gather_haloarray(red_black!(copy(loc)))
            @test W == 3 .* gather_haloarray(loc)
        end
    end
    @test_throws ArgumentError HaloArray(Float64, (4, 4), 1, topo; boundary_condition=:periodic, chunks=5)
end
