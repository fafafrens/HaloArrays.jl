using Test
using MPI
using HaloArrays
using LinearAlgebra

# A different halo width per dimension, and width 0, on a HaloArray. Every
# rank builds the LocalHaloArray of the whole domain with the same widths and
# conditions: its own block must hold the same interior and the same face
# ghosts (the ghosts beyond two faces at once are not compared: ranks and a
# single block fill those corners in a different order, with any widths).

@testset "halo width per dimension (HaloArray)" begin
    comm = MPI.COMM_WORLD
    f(I) = Float64(sum(I[d] * 10^(d - 1) for d in eachindex(I)))
    bcs = ((Reflecting(), Repeating()), (:periodic, :periodic), (Extrapolation(2), Antireflecting()))
    periodic = (false, true, false)
    cases = (((6, 4), (2, 1)), ((6, 4), (1, 0)), ((6, 4), (0, 2)), ((6, 4), (0, 0)),
             ((4, 4, 6), (2, 0, 1)), ((4, 4, 6), (0, 0, 2)), ((4, 4, 6), (1, 2, 3)))
    exchanges = (synchronize_halo!,
                 u -> (start_halo_exchange!(u); finish_halo_exchange!(u); boundary_condition!(u)))

    @testset "$sz per rank, widths $w, exchange $k" for (sz, w) in cases, k in 1:2
        N = length(sz); bc = bcs[1:N]
        topo = CartesianTopology(comm, ntuple(_ -> 0, N); periodic=periodic[1:N])
        u = HaloArray(Float64, sz, w, topo; boundary_condition=bc)
        r = LocalHaloArray(Float64, size(u), w; boundary_condition=bc)
        @test halo_width(u) === w && storage_size(u) == sz .+ 2 .* w && size(u) == sz .* topo.dims
        fill_from_global_indices!(f, u); fill_from_global_indices!(f, r)
        exchanges[k](u); synchronize_halo!(r)

        p = parent(u)
        shift = interior_to_global_index(u, ntuple(_ -> 1, N)) .- 1
        same = all(CartesianIndices(p)) do I
            count(d -> !(w[d] < I[d] <= w[d] + sz[d]), 1:N) <= 1 || return true
            p[I] == parent(r)[(Tuple(I) .+ shift)...]
        end
        @test same
        @test (@allocated synchronize_halo!(u)) == 0

        @test sum(u) ≈ sum(r) && norm(u) ≈ norm(r)
        v = similar(u); v .= 2 .* u .+ 1
        @test halo_width(v) === w && sum(v) ≈ 2sum(r) + length(r)
        @test halo_width(copy(u)) === w && halo_width(zero(u)) === w
        g = gather_haloarray(u)
        is_root(u) && @test g == interior_view(r)

        q = reduce!(DimReductionPlan(u, 1), identity, +, u)
        if is_active(q)
            @test halo_width(parent(q)) === w[2:end]
            gq = gather_haloarray(parent(q))
            is_root(parent(q)) && @test gq ≈ dropdims(sum(interior_view(r); dims=1); dims=1)
        end
    end

    @testset "collections" begin
        topo = CartesianTopology(comm, (0, 0); periodic=(true, true))
        m = MultiHaloArray(HaloArray, Float64, (6, 4), (2, 0), topo; fields=(:a, :b), boundary_condition=:periodic)
        r = LocalHaloArray(Float64, size(m.a), (2, 0); boundary_condition=:periodic)
        @test halo_width(m) === (2, 0)
        fill_from_global_indices!(I -> (f(I), 2f(I)), m); fill_from_global_indices!(f, r)
        synchronize_halo!(m); synchronize_halo!(r)
        shift = interior_to_global_index(m.a, (1, 1)) .- 1
        @test all(I -> parent(m.a)[I] == parent(r)[(Tuple(I) .+ shift)...], CartesianIndices(parent(m.a)))
        @test parent(m.b) == 2 .* parent(m.a)
        @test sum(m) ≈ 3sum(r)
    end
end
