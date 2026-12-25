using Test
using MPI
using HaloArrays
using LinearAlgebra
using StaticArrays
using HDF5

_mpi_width_sync_allocations(u) = (synchronize_halo!(u); @allocated synchronize_halo!(u))   # measured behind a function: `u` is inferred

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
        @test _mpi_width_sync_allocations(u) == 0

        @test sum(u) ≈ sum(r) && norm(u) ≈ norm(r)
        v = similar(u); v .= 2 .* u .+ 1
        @test halo_width(v) === w && sum(v) ≈ 2sum(r) + length(r)
        @test halo_width(copy(u)) === w && halo_width(zero(u)) === w
        g = gather_haloarray(u)
        is_root(u) && @test g == interior_view(r)
    end

    @testset "loops, windows and output: $sz per rank, widths $w" for (sz, w) in (((6, 4), (2, 1)), ((6, 4), (1, 0)), ((6, 4), (0, 2)),
                                                                              ((4, 4, 6), (2, 0, 1)), ((4, 4, 6), (0, 0, 0)))
        N = length(sz)
        topo = CartesianTopology(comm, ntuple(_ -> 0, N); periodic=ntuple(_ -> true, N))
        u = HaloArray(Float64, sz, w, topo; boundary_condition=:periodic)
        r = LocalHaloArray(Float64, size(u), w; boundary_condition=:periodic)
        fill_from_global_indices!(f, u); fill_from_global_indices!(f, r); synchronize_halo!(r)
        total = sum(u)

        # all cells once, then the two colours through each index of the window
        foreach_block(u) do b
            all_cells = interior_cell_window(b)
            @test all(J -> b[cell_index(all_cells, J)] == f(Tuple(global_cell_index(all_cells, J))), CartesianIndices(size(all_cells)))
            for color in 0:1
                cw = interior_cell_window(b, color)
                for J in CartesianIndices(size(cw))
                    is_cell_inbounds(cw, J) && (b[cell_index(cw, J)] += 1)
                end
                lw = interior_cell_window(b, color; compressed_dim=N)
                for J in CartesianIndices(size(lw))
                    is_cell_inbounds(lw, Tuple(J)) && (b[cell_linear_index(lw, Tuple(J))] += 1)
                end
            end
        end
        @test sum(u) ≈ total + 2length(u)

        # face loops along the dimensions that have ghosts: the second difference of the global field
        fill_from_global_indices!(f, u); synchronize_halo!(u)
        for d in 1:N
            du = zero(u)
            if w[d] == 0
                foreach_block(b -> (@test_throws ArgumentError interior_faces(b, d)), u)
                continue
            end
            foreach_block(du, u) do db, b
                e = unit_vector(b, d)
                for IL in interior_faces(b, d)
                    F = b[IL + e] - b[IL]
                    db[IL] += F; db[IL + e] -= F
                end
            end
            p = parent(r); ed = CartesianIndex(ntuple(k -> Int(k == d), N))
            g = gather_haloarray(du)
            is_root(du) && @test g ≈ [p[I + ed] - 2p[I] + p[I - ed] for I in CartesianIndices(interior_range(r))]
        end

        # HDF5 time series of the interior
        path = MPI.bcast(tempname() * ".h5", 0, comm)             # one name for all ranks, new at every run
        is_root(u) && rm(path; force=true)
        MPI.Barrier(comm)
        append_haloarray!(path, "u", u)
        u .= 2 .* u
        append_haloarray!(path, "u", u)
        MPI.Barrier(comm)
        if is_root(u)
            A = h5open(fid -> read(fid["u"]), path, "r")
            @test size(A) == (2, size(u)...)
            @test selectdim(A, 1, 1) == interior_view(r) && selectdim(A, 1, 2) == 2 .* interior_view(r)
            rm(path; force=true)
        end

        # static cells
        g2(I) = SVector(f(I), -f(I))
        s = HaloArray(SVector{2,Float64}, sz, w, topo; boundary_condition=:periodic)
        rs = LocalHaloArray(SVector{2,Float64}, size(s), w; boundary_condition=:periodic)
        fill_from_global_indices!(g2, s); fill_from_global_indices!(g2, rs)
        synchronize_halo!(s); synchronize_halo!(rs)
        shift = interior_to_global_index(s, ntuple(_ -> 1, N)) .- 1
        @test all(CartesianIndices(parent(s))) do I
            count(d -> !(w[d] < I[d] <= w[d] + sz[d]), 1:N) <= 1 || return true
            parent(s)[I] == parent(rs)[(Tuple(I) .+ shift)...]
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
