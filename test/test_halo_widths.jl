using Test
using MPI
using HaloArrays
using LinearAlgebra
using StaticArrays

_width_sync_allocations(u) = (synchronize_halo!(u); @allocated synchronize_halo!(u))   # measured behind a function: `u` is inferred

# A different halo width per dimension, and width 0, on a LocalHaloArray.
# The reference is an array as wide as the widest dimension everywhere: the
# cells the two arrays share must agree after a halo refresh.

@testset "halo width per dimension (LocalHaloArray)" begin
    f(I) = Float64(sum(I[d] * 10^(d - 1) for d in eachindex(I)))
    bcs = ((Reflecting(), Repeating()), (:periodic, :periodic), (Extrapolation(2), Antireflecting()))
    cases = (((6, 5), (2, 1)), ((6, 5), (1, 0)), ((6, 5), (0, 2)), ((6, 5), (0, 0)),
             ((5, 4, 6), (2, 0, 1)), ((5, 4, 6), (0, 0, 2)), ((5, 4, 6), (1, 2, 3)))

    # ghost cells of face (s, d), in the storage of an array of widths w
    ghosts(sz, w, s, d) = CartesianIndices(ntuple(i -> i == d ?
        (s == 1 ? (1:w[d]) : ((sz[d] + w[d] + 1):(sz[d] + 2w[d]))) : ((w[i] + 1):(w[i] + sz[i])), length(sz)))

    @testset "sizes, refresh and bulk operations $sz widths $w" for (sz, w) in cases
        N = length(sz); bc = bcs[1:N]
        u = LocalHaloArray(Float64, sz, w; boundary_condition=bc)
        @test halo_width(u) === w && all(d -> halo_width(u, d) == w[d], 1:N)
        @test storage_size(u) == sz .+ 2 .* w && interior_size(u) == sz && size(u) == sz
        @test interior_range(u) == ntuple(d -> (w[d] + 1):(w[d] + sz[d]), N)
        fill_from_global_indices!(f, u); synchronize_halo!(u)

        H = maximum(w)
        r = LocalHaloArray(Float64, sz, H; boundary_condition=bc)
        fill_from_global_indices!(f, r); synchronize_halo!(r)
        shift = CartesianIndex(ntuple(i -> H - w[i], N))
        for d in 1:N, s in 1:2
            @test all(I -> parent(u)[I] == parent(r)[I + shift], ghosts(sz, w, s, d))
        end
        @test interior_view(u) == interior_view(r) == [f(Tuple(I)) for I in CartesianIndices(sz)]   # the refresh leaves the interior alone
        @test u[ntuple(_ -> 2, N)...] == f(ntuple(_ -> 2, N))
        @test _width_sync_allocations(u) == 0

        v = similar(u); v .= 2 .* u .+ 1
        @test halo_width(v) === w && sum(v) ≈ 2sum(u) + length(u)
        @test norm(u) ≈ norm(interior_view(u)) && dot(u, v) ≈ dot(interior_view(u), interior_view(v))
        @test halo_width(copy(u)) === w && halo_width(zero(u)) === w
        @test gather_haloarray(u) == interior_view(u)
        @test size(interior_cells(CellRanges(u))) == sz
        @test occursin(string(w), repr(MIME("text/plain"), u))

        # cell loops, the two colours and the block loop cover the interior once
        n = zeros(Int, storage_size(u))
        for color in 0:1, sub in interior_cells(CellRanges(u), color), I in sub
            n[I] += 1
        end
        @test all(==(1), n[interior_range(u)...]) && sum(n) == prod(sz)
        foreach_block(u) do b
            for I in interior_cells(b)
                b[I] += 1
            end
        end
        @test sum(u) ≈ sum(r) + length(u)
    end

    @testset "a dimension of width 0 has no ghosts and uses no boundary condition" begin
        # any condition is accepted on it, and none is applied
        for bc2 in (:periodic, :reflecting, Extrapolation(3), (u, k) -> error("not called"))
            u = LocalHaloArray(Float64, (4, 3), (1, 0); boundary_condition=(:periodic, bc2))
            interior_view(u) .= reshape(1.0:12.0, 4, 3)
            synchronize_halo!(u)
            @test size(parent(u)) == (6, 3)
            @test parent(u)[1, :] == parent(u)[5, :] && parent(u)[6, :] == parent(u)[2, :]
        end
        # the periodic extent check and a mirror's need for cells use the width of their own dimension
        @test LocalHaloArray(Float64, (1, 4), (0, 2); boundary_condition=:periodic) isa LocalHaloArray
        @test_throws ArgumentError LocalHaloArray(Float64, (1, 4), (2, 0); boundary_condition=:periodic)
        m = LocalHaloArray(Float64, (1, 4), (0, 2); boundary_condition=:reflecting)
        @test synchronize_halo!(m) === m
        @test_throws ArgumentError synchronize_halo!(LocalHaloArray(Float64, (1, 4), (2, 0); boundary_condition=:reflecting))
        # edge and ghost views are empty along it
        u = LocalHaloArray(Float64, (4, 3), (1, 0))
        @test size(ghost_view(u, Side(1), Dim(1))) == (1, 3) && size(edge_view(u, Side(2), Dim(1))) == (1, 3)
        @test size(ghost_view(u, Side(1), Dim(2))) == (4, 0) && size(edge_view(u, Side(2), Dim(2))) == (4, 0)
    end

    @testset "a custom rule sees the width of its own dimension" begin
        seen = Dict{Int,Int}()
        rule(d) = (u, k) -> (seen[d] = max(get(seen, d, 0), k); 2 * 7.0 - u(k - 1))
        u = LocalHaloArray(Float64, (6, 5), (3, 1); boundary_condition=(rule(1), rule(2)))
        interior_view(u) .= 1.0
        synchronize_halo!(u)
        @test seen == Dict(1 => 3, 2 => 1)
        @test all(==(13.0), ghost_view(u, Side(1), Dim(1))) && all(==(13.0), ghost_view(u, Side(2), Dim(2)))
    end

    @testset "face loops: along the dimensions that have ghosts" begin
        u = LocalHaloArray(Float64, (6, 5), (2, 0); boundary_condition=:periodic)
        fr = CellRanges(u)
        @test size(interior_faces(fr, 1)) == (7, 5)
        @test first(interior_faces(fr, 1)) == CartesianIndex(2, 1)
        @test length(interior_faces(fr, 1, 0)) + length(interior_faces(fr, 1, 1)) == 35
        @test_throws ArgumentError interior_faces(fr, 2)
        @test_throws ArgumentError interior_faces(fr, Dim(2), 0)
        @test_throws ArgumentError face_pairs(fr, 2)
        @test size(face_pairs(fr, 1)) == (7, 5) && face_pairs(fr, 1)[1, 1] == (CartesianIndex(2, 1), CartesianIndex(3, 1))
        foreach_block(u) do b
            @test size(interior_faces(b, 1)) == (7, 5)
            @test_throws ArgumentError interior_faces(b, 2)
        end

        # a conservative sweep along the haloed dimension conserves the sum
        fill_from_global_indices!(I -> Float64(I[1]^2 + I[2]), u); synchronize_halo!(u)
        du = zero(u); s, d = parent(u), parent(du); e = unit_vector(fr, 1)
        for IL in interior_faces(fr, 1)
            F = s[IL + e] - s[IL]
            d[IL] += F; d[IL + e] -= F
        end
        @test abs(sum(du)) < 1e-12
        @test interior_view(du)[2, 3] == s[5, 3] - 2s[4, 3] + s[3, 3]
    end

    @testset "kernel windows" begin
        u = LocalHaloArray(Float64, (6, 5), (2, 1); boundary_condition=:periodic)
        cr = CellRanges(u)
        w = interior_cell_window(cr, parent(u))
        @test w === interior_cell_window(u)
        seen = zeros(Int, storage_size(u))
        for J in CartesianIndices(size(w))
            seen[cell_index(w, J)] += 1
        end
        @test all(==(1), seen[interior_range(u)...]) && sum(seen) == 30
        lin = LinearIndices(parent(u))
        @test all(J -> cell_linear_index(w, J) == lin[cell_index(w, J)], CartesianIndices(size(w)))
        @test all(J -> Tuple(global_cell_index(w, J)) ==
                       interior_to_global_index(u, Tuple(cell_index(w, J)) .- halo_width(u)), CartesianIndices(size(w)))
    end

    @testset "collections share the widths of their fields" begin
        m = MultiHaloArray(LocalHaloArray, Float64, (6, 5), (2, 0); fields=(:a, :b), boundary_condition=:periodic)
        @test halo_width(m) === (2, 0) && halo_width(m.a) === (2, 0)
        fill_from_global_indices!(I -> (1.0 * I[1], 10.0 * I[2]), m); synchronize_halo!(m)
        @test parent(m.a)[1, 2] == 5.0 && parent(m.b)[8, 3] == 30.0
        @test sitevector(m, CartesianIndex(3, 2)) == SVector(1.0, 20.0)
        m2 = similar(m); m2 .= m .+ 1
        @test sum(m2) ≈ sum(m) + 60 && halo_width(m2) === (2, 0)
        a = MultiHaloArray(LocalHaloArray, Float64, (6, 5), (0, 1); fields=(:a, :b), boundary_condition=:periodic)
        @test halo_width(a) === (0, 1) && synchronize_halo!(a) === a
        # fields of different widths do not form a collection
        x = LocalHaloArray(Float64, (6, 5), (2, 0)); y = LocalHaloArray(Float64, (6, 5), (0, 2))
        @test_throws DimensionMismatch MultiHaloArray((; x, y))
    end

    @testset "static cells" begin
        u = LocalHaloArray(SVector{2,Float64}, (4, 3), (1, 0); boundary_condition=:periodic)
        fill_from_global_indices!(I -> SVector(1.0 * I[1], 1.0 * I[2]), u); synchronize_halo!(u)
        @test parent(u)[1, 2] == SVector(4.0, 2.0) && size(parent(u)) == (6, 3)
    end

end

# Measured behind a function: at test scope `u` has no inferred type here (the
# cases differ in dimension), and Julia 1.10 counts the dynamic call.

# The same in chunks. The reference is the same array in one chunk: the two
# have the same storage, so a refresh must leave them equal ghosts and all.
@testset "halo width per dimension (chunks of a LocalHaloArray)" begin
    f(I) = Float64(sum(I[d] * 10^(d - 1) for d in eachindex(I)))
    bcs = ((Reflecting(), Repeating()), (:periodic, :periodic), (Extrapolation(2), Antireflecting()))
    cases = (((6, 4), (2, 1), 2), ((6, 4), (1, 0), 4), ((6, 4), (0, 2), 3), ((6, 4), (0, 0), 2),
             ((4, 4, 6), (2, 0, 1), 3), ((4, 4, 6), (0, 0, 2), 6), ((4, 4, 6), (1, 2, 3), 2))

    # The widths enter the refresh and the ranges of a chunk, the thread backend
    # only chooses how the chunks are visited: every case runs on the serial
    # backend, the most general one also on tasks.
    @testset "$(nameof(typeof(tb))) $sz widths $w, $chunks chunks" for (tb, (sz, w, chunks)) in
            (map(c -> SerialBackend() => c, cases)..., ThreadsBackend() => cases[end])
        N = length(sz); bc = bcs[1:N]
        u = LocalHaloArray(Float64, sz, w; boundary_condition=bc, chunks, thread_backend=tb)
        r = LocalHaloArray(Float64, sz, w; boundary_condition=bc)
        fill_from_global_indices!(f, u); fill_from_global_indices!(f, r)
        synchronize_halo!(u); synchronize_halo!(r)
        @test halo_width(u) === w && storage_size(u) == sz .+ 2 .* w && size(u) == sz
        @test length(PerBlock(identity, u)) == chunks
        @test parent(u) == parent(r)
        tb isa SerialBackend && @test _width_sync_allocations(u) == 0

        @test sum(u) ≈ sum(r) && norm(u) ≈ norm(r)
        v = similar(u); v .= 2 .* u .+ 1
        @test halo_width(v) === w && sum(v) ≈ 2sum(r) + prod(sz) && dot(u, v) ≈ dot(interior_view(r), 2 .* interior_view(r) .+ 1)
        @test halo_width(copy(u)) === w && halo_width(zero(u)) === w

        # the block loop and the two colours cover every cell once
        for color in 0:1
            foreach_block(u) do b
                for sub in interior_cells(b, color), I in sub
                    b[I] += 1
                end
            end
        end
        @test interior_view(u) == interior_view(r) .+ 1
    end

    @testset "face loops: along the dimensions that have ghosts" begin
        u = LocalHaloArray(Float64, (6, 5), (2, 0); boundary_condition=:periodic, chunks=5)
        fill_from_global_indices!(I -> Float64(I[1]^2 + I[2]), u); synchronize_halo!(u)
        du = zero(u)
        for color in 0:1
            foreach_block(du, u) do d, s
                @test size(interior_faces(s, 1)) == (7, 1)
                @test_throws ArgumentError interior_faces(s, 2)
                e = unit_vector(s, 1)
                for IL in interior_faces(s, 1, color)
                    F = s[IL + e] - s[IL]
                    d[IL] += F; d[IL + e] -= F
                end
            end
        end
        p = parent(u)
        @test abs(sum(du)) < 1e-12
        @test interior_view(du) == [p[i + 3, j] - 2p[i + 2, j] + p[i + 1, j] for i in 1:6, j in 1:5]
    end

    @testset "kernel windows of a chunk" begin
        @testset "$sz widths $w, $chunks chunks" for (sz, w, chunks) in (((6, 4), (2, 1), 2), ((6, 4), (1, 0), 4),
                                                                         ((4, 4, 6), (0, 2, 1), 3), ((4, 4, 6), (0, 0, 0), 6))
            u = LocalHaloArray(Float64, sz, w; boundary_condition=:periodic, chunks, thread_backend=ThreadsBackend())
            fill_from_global_indices!(I -> Float64(sum(I)), u); total = sum(u)
            # all cells once, then the two colours through each index of the window
            foreach_block(u) do b
                all_cells = interior_cell_window(b)
                for J in CartesianIndices(size(all_cells))
                    b[cell_index(all_cells, J)] += 1
                end
            end
            for color in 0:1
                foreach_block(u) do b
                    cw = interior_cell_window(b, color)
                    for J in CartesianIndices(size(cw))
                        is_cell_inbounds(cw, J) && (b[cell_index(cw, J)] += 1)
                    end
                    lw = interior_cell_window(b, color; compressed_dim=length(sz))
                    for J in CartesianIndices(size(lw))
                        is_cell_inbounds(lw, Tuple(J)) && (b[cell_linear_index(lw, Tuple(J))] += 1)
                    end
                end
            end
            @test sum(u) ≈ total + 3length(u)
            # a window knows the global index of its cells
            fill_from_global_indices!(I -> Float64(sum(I)), u)
            @test mapreduce_block(&, u) do b
                cw = interior_cell_window(b)
                all(J -> b[cell_index(cw, J)] == sum(Tuple(global_cell_index(cw, J))), CartesianIndices(size(cw)))
            end
            # launched face pairs exist along the dimensions that have ghosts
            synchronize_halo!(u)
            for d in eachindex(w)
                du = zero(u)
                if w[d] == 0
                    @test mapreduce_block(b -> try face_pairs(b, d); false catch e; e isa ArgumentError end, &, u)
                    continue
                end
                for color in 0:1
                    foreach_block(du, u) do db, b
                        pairs = face_pairs(b, d, color)
                        for J in CartesianIndices(size(pairs))
                            IL, IR = pairs[J]
                            F = b[IR] - b[IL]
                            db[IL] += F; db[IR] -= F
                        end
                    end
                end
                p = parent(u)
                ed = CartesianIndex(ntuple(k -> Int(k == d), length(w)))
                lap = [p[I + ed] - 2p[I] + p[I - ed] for I in CartesianIndices(interior_range(u))]
                @test interior_view(du) ≈ lap
            end
        end
    end

    @testset "collections" begin
        m = MultiHaloArray(LocalHaloArray, Float64, (6, 5), (2, 0); fields=(:a, :b), boundary_condition=:periodic,
                           chunks=5, thread_backend=ThreadsBackend())
        @test halo_width(m) === (2, 0) && halo_width(m.a) === (2, 0)
        fill_from_global_indices!(I -> (1.0 * I[1], 10.0 * I[2]), m); synchronize_halo!(m)
        @test parent(m.a)[1, 2] == 5.0 && parent(m.b)[8, 3] == 30.0
        m2 = similar(m); m2 .= m .+ 1
        @test sum(m2) ≈ sum(m) + 60 && halo_width(m2) === (2, 0)
    end
end

# One rank of the MPI array (the runs with several ranks are in
# test_mpi_halo_widths.jl): it wraps onto itself along the periodic dimensions.
@testset "halo width per dimension (HaloArray, one rank)" begin
    f(I) = Float64(sum(I[d] * 10^(d - 1) for d in eachindex(I)))
    bc = ((Reflecting(), Repeating()), (:periodic, :periodic), (Extrapolation(2), Antireflecting()))
    topo = CartesianTopology(MPI.COMM_SELF, (1, 1, 1); periodic=(false, true, false))
    @testset "widths $w" for w in ((2, 0, 1), (0, 0, 2), (1, 2, 3), (0, 0, 0))
        u = HaloArray(Float64, (4, 4, 6), w, topo; boundary_condition=bc)
        r = LocalHaloArray(Float64, (4, 4, 6), w; boundary_condition=bc)
        fill_from_global_indices!(f, u); fill_from_global_indices!(f, r)
        synchronize_halo!(u); synchronize_halo!(r)
        @test halo_width(u) === w && storage_size(u) == (4, 4, 6) .+ 2 .* w
        @test all(CartesianIndices(parent(u))) do I
            count(d -> !(w[d] < I[d] <= w[d] + size(u, d)), 1:3) <= 1 || return true
            parent(u)[I] == parent(r)[I]
        end
        @test _width_sync_allocations(u) == 0
        @test sum(u) ≈ sum(r) && gather_haloarray(u) == interior_view(r)
    end
end

# A block narrower than the halo cannot feed its neighbour: refused at
# construction along every dimension that is exchanged, accepted along the
# others (a wall, or a dimension without ghosts).
@testset "a HaloArray block narrower than its halo" begin
    comm = MPI.COMM_WORLD
    periodic_x = CartesianTopology(comm, (1, 1); periodic=(true, false))
    @test_throws ArgumentError HaloArray(Float64, (1, 4), 2, periodic_x; boundary_condition=((:periodic, :periodic), (:repeating, :repeating)))
    @test_throws ArgumentError HaloArray(Float64, (0, 4), 2, periodic_x; boundary_condition=((:periodic, :periodic), (:repeating, :repeating)))
    @test_throws ArgumentError HaloArray(Float64, (1, 4), 2, periodic_x; leading_axes=(3,), boundary_condition=((:periodic, :periodic), (:repeating, :repeating)))
    u = HaloArray(Float64, (2, 4), 2, periodic_x; boundary_condition=((:periodic, :periodic), (:repeating, :repeating)))
    @test interior_size(u) == (2, 4)                                   # as wide as the halo: accepted
    u = HaloArray(Float64, (1, 4), (0, 2), periodic_x; boundary_condition=((:periodic, :periodic), (:repeating, :repeating)))
    @test interior_size(u) == (1, 4)                                   # no ghosts along x
    walls = CartesianTopology(comm, (1, 1); periodic=(false, false))
    @test_throws ArgumentError synchronize_halo!(HaloArray(Float64, (1, 4), 2, walls; boundary_condition=:reflecting))   # a wall: the rule's own check, at the fill
    @test interior_size(HaloArray(Float64, (1, 4), 2, walls; boundary_condition=:noboundary)) == (1, 4)
end
