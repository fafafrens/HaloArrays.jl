using Test
using MPI
using HaloArrays
using LinearAlgebra
using StaticArrays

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
        @test (@allocated synchronize_halo!(u)) == 0

        v = similar(u); v .= 2 .* u .+ 1
        @test halo_width(v) === w && sum(v) ≈ 2sum(u) + length(u)
        @test norm(u) ≈ norm(interior_view(u)) && dot(u, v) ≈ dot(interior_view(u), interior_view(v))
        @test halo_width(copy(u)) === w && halo_width(zero(u)) === w
        @test gather_haloarray(u) == interior_view(u)
        @test size(interior_cells(CellRanges(u))) == sz
        @test occursin(string(w), repr(MIME("text/plain"), u))

        # a dimension reduction keeps the widths of the kept dimensions
        q = reduce!(DimReductionPlan(u, 1), identity, +, u)
        @test halo_width(q) === w[2:end]
        @test interior_view(q) ≈ dropdims(sum(interior_view(u); dims=1); dims=1)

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
        fr = FaceRanges(u)
        @test size(interior_faces(fr, 1)) == (7, 5)
        @test first(interior_faces(fr, 1)) == CartesianIndex(2, 1)
        @test length(interior_faces(fr, 1, 0)) + length(interior_faces(fr, 1, 1)) == 35
        @test_throws ArgumentError interior_faces(fr, 2)
        @test_throws ArgumentError interior_faces(fr, Dim(2), 0)
        @test_throws ArgumentError interior_face_window(fr, 2)
        @test interior_face_window(fr, 1) isa FaceWindow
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
        w = interior_cell_window(cr)
        seen = zeros(Int, storage_size(u))
        for J in CartesianIndices(w.size)
            seen[cell_index(w, J)] += 1
        end
        @test all(==(1), seen[interior_range(u)...]) && sum(seen) == 30
        lw = linear_cell_window(cr, parent(u))
        lin = LinearIndices(parent(u))
        @test all(J -> cell_linear_index(lw, J) == lin[cell_index(w, J)], CartesianIndices(w.size))
        @test all(J -> Tuple(global_cell_index(w, J)) ==
                       interior_to_global_index(u, Tuple(cell_index(w, J)) .- halo_width(u)), CartesianIndices(w.size))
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
_width_sync_allocations(u) = (synchronize_halo!(u); @allocated synchronize_halo!(u))

# The same on tiles. The reference is the LocalHaloArray of the whole domain
# with the same widths: every tile must hold the same interior and the same
# face ghosts (the ghosts beyond two faces at once are not compared: tiles and
# a single block fill those corners in a different order, with any widths).
@testset "halo width per dimension (ThreadedHaloArray)" begin
    f(I) = Float64(sum(I[d] * 10^(d - 1) for d in eachindex(I)))
    bcs = ((Reflecting(), Repeating()), (:periodic, :periodic), (Extrapolation(2), Antireflecting()))
    cases = (((6, 4), (2, 1), (2, 2)), ((6, 4), (1, 0), (2, 2)), ((6, 4), (0, 2), (3, 1)), ((6, 4), (0, 0), (2, 2)),
             ((4, 4, 6), (2, 0, 1), (2, 2, 1)), ((4, 4, 6), (0, 0, 2), (1, 2, 2)), ((4, 4, 6), (1, 2, 3), (2, 1, 2)))

    # The widths enter the tile exchange and the boundary fill, the thread backend
    # only chooses how the tiles are visited (`tile_foreach` / `tile_mapreduce`):
    # every case runs on the serial backend, the most general one also on tasks.
    @testset "$(nameof(typeof(tb))) $sz widths $w tiles $td" for (tb, (sz, w, td)) in
            (map(c -> SerialBackend() => c, cases)..., ThreadsBackend() => cases[end])
        N = length(sz); bc = bcs[1:N]; ts = sz .÷ td
        u = ThreadedHaloArray(Float64, ts, w; dims=td, boundary_condition=bc, thread_backend=tb)
        r = LocalHaloArray(Float64, sz, w; boundary_condition=bc)
        fill_from_global_indices!(f, u); fill_from_global_indices!(f, r)
        synchronize_halo!(u); synchronize_halo!(r)
        @test halo_width(u) === w && all(d -> halo_width(u, d) == w[d], 1:N)
        @test storage_size(u) == ts .+ 2 .* w && size(u) == sz
        @test size(tile_parent(u, 1)) == ts .+ 2 .* w

        same = fill(true, tile_count(u))
        tile_foreach(u) do t
            p = tile_parent(u, t)
            first_owned = Tuple(first(interior_cells(CellRanges(u, t))))
            shift = interior_to_global_index(u, t, first_owned .- w) .+ w .- first_owned
            for I in CartesianIndices(p)
                count(d -> !(w[d] < I[d] <= w[d] + ts[d]), 1:N) <= 1 || continue
                same[t] &= p[I] == parent(r)[(Tuple(I) .+ shift)...]
            end
        end
        @test all(same)
        tb isa SerialBackend && @test _width_sync_allocations(u) == 0

        @test sum(u) ≈ sum(r) && norm(u) ≈ norm(r)
        v = similar(u); v .= 2 .* u .+ 1
        @test halo_width(v) === w && sum(v) ≈ 2sum(r) + prod(sz) && dot(u, v) ≈ dot(interior_view(r), 2 .* interior_view(r) .+ 1)
        @test halo_width(copy(u)) === w && halo_width(zero(u)) === w
        @test gather_haloarray(u) == interior_view(r)
        @test occursin(string(w), repr(MIME("text/plain"), u))

        q = reduce!(DimReductionPlan(u, 1), identity, +, u)
        @test halo_width(q) === w[2:end]
        @test gather_haloarray(q) ≈ dropdims(sum(interior_view(r); dims=1); dims=1)

        # to one block and back
        l = LocalHaloArray(u)
        @test halo_width(l) === w && interior_view(l) == interior_view(r)
        u2 = ThreadedHaloArray(r; dims=td)
        @test halo_width(u2) === w && gather_haloarray(u2) == interior_view(r)

        # the block loop and the two colours cover every cell once
        foreach_block(u) do b
            for color in 0:1, sub in interior_cells(b, color), I in sub
                b[I] += 1
            end
        end
        @test sum(u) ≈ sum(r) + prod(sz)
    end

    @testset "a tile is at least as large as the width of each dimension" begin
        @test ThreadedHaloArray(Float64, (1, 4), (0, 2); dims=(2, 1)) isa ThreadedHaloArray
        @test_throws ArgumentError ThreadedHaloArray(Float64, (1, 4), (2, 0); dims=(2, 1))
    end

    @testset "face loops: along the dimensions that have ghosts" begin
        u = ThreadedHaloArray(Float64, (3, 5), (2, 0); dims=(2, 1), boundary_condition=:periodic)
        fill_from_global_indices!(I -> Float64(I[1]^2 + I[2]), u); synchronize_halo!(u)
        du = zero(u)
        foreach_block(du, u) do d, s
            @test size(interior_faces(s, 1)) == (4, 5)
            @test_throws ArgumentError interior_faces(s, 2)
            e = unit_vector(s, 1)
            for IL in interior_faces(s, 1)
                F = s[IL + e] - s[IL]
                d[IL] += F; d[IL + e] -= F
            end
        end
        r = LocalHaloArray(u); synchronize_halo!(r); p = parent(r)
        @test abs(sum(du)) < 1e-12
        @test gather_haloarray(du) == [p[i + 3, j] - 2p[i + 2, j] + p[i + 1, j] for i in 1:6, j in 1:5]
    end

    @testset "kernel windows of a tile" begin
        @testset "tile $ts widths $w" for (ts, w, td) in (((3, 2), (2, 1), (2, 2)), ((3, 2), (1, 0), (2, 2)),
                                                           ((2, 4, 3), (0, 2, 1), (2, 1, 2)), ((2, 4, 3), (0, 0, 0), (2, 1, 2)))
            u = ThreadedHaloArray(Float64, ts, w; dims=td, boundary_condition=:periodic)
            fill_from_global_indices!(I -> Float64(sum(I)), u); total = sum(u)
            # all cells once, then the two colours through each kind of window
            foreach_block(u) do b
                all_cells = interior_cell_window(b)
                for J in CartesianIndices(all_cells.size)
                    b[cell_index(all_cells, J)] += 1
                end
                for color in 0:1
                    cw = interior_cell_window(b, color)
                    for J in CartesianIndices(cw.size)
                        I = cell_index(cw, J)
                        is_cell_index_inbounds(cw, I) && (b[I] += 1)
                    end
                    lw = linear_cell_window(b, color)
                    for J in CartesianIndices(lw.size)
                        is_cell_linear_index_inbounds(lw, Tuple(J)) && (b[cell_linear_index(lw, Tuple(J))] += 1)
                    end
                end
            end
            @test sum(u) ≈ total + 3length(u)
            # a window knows the global index of its cells
            fill_from_global_indices!(I -> Float64(sum(I)), u)
            global_ok = fill(true, tile_count(u))
            tile_foreach(u) do t
                cw = interior_cell_window(CellRanges(u, t)); p = tile_parent(u, t)
                global_ok[t] = all(J -> p[cell_index(cw, J)] == sum(Tuple(global_cell_index(cw, J))), CartesianIndices(cw.size))
            end
            @test all(global_ok)
            # face windows exist along the dimensions that have ghosts
            synchronize_halo!(u)
            for d in eachindex(w)
                du = zero(u)
                if w[d] == 0
                    foreach_block(b -> (@test_throws ArgumentError interior_face_window(b, d)), u)
                    continue
                end
                foreach_block(du, u) do db, b
                    e = unit_vector(b, d)
                    for color in 0:1
                        fw = interior_face_window(b, d, color)
                        for J in CartesianIndices(fw.size)
                            IL = cell_index(fw, J)
                            is_cell_index_inbounds(fw, IL) || continue
                            F = b[IL + e] - b[IL]
                            db[IL] += F; db[IL + e] -= F
                        end
                    end
                end
                r = LocalHaloArray(u); synchronize_halo!(r); p = parent(r)
                ed = CartesianIndex(ntuple(k -> Int(k == d), length(w)))
                lap = [p[I + ed] - 2p[I] + p[I - ed] for I in CartesianIndices(interior_range(r))]
                @test gather_haloarray(du) ≈ lap
            end
        end
    end

    @testset "collections and static cells" begin
        m = MultiHaloArray(ThreadedHaloArray, Float64, (3, 5), (2, 0); dims=(2, 1), fields=(:a, :b), boundary_condition=:periodic)
        @test halo_width(m) === (2, 0) && halo_width(m.a) === (2, 0)
        fill_from_global_indices!(I -> (1.0 * I[1], 10.0 * I[2]), m); synchronize_halo!(m)
        @test tile_parent(m.a, 1)[1, 2] == 5.0 && tile_parent(m.b, 2)[7, 3] == 30.0
        m2 = similar(m); m2 .= m .+ 1
        @test sum(m2) ≈ sum(m) + 60
        s = ThreadedHaloArray(SVector{2,Float64}, (2, 3), (1, 0); dims=(2, 1), boundary_condition=:periodic)
        fill_from_global_indices!(I -> SVector(1.0 * I[1], 1.0 * I[2]), s); synchronize_halo!(s)
        @test tile_parent(s, 1)[1, 2] == SVector(4.0, 2.0) && size(tile_parent(s, 1)) == (4, 3)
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
        @test (@allocated synchronize_halo!(u)) == 0
        @test sum(u) ≈ sum(r) && gather_haloarray(u) == interior_view(r)
        q = parent(reduce!(DimReductionPlan(u, (1, 3)), identity, +, u))
        @test halo_width(q) === (w[2],) && interior_view(q) ≈ dropdims(sum(interior_view(r); dims=(1, 3)); dims=(1, 3))
    end
end
