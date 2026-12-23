using Test
using MPI
using HaloArrays
using HaloArrays.Krylov
using LinearAlgebra
using Adapt
using JLArrays
using StaticArrays

# Field axes on a LocalHaloArray: dimensions that index the components of a
# cell. The reference is the same storage built by hand, an array with a
# dimension of halo width 0 and no boundary condition there: the two must hold
# the same numbers after every operation.

struct _FieldAxisOperator{F}; apply!::F; end
LinearAlgebra.mul!(y, A::_FieldAxisOperator, x) = A.apply!(y, x)

@testset "field axes (LocalHaloArray)" begin
    f(I) = Float64(sum(I[d] * 10^(d - 1) for d in eachindex(I)))
    none = (NoBoundaryCondition(), NoBoundaryCondition())
    grid_bcs = ((Reflecting(), Repeating()), (:periodic, :periodic), (Extrapolation(2), Antireflecting()))
    # (grid size, grid halo widths, leading lengths, trailing lengths)
    cases = (((6, 5), (1, 1), (4,), ()), ((6, 5), (2, 1), (), (3,)), ((6, 5), (1, 0), (2,), (3,)),
             ((5, 4, 6), (1, 2, 1), (3,), ()), ((6, 5), (1, 2), (2, 3), ()), ((7,), (2,), (), (2, 2)))

    @testset "grid $sz widths $w leading $lead trailing $trail" for (sz, w, lead, trail) in cases
        S = length(sz); bc = grid_bcs[1:S]
        u = LocalHaloArray(Float64, sz, w; boundary_condition=bc, leading_axes=lead, trailing_axes=trail)
        full = (lead..., sz..., trail...)
        zeros_lead, zeros_trail = map(_ -> 0, lead), map(_ -> 0, trail)
        r = LocalHaloArray(Float64, full, (zeros_lead..., w..., zeros_trail...);
                           boundary_condition=(map(_ -> none, lead)..., bc..., map(_ -> none, trail)...))

        # what is declared, and what stays the shape of the whole array
        @test field_axes(u) === (lead, trail) && field_axes(r) === ((), ())
        @test halo_width(u) === w && all(d -> halo_width(u, d) == w[d], 1:S)
        @test size(u) == full && interior_size(u) == full && ndims(u) == length(full)
        @test storage_size(u) == storage_size(r) && interior_range(u) == interior_range(r)
        @test eltype(u) === Float64

        fill_from_global_indices!(f, u); fill_from_global_indices!(f, r)
        synchronize_halo!(u); synchronize_halo!(r)
        @test parent(u) == parent(r)
        @test u[ntuple(_ -> 1, length(full))...] == r[ntuple(_ -> 1, length(full))...]

        # bulk operations, reductions, copies keep the layout
        v = similar(u); @test typeof(v) === typeof(u)
        v .= 2 .* u .+ 1; rv = similar(r); rv .= 2 .* r .+ 1
        @test interior_view(v) == interior_view(rv)
        @test sum(u) == sum(r) && norm(v) == norm(rv) && dot(u, v) == dot(r, rv)
        axpy!(0.5, u, v); rmul!(v, 3.0); axpy!(0.5, r, rv); rmul!(rv, 3.0)
        @test interior_view(v) == interior_view(rv)
        c = copy(u); @test typeof(c) === typeof(u) && parent(c) == parent(u) && parent(c) !== parent(u)
        w32 = similar(u, Float32); @test eltype(w32) === Float32 && field_axes(w32) === (lead, trail) && halo_width(w32) === w
        @test gather_haloarray(u) == gather_haloarray(r)
        z = zero(u); @test field_axes(z) === (lead, trail) && iszero(sum(z))

        # another device keeps the layout too
        g = adapt(JLArray, u)
        @test field_axes(g) === (lead, trail) && halo_width(g) === w
        fill!(g, 0.0); copyto!(interior_view(g), JLArray(collect(interior_view(u)))); synchronize_halo!(g)
        @test Array(parent(g)) == parent(u)
    end

    @testset "a number or a tuple of lengths" begin
        a = LocalHaloArray(Float64, (6, 5), 1; leading_axes=4, trailing_axes=(2,))
        @test field_axes(a) === ((4,), (2,)) && size(a) == (4, 6, 5, 2)
        @test LocalHaloArray((6, 5), 1; leading_axes=4) isa LocalHaloArray{Float64,3}
        # from existing storage: the field axes say which dimensions are the grid
        data = zeros(4, 8, 7)
        b = LocalHaloArray(data, 1, :periodic; leading_axes=4)
        @test parent(b) === data && size(b) == (4, 6, 5) && halo_width(b) === (1, 1)
        @test_throws DimensionMismatch LocalHaloArray(data, 1, :periodic; leading_axes=3)
        @test_throws DimensionMismatch LocalHaloArray(data, 1, :periodic; trailing_axes=4)
    end

    @testset "what is refused" begin
        @test_throws ArgumentError LocalHaloArray(Float64, (6, 5), 1; leading_axes=(0,))
        @test_throws ArgumentError LocalHaloArray(Float64, (6, 5), 1; trailing_axes=(3, -1))
        # halo widths and boundary conditions list the grid dimensions only
        @test_throws MethodError LocalHaloArray(Float64, (6, 5), (1, 1, 0); leading_axes=(4,))
        @test_throws ArgumentError LocalHaloArray(Float64, (6, 5), 1; leading_axes=(4,),
                                                  boundary_condition=(:periodic, :periodic, :periodic))
        # a periodic grid dimension still needs as many cells as its halo width
        @test_throws ArgumentError LocalHaloArray(Float64, (1, 5), 2; leading_axes=(4,), boundary_condition=:periodic)
    end

    @testset "an array without field axes is unchanged" begin
        a = LocalHaloArray(Float64, (6, 5, 4), (1, 1, 0); boundary_condition=:periodic)   # replicas: a grid dimension of width 0
        @test field_axes(a) === ((), ()) && halo_width(a) === (1, 1, 0)
        t = ThreadedHaloArray(Float64, (3, 5), 1; dims=(2, 1), boundary_condition=:periodic)
        @test field_axes(t) === ((), ())
        m = MultiHaloArray((; p=LocalHaloArray(Float64, (6, 5), 1), q=LocalHaloArray(Float64, (6, 5), 1)))
        @test field_axes(m) === ((), ())
    end

    # The loops run over the cells of the grid: ranges, colours, faces and unit
    # vectors have the dimensions of the grid, whatever the field axes.
    @testset "cell loops are those of the grid" begin
        f3(m, i, j) = Float64(m + 10i + 100j)
        lead = LocalHaloArray(Float64, (8, 6), (1, 2); leading_axes=3, boundary_condition=:periodic)
        trail = LocalHaloArray(Float64, (8, 6), (1, 2); trailing_axes=3, boundary_condition=:periodic)
        plain = LocalHaloArray(Float64, (8, 6), (1, 2); boundary_condition=:periodic)
        fill_from_global_indices!(I -> f3(I[1], I[2], I[3]), lead)      # the index of an entry: component, then cell
        fill_from_global_indices!(I -> f3(I[3], I[1], I[2]), trail)     # cell, then component
        @test lead[2, 5, 3] == f3(2, 5, 3) == trail[5, 3, 2]
        foreach(synchronize_halo!, (lead, trail, plain))

        for u in (lead, trail)
            r, rp = CellRanges(u), CellRanges(plain)
            @test interior_cells(r) == interior_cells(rp) == CartesianIndices((2:9, 3:8))
            @test r.halo === (1, 2) && r.global_offset === rp.global_offset
            @test interior_cells(r, 0) == interior_cells(rp, 0) && interior_cells(r, 1) == interior_cells(rp, 1)
            @test unit_vector(u, 2) === CartesianIndex(0, 1) && unit_vector(u) === unit_vector(plain)
            fr, fp = FaceRanges(u), FaceRanges(plain)
            @test all(d -> interior_faces(fr, d) == interior_faces(fp, d), 1:2)
            @test all(d -> collect(face_pairs(fr, d)) == collect(face_pairs(fp, d)), 1:2)
            @test interior_cell_window(r).size == (8, 6) && interior_cell_window(r, 1).color == 1
            @test_throws ArgumentError unit_vector(u, 3)                # 3 is not a grid dimension
            @test_throws ArgumentError linear_cell_window(r, parent(u)) # the storage has field axes: say so, or pass the array
        end

        # on a block: the same, with the global position of a cell, and one
        # component by its index next to the cell
        dl, dt = similar(lead), similar(trail)
        foreach_block(dl, lead) do d, s
            @test s isa HaloBlock && field_axes(s) === ((3,), ())
            @test size(interior_view(s)) == (3, 8, 6)
            e1, e2 = unit_vector(s, 1), unit_vector(s, 2)
            for I in interior_cells(s), m in 1:3
                @test s[m, I] == f3(m, Tuple(global_index(s, I))...)
                d[m, I] = s[m, I + e1] + s[m, I - e1] + s[m, I + 2 * e2] - 3s[m, I]
            end
        end
        foreach_block(dt, trail) do d, s
            e1, e2 = unit_vector(s, 1), unit_vector(s, 2)
            for m in 1:3, I in interior_cells(s)
                d[I, m] = s[I + e1, m] + s[I - e1, m] + s[I + 2 * e2, m] - 3s[I, m]
            end
        end
        @test gather_haloarray(dl) == permutedims(gather_haloarray(dt), (3, 1, 2))
        @test !iszero(sum(abs, dl))
        # the colour of a cell is the parity of its position on the grid
        ncells = mapreduce_block(+, lead) do s
            count(iseven(sum(Tuple(global_index(s, I)))) for cells in interior_cells(s, 0) for I in cells) +
            count(isodd(sum(Tuple(global_index(s, I)))) for cells in interior_cells(s, 1) for I in cells)
        end
        @test ncells == 48
        # arrays that share the grid loop together, with or without field axes
        w = similar(plain); fill!(w, 2.0); out = similar(lead)
        foreach_block(out, lead, w) do d, s, c
            for I in interior_cells(s), m in 1:3
                d[m, I] = c[I] * s[m, I]
            end
        end
        @test interior_view(out) == 2 .* interior_view(lead)
        other = LocalHaloArray(Float64, (8, 5), (1, 2); leading_axes=3, boundary_condition=:periodic)
        @test_throws DimensionMismatch foreach_block((d, s) -> nothing, other, lead)
        # a collection takes fields without field axes
        @test_throws ArgumentError MultiHaloArray((; a=lead, b=similar(lead)))
        @test occursin("(8, 6) cells", sprint(show, HaloArrays._block(lead, CellRanges(lead), 1)))
    end

    # All components of a cell: `sitevector` reads them as one static vector,
    # `siteview` writes them, as on a collection of scalar fields.
    @testset "the components of a cell" begin
        N = 5; f3(m, i, j) = Float64(sin(m) + 0.1i * j)
        A = SMatrix{N,N}(reshape(collect(1.0:N^2), N, N) ./ N^2)
        flux(u) = A * u + dot(u, u) * u
        # ONE kernel for every layout
        function rhs!(du, u)
            foreach_block(du, u) do d, s
                e = unit_vector(s, 1)
                @inbounds for I in interior_cells(s)
                    siteview(d, I) .= (flux(sitevector(s, I + e)) - flux(sitevector(s, I - e))) / 2
                end
            end
            return du
        end
        lead = LocalHaloArray(Float64, (8, 6), 1; leading_axes=N, boundary_condition=:periodic)
        trail = LocalHaloArray(Float64, (8, 6), 1; trailing_axes=N, boundary_condition=:periodic)
        coll = MultiHaloArray(LocalHaloArray, Float64, (8, 6), 1; fields=ntuple(m -> Symbol(:f, m), N), boundary_condition=:periodic)
        fill_from_global_indices!(I -> f3(I[1], I[2], I[3]), lead); fill_from_global_indices!(I -> f3(I[3], I[1], I[2]), trail)
        for m in 1:N; fill_from_global_indices!(I -> f3(m, I[1], I[2]), coll[m]); end
        foreach(synchronize_halo!, (lead, trail, coll))
        dl, dt, dc = rhs!(similar(lead), lead), rhs!(similar(trail), trail), rhs!(similar(coll), coll)
        L = gather_haloarray(dl)
        @test L ≈ permutedims(gather_haloarray(dt), (3, 1, 2))
        @test all(m -> L[m, :, :] ≈ gather_haloarray(dc[m]), 1:N) && !iszero(sum(abs, L))

        # on the array itself, with the storage index of a cell
        I = CartesianIndex(4, 5)                                   # cell (3, 4)
        v = sitevector(lead, I)
        @test v isa SVector{N,Float64} && v == SVector{N}(ntuple(m -> f3(m, 3, 4), N)) == sitevector(trail, I)
        q = siteview(lead, I)
        @test q isa AbstractVector{Float64} && length(q) == N && collect(q) == v && parent(q) === (parent(lead),)
        q .+= 1; @test sitevector(lead, I) == v .+ 1
        q[2] = -3.0; @test lead[2, 3, 4] == -3.0 && q[2] == -3.0
        q .= v; @test sitevector(lead, I) == v
        copyto!(q, collect(2.0 .* v)); @test sitevector(lead, I) == 2 .* v
        @test_throws DimensionMismatch (q .= SVector(1.0, 2.0))
        @test_throws BoundsError q[N + 1]

        # several axes: the site has their shape, leading then trailing
        b = LocalHaloArray(Float64, (4, 3), 1; leading_axes=(2, 3), trailing_axes=2)
        fill_from_global_indices!(I -> Float64(I[1] + 10I[2] + 100I[3] + 1000I[4] + 10000I[5]), b)
        foreach_block(b) do s
            for I in interior_cells(s)
                v, q = sitevector(s, I), siteview(s, I)
                @test v isa SArray{Tuple{2,3,2},Float64} && v == parent(s)[:, :, I, :] == q && size(q) == (2, 3, 2)
            end
            J = first(interior_cells(s)); q = siteview(s, J)
            q .= reshape(1:12, 2, 3, 2); @test vec(parent(s)[:, :, J, :]) == 1:12
            q[2, 3, 1] = -1.0; @test parent(s)[2, 3, J, 1] == -1.0 == q[6]
            q .= SVector(10.0, 20.0); @test all(parent(s)[1, :, J, :] .== 10) && all(parent(s)[2, :, J, :] .== 20)
            @test_throws DimensionMismatch (q .= 1:12)
        end
        # a matrix per cell: two leading axes, or one leading and one trailing
        M = SMatrix{3,3}(1.0:9.0)
        for kw in ((; leading_axes=(3, 3)), (; leading_axes=3, trailing_axes=3), (; trailing_axes=(3, 3)))
            m = LocalHaloArray(Float64, (4, 3), 1; kw...); p = similar(m)
            foreach_block(p, m) do d, s
                for I in interior_cells(s); siteview(s, I) .= M; end
                for I in interior_cells(s); siteview(d, I) .= sitevector(s, I) * sitevector(s, I)'; end
                @test all(I -> sitevector(d, I) === M * M', interior_cells(s))
            end
        end
        # Float32 storage, and a source of another type
        g = LocalHaloArray(Float32, (4, 3), 1; trailing_axes=3); fill!(g, 1f0)
        foreach_block(g) do s
            J = first(interior_cells(s)); siteview(s, J) .= SVector(1, 2, 3)
            @test sitevector(s, J) === SVector{3,Float32}(1, 2, 3)
        end

        # no allocation
        kernel_alloc(du, u) = (rhs!(du, u); @allocated rhs!(du, u))
        @test kernel_alloc(dl, lead) == 0 && kernel_alloc(dt, trail) == 0
    end

    # A linear window addresses the first entry of each cell; its strides are
    # those of the grid, and a site takes the linear index of the cell.
    @testset "linear cell windows" begin
        stencil(s, i, st) = sitevector(s, i + st[1]) .+ sitevector(s, i - st[1]) .+ 2 .* sitevector(s, i + st[2]) .- sitevector(s, i - st[2])
        function cartesian!(d, s)
            foreach_block(d, s) do db, sb
                e = (unit_vector(sb, 1), unit_vector(sb, 2))
                @inbounds for I in interior_cells(sb)
                    siteview(db, I) .= sitevector(sb, I + e[1]) .+ sitevector(sb, I - e[1]) .+ 2 .* sitevector(sb, I + e[2]) .- sitevector(sb, I - e[2])
                end
            end
            return d
        end
        function linear!(d, s, windows)
            foreach_block(d, s) do db, sb
                for w in windows(sb), J in CartesianIndices(w.size)
                    is_cell_linear_index_inbounds(w, J) || continue
                    i = cell_linear_index(w, J)
                    @inbounds siteview(db, i) .= stencil(sb, i, cell_strides(w))
                end
            end
            return d
        end
        full(s) = (linear_cell_window(s),)
        colours(s) = (linear_cell_window(s, 0), linear_cell_window(s, 1, Dim(2); index_type=Int))
        layouts = ((; leading_axes=3), (; trailing_axes=3), (; leading_axes=(2, 3)),
                   (; leading_axes=2, trailing_axes=3), (; leading_axes=2, trailing_axes=(2, 2)))
        @testset "$kw" for kw in layouts
            u = LocalHaloArray(Float64, (12, 10), (2, 1); boundary_condition=:periodic, kw...)
            fill_from_global_indices!(I -> sin(sum(I .* (1, 3, 7, 11, 13)[1:length(I)])), u)
            synchronize_halo!(u)
            reference = gather_haloarray(cartesian!(similar(u), u))
            @test gather_haloarray(linear!(similar(u), u, full)) == reference
            @test gather_haloarray(linear!(similar(u), u, colours)) == reference
            w = linear_cell_window(u)
            @test w isa LinearCellWindow{2,0,Int32} && w.size == (12, 10) && w == linear_cell_window(CellRanges(u), parent(u); field_axes=field_axes(u))
            first_cell = first(interior_cells(CellRanges(u)))
            site = HaloArrays._site_storage(u)
            @test (@inferred sitevector(site, cell_linear_index(w, (1, 1)))) === sitevector(u, first_cell)
            @test global_cell_index(w, (3, 2)) == (3, 2)
            q = siteview(site, cell_linear_index(w, (2, 3)))
            @test q == sitevector(u, first_cell + CartesianIndex(1, 2)) && size(q) == size(sitevector(u, first_cell))
            d = similar(u); linear!(d, u, full)
            @test (@allocated linear!(d, u, full)) == 0
        end
        tiles = ThreadedHaloArray(Float64, (6, 5), 1; dims=(2, 2), trailing_axes=3, boundary_condition=:periodic)
        block = LocalHaloArray(Float64, (12, 10), 1; trailing_axes=3, boundary_condition=:periodic)
        for u in (tiles, block); fill_from_global_indices!(I -> sin(sum(I .* (1, 3, 7))), u); synchronize_halo!(u); end
        @test gather_haloarray(linear!(similar(tiles), tiles, colours)) == gather_haloarray(cartesian!(similar(block), block))
    end

    # The geometry is that of the grid: one coordinate per cell, whatever its components.
    @testset "cell geometry" begin
        axes2 = (UniformAxis(0.0, 2.0), UniformAxis(-1.0, 1.0))
        plain = LocalHaloArray(Float64, (8, 6), 1; boundary_condition=:periodic)
        reference = cell_geometry(plain, axes2)
        @testset "$kw" for kw in ((; leading_axes=3), (; trailing_axes=3), (; leading_axes=2, trailing_axes=2))
            u = LocalHaloArray(Float64, (8, 6), 1; boundary_condition=:periodic, kw...)
            g = cell_geometry(u, axes2)
            @test all(k -> parent(parent(g)[k]) == parent(parent(reference)[k]), 1:4)
            @test field_axes(g.x) === ((), ()) && size(g.x) == (8, 6)
            @test_throws DimensionMismatch cell_geometry(u, (axes2..., UniformAxis(0.0, 1.0)))
            fill!(u, 1.0)
            total = mapreduce_block(+, u, g) do s, gb
                sum(I -> cell_volume(gb, I) * sum(sitevector(s, I)), interior_cells(s))
            end
            @test total ≈ 4.0 * length(sitevector(u, first(interior_cells(CellRanges(u)))))
        end
        tiles = ThreadedHaloArray(Float64, (4, 3), 1; dims=(2, 2), leading_axes=3, boundary_condition=((Reflecting(), Reflecting()), (:periodic, :periodic)))
        g = cell_geometry(tiles, (UniformAxis(0.1, 1.0), UniformAxis(0.0, 2pi)); system=Polar())
        @test gather_haloarray(g.r) ≈ gather_haloarray(cell_geometry(LocalHaloArray(Float64, (8, 6), 1), (UniformAxis(0.1, 1.0), UniformAxis(0.0, 2pi)); system=Polar()).r)
        fill!(tiles, 1.0)
        area = mapreduce_block((s, gb) -> sum(I -> cell_volume(gb, I) * sitevector(s, I)[2], interior_cells(s)), +, tiles, g)
        @test area ≈ pi * (1 - 0.1^2)
        # a plain array on the same grid shares the block loop
        coefficient = ThreadedHaloArray(Float64, (4, 3), 1; dims=(2, 2)); fill!(coefficient, 2.0)
        @test mapreduce_block((s, c) -> sum(I -> c[I] * sum(sitevector(s, I)), interior_cells(s)), +, tiles, coefficient) == 2.0 * 3 * 48
    end

    # sum, norm and dot run over the leading axes and the first grid dimension
    # as one contiguous run: the same numbers as on the interior view.
    reduce_both(u, v) = (sum(u); dot(u, v); nothing)
    reduction_allocations(u, v) = (reduce_both(u, v); @allocated reduce_both(u, v))
    @testset "reductions, $kw" for kw in ((; leading_axes=3), (; leading_axes=(2, 3)), (; trailing_axes=3), (; leading_axes=2, trailing_axes=3))
        for T in (Float64, ComplexF64, Int8), halo in ((2, 1), (0, 1), (1, 1, 2))
            u = LocalHaloArray(T, ntuple(d -> 3 + d, length(halo)), halo; kw...)
            fill!(parent(u), T(100))                                  # ghosts must not count
            fill_from_global_indices!(I -> T(mod(sum(I .* (1, 3, 5, 7, 9)[1:length(I)]), 7) - 3), u)
            v = similar(u); v .= 2 .* u .+ 1
            A, B = interior_view(u), interior_view(v)
            @test sum(u) == sum(A) && dot(u, v) == dot(A, B) && norm(u) ≈ norm(A)
            @test reduction_allocations(u, v) == 0
        end
    end

    @testset "a solver state: elements are numbers" begin
        # (2 - Laplacian along x) u = b on 3 components per cell
        apply!(y, x) = begin
            synchronize_halo!(x)
            foreach_block(y, x) do d, s
                e = unit_vector(s, 1)
                @inbounds for I in interior_cells(s), m in 1:3
                    d[m, I] = 4s[m, I] - s[m, I + e] - s[m, I - e]
                end
            end
            return y
        end
        A = _FieldAxisOperator(apply!)
        b = LocalHaloArray(Float64, (16, 4), 1; leading_axes=3, boundary_condition=:periodic)
        fill_from_global_indices!(I -> sin(I[2]) + I[1], b)
        x = zero(b)
        res = gmres!(x, A, b, GMRESWorkspace(b; restart=20); Pl=nothing, abstol=0.0, reltol=1e-10, maxiter=200)
        @test res.converged
        y = similar(b); mul!(y, A, x)
        @test norm(y .- b) <= 1e-8 * norm(b)
    end

    @testset "no allocation, inferred" begin
        u = LocalHaloArray(Float64, (16, 12), 1; leading_axes=4, boundary_condition=:periodic)
        v = similar(u); fill!(u, 1.0); fill!(v, 2.0)
        refresh(u) = (synchronize_halo!(u); nothing)
        update(v, u) = (v .= v .+ 0.5 .* u; nothing)
        refresh(u); update(v, u)
        @test (@allocated refresh(u)) == 0
        @test (@allocated update(v, u)) == 0
        @test (@inferred interior_range(u)) == (1:4, 2:17, 2:13)
        @test (@inferred halo_width(u)) === (1, 1)
        @test (@inferred field_axes(u)) === ((4,), ())
        @test occursin("field axes: leading (4,), trailing ()", sprint(show, u))
        @test !occursin("field axes", sprint(show, LocalHaloArray(Float64, (16, 12), 1)))
    end
end

@testset "field axes (ThreadedHaloArray)" begin
    f(I) = Float64(sum(I[d] * 10^(d - 1) for d in eachindex(I)))
    # ONE kernel: a stencil on all components of a cell
    function stencil!(du, u)
        foreach_block(du, u) do d, s
            e1, e2 = unit_vector(s, 1), unit_vector(s, 2)
            @inbounds for I in interior_cells(s)
                siteview(d, I) .= sitevector(s, I + e1) .- sitevector(s, I - e1) .+ 2 .* sitevector(s, I + e2) .- sitevector(s, I - e2)
            end
        end
        return du
    end
    layouts = (((3,), ()), ((), (3,)), ((2,), (3,)), ((2, 2), ()))
    @testset "leading $lead trailing $trail, $(nameof(typeof(tb)))" for (lead, trail) in layouts, tb in (SerialBackend(), ThreadsBackend())
        kw = (; leading_axes=lead, trailing_axes=trail)
        for bc in (:periodic, ((Reflecting(), Repeating()), (Extrapolation(2), Antireflecting())))
            loc = LocalHaloArray(Float64, (8, 12), (2, 1); kw..., boundary_condition=bc)
            th = ThreadedHaloArray(Float64, (4, 6), (2, 1); dims=(2, 2), kw..., boundary_condition=bc, thread_backend=tb)
            @test size(th) == size(loc) && field_axes(th) === (lead, trail) && halo_width(th) === (2, 1)
            @test tile_count(th) == 4 && tile_size(th) == (lead..., 4, 6, trail...)
            fill_from_global_indices!(f, loc); fill_from_global_indices!(f, th)
            @test gather_haloarray(th) == gather_haloarray(loc)
            synchronize_halo!(loc); synchronize_halo!(th)
            dl, dt = stencil!(similar(loc), loc), stencil!(similar(th), th)       # reads face ghosts only
            @test gather_haloarray(dt) == gather_haloarray(dl) && !iszero(norm(dt))
            @test sum(th) ≈ sum(loc) && norm(th) ≈ norm(loc) && dot(th, dt) ≈ dot(loc, dl) && maximum(th) == maximum(loc)
            w = similar(th); w .= th .+ 2 .* dt; axpy!(0.5, dt, w)
            @test gather_haloarray(w) ≈ gather_haloarray(loc) .+ 2.5 .* gather_haloarray(dl)
            @test field_axes(w) === (lead, trail)
            one_entry = (map(_ -> 1, lead)..., 3, 7, map(_ -> 1, trail)...)
            @test th[one_entry...] == loc[one_entry...]
            # the two single-process layouts convert into each other
            split = ThreadedHaloArray(loc; dims=(2, 2), thread_backend=tb)
            @test gather_haloarray(split) == gather_haloarray(loc) && field_axes(split) === (lead, trail)
            joined = LocalHaloArray(th)
            @test gather_haloarray(joined) == gather_haloarray(loc) && field_axes(joined) === (lead, trail)
            @test joined.boundary_condition == loc.boundary_condition
        end
    end

    @testset "grid loops and colours on tiles" begin
        th = ThreadedHaloArray(Float64, (4, 6), 1; dims=(2, 2), leading_axes=3, boundary_condition=:periodic, thread_backend=SerialBackend())
        seen = zeros(Int, 8, 12)
        foreach_block(th) do s
            @test length(unit_vector(s, 1)) == 2 && field_axes(s) === ((3,), ())
            for color in 0:1, cells in interior_cells(s, color), I in cells
                g = global_index(s, I); @test iseven(sum(Tuple(g))) == (color == 0); seen[g] += 1
            end
            @test length(collect(face_pairs(s, 1))) == 5 * 6 && length(collect(face_pairs(s, 2))) == 4 * 7
        end
        @test all(==(1), seen)
        @test_throws ArgumentError unit_vector(th, 3)
        @test_throws ArgumentError ThreadedHaloArray(Float64, (4, 6), 1; dims=(2, 2), leading_axes=0)
        @test_throws ArgumentError ThreadedHaloArray(LocalHaloArray(Float64, (8, 12), 1; leading_axes=3); dims=(3, 2))
        @test occursin("field axes: leading (3,), trailing ()", sprint(show, th))
    end

    @testset "no allocation on serial tiles" begin
        th = ThreadedHaloArray(Float64, (8, 8), 1; dims=(2, 2), leading_axes=4, boundary_condition=:periodic, thread_backend=SerialBackend())
        d = similar(th); fill!(th, 1.0)
        refresh(u) = (synchronize_halo!(u); nothing)
        kernel(d, u) = (stencil!(d, u); nothing)
        update(d, u) = (d .= d .+ 0.5 .* u; nothing)
        refresh(th); kernel(d, th); update(d, th)
        @test (@allocated refresh(th)) == 0 && (@allocated kernel(d, th)) == 0 && (@allocated update(d, th)) == 0
    end
end
