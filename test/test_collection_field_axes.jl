using Test
using MPI
using HaloArrays
using HaloArrays.Krylov
using LinearAlgebra
using StaticArrays

# A collection whose fields have field axes: several objects on one grid, each
# with its own components per cell. The grid is shared; a field keeps its own
# field axes, boundary conditions and element type.

struct TwiceOperator end
LinearAlgebra.mul!(y, ::TwiceOperator, x) = (y .= 2 .* x; y)

# the kernel of the tests: every field read and written as the cells of that field
function shift_fields!(out, state)
    foreach_block(out, state) do d, s
        e1 = unit_vector(s, 1)
        @inbounds for I in interior_cells(s)
            siteview(d.c, I) .= sitevector(s.c, I + e1) .- sitevector(s.c, I)
            siteview(d.w, I) .= 2 .* sitevector(s.w, I)
        end
    end
    return nothing
end
first_block(u) = (seen = Ref{Any}(); foreach_block(s -> (seen[] = s), u); seen[])
field_w(s) = s.w

@testset "collections of arrays with field axes" begin
    grid = (8, 6)
    numbered(I) = Float64(sum(I[d] * 10^(d - 1) for d in eachindex(I)))
    function fields(; chunks=1)
        c = LocalHaloArray(Float64, grid, 1; leading_axes=4, boundary_condition=:periodic, chunks)
        w = LocalHaloArray(Float64, grid, 1; leading_axes=(2, 3), boundary_condition=((Reflecting(), Repeating()), (:periodic, :periodic)), chunks)
        p = LocalHaloArray(Float64, grid, 1; trailing_axes=2, boundary_condition=:periodic, chunks)
        q = LocalHaloArray(Float64, grid, 1; boundary_condition=:periodic, chunks)
        fill_from_global_indices!(numbered, c); fill_from_global_indices!(I -> 2 * numbered(I), w)
        fill_from_global_indices!(I -> -numbered(I), p); fill_from_global_indices!(I -> 0.5 * numbered(I), q)
        return (; c, w, p, q)
    end
    arrays = fields()
    u = MultiHaloArray(arrays)

    @testset "shape: the components of every field, then the grid" begin
        @test size(u) == (4 + 6 + 2 + 1, grid...)
        @test length(u) == sum(length, arrays)
        @test ndims(u) == 3
        @test axes(u) == (Base.OneTo(13), Base.OneTo(8), Base.OneTo(6))
        @test interior_size(u) == (13, grid...)
        @test storage_size(u) == (13, 10, 8)
        @test halo_width(u) == (1, 1)
        @test HaloArrays.n_field(u) == 4
        @test field_axes(u) == (c=((4,), ()), w=((2, 3), ()), p=((), (2,)), q=((), ()))
        @test (@inferred field_axes(u)) == field_axes(u)
        @test u.w === arrays.w && u[2] === arrays.w
        @test_throws BoundsError u[5]
        # a component by its position: the entries of a field in array order
        @test u[4, 3, 2] == arrays.c[4, 3, 2]
        @test u[5, 3, 2] == arrays.w[1, 1, 3, 2]
        @test u[6, 3, 2] == arrays.w[2, 1, 3, 2]
        @test u[10, 3, 2] == arrays.w[2, 3, 3, 2]
        @test u[12, 8, 6] == arrays.p[8, 6, 2]
        @test u[13, 8, 6] == arrays.q[8, 6]
        @test_throws BoundsError u[14, 1, 1]
        @test_throws BoundsError u[0, 1, 1]
        @test_throws BoundsError u[1, 1]
        v = copy(u); v[10, 3, 2] = -1.0
        @test v.w[2, 3, 3, 2] == -1.0 && u.w[2, 3, 3, 2] != -1.0
        @test sum(u[m, i, j] for m in 1:13, i in 1:8, j in 1:6) ≈ sum(u)
        @test occursin("13×8×6", sprint(show, MIME"text/plain"(), u))
        # a collection without field axes keeps the value of a plain array
        plain = MultiHaloArray(LocalHaloArray, Float64, grid, 1; fields=(:a, :b), boundary_condition=:periodic)
        @test field_axes(plain) == ((), ()) && size(plain) == (2, grid...)
        @test field_axes(first_block(plain)) == ((), ())
    end

    # `f` of the collection sees the grid index for every field, whatever its field axes.
    @testset "fill_from_global_indices! on the collection" begin
        z = zero(u)
        fill_from_global_indices!(I -> Float64(I[1] + 10 * I[2]), z)                    # one number per cell
        position = [Float64(i + 10j) for i in 1:8, j in 1:6]
        @test all(m -> interior_view(z.c)[m, :, :] == position, 1:4)
        @test all(I -> interior_view(z.w)[I, :, :] == position, CartesianIndices((2, 3)))
        @test all(m -> interior_view(z.p)[:, :, m] == position, 1:2)
        @test interior_view(z.q) == position
        seen = Set{Int}()
        fill_from_global_indices!(I -> (push!(seen, length(I)); 0.0), z)
        @test seen == Set(2)                                                            # never the components
        # the components of a cell, per field
        cw = MultiHaloArray((; c=zero(arrays.c), w=zero(arrays.w), q=zero(arrays.q)))
        fill_from_global_indices!(cw) do I
            (SVector{4}(I[1] .* (1:4)), SMatrix{2,3}(I[2] .+ (1:6)), -1.0)
        end
        @test cw.c[3, 5, 2] == 15 && cw.w[2, 3, 5, 2] == 8 && cw.w[1, 2, 5, 2] == 5 && cw.q[5, 2] == -1
        one = MultiHaloArray((; c=LocalHaloArray(Float64, (5,), 1; leading_axes=2, boundary_condition=:periodic),
                               q=LocalHaloArray(Float64, (5,), 1; boundary_condition=:periodic)))
        fill_from_global_indices!(I -> Float64(I[1]), one)
        @test interior_view(one.c) == [1 2 3 4 5; 1 2 3 4 5] && interior_view(one.q) == 1:5
    end

    @testset "the grid must be shared" begin
        other = LocalHaloArray(Float64, (8, 5), 1; leading_axes=4, boundary_condition=:periodic)
        @test_throws DimensionMismatch MultiHaloArray((; c=arrays.c, other))
        wide = LocalHaloArray(Float64, grid, 2; leading_axes=4, boundary_condition=:periodic)
        @test_throws DimensionMismatch MultiHaloArray((; c=arrays.c, wide))
        line = LocalHaloArray(Float64, (8,), 1; leading_axes=(4, 6), boundary_condition=:periodic)
        @test_throws ArgumentError MultiHaloArray((; c=arrays.c, line))
    end

    @testset "bulk operations are those of the fields" begin
        @test sum(u) ≈ sum(sum, arrays)
        @test norm(u) ≈ sqrt(sum(a -> norm(a)^2, arrays))
        @test dot(u, u) ≈ sum(a -> dot(a, a), arrays)
        @test maximum(u) == maximum(maximum, arrays)
        v = copy(u)
        @test v == u && v.w !== u.w
        @test field_axes(v) == field_axes(u) && field_axes(similar(u)) == field_axes(u)
        @test iszero(sum(zero(u)))
        v .= u .+ 2 .* v
        @test all(k -> interior_view(v[k]) == 3 .* interior_view(u[k]), 1:4)
        t = 2 .* u .- u
        @test t isa MultiHaloArray && t == u
        axpy!(2.0, u, v); rmul!(v, 0.2)
        @test all(k -> interior_view(v[k]) ≈ interior_view(u[k]), 1:4)
        fill!(v, 1.0)
        @test sum(v) == length(u)
        s32 = similar(u, Float32, size(u))
        @test eltype(s32) == Float32 && size(s32) == size(u) && field_axes(s32) == field_axes(u)
        @test_throws DimensionMismatch similar(u, Float64, (4, grid...))
        # ghosts: every field by its own boundary conditions
        synchronize_halo!(u)
        @test parent(u.c)[:, 1, 2:7] == parent(u.c)[:, 9, 2:7]                   # periodic
        @test parent(u.w)[:, :, 1, 2:7] == parent(u.w)[:, :, 2, 2:7]             # reflecting
        @test parent(u.w)[:, :, 10, 2:7] == parent(u.w)[:, :, 9, 2:7]            # repeating
    end

    @testset "block loops: a field of the block has its own field axes" begin
        s = first_block(u)
        @test field_axes(s) == field_axes(u)
        @test field_axes(s.c) == ((4,), ()) && field_axes(s.w) == ((2, 3), ())
        @test field_axes(s.p) == ((), (2,)) && field_axes(s.q) == ((), ())
        @test (@inferred field_w(s)) isa HaloBlock
        blocks = @inferred eachfield(s)
        @test keys(blocks) == (:c, :w, :p, :q) && map(field_axes, blocks) == field_axes(u)
        I = CartesianIndex(3, 4)                                                 # storage index of cell (2, 3)
        @test sitevector(s.c, I) == SVector{4}(arrays.c[m, 2, 3] for m in 1:4)
        @test sitevector(s.w, I) == SMatrix{2,3}(arrays.w[a, b, 2, 3] for a in 1:2, b in 1:3)
        @test sitevector(s.p, I) == SVector{2}(arrays.p[2, 3, m] for m in 1:2)
        @test s.q[I] == arrays.q[2, 3]
        @test eltype(s) == Float64
        # all fields at a cell have no single shape: a cell of one field is a site
        @test_throws ArgumentError sitevector(s, I)
        @test_throws ArgumentError siteview(s, I)
        @test_throws ArgumentError sitevector(u, CartesianIndex(2, 3))
        @test_throws ArgumentError interior_cell_window(s)
        @test size(interior_cell_window(s.w)) == grid
        @test mapreduce_block(b -> sum(J -> sum(sitevector(b.w, J)), interior_cells(b)), +, u) ≈ sum(u.w)
        profile = mapreduce_slices((b, J) -> sum(sitevector(b.c, J)) + b.q[J], +, u; dims=1)
        @test profile ≈ vec(sum(interior_view(u.c); dims=(1, 3))) .+ vec(sum(interior_view(u.q); dims=2))
    end

    @testset "a kernel on two fields, chunks and allocations" begin
        for chunks in (1, 3)
            a = fields(; chunks)
            state = MultiHaloArray((; c=a.c, w=a.w)); synchronize_halo!(state)
            out = zero(state)
            shift_fields!(out, state)
            c = parent(state.c)
            @test interior_view(out.c) == c[:, 3:10, 2:7] .- c[:, 2:9, 2:7]
            @test interior_view(out.w) == 2 .* interior_view(state.w)
            @test (@allocated shift_fields!(out, state)) == 0 || chunks > 1
        end
    end

    @testset "nested collections" begin
        inner = MultiHaloArray((; c=arrays.c, q=arrays.q))
        state = MultiHaloArray((; inner, w=arrays.w))
        @test size(state) == (4 + 1 + 6, grid...) && HaloArrays.n_field(state) == 3
        @test field_axes(state) == (inner=(c=((4,), ()), q=((), ())), w=((2, 3), ()))
        @test state[5, 3, 2] == arrays.q[3, 2] && state[6, 3, 2] == arrays.w[1, 1, 3, 2]
        s = first_block(state)
        @test field_axes(s.inner.c) == ((4,), ()) && field_axes(s.inner.q) == ((), ())
        @test sum(state) ≈ sum(arrays.c) + sum(arrays.q) + sum(arrays.w)
        # a sub-collection without field axes is a plain collection
        scalars = MultiHaloArray((; q=arrays.q, r=copy(arrays.q)))
        mixed = MultiHaloArray((; scalars, c=arrays.c))
        @test field_axes(mixed) == (scalars=((), ()), c=((4,), ()))
        @test sitevector(first_block(mixed).scalars, CartesianIndex(3, 4)) == SVector(arrays.q[2, 3], arrays.q[2, 3])
    end

    @testset "restart, gather, solver state" begin
        path = tempname()
        save_blocks(path, u)
        z = zero(u); load_blocks!(z, path)
        @test z == u
        rm(path)
        g = gather_haloarray(u)
        @test g.c == interior_view(u.c) && g.w == interior_view(u.w)
        x = zero(u)
        r = gmres!(x, TwiceOperator(), u, GMRESWorkspace(u; restart=4); abstol=0.0, reltol=1e-12, maxiter=8)
        @test r.converged && all(k -> interior_view(x[k]) ≈ interior_view(u[k]) ./ 2, 1:4)
    end
end

# The size of the grid and the shape of the components of a cell, apart: on
# arrays, collections, their blocks and the ranges.
@testset "grid_size and component_size" begin
    make(; kw...) = LocalHaloArray(Float64, (8, 6), 1; boundary_condition=:periodic, kw...)
    plain, lead, both = make(), make(; leading_axes=(4,)), make(; leading_axes=(2,), trailing_axes=(3,), chunks=2)
    flat = MultiHaloArray((; a=make(), b=make()))
    mixed = MultiHaloArray((; lead, plain))
    nested = MultiHaloArray((; flat, mixed))
    cases = ((plain, ()), (lead, (4,)), (both, (2, 3)), (flat, (2,)), (mixed, (5,)), (nested, (7,)))
    @testset "$(summary(x))" for (x, components) in cases
        @test @inferred(grid_size(x)) == (8, 6)
        @test @inferred(component_size(x)) == components
        @test grid_size(CellRanges(x)) == (8, 6)
        foreach_block(x) do s
            @test grid_size(s) == (8, 6)                      # the domain, also on a chunk
            @test @inferred(component_size(s)) == components
        end
    end
    @test size(lead) == (component_size(lead)..., grid_size(lead)...)
    @test size(mixed) == (component_size(mixed)..., grid_size(mixed)...)
    foreach_block(both) do s
        @test size(sitevector(s, first(interior_cells(s)))) == component_size(s)
    end
    topo = CartesianTopology(MPI.COMM_WORLD, (0, 0); periodic=(true, true))
    h = HaloArray(Float64, (8, 6), 1, topo; leading_axes=(4,), boundary_condition=:periodic)
    @test grid_size(h) == (8, 6) .* Tuple(topo.dims)
    @test component_size(h) == (4,)
end
