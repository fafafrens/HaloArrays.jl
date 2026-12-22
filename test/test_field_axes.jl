using Test
using MPI
using HaloArrays
using HaloArrays.Krylov
using LinearAlgebra
using Adapt
using JLArrays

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

    @testset "a solver state: elements are numbers" begin
        # (2 - Laplacian along x) u = b on 3 components per cell
        apply!(y, x) = begin
            synchronize_halo!(x)
            foreach_block(y, x) do d, s
                @inbounds for I in interior_cells(s)
                    e = CartesianIndex(0, 1, 0)
                    d[I] = 4s[I] - s[I + e] - s[I - e]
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
