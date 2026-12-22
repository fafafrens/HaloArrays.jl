using Test
using MPI
using HaloArrays
using LinearAlgebra
using StaticArrays
using Adapt

# Field axes on a HaloArray. The topology, the per-rank size and the halo
# widths are those of the grid; every rank holds all components of its cells.
# The reference is the LocalHaloArray of the whole domain, built on every rank.

@testset "field axes (HaloArray)" begin
    comm = MPI.COMM_WORLD
    function stencil!(du, u)
        foreach_block(du, u) do d, s
            e1, e2 = unit_vector(s, 1), unit_vector(s, 2)
            @inbounds for I in interior_cells(s)
                siteview(d, I) .= sitevector(s, I + e1) .- sitevector(s, I - e1) .+ 2 .* sitevector(s, I + e2) .- sitevector(s, I - e2)
            end
        end
        return du
    end
    f(I) = Float64(sum(I[d] * 10^(d - 1) for d in eachindex(I)))
    for (lead, trail) in (((3,), ()), ((), (3,)), ((2,), (3,)), ((2, 2), ())), bc in (:periodic, ((Reflecting(), Repeating()), (Extrapolation(2), Antireflecting())))
        kw = (; leading_axes=lead, trailing_axes=trail)
        per = bc === :periodic
        topo = CartesianTopology(comm, (0, 0); periodic=(per, per))
        pd = topo.dims
        u = HaloArray(Float64, (8, 12) .÷ pd, (2, 1), topo; kw..., boundary_condition=bc)
        loc = LocalHaloArray(Float64, (8, 12), (2, 1); kw..., boundary_condition=bc)
        @test size(u) == size(loc) && field_axes(u) === (lead, trail) && halo_width(u) === (2, 1)
        fill_from_global_indices!(f, u); fill_from_global_indices!(f, loc)
        synchronize_halo!(u); synchronize_halo!(loc)
        du, dl = stencil!(similar(u), u), stencil!(similar(loc), loc)
        @test field_axes(du) === (lead, trail)
        @test sum(u) ≈ sum(loc) && norm(du) ≈ norm(dl) && dot(u, du) ≈ dot(loc, dl)
        w = similar(u); w .= u .+ 2 .* du
        G = gather_haloarray(w)
        is_root(u) && @test G == gather_haloarray(loc) .+ 2 .* gather_haloarray(dl)
        r(u) = (synchronize_halo!(u); nothing); k(d, u) = (stencil!(d, u); nothing); r(u); k(du, u)
        @test (@allocated r(u)) == 0 && (@allocated k(du, u)) == 0
        # one entry by its global index, on the rank that owns it; the topology of the array is per storage dimension
        @test ndims(u.topology) == ndims(u) && u.topology.cart_comm === topo.cart_comm
        A = Adapt.adapt(Array, u); @test field_axes(A) === (lead, trail) && parent(A) == parent(u)
    end

    @testset "what is refused" begin
        topo = CartesianTopology(comm, (0, 0); periodic=(true, true))
        @test_throws ArgumentError HaloArray(Float64, (4, 4), 1, topo; leading_axes=0)
        @test_throws DimensionMismatch HaloArray(zeros(3, 6, 6), 1, topo, :periodic; leading_axes=2)
        u = HaloArray(zeros(3, 6, 6), 1, topo, :periodic; leading_axes=3)
        @test field_axes(u) === ((3,), ()) && interior_size(u) == (3, 4, 4)
        @test occursin("field axes: leading (3,), trailing ()", sprint(show, u))
    end
end
