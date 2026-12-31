using Test
using MPI
using HaloArrays

# A deliberately *coupled* test BC: each field's ghost is filled from the OTHER
# field's interior edge. This cannot be expressed as an independent per-field BC,
# which is exactly the case the coupled hook exists for.
#
# ONE method for every kind of field: a side and a dimension, handed on to
# edge_view/ghost_view.
struct SwapBC <: AbstractCoupledBoundaryCondition end
function HaloArrays.apply_coupled_bc!(::SwapBC, state, s::Side{S}, d::Dim{D}) where {S,D}
    a, b = eachfield(state)
    ghost_view(a, s, d) .= edge_view(b, s, d)
    ghost_view(b, s, d) .= edge_view(a, s, d)
    return nothing
end

struct UnimplementedBC <: AbstractCoupledBoundaryCondition end
_drive_coupled!(bc, state) = (apply_coupled_bc!(bc, state); nothing)    # a function barrier for @allocated

@testset "Coupled boundary conditions" begin
    nx = 6

    @testset "swap BC ($(nameof(typeof(bc)))) on $(nameof(typeof(make())))" for bc in (SwapBC(),), make in (
            () -> MultiHaloArray(LocalHaloArray, Float64, (nx,), 1; fields=(:a, :b),
                      boundary_condition=((:noboundary, :noboundary),)),
            () -> MultiHaloArray(LocalHaloArray, Float64, (nx,), 1; boundary_conditions=(
                      a=((NoBoundaryCondition(), NoBoundaryCondition()),),
                      b=((NoBoundaryCondition(), NoBoundaryCondition()),))),
        )
        state = make()
        a, b = eachfield(state)
        interior_view(a) .= Float64.(1:nx)          # 1..nx
        interior_view(b) .= Float64.((1:nx) .+ 100) # 101..100+nx

        apply_coupled_bc!(bc, state)

        # left ghost of a = b's first interior cell, and vice versa
        @test parent(a)[1]      == 101.0
        @test parent(b)[1]      == 1.0
        # right ghost of a = b's last interior cell, and vice versa
        @test parent(a)[nx + 2] == 100.0 + nx
        @test parent(b)[nx + 2] == Float64(nx)
        # interior is untouched
        @test interior_view(a) == Float64.(1:nx)
    end

    # x is coupled (:noboundary), y is periodic and belongs to the halo refresh:
    # the driver fills the two x faces and leaves the periodic ghosts alone, on
    # one block, on chunks and on an MPI array (one rank here).
    ny = 4
    coupled_x = ((:noboundary, :noboundary), (:periodic, :periodic))
    topology = CartesianTopology(MPI.COMM_WORLD, (0, 0); periodic=(false, true))
    @testset "the driver fills the coupled faces only: $name" for (name, make) in (
            "one block" => () -> MultiHaloArray(LocalHaloArray, Float64, (nx, ny), 1; fields=(:a, :b),
                boundary_condition=coupled_x),
            "chunks" => () -> MultiHaloArray(LocalHaloArray, Float64, (nx, ny), 1; fields=(:a, :b),
                boundary_condition=coupled_x, chunks=2, thread_backend=ThreadsBackend()),
            "MPI array" => () -> MultiHaloArray(HaloArray, Float64, (nx, ny), 1, topology; fields=(:a, :b),
                boundary_condition=coupled_x),
        )
        state = make()
        a, b = eachfield(state)
        fill_from_global_indices!(I -> (Float64(I[1] + 10I[2]), 100.0 + I[1] + 10I[2]), state)

        synchronize_halo!(state)             # fills y ghosts (periodic); leaves x alone
        a_before, b_before = copy(parent(a)), copy(parent(b))
        @test all(iszero, a_before[1, 2:ny+1]) && all(iszero, a_before[nx+2, 2:ny+1])
        apply_coupled_bc!(SwapBC(), state)

        rows = 2:ny+1
        # x ghosts were swapped from the other field
        @test parent(a)[1, rows] == parent(b)[2, rows] && parent(b)[1, rows] == parent(a)[2, rows]
        @test parent(a)[nx + 2, rows] == parent(b)[nx + 1, rows] && parent(b)[nx + 2, rows] == parent(a)[nx + 1, rows]
        # the periodic ghosts and the interior are untouched
        @test parent(a)[2:nx+1, :] == a_before[2:nx+1, :] && parent(b)[2:nx+1, :] == b_before[2:nx+1, :]
        @test parent(a)[2:nx+1, 1] == parent(a)[2:nx+1, ny + 1]
        @test !is_physical_boundary(state, Side(1), Dim(2)) && is_physical_boundary(state, Side(2), Dim(1))
    end

    # A direction given to the driver, to `edge_view`, `ghost_view` and
    # `is_physical_boundary` is a direction of the GRID, wherever the field axes
    # sit in the storage.
    # The ghost layers of grid direction `g`, over the owned cells of the other directions.
    function grid_ghosts(x, g, side)
        lead, w, p = length(field_axes(x)[1]), halo_width(x), parent(x)
        view(p, ntuple(ndims(p)) do k
            1 <= k - lead <= length(w) || return Colon()                 # a field axis: all of it
            n, h = size(p, k), w[k - lead]
            k - lead == g ? (side == 1 ? (1:h) : (n-h+1:n)) : (h+1:n-h)
        end...)
    end
    layouts = ("no field axes" => (;), "leading (3,)" => (; leading_axes=(3,)),
               "trailing (3,)" => (; trailing_axes=(3,)), "leading (2, 3)" => (; leading_axes=(2, 3)),
               "leading (2,), trailing (3,)" => (; leading_axes=(2,), trailing_axes=(3,)))
    conditions = ("x" => ((:noboundary, :noboundary), (:periodic, :periodic)),
                  "y" => ((:periodic, :periodic), (:noboundary, :noboundary)),
                  "x and y" => ((:noboundary, :noboundary), (:noboundary, :noboundary)))
    kinds = ("one block" => (kw, bc) -> LocalHaloArray(Float64, (6, 5), 2; kw..., boundary_condition=bc),
             "chunks" => (kw, bc) -> LocalHaloArray(Float64, (6, 5), 2; kw..., boundary_condition=bc, chunks=2),
             "MPI array" => (kw, bc) -> HaloArray(Float64, (6, 5), 2,
                 CartesianTopology(MPI.COMM_WORLD, (0, 0); periodic=map(c -> c[1] == :periodic, bc));
                 kw..., boundary_condition=bc))
    @testset "coupled along $coupled, $layout, $kind" for (coupled, bc) in conditions, (layout, kw) in layouts, (kind, make) in kinds
        a, b = make(kw, bc), make(kw, bc)
        fill!(a, 1.0); fill!(b, 2.0)
        state = MultiHaloArray((; a, b))
        synchronize_halo!(state)
        apply_coupled_bc!(SwapBC(), state)
        for g in 1:2, side in 1:2
            physical = bc[g][1] == :noboundary
            @test is_physical_boundary(state, Side(side), Dim(g)) == physical
            # coupled: the other field's value; periodic: the field's own, from the refresh
            @test all(==(physical ? 2.0 : 1.0), grid_ghosts(a, g, side))
            @test all(==(physical ? 1.0 : 2.0), grid_ghosts(b, g, side))
            @test ghost_view(a, Side(side), Dim(g)) == grid_ghosts(a, g, side)
            @test size(edge_view(a, Side(side), Dim(g))) == size(grid_ghosts(a, g, side))
        end
        @test all(==(1.0), interior_view(a)) && all(==(2.0), interior_view(b))
        # the storage dimension is a constant of the array type
        @test (@inferred HaloArrays._storage_dim(a, Dim(2))) isa Dim
        @inferred edge_view(a, Side(1), Dim(2))
        @inferred ghost_view(a, Side(2), Dim(1))
        @inferred is_physical_boundary(state, Side(1), Dim(2))
        _drive_coupled!(SwapBC(), state)                      # compiled: Julia 1.10 counts the compilation
        @test (@allocated _drive_coupled!(SwapBC(), state)) == 0
    end

    @testset "helpers + unimplemented error" begin
        u = LocalHaloArray(Float64, (4,), 1; boundary_condition=:noboundary)
        @test is_physical_boundary(u, Side(1), Dim(1))
        @test !is_physical_boundary(LocalHaloArray(Float64, (4,), 1; boundary_condition=:periodic), Side(1), Dim(1))
        @test_throws MethodError ghost_view(u, Side(1), Dim(1), nothing)   # a side and a dimension: no tile argument
        @test_throws MethodError edge_view(u, Side(1), Dim(1), nothing)

        state = MultiHaloArray(LocalHaloArray, Float64, (4,), 1; fields=(:a, :b),
            boundary_condition=((:noboundary, :noboundary),))
        @test length(eachfield(state)) == 2
        @test_throws MethodError apply_coupled_bc!(UnimplementedBC(), state)
    end
end
