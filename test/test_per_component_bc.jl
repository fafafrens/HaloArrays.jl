using Test
using HaloArrays
using StaticArrays
using Adapt

# PerComponent: one boundary condition per component of a cell. The reference
# is one scalar array per component with that component's condition.

@testset "PerComponent boundary conditions" begin
    conditions = (Repeating(), Antireflecting(), Reflecting(), Extrapolation(1))
    wall = PerComponent(conditions...)
    value(m, G) = 100.0m + 3G[1] + 0.5G[2]
    sync_bytes(u) = @allocated synchronize_halo!(u)

    @testset "equal to one scalar array per component ($name, chunks=$chunks)" for
            (name, kw, at) in (("leading", (; leading_axes=(4,)), (p, m) -> view(p, m, :, :)),
                               ("trailing", (; trailing_axes=(4,)), (p, m) -> view(p, :, :, m))), chunks in (1, 2)
        bc = ((wall, wall), (:periodic, :periodic))
        u = LocalHaloArray(Float64, (6, 4), (2, 1); kw..., boundary_condition=bc, chunks)
        fill_from_global_indices!(I -> name == "leading" ? value(I[1], Base.tail(I)) : value(I[end], Base.front(I)), u)
        synchronize_halo!(u)
        for m in 1:4
            ref = LocalHaloArray(Float64, (6, 4), (2, 1); boundary_condition=((conditions[m], conditions[m]), (:periodic, :periodic)))
            fill_from_global_indices!(G -> value(m, G), ref)
            synchronize_halo!(ref)
            @test at(parent(u), m) == parent(ref)
        end
        sync_bytes(u)
        @test sync_bytes(u) == 0
    end

    @testset "two field axes: the order of sitevector" begin
        signs = PerComponent(Repeating(), Antireflecting(), Antireflecting(), Repeating())
        u = LocalHaloArray(Float64, (4, 3), 1; leading_axes=(2,), trailing_axes=(2,), boundary_condition=signs)
        fill!(u, 1.0)
        synchronize_halo!(u)
        @test parent(u)[:, 1, 2, :] == [1.0 -1.0; -1.0 1.0]
        I = first(interior_cells(CellRanges(u)))
        @test vec(sitevector(u, I)) == ones(4)
    end

    @testset "a different condition on each side, and a custom rule" begin
        low = PerComponent(Reflecting(), (u, k) -> 7.0)
        high = PerComponent(NoBoundaryCondition(), Antireflecting())
        u = LocalHaloArray(Float64, (4,), 1; leading_axes=(2,), boundary_condition=((low, high),))
        fill_from_global_indices!(I -> 10.0I[1] + I[2], u)
        parent(u)[1, end] = -5.0                              # the ghost that is left alone
        synchronize_halo!(u)
        @test parent(u)[:, 1] == [11.0, 7.0]
        @test parent(u)[:, end] == [-5.0, -24.0]

        signs = (1, -1, 1)
        rule = (u, k) -> signs[HaloArrays.component(u)] * u(k - 1)
        v = LocalHaloArray(Float64, (4,), 1; leading_axes=(3,), boundary_condition=rule)
        fill!(v, 2.0)
        synchronize_halo!(v)
        @test parent(v)[:, 1] == [2.0, -2.0, 2.0]
        plain = LocalHaloArray(Float64, (4,), 1; boundary_condition=(u, k) -> Float64(HaloArrays.component(u)))
        synchronize_halo!(plain)
        @test parent(plain)[1] == 1.0                          # no field axes: one component

        # the position along each field axis: a sign (-1)^(m + p), p the parity of the field
        parity = (0, 1)
        axis = (u, k) -> begin
            a, c = HaloArrays.component_index(u)
            (iseven(c - 1 + parity[a]) ? 1 : -1) * u(k - 1)
        end
        for (leading, trailing) in (((2, 3), ()), ((2,), (3,)))
            w = LocalHaloArray(Float64, (4, 5), 1; leading_axes=leading, trailing_axes=trailing,
                               boundary_condition=((axis, Repeating()), (:periodic, :periodic)))
            fill!(w, 2.0)
            synchronize_halo!(w)
            ghosts = trailing == () ? parent(w)[:, :, 1, 2] : parent(w)[:, 1, 2, :]
            @test ghosts == [2.0 -2.0 2.0; -2.0 2.0 -2.0]
            @test (@allocated synchronize_halo!(w)) == 0
        end
        @test begin
            empty = LocalHaloArray(Float64, (4,), 1; boundary_condition=(u, k) -> Float64(length(HaloArrays.component_index(u))))
            synchronize_halo!(empty)
            parent(empty)[1] == 0.0
        end
    end

    @testset "the interior a condition needs" begin
        short = LocalHaloArray(Float64, (2,), 1; leading_axes=(2,), boundary_condition=PerComponent(Repeating(), Extrapolation(2)))
        @test_throws ArgumentError synchronize_halo!(short)
    end

    @testset "refused" begin
        @test_throws ArgumentError LocalHaloArray(Float64, (4, 4), 1; leading_axes=(3,), boundary_condition=wall)
        @test_throws ArgumentError LocalHaloArray(Float64, (4, 4), 1; boundary_condition=wall)
        @test_throws ArgumentError PerComponent(Periodic(), Repeating())
        @test_throws ArgumentError PerComponent(:periodic, Repeating())
        @test_throws ArgumentError PerComponent()
        @test PerComponent((Repeating(), :reflecting)) === PerComponent(Repeating(), Reflecting())
    end

    @testset "similar, copy and adapt keep the conditions" begin
        u = LocalHaloArray(Float64, (4, 4), 1; leading_axes=(4,), boundary_condition=wall)
        @test similar(u).boundary_condition === u.boundary_condition
        @test adapt(Array, u).boundary_condition === u.boundary_condition
        table = PerComponent(Repeating(), (u, k) -> 1.0)
        @test adapt(Array, table) isa PerComponent
    end
end
