using HDF5
using Test
using HaloArrays
using StaticArrays

_h5(name) = joinpath(tempdir(), "haloarrays_$(name)_$(getpid()).h5")
_read(path, dset) = h5open(path, "r") do fid; read(fid[dset]); end

@testset "Local HDF5 output" begin
    @testset "LocalHaloArray: filename form appends and validates" begin
        path = _h5("local"); rm(path; force=true)
        halo = LocalHaloArray(Int, (2, 3), 1; boundary_condition=:repeating)
        interior_view(halo) .= reshape(collect(1:6), 2, 3)

        @test append_haloarray!(path, "field", halo) === nothing
        data = _read(path, "field")
        @test size(data) == (1, 2, 3)
        @test data[1, :, :] == interior_view(halo)

        # An existing dataset is validated against the array: a smaller array
        # would silently write a partial slab into each step.
        wrong_shape = LocalHaloArray(Int, (2, 4), 1; boundary_condition=:repeating)
        @test_throws DimensionMismatch append_haloarray!(path, "field", wrong_shape)
        wrong_eltype = LocalHaloArray(Float64, (2, 3), 1; boundary_condition=:repeating)
        @test_throws ArgumentError append_haloarray!(path, "field", wrong_eltype)
        interior_view(halo) .+= 10
        append_haloarray!(path, "field", halo)          # a matched append grows
        data = _read(path, "field")
        @test size(data) == (2, 2, 3)
        @test data[2, :, :] == reshape(collect(11:16), 2, 3)

        # Something else under that name is refused too.
        h5open(path, "r+") do fid; create_group(fid, "grp"); end
        @test_throws ArgumentError append_haloarray!(path, "grp", halo)
        # A fixed-time-axis dataset (not made for appending) is refused up front.
        h5open(path, "r+") do fid
            create_dataset(fid, "fixed", Int, dataspace((2, 2, 3)); chunk=(1, 2, 3))
        end
        @test_throws ArgumentError append_haloarray!(path, "fixed", halo)
        rm(path; force=true)
    end

    @testset "LocalHaloArray: handle form, returned dataset, attributes, groups" begin
        path = _h5("local_handle"); rm(path; force=true)
        halo = LocalHaloArray(Float64, (2, 3), 1; boundary_condition=:repeating)
        h5open(path, "w") do fid
            for step in 1:3
                fill!(halo, Float64(step))
                dset = append_haloarray!(fid, "field", halo)
                @test dset isa HDF5.Dataset
                @test size(dset) == (step, 2, 3)
                step == 3 && (attributes(dset)["t"] = 1.5)   # the caller keeps the handle
            end
            g = create_group(fid, "run1")
            @test append_haloarray!(g, "field", halo) isa HDF5.Dataset
        end
        data = _read(path, "field")
        @test all(all(data[s, :, :] .== s) for s in 1:3)
        @test h5open(path, "r") do fid; read(attributes(fid["field"])["t"]); end == 1.5
        @test size(_read(path, "run1/field")) == (1, 2, 3)
        rm(path; force=true)
    end

    @testset "snapshot: gather_haloarray + plain HDF5.jl" begin
        path = _h5("snapshot"); rm(path; force=true)
        halo = LocalHaloArray(Int, (2, 3), 1; boundary_condition=:repeating)
        interior_view(halo) .= reshape(collect(1:6), 2, 3)
        A = gather_haloarray(halo)
        is_root(halo) && h5write(path, "dataset", A)
        @test _read(path, "dataset") == interior_view(halo)
        rm(path; force=true)
    end

    @testset "MultiHaloArray append: a group with one dataset per field" begin
        path = _h5("multi"); rm(path; force=true)
        mk(dims) = MultiHaloArray((;
            rho=LocalHaloArray(Int, dims, 1; boundary_condition=:repeating),
            mom=LocalHaloArray(Int, dims, 1; boundary_condition=:repeating)))
        state = mk((2, 3))
        interior_view(state.rho) .= reshape(collect(1:6), 2, 3)
        interior_view(state.mom) .= reshape(collect(101:106), 2, 3)

        h5open(path, "w") do fid
            g = append_haloarray!(fid, "state", state)
            @test g isa HDF5.Group
            @test keys(g) == ["mom", "rho"]
        end
        @test _read(path, "state/rho")[1, :, :] == interior_view(state.rho)
        @test _read(path, "state/mom")[1, :, :] == interior_view(state.mom)
        # each existing child dataset is validated
        @test_throws DimensionMismatch append_haloarray!(path, "state", mk((2, 4)))
        append_haloarray!(path, "state", state)          # matched append still grows
        @test size(_read(path, "state/mom")) == (2, 2, 3)
        rm(path; force=true)

        # chunked fields, and a nested collection
        path = _h5("multi_nested"); rm(path; force=true)
        rho = LocalHaloArray(Int, (4,), 1; boundary_condition=:repeating, chunks=2, thread_backend=ThreadsBackend())
        interior_view(rho) .= [1, 2, 3, 4]
        q1 = LocalHaloArray(Int, (2,), 1; boundary_condition=:repeating)
        q2 = similar(q1)
        interior_view(q1) .= [1, 2]; interior_view(q2) .= [3, 4]
        scalar = similar(q1); interior_view(scalar) .= [7, 8]
        append_haloarray!(path, "t", MultiHaloArray((; rho, mom=copy(rho))))
        @test vec(_read(path, "t/rho")[1, :]) == [1, 2, 3, 4]
        # a leaf beside a collection (one leaf axis): a dataset per leaf, a group per collection
        q = MultiHaloArray((; q1, q2))
        append_haloarray!(path, "r", MultiHaloArray((; scalar, q)))
        @test vec(_read(path, "r/scalar")[1, :]) == [7, 8]
        @test size(_read(path, "r/q/q1")) == (1, 2)
        # a rectangular nesting is a group of one group per inner collection
        p = MultiHaloArray((; p1=scalar, p2=copy(scalar)))
        append_haloarray!(path, "n", MultiHaloArray((; p, q)))
        @test vec(_read(path, "n/p/p1")[1, :]) == [7, 8] && vec(_read(path, "n/p/p2")[1, :]) == [7, 8]
        @test size(_read(path, "n/q/q1")) == (1, 2)
        @test vec(_read(path, "n/q/q1")[1, :]) == [1, 2]
        @test vec(_read(path, "n/q/q2")[1, :]) == [3, 4]
        # a cell geometry is written as its MultiHaloArray (one dataset per coordinate)
        geo = cell_geometry(q1, UniformAxis(0, 1); system=Spherical())
        append_haloarray!(path, "geo", geo)
        @test vec(_read(path, "geo/r")[1, :]) ≈ [0.25, 0.75]
        rm(path; force=true)
    end

    @testset "a halo width per dimension writes the interior" begin
        path = _h5("widths"); rm(path; force=true)
        u = LocalHaloArray(Float64, (6, 5), (2, 0); boundary_condition=:periodic)
        fill_from_global_indices!(I -> Float64(I[1] + 10I[2]), u)
        append_haloarray!(path, "u", u)
        u .= 2 .* u
        append_haloarray!(path, "u", u)
        A = _read(path, "u")
        @test size(A) == (2, 6, 5) && A[2, :, :] == interior_view(u) && 2 .* A[1, :, :] == interior_view(u)
        rm(path; force=true)
    end

    @testset "field axes: the dataset has the layout of the array" begin
        path = _h5("field_axes"); rm(path; force=true)
        for (name, axes, shape) in (("lead", (; leading_axes=3), (3, 6, 5)), ("trail", (; trailing_axes=2), (6, 5, 2)),
                                    ("both", (; leading_axes=3, trailing_axes=2), (3, 6, 5, 2)))
            u = LocalHaloArray(Float64, (6, 5), 1; boundary_condition=:periodic, axes...)
            fill_from_global_indices!(I -> Float64(sum(I .* (1, 10, 100, 1000)[1:length(I)])), u)
            append_haloarray!(path, name, u)
            u .= 2 .* u
            append_haloarray!(path, name, u)
            A = _read(path, name)
            @test size(A) == (2, shape...)
            @test selectdim(A, 1, 2) == interior_view(u) && 2 .* selectdim(A, 1, 1) == interior_view(u)
        end
        rm(path; force=true)
    end

    @testset "static cells: one compound value per cell" begin
        path = _h5("static_cells"); rm(path; force=true)
        u = LocalHaloArray(SVector{3,Float64}, (6, 5), 1; boundary_condition=:periodic)
        fill_from_global_indices!(I -> SVector(1.0 * I[1], 2.0 * I[2], 3.0), u)
        append_haloarray!(path, "u", u)
        append_haloarray!(path, "u", u)
        A = _read(path, "u")
        @test size(A) == (2, 6, 5)
        @test all(I -> SVector(values(A[2, I].data)...) == interior_view(u)[I], CartesianIndices((6, 5)))
        rm(path; force=true)
    end
end
