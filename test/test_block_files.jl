using Test
using HaloArrays
using StaticArrays

@testset "save_blocks / load_blocks!" begin
    dir = mktempdir()
    path = joinpath(dir, "restart.bin")
    numbered!(u) = fill_from_global_indices!(I -> eltype(u)(sum(I .* (1, 10, 100, 1000)[1:length(I)])), u)

    @testset "one array: bit for bit, ghosts and layout free" begin
        u = numbered!(LocalHaloArray(Float32, (8, 6), (2, 1); boundary_condition=:periodic, chunks=2))
        @test save_blocks(path, u) === nothing
        @test readdir(dir) == ["restart.bin"]                     # the temporary file is gone
        v = LocalHaloArray(Float32, (8, 6), 1; boundary_condition=Reflecting())
        fill!(parent(v), -1)
        @test load_blocks!(v, path) === v
        @test interior_view(v) == interior_view(u)
        @test parent(v)[1, 1] == -1                               # ghosts are not stored
        save_blocks(path, v)                                      # replaces the file
        @test interior_view(load_blocks!(zero(u), path)) == interior_view(u)
    end

    @testset "static cells, field axes, a width-0 dimension" begin
        a = LocalHaloArray(SVector{3,Float64}, (4, 5), 1; boundary_condition=:periodic)
        interior_view(a) .= (SVector(1.0, 2.0, 3.0),) .* reshape(1:20, 4, 5)
        save_blocks(path, a)
        b = LocalHaloArray(SVector{3,Float64}, (4, 5), 2; boundary_condition=:periodic)
        @test interior_view(load_blocks!(b, path)) == interior_view(a)

        for axes in ((; leading_axes=(3,)), (; trailing_axes=(2,)), (; leading_axes=(2,), trailing_axes=(3,)))
            f = numbered!(LocalHaloArray(Float64, (4, 5), 1; boundary_condition=:periodic, axes...))
            save_blocks(path, f)
            @test load_blocks!(zero(f), path) == f
        end
        r = numbered!(LocalHaloArray(Int32, (4, 5, 3), (1, 1, 0); boundary_condition=:periodic))
        save_blocks(path, r)
        @test load_blocks!(zero(r), path) == r
    end

    @testset "a collection, nested" begin
        new(T) = LocalHaloArray(T, (4, 4), 1; boundary_condition=:periodic)
        state() = MultiHaloArray((; rho=new(Float64), w=MultiHaloArray((; x=new(Float32), y=new(Float32)))))
        s = state()
        numbered!(s.rho); numbered!(s.w.x); fill!(s.w.y, 3)
        save_blocks(path, s)
        t = load_blocks!(state(), path)
        @test t.rho == s.rho && t.w.x == s.w.x && t.w.y == s.w.y
    end

    # The interior of a one-dimensional array is a contiguous view: its header is that of any block.
    @testset "one dimension" begin
        line(T=Float64; kw...) = LocalHaloArray(T, (9,), 1; boundary_condition=:periodic, kw...)
        u = fill_from_global_indices!(I -> Float64(I[1]^2), line())
        save_blocks(path, u)
        @test load_blocks!(line(), path) == u
        @test_throws ArgumentError load_blocks!(LocalHaloArray(Float64, (8,), 1; boundary_condition=:periodic), path)
        cells = line(SVector{2,Float64}); interior_view(cells) .= SVector.(1.0:9.0, 10.0:18.0)
        pair = MultiHaloArray((; u, cells))
        save_blocks(path, pair)
        back = load_blocks!(MultiHaloArray((; u=line(), cells=line(SVector{2,Float64}))), path)
        @test back.u == u && interior_view(back.cells) == interior_view(cells)
        no_ghosts = fill_from_global_indices!(I -> Float64(I[1]), LocalHaloArray(Float64, (9,), 0; boundary_condition=:periodic))
        save_blocks(path, no_ghosts)
        @test load_blocks!(line(), path) == no_ghosts
    end

    @testset "refused before a cell is written" begin
        new(T, n=(4, 4)) = LocalHaloArray(T, n, 1; boundary_condition=:periodic)
        save_blocks(path, MultiHaloArray((; a=new(Float64), b=new(Float64))))
        mixed = MultiHaloArray((; a=fill!(new(Float64), 7), b=new(Float32)))
        @test_throws ArgumentError load_blocks!(mixed, path)                            # element type
        @test all(==(7), interior_view(mixed.a))
        @test_throws ArgumentError load_blocks!(new(Float64, (4, 5)), path)             # block
        @test_throws ArgumentError load_blocks!(new(Float64), path)                     # more arrays in the file
        three = MultiHaloArray((; a=new(Float64), b=new(Float64), c=new(Float64)))
        @test_throws ArgumentError load_blocks!(three, path)                            # fewer
        write(path, "something else")
        @test_throws ArgumentError load_blocks!(new(Float64), path)
        @test_throws ArgumentError save_blocks(path, new(BigFloat))                     # not bits
        @test !any(endswith(".tmp"), readdir(dir))                                      # and nothing left behind
        @test_throws ArgumentError save_blocks(joinpath(dir, "no such directory", "a"), new(Float64))
        @test_throws ArgumentError load_blocks!(new(Float64), joinpath(dir, "missing"))
        # a file cut inside the cells of its last array: nothing is read
        pair() = MultiHaloArray((; a=fill!(new(Float64), 1), b=fill!(new(Float64), 2)))
        save_blocks(path, pair())
        write(path, read(path)[1:end-8])
        target = fill!(pair(), 7)
        @test_throws ArgumentError load_blocks!(target, path)
        @test all(==(7), interior_view(target.a))
    end
end
