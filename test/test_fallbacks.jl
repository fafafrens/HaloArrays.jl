using Test
using HaloArrays

@testset "MultiHaloArray neighbor_tile_id fallback" begin
    nthreads = max(1, Threads.nthreads())
    state = MultiHaloArray(ThreadedHaloArray, Float64, (8,), 1;
        dims=(nthreads,),
        boundary_conditions=(
            a=((Repeating(), Repeating()),),
            b=((Repeating(), Repeating()),),
        ))

    @testset "tile_count" begin
        @test tile_count(state) == nthreads
    end

    @testset "tile_size" begin
        @test tile_size(state) == tile_size(state[1])
    end

    @testset "tile_coordinates" begin
        for t in 1:tile_count(state)
            @test tile_coordinates(state, t) == tile_coordinates(state[1], t)
        end
    end

    @testset "CellRanges on a collection" begin
        cr = CellRanges(state)
        @test size(interior_cells(cr)) == (8,)   # per-tile range (interior_range of one tile)
    end

    @testset "neighbor_tile_id" begin
        tc = tile_count(state)
        if tc >= 2
            @test neighbor_tile_id(state, 1, 1, 2) ==
                  neighbor_tile_id(state.arrays.a, 1, 1, 2)
        end
    end
end
