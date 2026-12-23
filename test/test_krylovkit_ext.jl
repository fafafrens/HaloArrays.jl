using Test
using HaloArrays
using MPI
using KrylovKit
using LinearAlgebra

# HaloArraysKrylovKitExt: a halo array is a KrylovKit vector as-is. KrylovKit
# touches it only through VectorInterface, which the extension routes to the
# interior broadcasts, the BLAS-1 updates and the global `dot`/`norm`. So
# `linsolve`, `eigsolve` and `exponentiate` run on every backend, chunked and
# distributed states included (this file also runs under MPI).
const _KK_SHIFT = 0.5
_kk_fields(x) = (x,)
_kk_fields(x::MultiHaloArray) = eachfield(x)
# y = (σ - ∇²) x on a periodic 1-D grid: symmetric positive definite, lowest
# eigenvalue σ (the constant mode). Out of place, as KrylovKit calls it.
function _kk_shifted_laplacian(x)
    synchronize_halo!(x)
    y = similar(x)
    foreach(_kk_fields(y), _kk_fields(x)) do yf, xf
        foreach_block(yf, xf) do d, s
            e = unit_vector(s, 1)
            @inbounds for I in interior_cells(s)
                d[I] = (2 + _KK_SHIFT) * s[I] - s[I - e] - s[I + e]
            end
        end
    end
    return y
end

@testset "KrylovKit on halo arrays" begin
    @test !isnothing(Base.get_extension(HaloArrays, :HaloArraysKrylovKitExt))

    σ = _KK_SHIFT
    residual(x, b) = norm(_kk_shifted_laplacian(x) - b) / norm(b)

    nr = MPI.Comm_size(MPI.COMM_WORLD)
    n = 48                                        # global cells; 1, 2 and 4 ranks divide it
    rhs(I) = sin(2π * I[1] / n) + 0.3
    topo = CartesianTopology(MPI.COMM_WORLD, (0,); periodic = (true,))
    states = (
        ("LocalHaloArray", () -> LocalHaloArray(Float64, (n,), 1; boundary_condition = :periodic)),
        ("LocalHaloArray in chunks", () -> LocalHaloArray(Float64, (n,), 1; boundary_condition = :periodic, chunks = 4, thread_backend = ThreadsBackend())),
        ("HaloArray", () -> HaloArray(Float64, (n ÷ nr,), 1, topo; boundary_condition = :periodic)),
        ("MultiHaloArray", () -> MultiHaloArray(LocalHaloArray, Float64, (n,), 1; fields = (:a, :b), boundary_condition = :periodic)),
    )
    fill_rhs!(b) = (foreach(f -> fill_from_global_indices!(rhs, f), _kk_fields(b)); b)

    @testset "$name" for (name, make) in states
        b = fill_rhs!(make())
        @testset "linsolve, $(nameof(typeof(alg)))" for alg in (CG(; tol = 1e-10, maxiter = 200),
                                                               GMRES(; tol = 1e-10, krylovdim = 30, maxiter = 10),
                                                               BiCGStab(; tol = 1e-10, maxiter = 200))
            x, info = linsolve(_kk_shifted_laplacian, b, zero(b), alg)
            @test info.converged == 1
            @test x isa typeof(b)
            @test residual(x, b) < 1e-8
        end
        # Lowest eigenpair: the constant mode, eigenvalue σ.
        vals, vecs, info = eigsolve(_kk_shifted_laplacian, b, 1, :SR; ishermitian = true, tol = 1e-10, krylovdim = 30)
        @test info.converged ≥ 1
        @test vals[1] ≈ σ atol = 1e-8
        @test vecs[1] isa typeof(b)
        @test norm(_kk_shifted_laplacian(vecs[1]) - σ * vecs[1]) < 1e-6
        # exp(-t A) on the constant mode decays as exp(-t σ).
        one_ = fill!(make(), 1.0)
        y, info = exponentiate(_kk_shifted_laplacian, -0.7, one_; ishermitian = true, tol = 1e-12)
        @test info.converged == 1
        @test y ≈ exp(-0.7σ) * one_
    end
end
