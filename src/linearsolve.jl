# Entry points for the LinearSolve extension. The methods live in
# `ext/HaloArraysLinearSolveExt.jl` (needs `LinearSolve`), so the solver stack
# stays optional.

"""
    HaloCG()
    HaloBiCGStab()
    HaloMINRES()
    HaloGMRES(; restart = 30, orth = :auto)
    HaloFGMRES(; restart = 30, orth = :auto)

LinearSolve algorithms for solving a linear system with a **halo array of any
dimensionality** as the unknown — matrix-free, no marshalling to a flat vector.
Pass as the `linsolve` of a `LinearProblem` or an implicit SciML integrator:

```julia
using HaloArrays, LinearSolve
sol = solve(LinearProblem(A, b; u0 = zero(b)), HaloCG())   # b an N-D halo array
```

Unlike LinearSolve's stock `KrylovJL_*` (which require a 1-D `b::AbstractVector`
and so cannot take an N-D halo array), these are **coordinate-free**: they touch the
unknown only through `similar`/`copy`/broadcast/`dot`/`norm`/`mul!`, so they run
on a 2-D or 3-D halo array, and stay correct under MPI (`dot`/`norm` are global
reductions). The Krylov workspace is built once and cached by LinearSolve.

- `HaloCG` — Conjugate Gradient, for symmetric/Hermitian positive-definite `A`.
- `HaloMINRES` — MINRES, for symmetric/Hermitian `A` (including **indefinite**,
  where `HaloCG` would break down).
- `HaloBiCGStab` — BiCGStab, for general square `A`.
- `HaloGMRES` — restarted GMRES (`restart` basis vectors), for general square `A`.
  `orth` picks the Gram–Schmidt variant: `:mgs`, `:cgs2` (classical, twice:
  two global reductions per Arnoldi step instead of `j`, at twice the local
  work), or `:auto` — `:cgs2` on a distributed `HaloArray`, `:mgs` otherwise.
- `HaloFGMRES` — flexible GMRES (Saad): the right preconditioner may change from
  iteration to iteration (a nested iterative solve, smoother sweeps, a multigrid
  cycle). `Pl` is taken too but must be a fixed linear operator (it defines the
  minimised norm). Stores the `restart` preconditioned directions as well, so
  twice the memory of `HaloGMRES`.

Preconditioning follows the LinearSolve convention (`Pl`, `Pr` applied with
`ldiv!`; the solved system is `Pl⁻¹ A Pr⁻¹ y = Pl⁻¹ b`, `x = Pr⁻¹ y`):
`HaloGMRES`/`HaloBiCGStab` take both sides, `HaloCG` takes `Pl` only (the
right form is not symmetric), `HaloMINRES` takes neither. An unsupported
preconditioner throws rather than being silently ignored. With `Pr` only, the
monitored residual is the true residual `b - Ax`.

For a `LinearProblem`, pass `u0` explicitly (e.g. `zero(b)`) — LinearSolve's
default initial guess flattens `b` to a 1-D vector, which a halo array can't be.

!!! note
    Defined only when `LinearSolve` is loaded (a package extension); without it
    this throws a `MethodError`.
"""
function HaloCG end
function HaloBiCGStab end
function HaloMINRES end
function HaloGMRES end
function HaloFGMRES end
@doc (@doc HaloCG) HaloBiCGStab
@doc (@doc HaloCG) HaloMINRES
@doc (@doc HaloCG) HaloGMRES
@doc (@doc HaloCG) HaloFGMRES
