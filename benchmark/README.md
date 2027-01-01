# HaloArrays benchmarks

One directory, two tiers:

- **Quick-start harnesses** — `stencil.jl` (single-process stencil throughput,
  Mcell/s, a `LocalHaloArray` serial vs threaded with `chunks=`) and `exchange_mpi.jl`
  (MPI halo-exchange cost vs message size and how much the split
  `start_/finish_halo_exchange!` overlap hides; launched via `run_mpi.jl`).
  No options to think about — start here.
- **CLI micro-suite** — per-subsystem benchmarks (halo exchange variants,
  boundary conditions, reductions, gather/HDF5, heat solvers,
  thread backends, full hydro steps) with
  `--samples/--warmups/--csv` options for regression tracking.

## Setup (once)

From the repository root:

```bash
julia --project=benchmark -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
```

Unless a section says otherwise, run everything with `--project=benchmark`.

## Quick start

```bash
# stencil throughput, serial then 8 threads
julia --project=benchmark        benchmark/stencil.jl
julia --project=benchmark -t 8   benchmark/stencil.jl

# MPI exchange + overlap, 4 ranks
julia --project=benchmark benchmark/run_mpi.jl 4
```

Set `HALO_BENCH_QUICK=1` for a fast smoke run (small sizes, short loops).

- `stencil.jl` reports sustained **Mcell/s** for `synchronize_halo!` + one
  explicit Euler step. The threaded/local ratio at large sizes is the honest
  thread-scaling number; at small sizes the cost of starting the threads dominates.
- `exchange_mpi.jl` reports, per cube size (max over ranks, median of samples):
  the blocking exchange, the standalone compute kernel, the two run
  sequentially, and the overlapped version — `hidden` is the fraction of the
  exchange cost that overlap recovered.

### Reference results (Apple M4 Max, 12 P + 4 E cores; indicative only)

The unreleased state that becomes 0.19.0 (0.18.0 plus the removals listed in
the changelog), Julia 1.13.3, macOS 26.7, 2026-12-17. One run each, on a
machine doing nothing else, so read them as indicative, not as a scaling study.

**Threaded numbers on this page.** The "threaded" case of the
scripts is a `LocalHaloArray` built with `chunks=n,
thread_backend=ThreadsBackend()` (one block of storage, its loops in chunks).
The threaded and Metal numbers below were re-measured on chunks on 2026-12-24
(the unreleased state that becomes 0.21.0, same machine, quiet: the serial
stencil read the values of 2026-12-17 before the run). Each is the median of
three runs of the script; where the three disagree the spread is given. The
MPI numbers are those of 2026-12-17: the code behind them has not changed.

`stencil.jl`, 2-D heat stencil, halo 1, Float64, periodic, in **Mcell/s**:

| size | Local | Threaded 1 | 2 threads | 4 threads | 8 threads | 16 threads |
|---|---|---|---|---|---|---|
| 256² | 1667 | 1646 | 1884 | 2635 | 2867 | 1293 |
| 1024² | 1680 | 1679 | 3096 | 5334 | 9305 | 9025 |
| 2048² | 1538 | 1529 | 2881 | 4713 | 7357 | 11183 |

One chunk costs nothing against the plain local array. At 1024² eight threads
run 5.5× the local array. At 2048² the runs spread more than elsewhere: four
threads read 4634 to 5266 and eight threads 7338 to 9754 (one run of three), so
the speedup there is 4.8× to 6.3×. Sixteen threads spill onto the efficiency
cores: they gain at 2048² (7.3×), are unstable at 1024² (6304 in one run of
three) and are slower than serial at 256². The script cuts the array
into one chunk per thread along the last dimension, so any thread count runs.

`run_mpi.jl` (`exchange_mpi.jl`), 3-D exchange, halo 1, Float64, periodic,
MPICH 5.0.2 from `MPICH_jll` (the benchmark environment's default, not the
Homebrew OpenMPI), blocking `exchange` time in µs and `hidden` fraction:

| per-rank size | face | 2 ranks | 4 ranks | 8 ranks |
|---|---|---|---|---|
| 16³ | 2 KiB | 17 (−74 %) | 22 (6 %) | 30 (−3 %) |
| 32³ | 8 KiB | 14 (−2 %) | 36 (12 %) | 70 (7 %) |
| 64³ | 32 KiB | 57 (−9 %) | 73 (−14 %) | 152 (−1 %) |
| 128³ | 128 KiB | 182 (−6 %) | 280 (−5 %) | 519 (14 %) |

The overlap gain is noise on this machine (see the caveat below): the `hidden`
column changes sign from one size to the next.

## Caveat: laptops lie about scaling

On a typical laptop (shared memory bandwidth, heterogeneous cores,
oversubscribed ranks) weak scaling will **not** look flat, the overlap gain
is erratic, and threaded timings swing ±2× with OS thread placement — that
reflects the machine, not the algorithm. Treat local runs as smoke tests and
regression checks; measure scaling on a cluster with one rank per core and a
real interconnect.

---

# CLI micro-suite

Common options, always written `--name=value`: `--ndims=2`, `--halo=1`,
`--samples=30`, `--warmups=5`, `--csv=path/to/results.csv`. MPI benchmarks use
`--owned-size` for the per-rank local domain size and report the maximum
elapsed time across ranks per sample. `--timer=benchmarktools` (where
supported) needs BenchmarkTools, which the benchmark environment provides.

**Launching on several ranks.** `run_mpi.jl` takes the rank count, then a
script of this directory and its options, and starts it with the `mpiexec` of
MPI.jl in the active project:

```sh
julia --project=benchmark benchmark/run_mpi.jl 4 reductions.jl --samples=20
julia --project=benchmark -t 2 benchmark/run_mpi.jl 2 heat_solver_mpi.jl   # 2 threads on every rank
```

Without a script it runs `exchange_mpi.jl`. Do not call a bare `mpiexec`: the
benchmark environment uses the MPICH of `MPICH_jll`, and an `mpiexec` of
another MPI starts N unconnected single-rank processes.

**The MPI timer.** For a collective case each sample is: barrier, start the
clock, run the operation, stop the clock on each rank, take the maximum over
ranks. The barrier that follows is outside the timed region.

**Reference numbers.** The reference numbers quoted below were taken on
2026-12-17 on an Apple M4 Max (12 P + 4 E cores), Julia 1.13.3, with the
unreleased state that becomes 0.19.0, unless a section says otherwise: medians
of single runs on a machine doing nothing else. The MPI numbers are lower than
the 0.16.1 ones quoted here before mostly because the timer no longer includes
a trailing barrier, not because the code is faster.

## Halo Exchange

```sh
julia --project=benchmark benchmark/run_mpi.jl 4 halo_exchange.jl --owned-size=128,128
julia --project=benchmark benchmark/run_mpi.jl 4 halo_exchange.jl --ndims=3 --owned-size=64,64,64 --methods=blocking,split
```

`blocking` is `halo_exchange!` (one `Waitall`); `split` is the
`start_halo_exchange!` / `finish_halo_exchange!` pair (one `Wait` per face).

Reference (4 ranks; median): 2×2, 128²: `blocking` ~20 µs,
`split` ~21 µs; 2×2×1, 64³: `blocking` ~79 µs, `split` ~82 µs. The split path
mainly helps when overlapped with compute, not in this back-to-back
microbenchmark.

## Reductions

Benchmarks `mapreduce`, `all`, and `any` for `HaloArray`, `LocalHaloArray`
(serial, and threaded with `chunks=`), and compatible `MultiHaloArray` cases. The `mpi_*` cases
are collective; the `local_*` and `threaded_*` cases are rank-local and run on
rank 0 alone with the plain timer. The script prints the thread count.

```sh
julia --project=benchmark benchmark/run_mpi.jl 4 reductions.jl --owned-size=128,128 --chunks=4
```

Reference (4 ranks, 128², one thread; median): `mpi_mapreduce` ~29 µs,
`mpi_all`/`mpi_any` ~29–31 µs; `local` and `threaded` `mapreduce` ~11 µs,
all/any ~10 µs. The 2-field `multi` variants cost twice as much: ~20–22 µs on
the serial backends and ~59–64 µs on MPI.

## Ideal Hydro

Benchmarks the 2D ideal-hydrodynamics example. The state is one array with a
leading field axis (the four conserved variables of a cell next to each other),
local, threaded (`--chunks`: threads on one block) or MPI. The case `<backend>_steps` times `--steps`
(default 6) fixed Tsit5 steps: the state, the ODE problem and the integrator
are built once, and before each sample the integrator is reset to the same
initial state outside the clock. The output includes the allocation bytes of
those steps and diagnostics for the package-owned fill, RHS, and wave-speed
reduction kernels.

Run from the `examples` environment (the hydro solver pulls in DiffEqBase /
OrdinaryDiffEq):

```sh
julia --project=examples -t 8 benchmark/ideal_hydro.jl --cases=local,threaded --nx=128 --ny=128 --chunks=8
julia --project=examples benchmark/run_mpi.jl 4 ideal_hydro.jl --cases=mpi --nx=128 --ny=128
```

Reference (128², 6 steps; median, single runs on 2027-01-01, machine not
idle): local ~15.1 ms, threaded (8 threads, 8 chunks) ~5.4 ms (2.8×); MPI on
4 ranks ~4.8 ms. At 512²: local ~244 ms, 8 chunks ~40 ms. The same runs with
the state as a `MultiHaloArray` of four fields, as it was until 0.22.6:
15.8 / 9.5 / 6.7 ms at 128² and 266 / 49 ms at 512².
The fill, RHS and wave-speed kernels are inferred on every backend and
allocation-free on the local array; on `ThreadsBackend` the
threaded RHS and the wave-speed reduction allocate per call
(task spawns: 16 KB and 2.9 KB with 8 chunks; the RHS runs one block loop per
direction and colour). A full hydro step has enough
work per chunk to amortize the
task-spawn overhead, so threading pays here.

## Relativistic hydro steps

Full-step benchmarks of the relativistic examples (serial vs threaded vs MPI),
with per-kernel splits:

```sh
julia --project=benchmark -t 8 benchmark/bench_relhydro_mu0_2d.jl             # serial vs threaded
julia --project=benchmark benchmark/run_mpi.jl 8 bench_relhydro_mu0_2d.jl     # serial vs MPI
julia --project=benchmark -t 8 benchmark/bench_cylindrical_threaded.jl
```

The state is one array with a leading field axis (three components per cell).

Reference (8 threads/ranks; single runs on 2027-01-01, machine not idle):
1024² 2-D μ=0 serial ~146 ms/step, threaded 6.7× (21.9 ms), MPI 6.8×
(21.5 ms, 4×2 ranks); cylindrical, `nx=12000`: serial 7.8 ms/step, threaded
5.6× (1.40 ms) — compute-heavy steps scale, unlike thin sweeps. The same runs
with the state as a `MultiHaloArray` of three fields, as it was until 0.22.6:
152 / 22.8 / 22.8 ms and 8.1 / 1.51 ms.

## Gather And HDF5

Benchmarks MPI gather and HDF5 write paths. File removal and the creation of
each case's starting state are outside the timed region:

- `gather_haloarray`: gather to the root;
- `gather_haloarray+h5write`: gather, then the root writes a new file;
- `append_haloarray!_first`: collective write into a new file (creates the
  file and the dataset, writes the first record);
- `append_haloarray!`: collective append of one record to an existing file
  and dataset.

```sh
julia --project=benchmark benchmark/run_mpi.jl 4 gather_hdf5.jl --owned-size=64,64 --output=/private/tmp/haloarrays_bench
```

Reference (4 ranks, 64²; median): `gather_haloarray` ~190 µs,
`gather_haloarray+h5write` ~0.33 ms, `append_haloarray!_first` ~2.5 ms,
`append_haloarray!` ~2.5 ms — the collective HDF5 write dominates by an order
of magnitude, and appending to an existing file costs the same as the first
write.

The `--output` option is a path prefix (default: in `tempdir()`). The script
writes files with suffixes for the three HDF5 cases and removes them at the end.

`run_mpi.jl` starts the ranks with the launcher bundled with MPI.jl, so MPI.jl,
HDF5_jll, and `mpiexec` agree on the MPI library.

If you use a system MPI instead, every MPI-linked library in the process must
be the same implementation (a PMIx error means `mpiexec` and Julia's MPI
disagree; a crash involving both a system `libmpi` and an artifact `libmpi`
means system MPI was mixed with an MPI-enabled JLL such as HDF5_jll). For
Homebrew OpenMPI on macOS with `brew install hdf5-mpi`:

```sh
julia --project=benchmark -e 'using MPI; MPI.MPIPreferences.use_system_binary(; mpiexec="mpiexec", extra_paths=["/opt/homebrew/lib"])'
julia --project=benchmark -e 'using HDF5; HDF5.API.set_libraries!("/opt/homebrew/lib/libhdf5.dylib", "/opt/homebrew/lib/libhdf5_hl.dylib")'
```

## Thread Backends

Compares the `ThreadBackend` implementations — `ThreadsBackend`,
`SerialBackend` (the default of an array) and `PolyesterBackend` — on the operations that dispatch through
the backend (`foreach_chunk` / `mapreduce_chunk`), on a `LocalHaloArray` in
chunks: `fill!`, `mapreduce` and broadcast. Each case
reports timing and per-call allocations. **Start Julia with `-t N`** or the
backends cannot be distinguished.

```sh
julia --project=benchmark -t 4 benchmark/thread_backends.jl --owned-size=256,256 --chunks=4
```

Useful options:

- `--backends=threads,serial,polyester` (subset/order to run)
- `--chunks=4` (the thread count, for best parallelism)
- `--owned-size=256,256`, `--samples=30`, `--warmups=5`
- `--csv=/tmp/thread_backends.csv`

Reference (4 threads, 256×256, 4 chunks; median µs, allocation per call):

| operation | `threads` | `serial` | `polyester` |
|---|---|---|---|
| fill | 14.7 (1.2 KB) | 5.8 (0 B) | 2.3 (48 B) |
| mapreduce | 24.0 (1.2 KB) | 38.7 (0 B) | 11.3 (32 B) |
| broadcast | 15.9 (1.5 KB) | 8.4 (0 B) | 2.4 (144 B) |

The three runs agree to 2 %. On `threads` the fastest sample of a run can be
3 to 4 µs (the tasks happened to be warm); the median is the cost to expect.

`PolyesterBackend` has the lowest overhead and near-zero allocation on the small
per-chunk kernels, while the task-based `ThreadsBackend`
pays a fixed ~13–15 µs spawn and 1.2 to 1.5 KB per call, more than the serial loop
costs on everything here except `mapreduce`. On `mapreduce` every parallel
backend beats `SerialBackend`, which cannot parallelize the reduction. Choose
the backend per workload via the `thread_backend=` keyword of the array.

## Metal Colored Cells

Benchmarks a 2D Metal red-black cell stencil using a naive full launch with a
parity branch versus the compressed launches of a coloured `CellRanges`
(`interior_cell_window(ranges, data, color; compressed_dim)`). The optional
manual kernels are hardcoded reference implementations used to check that the
generic helper path compiles to comparable code.

Requires `Metal.jl` and `KernelAbstractions.jl`; the repository's `examples`
environment provides both:

```sh
julia --project=examples benchmark/metal_colored_cells.jl --sizes=128,256,512,1024
```

Useful options: `--sizes=…`, `--steps=50`, `--samples=10`, `--warmups=3`,
`--include-manual=true`, `--csv=/tmp/metal_colored_cells.csv`.

Reference (M4 Max GPU; median µs per step, speedup vs the naive full
launch with a parity branch):

| size | naive | coloured `CellRanges` dim 1 | dim 2 | manual kernels |
|---|---|---|---|---|
| 128² | 25.7 | 19.5 (1.3×) | 18.8 (1.4×) | 0.75× |
| 256² | 23.0 | 12.0 (1.9×) | 11.5 (2.0×) | 1.1× |
| 512² | 59.4 | 24.4 (2.4×) | 23.3 (2.6×) | 1.1× |
| 1024² | 195.6 | 58.6 (3.3×) | 54.8 (3.6×) | 1.2× |

The compressed launch gains grow with the size, from 1.3× to 3.6×. The
hardcoded manual kernels reach only ~1.1–1.2×, so the generic helper path is
well ahead of them. Three runs agree to 2 % at every size except 256², where
the compressed launches read 11.3 to 12.4 µs.

## GPU Linear Cell Window

`gpu_cell_window.jl` times the two ways of addressing a halo array from a
GPU stencil kernel with one `CellRanges`, in 2D, 3D and 4D: Cartesian
(`cell_index`, neighbours at `I ± eμ`) and linear-index (`cell_linear_index`,
neighbours at `i ± sμ`), for
a checkerboard-coloured in-place sweep and for a full out-of-place pass. Both
variants do the same arithmetic in the same order and the script checks that
the results are bit-identical. Metal (`--project=examples`) or CUDA:

```sh
julia --project=examples benchmark/gpu_cell_window.jl
# CUDA: an environment with CUDA.jl, once, from the repository root
julia -e 'using Pkg; Pkg.activate("haloarrays-cuda"; shared=true); Pkg.add(["CUDA", "KernelAbstractions", "MPI"]); Pkg.develop(path=".")'
julia --project=@haloarrays-cuda benchmark/gpu_cell_window.jl --backend=cuda --eltypes=Float32,Float64
```

Options: `--dims=2,3,4`, `--sizes=1024,128,48` (one per dim), `--eltypes=…`,
`--steps=20`, `--samples=10`, `--warmups=3`, `--csv=…`.

Reference (Float32, default sizes; median, results bit-identical):

| case | coloured sweep: linear vs Cartesian | full pass: linear vs Cartesian | full linear, ns/site |
|---|---|---|---|
| 2D 1024² | 0.74× | 1.5× | 0.075 |
| 3D 128³ | 1.4× | 1.5× | 0.097 |
| 4D 48⁴ | 1.2× | 1.5× | 0.21 |

The gain does not grow with the dimension. Three runs agree to 1 % in every
case. In 2D the samples of one run are still bimodal (the coloured Cartesian
sweep reads 84 or 151 µs, the coloured linear one 75 or 114 µs, the Cartesian
full pass 66 or 121 µs), so the 2D ratios follow from which mode holds the
median and do not settle the comparison; the coloured linear sweep was the
slower one by the median in all three runs.

## Checkerboard: in-place vs out-of-place

Measures the cost of the red-black coloring in a checkerboard stencil sweep, on
both the CPU (plain loops) and the Metal GPU (KernelAbstractions). Three ways to
do one full-grid update:

- `inplace` — two colored passes, read+write the same array (red-black
  Gauss-Seidel; the coloring is what makes the in-place update race-free);
- `outplace` — two colored passes, read `u` write `un` (still two passes);
- `jacobi` — one pass over the whole grid, read `u` write `un` (out-of-place
  needs no coloring, so the update is a single pass/launch).

```sh
julia --project=benchmark -t 8 benchmark/checkerboard_inout.jl --sizes=256,512,1024,2048
julia --project=examples  -t 8 benchmark/checkerboard_inout.jl --sizes=256,512,1024,2048   # also runs Metal
```

The CPU path always runs; the Metal variants run only if Metal loads (so
`--project=examples` measures both backends, `--project=benchmark` the CPU).

Reference (Apple M-series; Mcell/s, speedup vs in-place): the **single-pass
Jacobi is ~2-3× faster than the two-pass checkerboard on both backends** — on
the GPU because it is one kernel launch instead of two (launch latency dominates
small GPU workloads), on the CPU because a contiguous `@simd` pass replaces the
checkerboard's stride-2 access (which defeats vectorization). It shows on the CPU
even single-threaded, so it is the access pattern, not thread overhead. In-place
vs out-of-place at the same two-pass structure is within noise (~0.9×): the
coloring is the cost, not the aliasing. The trade is Jacobi's slower
per-iteration convergence and 2× the memory.

Rerun (8 threads, Metal; Mcell/s, speedup vs in-place):

| size | CPU in-place | CPU out-of-place | CPU Jacobi | GPU in-place | GPU out-of-place | GPU Jacobi |
|---|---|---|---|---|---|---|
| 256² | 1353 | 1338 (0.99×) | 2396 (1.8×) | 3865 | 3753 (0.97×) | 4586 (1.19×) |
| 512² | 4645 | 4703 (1.01×) | 10072 (2.2×) | 7254 | 11949 (1.65×) | 14688 (2.0×) |
| 1024² | 11389 | 11464 (1.01×) | 27850 (2.4×) | 21634 | 20525 (0.95×) | 22413 (1.04×) |
| 2048² | 15749 | 14885 (0.95×) | 43604 (2.8×) | 12841 | 12414 (0.97×) | 12258 (0.95×) |

The CPU claim holds (Jacobi 1.8–2.8×). On the GPU the single launch gains
1.2× at 256² and nothing from 1024² up, where the launch latency no longer
dominates; at 2048² the 8-thread CPU Jacobi pass is three and a half times
faster than the GPU. Three runs agree to 2 % on the GPU, except GPU in-place at
512², which read 7218, 12163 and 7254: with the higher value the two-pass forms
are equal there and the single launch gains 1.2×, not 2×. The CPU numbers at
256² vary by 10 % from run to run.

## Boundary Conditions

Benchmarks `boundary_condition!` and `synchronize_halo!` for `LocalHaloArray`
and MPI `HaloArray`. The ghost fill is that of one block of storage and does
not depend on `chunks=`. The output includes allocation bytes,
reported as the maximum across MPI ranks for MPI cases.

```sh
julia --project=benchmark benchmark/boundary_conditions.jl --owned-size=128,128 --modes=repeating,reflecting,antireflecting,periodic
julia --project=benchmark benchmark/run_mpi.jl 4 boundary_conditions.jl --owned-size=128,128 --modes=repeating,periodic
```

Use `--timer=benchmarktools` for the rank-local `LocalHaloArray` cases. MPI cases always use the manual max-over-ranks
timer.

Reference (128²; median, 0 B alloc for every case):
local `synchronize_halo!` ~0.13–0.21 µs in every mode, a one-rank MPI `HaloArray` ~0.25–0.29 µs (periodic
~0.83 µs). With the per-cell rules the modes cost the same; none stands out.
On 4 ranks the MPI `synchronize_halo!` is ~21 µs, all of
it the exchange: `boundary_condition!` alone is ~0.1–0.5 µs.

## MPI Diagnostics

Benchmarks MPI exchange and synchronization paths with allocation reporting.
This is meant to catch hidden allocations or type-instability symptoms in the
low-level communication paths.

```sh
julia --project=benchmark benchmark/run_mpi.jl 4 mpi_diagnostics.jl --owned-size=128,128 --boundary=repeating
```

The periodic cases benchmark pure neighbor exchange. The physical-boundary cases
benchmark exchange, boundary fill, and the combined `synchronize_halo!` path.

Reference (4 ranks, 128²; median, 0 B alloc for every case):
periodic `halo_exchange!` ~20 µs, start/finish ~22 µs, `synchronize_halo!`
~21 µs; physical: exchange ~23 µs, `boundary_condition!` ~0.5 µs,
`synchronize_halo!` ~20 µs.

## MPI Heat Solver

Solves the same periodic heat equation workload with MPI `HaloArray`,
`LocalHaloArray`, and a `LocalHaloArray` in chunks on threads. `--owned-size` is the MPI owned size
per rank; the local and threaded cases use the equivalent global problem size.
For example, with 2 MPI ranks and topology `(2, 1)`, `--owned-size=256,512`
gives global problem size `(512, 512)`.
The output includes both the full `--steps` solve and single-step split timings
for halo synchronization, stencil work, and synchronization plus stencil.

```sh
julia --project=benchmark -t 2 benchmark/run_mpi.jl 2 heat_solver_mpi.jl --owned-size=256,512 --chunks=2 --steps=10
```

Reference (512² global, 10 steps; median): local 1.60 ms, MPI
on 2 ranks 0.85 ms (1.9×; one run of three read 1.16 ms), threaded on 2 threads
(2 chunks) 0.99 ms (1.6×). Per step: the stencil is ~157 µs local, ~79 µs per MPI rank,
~98 µs threaded; the halo synchronisation is 0.6 µs local and on chunks (it is
the serial refresh of the one block), 3–17 µs on MPI. The local and threaded
numbers are from `heat_solver_local_threaded.jl` on 2026-12-24, the MPI ones
from 2026-12-17.

## Local And Threaded Heat Solver

Compares a `LocalHaloArray` serial and in chunks on threads, without MPI. Here `--size`
is the full local problem size, so there is no owned/global distinction.
(`stencil.jl` above answers the same question with fewer knobs; this variant
adds split timings and the CLI/CSV machinery.)

```sh
JULIA_NUM_THREADS=2 julia --project=benchmark benchmark/heat_solver_local_threaded.jl --size=512,512 --chunks=2 --timer=benchmarktools
```

Reference (10 steps; median): local 1.56 ms, threaded on 2
threads (2 chunks) 0.99 ms (1.6×), results identical (max error 0.0). The manual and
BenchmarkTools timers agree to 3 %.
