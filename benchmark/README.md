# HaloArrays benchmarks

One directory, two tiers:

- **Quick-start harnesses** — `stencil.jl` (single-process stencil throughput,
  Mcell/s, a `LocalHaloArray` serial vs threaded with `chunks=`) and `exchange_mpi.jl`
  (MPI halo-exchange cost vs message size and how much the split
  `start_/finish_halo_exchange!` overlap hides; launched via `run_mpi.jl`).
  No options to think about — start here.
- **CLI micro-suite** — per-subsystem benchmarks (halo exchange variants,
  boundary conditions, reductions, gather/HDF5, heat solvers, threaded
  synchronization, thread backends, full hydro steps) with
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
  thread-scaling number; at small sizes tiling overhead dominates.
- `exchange_mpi.jl` reports, per cube size (max over ranks, median of samples):
  the blocking exchange, the standalone compute kernel, the two run
  sequentially, and the overlapped version — `hidden` is the fraction of the
  exchange cost that overlap recovered.

### Reference results (Apple M4 Max, 12 P + 4 E cores; indicative only)

The unreleased state that becomes 0.19.0 (0.18.0 plus the removals listed in
the changelog), Julia 1.13.3, macOS 26.7, 2026-12-17. One run each, on a
machine doing nothing else, so read them as indicative, not as a scaling study.

**Threaded numbers on this page.** Since 2026-12-23 the "threaded" case of the
scripts is a `LocalHaloArray` built with `chunks=n,
thread_backend=ThreadsBackend()` (one block of storage, its loops in chunks),
no longer a `ThreadedHaloArray` (tiles). The threaded reference numbers below
were measured on tiles and have not been re-measured. Chunks against tiles,
same day and same machine state (2026-12-23, machine not idle, one run each;
`stencil.jl`, Mcell/s, chunks / tiles): 4 threads 256² 2581 / 2357, 1024²
4209 / 4035, 2048² 3340 / 2980; 8 threads 256² 1757 / 2316, 1024² 6942 /
6572, 2048² 4995 / 5369. Full steps, 8 threads: relativistic 1024² 25.3 /
24.5 ms, cylindrical `nx=12000` 1.49 / 1.42 ms, ideal hydro 128² 10.0 / 9.7
to 11.1 ms. So read the threaded numbers below as valid for chunks within
about 10 %, except for what the halo refresh costs: on chunks it is the
serial refresh of one block.

`stencil.jl`, 2-D heat stencil, halo 1, Float64, periodic, in **Mcell/s**:

| size | Local | Threaded 1 | 2 threads | 4 threads | 8 threads | 16 threads |
|---|---|---|---|---|---|---|
| 256² | 1592 | 1567 | 1819 | 2573 | 2395 | 950 |
| 1024² | 1573 | 1644 | 3035 | 5243 | 8758 | 6251 |
| 2048² | 1553 | 1365 | 2886 | 5338 | 9926 | 10221 |

(Measured on tiles, see the note above.) At 2048² eight threads run 6.4× the
local array. Sixteen threads spill onto the efficiency cores and gain nothing;
at 256² they are 1.7 times slower than serial. The script now cuts the array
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

Benchmarks the 2D ideal-hydrodynamics example with a `MultiHaloArray` of
local, chunked (`chunks`: threads on one block), tiled (`threaded`) and MPI fields. The case `<backend>_steps` times `--steps`
(default 6) fixed Tsit5 steps: the state, the ODE problem and the integrator
are built once, and before each sample the integrator is reset to the same
initial state outside the clock. The output includes the allocation bytes of
those steps and diagnostics for the package-owned fill, RHS, and wave-speed
reduction kernels.

Run from the `examples` environment (the hydro solver pulls in DiffEqBase /
OrdinaryDiffEq):

```sh
julia --project=examples -t 8 benchmark/ideal_hydro.jl --cases=local,chunks,threaded --nx=128 --ny=128 --chunks=8 --tile-dims=2,2
julia --project=examples benchmark/run_mpi.jl 4 ideal_hydro.jl --cases=mpi --nx=128 --ny=128
```

Reference (128², 6 steps; median): local ~19.8 ms, threaded (8 threads, 2×2
tiles) ~8.6 ms (2.3×), MPI on 4 ranks ~8.2 ms (2.4×).
The fill, RHS and wave-speed kernels are inferred on every backend and
allocation-free on the local array; with the default `ThreadsBackend` the
threaded RHS allocates 5.6 KB per call and the wave-speed reduction 2.1 KB
(task spawns), the fill nothing. Unlike
the tiny halo sync, a full hydro step has enough per-tile work to amortize the
task-spawn overhead, so threading pays here.

## Relativistic hydro steps

Full-step benchmarks of the relativistic examples (serial vs threaded vs MPI),
with per-kernel splits:

```sh
julia --project=benchmark -t 8 benchmark/bench_relhydro_mu0_2d.jl             # serial vs threaded
julia --project=benchmark benchmark/run_mpi.jl 8 bench_relhydro_mu0_2d.jl     # serial vs MPI
julia --project=benchmark -t 8 benchmark/bench_cylindrical_threaded.jl
```

Reference (8 threads/ranks): 1024² 2-D μ=0 serial
~150 ms/step, threaded 6.8× (22.2 ms), MPI 6.7× (22.4 ms, 4×2 ranks);
cylindrical, `nx=12000`: serial 8.0 ms/step, threaded 5.8× (1.37 ms) —
compute-heavy steps scale, unlike thin sweeps.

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

Compares the `ThreadBackend` implementations — `ThreadsBackend` (default),
`SerialBackend` and `PolyesterBackend` — on the operations that dispatch through
the trait (`tile_foreach` / `tile_mapreduce`), on a `LocalHaloArray` in
chunks: `fill!`, `mapreduce` and broadcast. (`synchronize_halo!` and
`boundary_condition!` are timed too, but on chunks they are the serial refresh
of one block and do not depend on the backend.) Each case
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

Reference (4 threads, 256×256, measured on 4×1 tiles; median µs,
allocation per call). On chunks the first two rows are about 0.3 µs and 0 B
for every backend; the other three were re-read on 2026-12-23 (machine not
idle) at 15.9 / 6.0 / 2.4, 26.5 / 44.7 / 11.5 and 16.3 / 9.75 / 2.5 µs:

| operation | `threads` | `serial` | `polyester` |
|---|---|---|---|
| synchronize | 13.8 (1.3 KB) | 1.5 (0 B) | 1.8 (80 B) |
| boundary | 13.3 (1.3 KB) | 0.29 (0 B) | 0.25 (80 B) |
| fill | 15.0 (1.3 KB) | 5.9 (0 B) | 2.4 (96 B) |
| mapreduce | 24.0 (1.4 KB) | 39.2 (0 B) | 11.4 (80 B) |
| broadcast | 16.0 (1.5 KB) | 8.7 (0 B) | 2.6 (160 B) |

The `polyester` `fill` entry is from `--timer=benchmarktools`: the default
one-call-per-sample timer reads 5.1 µs for that case alone (2.0 µs with
`@btime` outside the script).

`PolyesterBackend` has the lowest overhead and near-zero allocation on the small
per-chunk kernels, while the task-based `ThreadsBackend`
pays a fixed ~13–15 µs spawn and about 1.3 KB per call, more than the serial loop
costs on everything here except `mapreduce`. On `mapreduce` every parallel
backend beats `SerialBackend`, which cannot parallelize the reduction. Choose
the backend per workload via the `thread_backend=` keyword of the array.

## Metal Colored Cells

Benchmarks a 2D Metal red-black cell stencil using a naive full launch with a
parity branch versus `CellCheckerboard` compressed launches. The optional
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

| size | naive | `CellCheckerboard` dim 1 | dim 2 | manual kernels |
|---|---|---|---|---|
| 128² | 26.1 | 20.4 (1.3×) | 19.6 (1.3×) | 0.75× |
| 256² | 23.2 | 12.2 (1.9×) | 12.0 (1.9×) | 1.1× |
| 512² | 59.6 | 25.7 (2.3×) | 24.4 (2.4×) | 1.1× |
| 1024² | 195.4 | 61.1 (3.2×) | 57.6 (3.4×) | 1.2× |

The compressed launch gains grow with the size, from 1.3× to 3.4×. The
hardcoded manual kernels reach only ~1.1–1.2×, so the generic helper path is
well ahead of them. Two runs agree to 2 % at every size.

## GPU Linear Cell Window

`gpu_linear_cell_window.jl` times the two ways of addressing a halo array from a
GPU stencil kernel, in 2D, 3D and 4D: Cartesian (`cell_index`, neighbours at
`I ± eμ`) and linear-index (`linear_cell_window`, neighbours at `i ± sμ`), for
a checkerboard-coloured in-place sweep and for a full out-of-place pass. Both
variants do the same arithmetic in the same order and the script checks that
the results are bit-identical. Metal (`--project=examples`) or CUDA:

```sh
julia --project=examples benchmark/gpu_linear_cell_window.jl
# CUDA: an environment with CUDA.jl, once, from the repository root
julia -e 'using Pkg; Pkg.activate("haloarrays-cuda"; shared=true); Pkg.add(["CUDA", "KernelAbstractions", "MPI"]); Pkg.develop(path=".")'
julia --project=@haloarrays-cuda benchmark/gpu_linear_cell_window.jl --backend=cuda --eltypes=Float32,Float64
```

Options: `--dims=2,3,4`, `--sizes=1024,128,48` (one per dim), `--eltypes=…`,
`--steps=20`, `--samples=10`, `--warmups=3`, `--csv=…`.

Reference (Float32, default sizes; median, results bit-identical):

| case | coloured sweep: linear vs Cartesian | full pass: linear vs Cartesian | full linear, ns/site |
|---|---|---|---|
| 2D 1024² | 1.3–1.6× | 0.85–1.3× | 0.076 |
| 3D 128³ | 1.4× | 1.5× | 0.098 |
| 4D 48⁴ | 1.2× | 1.4× | 0.21 |

The gain does not grow with the dimension. Two runs agree to 1 % in 3D and 4D.
In 2D every case is bimodal (the Cartesian full pass reads 67 or 105 µs, the
linear one 45 or 79 µs, from one sample to the next), hence the ranges; the 2D
numbers do not settle the comparison.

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
| 256² | 1163 | 1308 (1.13×) | 2386 (2.1×) | 3809 | 3683 (0.97×) | 4645 (1.22×) |
| 512² | 4722 | 4728 (1.00×) | 9778 (2.1×) | 12506 | 11884 (0.95×) | 15317 (1.22×) |
| 1024² | 11228 | 10986 (0.98×) | 26695 (2.4×) | 22387 | 20806 (0.93×) | 24344 (1.09×) |
| 2048² | 15659 | 15013 (0.96×) | 43105 (2.8×) | 13739 | 13135 (0.96×) | 13292 (0.97×) |

The CPU claim holds (Jacobi 2.0–2.8×). On the GPU the single launch gains
1.2× up to 512² and nothing from 1024² up, where the launch latency no longer
dominates; at 2048² the 8-thread CPU Jacobi pass is three times faster than
the GPU. Three runs agree to 2 %, except that in one of them GPU in-place at
512² read 8220 instead of 12500 (which turns the 1.2× into 1.9×).

## Threaded Synchronization Variants

Compares three ways of synchronizing a `ThreadedHaloArray`: `serial`, the
default serial tile loop (`synchronize_halo!(u; threads=false)`); `threads`,
`synchronize_halo!(u; threads=true)`, which runs the tiles on the array's
thread backend (`ThreadsBackend` by default: `Threads.@spawn` per chunk of
tiles); and `tasks`, a benchmark-only `OhMyThreads.@tasks` loop over the
tiles. This is useful for checking whether parallelizing halo copies helps for
a given tile size and halo width.

```sh
JULIA_NUM_THREADS=4 julia --project=benchmark benchmark/threaded_sync_variants.jl --owned-size=2048,2048 --tile-dims=4,1 --halo=8 --boundary=repeating --timer=benchmarktools
```

Reference (8 threads, `--boundary=repeating`, manual timer; median):

| Config | tiles | serial | tasks | threads | winner |
| --- | ---: | ---: | ---: | ---: | --- |
| 2D 64², halo 1 | 4 | 0.33 µs | 18 µs | 13 µs | serial 40× |
| 2D 256², halo 1 | 16 | 2.5 µs | 20 µs | 18 µs | serial 7× |
| 2D 1024², halo 1 | 16 | 7.7 µs | 21 µs | 17 µs | serial 2.3× |
| 2D 1024², halo 5 | 16 | 21 µs | 22 µs | 19 µs | threads 1.1× |
| 2D 2048², halo 3 | 64 | 58 µs | 33 µs | 25 µs | threads 2.3× |
| 3D 128³, halo 2 | 8 | 99 µs | 52 µs | 44 µs | threads 2.3× |

The sizes are the whole domain (`--owned-size`), split into `--tile-dims`
tiles of 2×2, 4×4, 4×4, 4×4, 8×8 and 2×2×2.
The command above (4 threads, 2048², `tile-dims=4,1`, halo 8): serial
28–30 µs, tasks 13 µs, threads 21–27 µs. The fixed spawn+join cost is ~13–20 µs (1–4 KB
per call), so the crossover is at roughly 20 µs of exchange work: threading the
sync pays from 1024² with a wide halo upward. The serial default is still right
for small tiles and thin halos. `PolyesterBackend` has no such fixed cost (see
*Thread Backends* above).

## Boundary Conditions

Benchmarks `boundary_condition!` and `synchronize_halo!` for `LocalHaloArray`
(serial, and built with `chunks=`), and MPI `HaloArray`. The output includes allocation bytes,
reported as the maximum across MPI ranks for MPI cases.

```sh
julia --project=benchmark -t 8 benchmark/boundary_conditions.jl --owned-size=128,128 --modes=repeating,reflecting,antireflecting,periodic
julia --project=benchmark benchmark/run_mpi.jl 4 boundary_conditions.jl --owned-size=128,128 --modes=repeating,periodic
```

Use `--timer=benchmarktools` for the rank-local `LocalHaloArray` cases. MPI cases always use the manual max-over-ranks
timer.

Reference (128², 8 threads; median, 0 B alloc for every case):
local `synchronize_halo!` ~0.13–0.21 µs in every mode (the `threaded_*` rows
now time the same refresh: an array in chunks is one block; 2×2 tiles read
~0.46 µs, periodic ~0.62 µs), a one-rank MPI `HaloArray` ~0.25–0.29 µs (periodic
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
on 2 ranks 0.85 ms (1.9×; one run of three read 1.16 ms), threaded on 2 tiles
1.15 ms (1.4×; measured on tiles). Per step: the stencil is ~157 µs local, ~79 µs per MPI rank,
~115 µs threaded; the halo synchronisation is 0.6 µs local, 1.6 µs threaded,
3–17 µs on MPI.

## Local And Threaded Heat Solver

Compares a `LocalHaloArray` serial and in chunks on threads, without MPI. Here `--size`
is the full local problem size, so there is no owned/global distinction.
(`stencil.jl` above answers the same question with fewer knobs; this variant
adds split timings and the CLI/CSV machinery.)

```sh
JULIA_NUM_THREADS=2 julia --project=benchmark benchmark/heat_solver_local_threaded.jl --size=512,512 --chunks=2 --timer=benchmarktools
```

Reference (10 steps; median): local 1.55 ms, threaded on 2
tiles 1.12 ms (1.4×; measured on tiles), results identical (max error 0.0). The manual and
BenchmarkTools timers agree to 3 %.
