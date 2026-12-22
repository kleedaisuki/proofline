# Measuring the analyzer

The [comparison driver](../benchmarks/compare.py) measures time **on the host**
to answer a modeling question. A shorter time here makes Proofline faster, not
the application running on the modeled accelerator. The two processes must
first agree on the relevant results of the calculation.

## Paired CPU results, 2026-12-22

Reference: [29fd769](https://github.com/kongtou20070406/proofline/commit/29fd769f252712fedc06b84fee35fc59b2bdc60d).
Candidate: this native engine, with the Release extension beside the Python source.
Both ran in the same Linux x86-64 KVM guest (16 virtual CPUs, QEMU Virtual CPU
2.5+, kernel 6.12.113), pinned to logical CPU 14, with CPython 3.13.5 and
PyTorch 2.16.0+cpu. The C++ build used GCC 14.2, CMake 3.31.6, pybind11 3.1.0,
and `-O3 -DNDEBUG`. Builds and test suites were idle. Warm samples targeted
80 ms of process CPU time per side. The table uses the final run after
configuration scoping and compatibility changes. It supersedes the earlier
pilot rather than pooling samples across different implementations. Repeat a row
with `--cases <name> --rounds <pairs> --target-ms 80 --cpu 14`.

Wall time in **milliseconds per call**, median [Q1, Q3]. Each ratio is a
median of matched pairs; higher is better.

| Workload | Pairs | Reference | Native | Paired speed ratio |
|---|---:|---:|---:|---:|
| `import` | 80 | 27.840 [26.613, 37.444] | 23.943 [22.164, 32.335] | 1.20× |
| `check_cli` | 8 | 2,998.324 [2,978.082, 3,030.317] | 185.146 [174.239, 199.583] | 16.51× |
| `fit_cli` | 16 | 393.084 [381.115, 400.119] | 209.118 [195.298, 223.608] | 1.93× |
| `quantization` | 16 | 4.918 [4.806, 5.237] | 0.336 [0.290, 0.391] | 14.95× |
| `serving` | 16 | 29.936 [28.648, 37.465] | 0.688 [0.660, 0.726] | 44.24× |
| `cluster` | 16 | 518.476 [488.851, 545.009] | 12.206 [11.014, 15.006] | 41.44× |
| `gemm` | 16 | 27.898 [27.406, 36.574] | 1.282 [1.156, 1.381] | 23.54× |
| `gemm_cached` | 16 | 0.366 [0.357, 0.391] | 0.076 [0.067, 0.084] | 5.29× |
| `program` | 16 | 50.441 [48.395, 52.094] | 25.836 [25.221, 26.953] | 1.94× |
| `trace` | 16 | 40.720 [38.717, 45.498] | 40.106 [36.123, 42.586] | 1.00× |
| `bounds` | 16 | 24.325 [23.247, 25.320] | 8.907 [8.572, 9.615] | 2.71× |
| `prepare_sweep` | 16 | 24.563 [21.462, 28.653] | 0.903 [0.877, 1.018] | 25.09× |
| `sweep` | 16 | 25.438 [24.454, 26.299] | 0.473 [0.419, 0.511] | 54.91× |

- **Where native execution pays.** For the 264-node DAG, the one-shot API
  converts Python nodes for each query. Compiling once and sweeping batches
  crosses that boundary once for preparation and once per phase. On these 24
  queries, most of the benefit is already visible with preparation included.
  The cluster search ranked 1,326 layouts, of which 1,232 fit. The general
  program interpreter and the direct Python loop both found 32,608 feasible
  points and the same 18 tied winners at 62.992812 modeled microseconds.
- **Where Python still matters.** A fresh LLM check now bypasses the PyTorch
  tracer, but actual module tracing still executes Python and FakeTensor
  dispatch. Single-block tracing was effectively tied: each implementation
  was faster in eight of the sixteen rounds. The native graph speedups apply
  after tracing. The warm serving search accelerates more than the complete CLI,
  which pays for imports, configuration and report construction on each run.
  The lightweight root import has substantial startup noise on this VM: 55 of
  80 paired samples were faster, with overlapping interquartile ranges.
- All selected output checks passed. These are measurements of this host and
  workload mix, not guaranteed speed ratios on other systems. The two
  revisions share a Python version identifier; use the reference commit and
  the driver's recorded native-module and worker metadata to distinguish them.

## Reproduce a comparison

Use the same Python environment with the project's CPU dependencies for both
trees. The inputs are *parent directories* of two `proofline/` packages. An
unpacked wheel provides a native module adjacent to the Python files, even if
the working checkout uses an editable install. For example, from the project
root, with `build` installed:

```bash
mkdir -p .temp/reference .temp/candidate .temp/wheels
git archive 29fd769 | tar -x -C .temp/reference
python -m build --wheel --outdir .temp/wheels
python -m zipfile -e .temp/wheels/proofline-*.whl .temp/candidate
python benchmarks/compare.py .temp/reference .temp/candidate \
  --rounds 16 --target-ms 80 --output .temp/comparison.json
```

Use fresh directories and a single wheel matching the benchmark interpreter.
On Linux, add e.g. `--cpu 3` to bind the driver and its children to an available
logical CPU. Stop builds and other busy processes first. For a smaller run, pass
`--cases serving gemm cluster`; omit the candidate to record just the reference.

## What is timed

The [workloads](../benchmarks/workloads.py) exercise public calls rather than
foreign-function microbenchmarks.

| Case | Work per timed call |
|---|---|
| `import` | Fresh Python process importing only `proofline`. |
| `check_cli` | Fresh `python -m proofline.cli check llama3-8b --json`, with default workload sizes. Includes all model imports required by this invocation. |
| `fit_cli` | Fresh `python -m proofline.cli fit deepseek-v3 --gpu 8xb200 --quant fp8 --json`, including startup, argument parsing, model and device resolution, analysis, launch planning, serialization and exit. |
| `quantization` | DeepSeek-V3, one B200, six weight/activation/cache choices, 4,096 prompt and 512 generated tokens. This models costs even when a model exceeds device capacity. |
| `serving` | DeepSeek-V3 FP8, 8 × B200, 4,096 + 512 tokens, including the search for viable parallelism and batch sizes under latency constraints. |
| `gemm` | H100 BF16 schedule search for a different matrix shape each round. After warming with 256 rows, each round adds 56 rows. N = 14,336, K = 4,096. |
| `gemm_cached` | Same public planner returning an independent report for the already-seen 256-row problem. |
| `program` | Solve an already compiled [split-K program](../benchmarks/split_k.json) over 32,768 candidates and materialize the minimum-latency frontier. The older tree runs the same equations directly in Python. |
| `cluster` | Rank training layouts for DeepSeek-V3 FP8, 2,048 GB200s, sequence length 4,096. |
| `trace` | Trace and analyze one [TransformerBlock](../examples/quickstart_models.py) in BF16, shape 1 × 256 × 512, H100. Module creation is outside the measurement. |
| `bounds` | Evaluate a previously traced stack of 24 such blocks through 24 separate `evaluate_dag_bounds` calls. |
| `prepare_sweep` | Same reports as `bounds`, building one `compile_dag` snapshot inside each timed call and sweeping the device list for each phase. |
| `sweep` | Same reports, reusing an existing snapshot. This isolates the repeated-query case, not the initial trace or compilation. |

The device list is V100, A100, RTX 4090, measured RTX 5090, H100, H200, B200 and
MI355X. Each is evaluated in the forward, stored-training and rematerialized-training
phases. All use the *same* H100-traced graph and tiling assumptions; this measures
sensitivity to device rates. In a release without `compile_dag`, all three graph
workloads use the separate-call implementation.

The `program` row compares an interpreter to handwritten arithmetic, not to the
legacy GEMM scheduler. The fixture varies both output tile dimensions, K tile
size, and split factor. It rejects double buffers over the per-SM budget. It
charges a whole number of SM waves and K slices for compute, tile rereads for
input traffic, and a dependent FP32 partial-result merge for split factors
greater than one. The two stages form a chain, so the sum of their individual
resource bounds already dominates aggregate resource consumption. The Python
loop directly evaluates this sum and keeps all tied minima as it scans. The
native run also returns diagnostics on winning rows. The comparison checks the
feasible count, all winning grid indices in order and each winner's latency.
Reading JSON and constructing the native plan are outside the timer.

## Timing and checks

- Each side has its own process, explicit import root and empty working
  directory. Python runs with `-S` to bypass editable-install hooks; the driver
  supplies dependency paths explicitly. Hash seed and BLAS/OpenMP thread counts
  are fixed, CUDA is hidden, and the project and environment configuration
  overlays are absent. Fresh-process measurements use warm filesystem and Python
  bytecode caches and omit user-specific site startup.
- The driver discards one warm-up per case. Long-lived workers then use one
  untimed pilot to select a repeat count targeting `--target-ms` of process CPU
  time per sample per side. Process starts and distinct-shape searches always run once
  per round. Each round alternates reference-first and candidate-first order.
  Worker timings exclude setup, communication with the parent and output checks.
- Results show median wall time per call and the interquartile range. The
  speed ratio is the median of paired reference/candidate ratios, not the
  ratio of independently aggregated medians. JSON includes each timing,
  repeat count, API CPU time and the compared result fields. Inspect dispersion
  and CPU vs. wall time before interpreting small changes. Shape-varying search
  times also include real variation in the size of the candidate set.
- The driver checks the output of the last call in each timed group. It compares
  trace completion and counts, graph cost and bottleneck, chosen tile and search
  counts, selected quantization metrics, layout and serving economics, and
  cluster top candidates. Floats use `rel_tol=abs_tol=1e-9`. A mismatch raises
  with its case and field rather than reporting a speedup for changed work.

The warm-up, calibration and affinity choices follow the principles of
[pyperf's benchmark runner](https://pyperf.readthedocs.io/en/latest/run_benchmark.html)
and [CPU pinning guide](https://pyperf.readthedocs.io/en/stable/system.html).
Alternating workers also lets the two revisions process identical schedules
while respecting each revision's cache semantics.
