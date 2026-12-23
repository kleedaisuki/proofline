# Measuring the analyzer

The [comparison driver](../benchmarks/compare.py) measures time **on the host**
to answer a modeling question. A shorter time here makes Proofline faster, not
the application running on the modeled accelerator. The two processes must
first agree on the relevant results of the calculation.

For **model execution** on physical hardware, see the
[seven small community models on CUDA](../benchmarks/community/README.md).
Those experiments compare the original forward with the transformed forward,
both directly and after passing both through TorchInductor.

## Source extraction on a framework checkout, 2026-12-23

The [source frontend](source-ir.md) requests a declaration view for
`index` and `extract`. The control used the **same extraction query** and
compact native syntax representation, with `Detail::Bodies` selected
unconditionally in [ingest](../cpp/python/application/source.cpp). Both
parsed each file with CPython, then released its Python tree. The declaration
view avoids retaining, for example, the operands of an unrelated training
step's arithmetic. Both retain nested scopes, imports, bindings and spans.

Development tree based on `27d329c`, i9-12900H, Ubuntu 24.04 WSL2 x86-64,
CPython 3.13.15, GCC 13.3, `-O1 -DNDEBUG`. Four pairs of fresh processes
alternating order, using the installed `torch` directory from 2.11.0+cu128
as **input files**. All eight runs processed 2,141 files and returned the
same 650 class records including text, bases and locations (SHA-256 prefix
`df367057311bc6e5` over `json.dumps(doc["classes"], sort_keys=True).encode()`).

| Syntax retained | Wall seconds, in pair order | Median | Median peak RSS |
|---|---|---:|---:|
| Full bodies | 5.6740, 5.6690, 5.4194, 5.6223 | 5.646 s | 1,099.6 MiB |
| Declarations | 4.4030, 4.4478, 4.3275, 4.3634 | 4.383 s | 413.9 MiB |

Use the following workload in a fresh Linux process. Timing includes source
I/O, parsing, indexing and materialization of the Python result, excluding
interpreter startup and JSON serialization. Peak RSS includes the interpreter.

```python
import gc, resource, sys, sysconfig, time
from pathlib import Path
from proofline.source import compile_files

root = Path(sysconfig.get_path("purelib"))
gc.collect()
start = time.perf_counter()
doc = compile_files([root / "torch"], root=root, stage="extract")
print(time.perf_counter() - start, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
print(len(doc["files"]), len(doc["classes"]), "torch" in sys.modules)
```

## Scaling static source optimization, 2026-12-23

[The source benchmark](../benchmarks/source_scale.py) generates distinct
Q/K projection classes. Each block consumes the preceding block's result;
each has two 16×8 weight matrices and concatenates the two outputs. The
input has 2,048 FP32 rows. This distinguishes the cost of propagating a
newly known rank through many definitions from repeatedly calling the
same one. It also exposes a genuine storage decision. At 256 blocks the
ordinary implementation reuses 128 KiB of transient storage. Packing all
blocks keeps 256 KiB of derived weights live. A 156 KiB budget admits 28
snapshots alongside the remaining 128 KiB workspace.

```sh
python -m benchmarks.source_scale --layers 16 64 128 256 --repeats 2
python -m benchmarks.source_scale --layers 256 --mode memory budget --repeats 2
```

In the original implementation, each call return could reveal the rank
of one more argument. Every such discovery repeated inference over the
whole program. Linux perf (`task-clock:u`, 799 Hz, 1,918 samples) attributed
77% of the 256-block workload to linkage. The [linker](../cpp/src/semantics/linkage.cpp)
now keeps the same ordered descending and ascending walks, but re-evaluates
a definition only when its incoming arguments change, or propagates changed
returns through their consumers. In particular, selection looks through
tuples and lists even when the aggregate itself has no tensor type. This
uses the value-level propagation idea of [sparse dataflow](https://mlir.llvm.org/doxygen/classmlir_1_1dataflow_1_1SparseForwardDataFlowAnalysis.html)
while retaining a single summary per function. Visiting a unique callee
immediately was also fast, but shifted the order of symbolic joins in
mixed graphs. The ordered implementation matched all 500 generated
call-graph documents used to compare those approaches.

The [report adapter](../cpp/python/application/source_exchange.hpp) inserts
fixed schema fields directly into dictionaries rather than collecting
keyword arguments and scanning earlier names for duplicates. The
[deployment context](../cpp/src/transformation/deployment_context.cpp)
indexes receiver multiplicities once per query, sharing the existing call
edges and function summaries between proposals. In the 256-block latency
case, the intermediate medians were 183.58 ms after sparse propagation and
131.65 ms after direct dictionary construction.

Development snapshot based on `27d329c`, i9-12900H, Ubuntu 24.04 WSL2
x86-64, logical CPU 3, CPython 3.13.15, GCC 13.3 `-O1 -DNDEBUG`.
The original and optimized extensions (SHA-256 prefixes
`b9e2aabf0176ea2d` and `150f1b83d8c1e35a`) share the same native objects
outside these changes. Four alternating pairs of fresh processes, one
warm-up and two timed queries per configuration per process. Other
development activity continued. Timing includes parsing, analysis, choosing
and rendering edits, and returning the full Python document, excluding
interpreter startup, JSON serialization and filesystem publication. Each
configuration had one identical document digest across all versions.

| Blocks | Objective | Original ms | Optimized ms | Median paired ratio | Packed |
|---:|---|---:|---:|---:|---:|
| 16 | latency | 11.98 | 6.61 | 1.86× | 16 |
| 64 | latency | 87.58 | 22.93 | 3.79× | 64 |
| 128 | latency | 276.82 | 50.37 | 5.15× | 128 |
| 256 | latency | 972.44 | 108.70 | 8.68× | 256 |
| 256 | memory | 1,086.69 | 110.21 | 9.23× | 0 |
| 256 | latency under 156 KiB | 960.37 | 113.64 | 8.69× | 28 |

In a separate four-pair run of the 256-block latency workload, median
peak process RSS fell from 91.56 to 74.21 MiB. This reads Linux
`/proc/self/status`'s `VmHWM` after three queries in each fresh process,
dropping the previous result and collecting garbage before each query.
This is the host memory of the compiler, including Python, distinct from
the estimated device storage of the generated model.

Using the [community driver](../benchmarks/community/deploy.py)'s workload
arguments, the same comparison on actual model files used
`semantics="numerical", backend="triton", frozen=True`, four alternating
process pairs and nine hot queries per process. Stories260K (T128) took
18.89 → 12.26 ms, MobileNetV3 (B8) 6.21 → 4.48 ms, and dense Cora 8.64 →
6.72 ms. Across all 13 community workloads and both Torch and Triton
backends, the full reports matched after accounting for one reporting
change: when all regions lack estimates and there is no known resident
allocation, `deployment.memory.peak_bytes` is null, distinct from a measured
zero. These are compiler host timings; [the model measurements](../benchmarks/community/README.md)
time the deployed code separately.

## Domain refactor vs. first native engine, 2026-12-22

These are **host analysis times** in milliseconds per call (median [Q1, Q3]).
Both sides already use C++ kernels. The reference was `6b2409a`; the
candidate was the integrated refactor. Both reported 2.2.0. Their stripped
native modules were 2,694,728 and 12,826,408 bytes, respectively (SHA-256
prefixes `cca81f6bc168`, `aaacc0d7e28c`). The larger extension includes new
application services across seven contexts.

Same Linux x86-64 KVM guest, kernel 6.12.113, logical CPU 14, CPython 3.13.5,
PyTorch 2.16.0+cpu, GCC 14.2 Release, `-O3 -DNDEBUG`. Builds and test runs
paused. Sixteen alternating pairs, 80 ms warm CPU-time target per sample.
All **368 pairs** agreed on the [compared outputs](#domain-workloads).
“Faster pairs” counts rounds in which the refactor took less wall time.
The last column is the median of paired reference/candidate time ratios,
where values above one favor the refactor. These are measurements of one
integrated build; earlier development runs are excluded. The subsequent
[PTX round-trip corrections](specialization.md#following-generated-code-back-into-the-evidence-context)
and small-product launch cap are outside this timed snapshot.

| Case | Faster pairs | Reference (ms) | Refactor (ms) | Paired speed ratio |
|---|---:|---:|---:|---:|
| `import` | 9/16 | 32.076 [27.885, 40.372] | 32.606 [30.699, 38.853] | 1.02× |
| `target` | 13/16 | 144.758 [135.988, 166.372] | 132.096 [122.478, 137.444] | 1.13× |
| `check_cli` | 9/16 | 206.441 [195.495, 226.406] | 211.300 [196.719, 232.499] | 1.00× |
| `fit_cli` | 12/16 | 224.905 [214.012, 241.966] | 202.188 [198.622, 214.913] | 1.10× |
| `quantization` | 16/16 | 0.345 [0.304, 0.369] | 0.224 [0.193, 0.237] | 1.54× |
| `serving` | 16/16 | 0.744 [0.711, 0.782] | 0.384 [0.322, 0.425] | 2.05× |
| `cluster` | 16/16 | 13.480 [12.016, 14.119] | 2.321 [2.174, 2.425] | 5.68× |
| `gemm` | 12/16 | 1.366 [1.279, 1.461] | 1.205 [1.095, 1.282] | 1.15× |
| `gemm_cached` | 6/16 | 0.074 [0.066, 0.097] | 0.083 [0.073, 0.091] | 0.91× |
| `program` | 14/16 | 27.475 [25.889, 34.962] | 22.849 [20.369, 27.533] | 1.27× |
| `program_override` | 15/16 | 1.970 [1.830, 2.091] | 1.442 [1.339, 1.683] | 1.33× |
| `program_offload` | 16/16 | 2.653 [2.582, 2.858] | 2.116 [1.915, 2.332] | 1.20× |
| `bounds` | 5/16 | 9.345 [8.919, 10.178] | 9.689 [9.165, 10.209] | 0.96× |
| `prepare_sweep` | 10/16 | 0.952 [0.893, 1.088] | 0.881 [0.854, 0.948] | 1.03× |
| `sweep` | 10/16 | 0.502 [0.470, 0.543] | 0.479 [0.409, 0.516] | 1.11× |
| `discovery` | 16/16 | 15.105 [14.333, 16.445] | 3.137 [2.892, 3.441] | 4.94× |
| `attention` | 16/16 | 6.058 [5.884, 6.298] | 1.974 [1.845, 2.070] | 3.01× |
| `moe` | 16/16 | 127.773 [120.951, 138.286] | 4.352 [4.184, 4.837] | 28.83× |
| `replay` | 9/16 | 41.979 [39.709, 43.913] | 41.803 [38.687, 48.907] | 1.02× |
| `trace` | 9/16 | 41.170 [37.748, 42.259] | 36.981 [34.946, 40.891] | 1.11× |
| `fx` | 8/16 | 295.077 [286.824, 337.184] | 321.026 [294.142, 325.754] | 1.01× |
| `blueprint` | 11/16 | 187.835 [178.192, 191.003] | 181.439 [172.851, 185.401] | 1.04× |
| `optimize` | 10/16 | 446.218 [435.611, 465.026] | 445.284 [426.595, 460.185] | 1.02× |

- **Search.** Serving, quantization, cluster, discovery, attention and MoE
  were faster in all 16 pairs each. The MoE result includes [reuse of
  routing weights](../proofline/scheduling/expert_routing.py). Profiling
  identified repeated high-precision Zipf log/exp calls as the dominant
  cost. Token counts change each round, but expert count, skew and precision
  stay fixed. Changing these parameters incurs a fresh weight calculation.
- **Program solving.** The [evaluator](../cpp/src/performance/program.cpp)
  advances Cartesian coordinates like an odometer. If only the last axis
  changes, all preceding inputs stay in place. Each linked expression
  records the last input it can read across **all branches**. The solver
  reuses `let` results computed exclusively from that unchanged prefix.
  Definitions reading earlier definitions still run in order. A context
  change or a jump to a nonconsecutive winning row recomputes the frame.
  The benefit depends on shared work between points. The full split-K
  scan still found 32,608 feasible points and 18 tied winners. The two
  override cases also check the entire result, including diagnostic rows.
- **Startup.** Preset devices resolve before loading the bundled-file reader.
  The host imports logging for PyTorch capture and the routing adapter for
  expert-offload assessment only on those paths. Device lookup and the fit
  command benefited more than the root import and the LLM check.
- **Repeated queries.** Searching a new GEMM shape was faster in 12 pairs,
  but returning an independent report for a cached shape cost about 9 µs
  more at the median. Twenty-four separate bound queries took about 0.34 ms
  longer. Reusing the prepared graph reduced that workload to 0.48 ms
  on the refactored build. Both releases support this batching interface.
- **Full models.** FX still runs shape propagation and CPU parity across eight
  MLP blocks (40 operations, 24 emitted kernels). Each revision won eight
  pairs. Its 1.01× paired ratio and the differently ordered medians illustrate
  why pairing matters. Blueprint retained 33 forward and 65 backward groups;
  the optimizer retained three plans on the effort–latency frontier.
  Framework dispatch remains a substantial part of these workflows.
  Overlapping quartiles and near-unity ratios warrant care when drawing
  conclusions about small differences.

## First native engine vs. pre-native engine, 2026-12-22

Reference: [29fd769](https://github.com/kongtou20070406/proofline/commit/29fd769f252712fedc06b84fee35fc59b2bdc60d).
Candidate: the first native engine at `6b2409a`, with the Release extension beside the Python source.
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

## Domain workloads

The domain refactor compares **two native builds**. The original cases stay
the default for older baselines. To exercise the added workflows explicitly,
use identical release flags and one Python environment for both trees:

```bash
python benchmarks/compare.py .temp/reference .temp/candidate \
  --cases import target check_cli fit_cli quantization serving cluster gemm gemm_cached \
  program program_override program_offload bounds prepare_sweep sweep discovery \
  attention moe replay trace fx blueprint optimize \
  --cpu 14 --rounds 16 --target-ms 80 --output .temp/domains.json
```

Choose an available CPU on Linux or omit `--cpu`. For the new comparison, build
and unpack a wheel for **each** tree, including the reference at `6b2409a`.
The JSON records native module sizes and SHA-256 digests, useful when both
wheels have the same version. Cases use shared shapes and options; every
warm worker gets the same example definitions and each measured pair must
agree on the specified results.

| Additional case | Workload and witness |
|---|---|
| `target` | Fresh process resolving the bundled H100 FP16 rate. This includes loading the native extension, unlike the root `import` case. |
| `program_override` | Narrow only M and N tiles in the linked split-K program to 32, 64, 96, 128. Compare the full frontier report including all 16 ties over 2,048 candidates. |
| `program_offload` | Repeat the [offload study](../examples/offload.toml) with tokens 2¹…2¹², hidden sizes 512, 1,024 and 4,096, and residency 0…1 in sixteenths. Compare the full report including 24 winners across four device/precision contexts and three objectives. |
| `fx` | Trace eight residual MLP blocks on a CPU FP32 4 × 64 × 256 example, hidden 1,024; emit and parse fused Triton code for H100 and replay each group in FP32. Compare ordered FX membership, traffic, shapes and parity. Seed 7. |
| `blueprint` | Capture four H100 BF16 Transformer blocks (1 × 256 × 512) with backward planning and a 192-register budget. Compare both ordered partitions, tile choices, feasibility, saved activations and the full training-step summary. |
| `optimize` | Optimize the same stack for inference at warp depth, top three schedules and the same register budget. Compare whole-plan eligibility, unrounded latency and traffic, frontier, assignments and winning GEMM tiles. |
| `discovery` | Analyze five H100 e-graphs: MLA decode and output, LoRA, normalization followed by a linear layer, and a Kronecker layer. Compare original and selected expressions and costs; numerical replay is outside this search. |
| `attention` | Search H100 BF16 paged GQA decoding: batch 32, 64 query and 8 KV heads of width 128, page size 16; KV length starts at 8,192 in warm-up and grows by 31 per round. |
| `moe` | H100 BF16 grouped GEMM search across 256 experts, top 8, hidden 7,168, FFN 2,048, Zipf skew 1.5. Token count starts at 4,096 and grows by 37 per round. Both schedule cases compare the selected schedule and candidate counts; MoE also checks routing statistics. |
| `replay` | Read a synthetic Chrome JSON trace from disk: 32 step windows, 8,192 kernel events, 1,024 overlapping device copies on a second stream. Compare all attributed timings, busy/idle and top kernels. Fixture generation is untimed. |

An implementation detail matters for command startup: the extension registers
its submodules at import, then binds each type family on first use. The
[registry generator](../tools/native_registry.py) obtains the prerequisites
of each family from its type declarations during the Python build. For example,
asking for the H100 profile also activates hardware rate types. This keeps
unrelated compiler classes out of a simple device query. The [fresh-process
journey](../tests/journeys/test_binding_startup.py) checks imports, pickle
resolution, help and concurrent introspection.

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

The `program` row compares two linked interpreters in the domain run and uses
handwritten arithmetic for the pre-native reference. The fixture varies
both output tile dimensions, K tile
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
