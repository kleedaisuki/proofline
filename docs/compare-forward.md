# Which single-forward compiler route wins?

The [four-route runner](../benchmarks/community/compare_forward.py) compares
two compilers on the **same calls**. It uses the seven
[pinned community applications](../benchmarks/community/README.md), their
original checkpoints and all 13 shapes from the single-forward study.
A [complete autoregressive request](decode-benchmark.md) is a different
workload: it includes sampling and has a history that can be reused.

| Route | Before model import | At execution |
|---|---|---|
| Eager | Original project | Original model |
| P | `proofline source optimize --backend auto`, [local device rates](../benchmarks/community/rtx3070ti-laptop.json) | Exported PyTorch and selected GPU operators |
| C | Original project | `torch.compile(model, backend="inductor")` |
| P+C | `proofline source optimize --backend inductor` | `torch.compile(exported, backend="inductor")` |

Both Proofline routes use frozen inference, numerical semantics and default
latency selection. P+C intentionally offers ordinary tensor expressions
to the downstream compiler, rather than wrapping P's standalone GPU
operators in another compiler. In the first sweep both C routes use the
[PyTorch 2.11 defaults](https://docs.pytorch.org/docs/2.11/generated/torch.compile.html)
for mode, dynamic shapes, graph breaks and backend options. This differs
from the older [paired Inductor experiment](../benchmarks/community/measure.py),
which fixed the shape and required full-graph tracing.

For a caller choosing a compiler, compare the ordinary synchronized
calls below and the [CPU-matched reduced-overhead results](#primary-reduced-overhead-results-matched-cpu-affinity).
Across all 13 shapes P's paired speed relative to C was **1.177×** with
default Inductor and **0.762×** with internal graph replay. These are
two separate four-way comparisons, each using its own eager controls.

## Local results, 2026-12-23 UTC

The compiler was built from the tree at `6dd62a9`, native extension SHA-256
prefix `4029ea79d113`. WSL2 Linux, i9-12900H, RTX 3070 Ti Laptop 8 GB,
driver 572.61, PyTorch 2.11.0+cu128, Triton 3.6.0, CPython 3.13.15.
The same process used two PyTorch CPU threads, affinity 0,2,4,6, FP32
and TF32 disabled. Input and output stayed on the GPU.

**The deployment boundary changes the answer.** On the ten shapes
other than Cora and the unchanged ESPCN controls, the standalone source
route ran faster than C on device replay (1.222×), while C led on
synchronized wall time (P/C speed 0.926×). P+C improved both geometric
means. Cora has the largest effect on the all-shape average.

| Equal weight per shape, paired speed vs C | Wall P | Wall P+C | Replay P | Replay P+C |
|---|---:|---:|---:|---:|
| All 13 | 1.177× | 1.210× | 1.472× | 1.396× |
| Except Cora | 1.015× | 1.077× | 1.261× | 1.189× |
| Except Cora and two empty-patch controls | 0.926× | 1.091× | 1.222× | 1.231× |

Median µs per complete forward. Each cell lists **eager / P / C / P+C**.
The paired statistics above use the raw rounds, so their ratios can
differ from ratios of the separate medians below.

| Workload | Synchronized call | Common CUDA graph |
|---|---:|---:|
| Cora dense | 2,367 / 367 / 2,491 / 518 | 2,387 / 252 / 2,388 / 250 |
| MNIST LoRA B1 | 402 / 205 / 343 / 233 | 45.45 / 19.12 / 35.98 / 18.22 |
| MNIST LoRA B128 | 432 / 220 / 398 / 259 | 83.67 / 35.08 / 77.75 / 37.18 |
| Stories260K T128 | 4,691 / 3,424 / 1,631 / 1,593 | 519 / 316 / 306 / 239 |
| Stories260K T512 | 4,759 / 3,733 / 1,860 / 1,709 | 963 / 715 / 743 / 631 |
| ESPCN B1 | 381 / 453 / 809 / 793 | 254 / 254 / 437 / 437 |
| ESPCN B8 | 2,568 / 2,579 / 3,478 / 3,427 | 2,363 / 2,362 / 3,005 / 3,005 |
| ResNet20 B1 | 1,731 / 1,691 / 1,816 / 1,722 | 291 / 288 / 333 / 330 |
| ResNet20 B8 | 2,095 / 1,942 / 1,930 / 1,905 | 361 / 357 / 427 / 426 |
| MobileNetV3 B1 | 6,051 / 4,697 / 3,596 / 3,421 | 653 / 516 / 484 / 467 |
| MobileNetV3 B8 | 7,503 / 5,050 / 4,444 / 4,484 | 1,526 / 1,164 / 1,242 / 1,222 |
| MobileNetV2 B1 | 5,309 / 4,735 / 4,343 / 4,111 | 991 / 914 / 910 / 880 |
| MobileNetV2 B8 | 5,520 / 5,181 / 5,465 / 5,626 | 4,517 / 4,032 / 4,409 / 4,380 |

- **Cora** changes the dimensions of the expensive operation: both
  source exports project the features before aggregating neighbors.
  All four graphs contain eight kernel nodes. The measured allocation
  peak above the loaded model dropped from 15,402 KiB (C) to 339 KiB
  (P and P+C).
- **MNIST** merges frozen LoRA weights. At B128 the graph shrinks
  from C's 16 kernel nodes to six in P and seven in P+C. P pays for
  1,050 KiB of prepared weights, and the total observed peak rises
  from C's 1,040 to 1,434 KiB.
- **Stories** couples row demand and projection packing with the downstream
  compiler. At T512, C used 68 GPU kernels and P+C used 53. P+C's
  paired speed vs C was 1.176× [1.174, 1.177] on device and 1.142×
  [1.063, 1.248] on the host. P won by 1.038× on device, yet the host
  ratio was 0.517×. This is a single next-token forward rather than a
  timed generation loop.
- **ESPCN** kept the original code under both source policies. At B8,
  C used 21 GPU kernels vs 11 in the original. The two compiled device
  times were within 0.1% of each other. The gap between P and C here is
  a choice of runtime, rather than a source rewrite.
- **MobileNet** illustrates why a graph win alone is insufficient. V3 B8
  P won by 1.070× on replay but reached 0.889× on wall time. V2 B8 P+C
  reached 1.006× [1.004, 1.009] on replay and **0.978× [0.944, 0.997]**
  on wall time. Across all shapes, P+C's wall-time interval favored it
  on five, overlapped parity on seven and favored C on one.

On the ten workloads preparing derived weights, P+C compiled two Dynamo
graphs in the initial preparation phase. C compiled one. At T512 the
first two P+C calls took 5.59 and 4.43 seconds; C took 4.73 seconds and
2.77 milliseconds. After checkpoint reload, P+C compiled one additional
graph on each of those ten shapes. At T512 the next four calls peaked
at 5,758, 2,360, 2,006 and 2,006 KiB above the reload baseline. This
matters for services that replace weights frequently.

Every timed wall loop recorded zero new Dynamo graphs. Graph setup
recorded two additional graphs per shape across the two compiled routes.
The counters reported zero graph breaks. The largest absolute difference
from eager was 3.362 × 10⁻⁵. Across three alternative routes, two clocks
and every classification or next-token batch, all 77,778 top-1 comparisons
agreed, including repeated examples. ESPCN used pixel-wise comparison.

## Reproduce

From a checkout with the native extension installed and the
[community dependencies](../benchmarks/community/README.md#reproduce-the-earlier-adapter-experiments),
including `cuda-bindings` for kernel inventories:

```sh
export PYTHONPATH="$PWD/.temp/community-deps:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TORCHINDUCTOR_COMPILE_THREADS=3
export TORCHINDUCTOR_CACHE_DIR="$PWD/.temp/compare-forward/shared"
export TRITON_CACHE_DIR="$PWD/.temp/compare-forward/triton"
taskset -c 0,2,4,6 .venv/bin/python -m benchmarks.community.compare_forward \
    --models cora mnist stories espcn resnet v3 v2 --rounds 80 --seed 1223
```

The runner writes `build/community/compare/forward/{report.json,summary.md}`
after every shape. Use `--resume` with the same arguments to finish an
interrupted suite, or `--summary-only` to render saved observations.
Every case has `proofline/` and `combined/` subdirectories containing
`project/`, `plan.json` and `optimized.patch`. Git applies each patch to a
fresh copy; the runner compares every artifact against the exported tree.
Inputs and checkpoints carry SHA-256 identities.

## Read the clocks separately

1. **Setup.** Native plan time covers a fresh session's source query,
   excluding copying an application, writing reports and invoking Git.
   The same session then republishes the project and checks the decisions.
   A first model call includes wrapping for C and P+C, lazy code generation,
   any prepared weights and a CUDA synchronization. The second call is
   recorded separately: preparing a projection and using it can require
   different graphs. Per-shape Dynamo reset and [fresh cache scopes](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/_inductor/utils.py#L1351-L1406)
   isolate Inductor and Triton disk directories for the preparation of
   every route. The interpreter, CUDA libraries, driver and compiler
   workers are shared. Alternating the setup order by shape distributes
   process warm-up effects. Treat these as setup observations in a running
   process rather than fresh-process startup costs.
2. **Steady wall time.** Four separate modules strictly reload the same
   weights. All routes process the same resident input each round. A
   synchronized call includes the Python entry, dispatch and waiting for
   one result. Warm-up, output verification, allocator probes and graph
   capture are outside this clock.
3. **Common CUDA graph.** Each warmed implementation gets its own capture.
   The static input changes before each timed group of replays. CUDA
   events bracket a common repeat count chosen from the fastest pilot to
   reduce timestamp noise. For the eager Stories gather only, a constant
   index tensor is [staged on the GPU](../benchmarks/community/activation.py)
   before capture. All routes check the replayed outputs on every input
   against ordinary upstream eager evaluation. The graph count in the
   inventory is the number of GPU kernel nodes. Dynamo's *unique graphs*
   count instead refers to compiler events, including capture preparation.
4. **Allocation.** The baseline follows checkpoint reload, with the input
   and model already on device. The first call prepares any snapshots.
   The main peak counts the maximum of calls 2–4 above the same baseline,
   including the result, retained snapshots and temporary tensors. The
   P+C trace lists all four calls to expose transient compilation work.
   CUDA reservation, external allocations and later graph pools are
   outside this measure.

Both clocks use 80 synchronized rounds per shape. Each block shuffles four
routes and rotates the starting position so that each route occupies every
slot once. The estimator is the median of within-round ratios. Resampling
5,000 sets of whole four-round blocks gives 95% intervals for variation
in this run. Ratios above 1× favor the named alternative over C. These
intervals capture timing variation, not every possible source of bias:
the unmodified ESPCN control illustrates how two equal programs can have
different host observations.

This separation follows [PyTorch's end-to-end timing tutorial](https://docs.pytorch.org/tutorials/intermediate/torch_compile_full_example.html)
and the [PyTorch 2 compiler paper](https://pytorch.org/assets/pytorch2-2.pdf).
The experiment measures compiled calls and static device replays as
separate interfaces rather than asking one to stand in for the other.

## What if Inductor controls graph replay?

The `--mode reduce-overhead` comparison asks a different question from
external CUDA graph capture. C and P+C now both use
`torch.compile(model, backend="inductor", mode="reduce-overhead")`.
This [mode](https://docs.pytorch.org/docs/2.11/generated/torch.compile.html)
can replay CUDA graphs inside an ordinary Python call. Eligibility depends
on the compiled program, so the runner observes `cudaGraphLaunch` events
in a separate PyTorch profiler call for each arm. The wall clock still
covers one result, including dispatch and synchronization. This mode skips
the second, externally captured graph to avoid nested capture. Changed
inputs are checked with a clone of each returned result before it can
be overwritten by replay.

For P+C **only when the source plan identifies model-owned state**, the
runner calls the published eager model once after each checkpoint load.
This materializes frozen weights outside the graph tree and keeps the
author's checkpoint format. The process records this work as
`snapshot_setup` and `snapshot_reload`, separately from the compiled
call costs. C always compiles the original model directly. In an
application using such an export, keep access to the underlying model
for loading and preparation:

```python
published.eval()
with torch.inference_mode():
    published.load_state_dict(checkpoint, strict=True)
    published(example)  # Materialize model state outside the graph tree.
    compiled = torch.compile(published, backend="inductor", mode="reduce-overhead")
    result = compiled(example)
```

The distinction follows a concrete failure on the same host. When the
first compiled MNIST B1 forward created the merged LoRA weights, the
second call failed while accessing the prepared tensor. PyTorch reported
an overwritten CUDA graph output in `_proofline_weights_affine_1098_1117_build`.
The original traceback is in
`build/community/compare/forward-reduce/cold-snapshots-mnist-b1.log`.
To reproduce that failure independently use `--models mnist --workers 1`
and `--mode reduce-overhead --cold-snapshots --output .temp/forward-error`.
The eager priming call is part of the measured deployment recipe; it
requires no edit to the source export.

Run on the same fixtures. The primary reduced-overhead sweep matches
the default sweep's CPU affinity. The second command reproduces an
independent run on another CPU set:

```sh
export PYTHONPATH="$PWD/.temp/community-deps:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TORCHINDUCTOR_COMPILE_THREADS=1
export TORCHINDUCTOR_CACHE_DIR="$PWD/.temp/compare-forward/shared"
export TRITON_CACHE_DIR="$PWD/.temp/compare-forward/triton"
taskset -c 0,2,4,6 .venv/bin/python -m benchmarks.community.compare_forward \
    --mode reduce-overhead --workers 4 --models cora mnist stories espcn resnet v3 v2 \
    --rounds 80 --seed 1223 --output build/community/compare/forward-matched

taskset -c 8-17 .venv/bin/python -m benchmarks.community.compare_forward \
    --models cora mnist stories espcn resnet v3 v2 \
    --mode reduce-overhead --workers 2 --rounds 80 --seed 1223
```

The workers use spawned processes and independent compiler directories.
Each worker owns a complete comparison for a shape. The
[device scheduler](../benchmarks/community/compare_metrics.py) shares
preparation across jobs and reserves the GPU exclusively for each
80-round wall clock and the subsequent profiler calls. This allows CPU
compilation and setup to overlap, so the cold call observations include
contention. Compare the four alternatives **within** each sweep. The
replication varies worker count and CPU placement together, so variation
between the sweeps cannot be attributed to affinity alone.

Both `build/community/compare/forward-matched/report.json` and
`build/community/compare/forward-reduce/report.json` separate
the allocation delta of a fully warmed invocation from the graph
arena. The former counts the maximum of three calls, including the
result while it is live, above each call's resident baseline. The
latter is the private reservation observed across the whole four-arm
process before timing. A [shared tree manager](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/_inductor/cudagraph_trees.py#L306-L375)
can reuse one pool across separate compiled functions. Consequently,
adding the full reservation to each arm would double-count the same
memory. The raw report also retains the four samples after weight
reload and, when applicable, snapshot preparation, before the final
warm-up. Each route also records the first five synchronized calls.

### Primary reduced-overhead results: matched CPU affinity

On 2026-12-23 UTC four workers ran on CPUs 0,2,4,6, the same CPU set
as the default comparison. Each used one Inductor compilation thread.
The checkpoint and input digests agreed across both sweeps and the
same native compiler produced all 26 patches byte-for-byte. The
profiler observed one compiled region and **one CUDA graph launch**
in every C and P+C profile, and zero graph launches in P and eager.
Every compiled route produced one initial Dynamo graph. The reload
checks and timed loops recorded zero new graphs. There were zero graph
breaks. All 38,889 top-1 comparisons agreed; the maximum absolute error
across all outputs was 2.72 × 10⁻⁵.

| Equal weight per shape, paired speed vs C in reduced mode | P | P+C |
|---|---:|---:|
| All 13 | 0.762× | 1.075× |
| Except Cora | 0.644× | 0.966× |
| Except Cora and the ESPCN controls | 0.542× | 0.960× |

Median synchronized µs per complete forward. Preparation of model
snapshots is charged separately from the warm P+C call.

| Workload | Eager | P | C | P+C | P+C vs C, paired 95% interval |
|---|---:|---:|---:|---:|---:|
| Cora dense | 2,336 | 454 | 2,573 | 671 | 3.851× [3.608, 4.026] |
| MNIST LoRA B1 | 387 | 196 | 175 | 185 | 0.911× [0.858, 0.992] |
| MNIST LoRA B128 | 435 | 222 | 237 | 226 | 1.060× [1.033, 1.112] |
| Stories260K T128 | 5,470 | 4,005 | 1,502 | 1,363 | 1.082× [1.059, 1.156] |
| Stories260K T512 | 5,885 | 4,493 | 1,589 | 1,560 | 1.031× [0.991, 1.065] |
| ESPCN B1 | 668 | 664 | 1,202 | 1,197 | 0.981× [0.955, 1.020] |
| ESPCN B8 | 2,599 | 2,570 | 3,425 | 3,395 | 1.014× [0.993, 1.023] |
| ResNet20 B1 | 2,610 | 2,361 | 1,016 | 1,113 | 0.886× [0.849, 0.931] |
| ResNet20 B8 | 2,875 | 2,328 | 1,320 | 1,480 | 0.912× [0.876, 0.932] |
| MobileNetV3 B1 | 8,048 | 5,519 | 1,897 | 2,009 | 0.929× [0.896, 0.961] |
| MobileNetV3 B8 | 7,639 | 5,816 | 1,886 | 2,031 | 0.929× [0.892, 0.971] |
| MobileNetV2 B1 | 5,532 | 4,892 | 2,094 | 2,282 | 0.901× [0.887, 0.938] |
| MobileNetV2 B8 | 5,828 | 4,648 | 5,029 | 5,052 | 0.985× [0.974, 1.004] |

P+C's interval favored the combination on three shapes, overlapped parity
on four and favored C on six. The largest advantage came from Cora's
change in matrix order. Both compiled routes reused resident storage
with zero additional warm allocation; the whole-process graph pool
reserved 22–198 MiB. On Stories T512 the eager P+C preparation cost
18.07 ms initially and 7.30 ms on reload, retaining 590 KiB. The first
compiled P+C call took 11.79 s.

**Why the GPU and application clocks disagree.** These are real executions
on the RTX 3070 Ti Laptop. In the default sweep the harness captured
*all four* warmed forwards, including P, and timed repeated replays with
CUDA events. For Stories T512, P and C took 715 and 743 µs in that
experiment. An ordinary call traverses host code and waits for the
result. With internal graph replay, Inductor can submit its captured
work as one graph while P issues individual operations. In the matched
T512 run the profiler summed **1,094 µs across 85 CUDA activities for P**
and **1,087 µs across 66 for C**, yet the uninstrumented calls took
**4,493 and 1,589 µs**. Similar device work thus coexisted with very
different caller latency. The sums exclude idle gaps and may include
overlapping work; the profile is a separate invocation, so subtracting
those sums from median wall time would not isolate Python overhead.

### Replication: CPUs 8–17 and two workers

The same native binary and checkpoints ran on the same laptop with
affinity 8–17 and one Inductor compilation thread per worker. All 26
published patches and all input digests matched the default sweep.
The profiler observed **one graph launch per compiled call** in both
compiled routes on every shape, and zero in both ordinary routes.
The three alternatives agreed with the original on all 38,889 top-1
comparisons, with maximum absolute error 2.67 × 10⁻⁵ across all outputs.
Each compiled route recorded one initial Dynamo graph, zero additional
graphs in the reload checks and wall clock, and zero graph breaks.

| Equal weight per shape, paired speed vs C in reduced mode | P | P+C |
|---|---:|---:|
| All 13 | 0.698× | 1.100× |
| Except Cora | 0.579× | 0.982× |
| Except Cora and the ESPCN controls | 0.482× | 0.979× |

Median synchronized µs per complete forward. P+C includes the source
changes and compiles the already prepared model. Its eager preparation
time is a separate setup cost.

| Workload | Eager | P | C | P+C | P+C vs C, paired 95% interval |
|---|---:|---:|---:|---:|---:|
| Cora dense | 2,333 | 429 | 2,598 | 657 | 4.285× [3.930, 4.568] |
| MNIST LoRA B1 | 531 | 276 | 367 | 301 | 1.234× [1.153, 1.275] |
| MNIST LoRA B128 | 443 | 229 | 239 | 214 | 1.083× [1.067, 1.145] |
| Stories260K T128 | 6,403 | 4,673 | 721 | 740 | 0.965× [0.858, 1.030] |
| Stories260K T512 | 6,528 | 4,571 | 1,150 | 1,190 | 0.972× [0.927, 1.031] |
| ESPCN B1 | 371 | 382 | 617 | 619 | 1.002× [0.982, 1.024] |
| ESPCN B8 | 2,542 | 2,527 | 3,310 | 3,324 | 0.996× [0.976, 1.010] |
| ResNet20 B1 | 3,092 | 2,772 | 1,662 | 1,816 | 0.928× [0.906, 0.965] |
| ResNet20 B8 | 2,935 | 2,587 | 1,117 | 1,240 | 0.914× [0.880, 0.951] |
| MobileNetV3 B1 | 8,131 | 5,578 | 1,550 | 1,758 | 0.889× [0.860, 0.911] |
| MobileNetV3 B8 | 8,840 | 6,218 | 2,697 | 2,759 | 0.982× [0.961, 1.001] |
| MobileNetV2 B1 | 5,483 | 5,234 | 1,633 | 1,852 | 0.904× [0.883, 0.931] |
| MobileNetV2 B8 | 6,744 | 5,275 | 5,058 | 5,250 | 0.959× [0.948, 0.969] |

The strongest source optimizations here are the graph multiplication
order and frozen LoRA merge: both change the mathematics that runs on
each input. Both Stories shapes favor C over P for standalone wall
time, and their P+C intervals overlap parity with C. The ResNet and
MobileNet source rewrites provide little benefit over a single graph
submission. P+C's paired interval favored it on three shapes, overlapped
parity on five, and favored C on five.

The two compiled routes showed **zero additional allocated bytes** in
the warm probes, using storage already reserved for replay. The observed
process-wide private pool ranged from 22 to 198 MiB, depending on shape.
These are different measures. For the T512 P+C export, the additional
eager call to prepare 590 KiB of retained weights took 16.65 ms before
compilation and 8.27 ms after reload. The first compiled call took
12.17 s. Consult the per-arm `warmup_ms` and allocation samples when
assessing a short-lived deployment.
