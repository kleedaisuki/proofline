# Which exported calls should replay?

2026-12-24 UTC, dispatch and replay working tree based on `feecac77`.
Measurements: RTX 3070 Ti Laptop GPU (SM 8.6, 8 GiB, driver 572.61),
i9-12900H, WSL2 Linux, CPython 3.13.15, PyTorch 2.11.0+cu128,
Triton 3.6.0, FP32 with TF32 disabled.
The [deployment contract](source-deployment.md#ordinary-requests-and-cuda-graphs)
and [request contract](source-decode.md) describe what callers receive.

## Current compiler on pinned upstream projects

The [fresh-checkout run](#run-on-a-fresh-checkout) uses only current
exports and upstream PyTorch. The clean build and incremental build
produced the same native extension (SHA-256
`dadfcdcb71b7367200f712778aeb387141c54461ecb51a5e2de9ad7a0e322c46`).
All 39 forward projects matched a second publication from the frozen
workload descriptions. Each shape ran six routes for 168 paired rounds.
Timings include input staging, output ownership and synchronization.
Each speed ratio is the median of baseline time divided by default time
within a round. A ratio above one favors the default.

| Shape | Default ms | vs eager | vs graphs off | vs compile | vs reduce-overhead | Graph launches |
|---|---:|---:|---:|---:|---:|---:|
| Cora dense | 0.356 | 6.458 | 0.939 | 7.052 | 7.286 | 0 |
| MNIST LoRA B1 | 0.124 | 3.372 | 1.555 | 2.885 | 1.483 | 1 |
| MNIST LoRA B128 | 0.151 | 3.041 | 1.471 | 2.634 | 1.661 | 1 |
| MobileNetV2 B1 | 1.251 | 2.778 | 2.219 | 2.194 | 1.054 | 1 |
| MobileNetV2 B8 | 4.529 | 1.182 | 0.983 | 1.148 | 1.072 | 1 |
| MobileNetV3 small B1 | 1.304 | 5.233 | 3.555 | 2.939 | 0.984 | 1 |
| MobileNetV3 small B8 | 1.644 | 4.261 | 2.809 | 2.271 | 1.090 | 1 |
| ResNet20 B1 | 0.532 | 3.546 | 2.812 | 3.287 | 1.134 | 1 |
| ResNet20 B8 | 0.693 | 3.088 | 2.606 | 2.730 | 1.235 | 1 |
| ESPCN B1 | 0.314 | 0.994 | 1.001 | 1.998 | 1.833 | 0 |
| ESPCN B8 | 2.530 | 0.998 | 0.995 | 1.321 | 1.333 | 0 |
| Stories260K B1 T128 | 0.533 | 7.167 | 5.128 | 2.677 | 1.211 | 1 |
| Stories260K B1 T512 | 0.986 | 5.253 | 3.630 | 1.867 | 1.110 | 1 |
| Equal-weight geometric mean | | **3.051** | **1.961** | **2.437** | **1.425** | |

With Cora excluded the geometric mean against reduced overhead is 1.244×.
The reduced-overhead compiler led on MobileNetV3 B1 (0.984×, paired 95%
interval [0.974, 0.994]); disabling replay led on MobileNetV2 B8 (0.983×,
[0.978, 0.991]). The three direct entries were identical to their graphs-off
exports, and each interval included one. All 12,963 predictions matched
eager. The largest absolute deviation, including image reconstruction, was
2.67e-5. Dynamo recorded zero compilations in the paired forward clocks.

On Stories260K, the fresh run also timed the upstream `generate` on batches
of eight 448-token prompts. Each of 72 rounds included six routes and three
request lengths (1, 16, 32). The default export used numerical semantics
and frozen weights, with the backend, graph policy, profile and token-count
hint omitted. Median latencies for 32 new tokens per prompt:

| Upstream eager | Upstream compile | Upstream reduced overhead | Graphs off | Default | Default + compile |
|---:|---:|---:|---:|---:|---:|
| 154.941 ms | 96.293 ms | 89.811 ms | 121.422 ms | **24.060 ms** | 14.165 ms |

Paired default speedups were 5.074× [4.901, 5.379] over turning off
native graphs and 3.724× [3.658, 3.806] over reduced overhead. The
last column adds an explicit `model.compile()` on the exported instance.
Its compiler setup is separate from the warm measurement. On two held-out
batches, each route matched 512/512 greedy tokens and 512/512 seeded
samples. Profiling the default separately showed one graph launch for
the one-token request and 30 launches for the 32-token request.

## What changes a decision?

The old default was already good at device work: on 13 community shapes,
an independently recorded CUDA graph of that program ran 1.463× as fast
as the same experiment on Inductor. But ordinary Python forwards achieved
0.773× relative to upstream `reduce-overhead`. The latter performs its own
capture. Recording the old export externally, **including** copies into
static inputs, owning the output and synchronizing, gave 2.677× over
its ordinary calls in a separate window. This motivated moving recording
to the generated model boundary. The decision is independent of which
kernels the [region dispatcher](graph-fusion.md) selected.

An initial automatic implementation recorded all 13 shapes. In this
version MobileNetV3 B1 gained 3.49× over disabling graphs, but ESPCN B1/B8
measured 0.930× / 0.980×. A second 280-round window measured 0.996×
[0.970, 1.027] and 0.988× [0.979, 0.993], with Cora at 0.944×
[0.922, 0.967]. These are short graphs with a large tensor crossing the
boundary. Keeping caller-owned outputs is part of the workload. PyTorch
also discusses [retaining CUDA graph results](https://docs.pytorch.org/docs/2.11/user_guide/torch_compiler/torch.compiler_cudagraph_trees.html#limitations);
[PyGraph](https://arxiv.org/abs/2503.19779) explores the benefit of selective
deployment and reducing parameter-copy overheads.

The [C++ comparison](../cpp/src/transformation/replay_candidates.cpp)
now quotes the incremental boundary rather than a second copy of model
FLOPs. Let N be the estimated number of tensor operations left in a known
entry, L the larger of the supplied launch and host issue prices, V the
combined logical bytes of inputs and outputs, B the transfer bandwidth,
and C the number of boundary copies. One graph submission can save
(N − 1)L. Charge CL + 2V/B + capture time / estimated reuse, converting
rates to the same units. This is a scheduling heuristic, not a count of
actual CUDA kernel launches. It assumes ordinary changing batches. When
addresses stay fixed the runtime can also eliminate input staging. When
rates, extents or the amount of work are symbolic the compiler retains
its structural rule. A measured host issue price can reverse the result.

For ESPCN the [shuffle transfer](../cpp/src/semantics/tensor_facts.cpp)
carries the final `[B,9,160,160] → [B,1,480,480]` permutation through
Sequential. B1's 921,600-byte output and 102,400-byte input cost 6.57 µs
including submissions versus a 5 µs issue budget; B8 costs 38.57 µs.
Cora's feature matrix alone is 15,522,256 bytes. All three choose direct
calls for this profile. Cora still benefits from product reassociation.
MNIST B128's 3.81 µs boundary fits its 18 µs budget.

## Historical seven-way comparison

This earlier comparison includes the preceding multiversion exports.
Its native extension (SHA-256
`38391b83c953a88f8e5a2c615cb64f0b7727e8cc04f18eda31ef86a270ba28a1`)
predates input-alias tracking through pass-through modules and graph-owned
autocast conversions. The following forward and generation tables describe
that experiment; compare arms within a table.

[Runner](../benchmarks/community/dispatch_forward.py) and
[catalog builder](../benchmarks/community/dispatch_suite.py).
Warm synchronized median milliseconds; each row uses seven arms, 168
paired rounds, 24 complete rotations. The table shows six arms. The
seventh is the same new compiler with `cuda_graphs=False`. One ordinary
CUDA launch trace per arm, outside the clock, confirmed exactly one graph
launch for every replay entry, zero on direct entries and one for the
upstream reduced-overhead compiler. All 12,963 classification and
next-token predictions agreed. The maximum absolute difference over
all default outputs, including super-resolution, was 2.67e-5.

| Model | Eager | Prior multi | Default | Static | compile | reduce | Default / prior speed | Replay |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| Cora dense | 2.282 | 0.324 | 0.318 | 0.350 | 2.530 | 2.623 | 0.998× | direct |
| MNIST LoRA B1 | 0.447 | 0.202 | 0.145 | 0.147 | 0.402 | 0.259 | 1.410× | yes |
| MNIST LoRA B128 | 0.493 | 0.247 | 0.209 | 0.203 | 0.449 | 0.360 | 1.186× | yes |
| MobileNetV2 B1 | 4.511 | 3.522 | 1.387 | 1.370 | 3.275 | 1.453 | 2.466× | yes |
| MobileNetV2 B8 | 6.127 | 4.624 | 4.544 | 4.582 | 5.354 | 4.931 | 1.017× | yes |
| MobileNetV3 small B1 | 7.950 | 5.100 | 1.534 | 1.522 | 4.504 | 1.536 | 3.360× | yes |
| MobileNetV3 small B8 | 8.270 | 5.064 | 1.886 | 1.875 | 4.385 | 2.111 | 2.582× | yes |
| ResNet20 B1 | 2.178 | 1.840 | 0.794 | 0.788 | 2.056 | 0.950 | 2.296× | yes |
| ResNet20 B8 | 3.678 | 3.462 | 0.917 | 0.903 | 3.578 | 1.083 | 3.566× | yes |
| ESPCN B1 | 0.484 | 0.499 | 0.494 | 0.514 | 1.174 | 0.901 | 0.972× | direct |
| ESPCN B8 | 2.694 | 2.708 | 2.709 | 2.665 | 3.637 | 3.589 | 1.001× | direct |
| Stories260K B1 T128 | 5.538 | 3.881 | 0.718 | 0.698 | 1.847 | 0.787 | 5.625× | yes |
| Stories260K B1 T512 | 6.202 | 4.305 | 1.217 | 1.210 | 2.224 | 1.338 | 3.496× | yes |

Geometric means across all 13 shapes, each weighted equally: **3.112×**
over eager, **1.945×** over the previous multiversion exports, **1.943×**
over explicitly disabling native graphs, **2.479×** over default Inductor
and **1.466×** over `reduce-overhead`. The latter becomes 1.270× excluding
Cora. In 12 of 13 rows the paired interval against reduced overhead lies
above one; MobileNetV3 B1 measured 1.004× [0.990, 1.023]. Versus the
previous export, nine intervals favor the new default, four include one.
Static versus default measured 0.998× overall. A/A controls include the
unchanged ESPCN Python and the identical optimized Cora variants.

The separate demo rows, excluded from all these means, are Projection
(memory-first, identical optimized Python, 0.074 ms) and Stories260K
B8 T448 (2.351 ms versus 3.511 ms prior, 2.982 ms compiled, 2.766 ms
reduced overhead). The demo's single forward and full generation have
different temporal boundaries.

## What survives a generation request?

The [generation runner](../benchmarks/community/dispatch_decode.py) uses the
upstream `generate` and two held-out prompt tensors. Each sample starts
from eight sequences of 448 input tokens. Seven randomized rotations
of ten implementations give 70 rounds. Each round measures 1, 16 and
32 new tokens in a balanced order (2,100 requests). First warm-ups,
segmented profiler calls and allocator observations are separate. The
32-token clock includes prefill, a real one-token warm-up, capture,
30 graph replays when selected, the author's greedy sampler and final
synchronization. Each arm matched all 512 held-out generated IDs both
greedily and under seeded sampling, including the final RNG state.

| Published path | +1 ms | +32 ms | Output tokens/s (+32) | Graph launches (+1 / +32) |
|---|---:|---:|---:|---:|
| Upstream eager | 6.306 | 187.817 | 1,363 | 0 / 0 |
| Upstream `model.compile()` | 3.534 | 96.295 | 2,659 | 0 / 0 |
| Upstream reduced overhead | 3.106 | 92.829 | 2,758 | 1 / 32 |
| Previous multiversion, calibrated | 4.445 | 25.363 | 10,093 | 0 / 30 |
| Current defaults | 2.772 | 27.067 | 9,458 | 1 / 30 |
| Current with hardware profile | 2.615 | 23.177 | 11,046 | 1 / 30 |
| Current with prior calibration | 2.597 | 23.463 | 10,911 | 1 / 30 |
| Current, native graphs off | 5.160 | 156.482 | 1,636 | 0 / 0 |
| Adaptive, no profile | 2.747 | 27.108 | 9,444 | 1 / 30 |
| Current defaults + `model.compile()` | 3.006 | 16.095 | 15,906 | 0 / 30 |

The model declaration, input/binding facts, frozen weights and numerical
semantics are common. The default omits backend, dispatch, CUDA graph
flags, profile and requested token count. Its GPU work uses ordinary
PyTorch calls. The hardware profile selects three generated regions.
The hardware and calibrated exports were byte-identical; their small
timing gap is an A/A control. With matching calibration the new program
gained 1.085× [1.055, 1.108] over the previous export. The earlier product's
directly runnable historical fallback and its one-stage control are
separate in the [ablation](dispatch-ablation.md).

On the identical unprofiled source workload, enabling native replay gained
5.758× [5.618, 6.162] over the compact KV route. The default measured
3.418× [3.086, 3.691] over reduced overhead. Compiling the exported
instance additionally achieved 6.010× [5.484, 6.320] over compiling the
original instance. It paid 4.85 s and 2.14 s for the first two requests
on this partially warm compiler cache. This is a separate deployment,
not part of native replay. See [why the compiled instance matters](compare-decode.md).
In a separate 56-round comparison, compiling the author's entire bound
`generate` produced one compiled region; default/reduced-overhead took
95.087/90.410 ms versus 24.303 ms for the preceding multiversion export.

Actual recorded graphs, 72 paired rounds of 30 increments, had 107 kernels
in both calibrated generations. The median GPU step changed from
386.25 to 322.36 µs (1.198× [1.197, 1.201]). Five FFN launches change from
one 128-thread block with 32 KiB of shared memory to four 64-thread
blocks with 2 KiB each. Unprofiled native/compiled exports took
372.38/225.19 µs with 167/84 kernels. The graph-only clock excludes
sampling, copying the caller's result and all prefix work.

After isolated warm-up, peak allocation above the loaded model was
25.19 MiB on the default route, 21.79 MiB with the hardware profile and
23.80 MiB on the compiled default. In the 100-request default run,
live allocations returned to 2.76 MiB, one graph pool retained 22 MiB
and total reserved storage stayed at 80 MiB from request 1 through 100.
The final idle-cache flush reduced total reservations to 34 MiB. No
request's attention history was shared with the next prompt.

## What the clocks include

All arms use strict checkpoint loads, the same resident inputs in a
round, and the same inference context. The source runs in its own Python
package, not through an FX adapter. First invocation and second invocation
are recorded separately. CUDA synchronization ends each timed call; output
copies performed by the deployment count. Data loading, the transfer to
CUDA, profiling, Python import and compilation are outside the hot clock.
Inputs are hashed before timing. Timed Dynamo counter deltas were empty.
The clock rotates a shuffled order through all positions in a block.
Speedup is the median of within-round reference/candidate ratios, not the
ratio of the two displayed medians. Intervals use 5,000 resamples of
complete rotations. See [paired metrics](../benchmarks/community/compare_metrics.py)
and [PyTorch's benchmarking guidance](https://docs.pytorch.org/docs/2.11/benchmark_utils.html).
Treat differences between separate windows as machine variation; use
the same window for ratios.

For storage, a signed process-wide allocation change after enabling
another compiler is **not** a model footprint. The generation study also
runs each arm in a fresh process. Peak active allocations, retained state
and reserved pool segments have different lifetimes; their sizes can
overlap. The forward boundary charges a new result rather than returning
a view into a slot a future invocation can overwrite.

## Run on a fresh checkout

Use the [CUDA environment and benchmark dependencies](../benchmarks/community/README.md#reproduce-the-earlier-adapter-experiments)
with this checkout's native extension. Run from the repository root.
The first command below the environment setup fetches pinned upstream
sources and publishes three projects per shape: default, graphs off and
static dispatch. Each patch is applied to a separate copy of the input
and compared to the project. Start with two models:

```sh
export PYTHONPATH="$PWD/.temp/community-deps:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TORCHINDUCTOR_COMPILE_THREADS=2
py=.venv/bin/python
base=build/dispatch-bench/current
"$py" -m benchmarks.community.dispatch_suite --current --models v3 stories
"$py" -m benchmarks.community.dispatch_forward --catalog "$base/catalog.json" \
    --wall-only --order-seed 6511 --out "$base/forward" --rounds 168
"$py" -m benchmarks.community.dispatch_decode --current --rounds 72 --seed 1224
```

Omit `--models v3 stories` for all 13 shapes. The forward run uses the
[laptop profile](../benchmarks/community/rtx3070ti-laptop.json) and adds
upstream eager and both Inductor modes to the three source exports.
Inspect `catalog.json` for entry selection and `forward/*.json` for
paired samples, graph launches and output agreement. Compare `default`
against `graphs_off` to isolate the effect of this compiler's graph policy.
The separate generation run omits the profile and token-count hint,
and includes the exported model with `model.compile()` as a sixth route.
It writes `decode/report.json`. To inspect allocation or the recorded
increments, repeat the last command with `--allocators` or `--replays`.

## Repeat the historical comparison with archived exports

Use the [community environment and pinned assets](../benchmarks/community/README.md)
and the experiment's separately archived source inputs. The prior arm
is the exact multiversion Python from the preceding demo and community
sweep, distinct from upstream `main` and from `graphs_off`. It requires
the original exports, calibration and checkpoint identities. The archive's
`inputs/README.md` lists the external checkpoints and dataset hashes.
Restore `inputs/inputs.zip` at the repository root before running:

```sh
export PYTHONPATH="$PWD/.temp/community-deps:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TORCHINDUCTOR_COMPILE_THREADS=2
export TRITON_CACHE_DIR="$PWD/.temp/dispatch-timing/triton"
export TORCHINDUCTOR_CACHE_DIR="$PWD/.temp/dispatch-timing/inductor"
py=.venv/bin/python
base=build/dispatch-bench/default
"$py" -m benchmarks.community.dispatch_suite --default
taskset -c 0,2,4,6 "$py" -m benchmarks.community.dispatch_forward \
    --catalog "$base/catalog.json" --wall-only --order-seed 6511 \
    --out "$base/forward" --rounds 168
taskset -c 0,2,4,6 "$py" -m benchmarks.community.dispatch_decode --defaults --rounds 70 --seed 1224
taskset -c 0,2,4,6 "$py" -m benchmarks.community.dispatch_decode --defaults --allocators --workers 2
taskset -c 0,2,4,6 "$py" -m benchmarks.community.dispatch_decode --defaults --replays --rounds 72
"$py" -m benchmarks.community.decode --residency "$base/decode/exports/default/project" \
    --shapes 8x448 --steps 32 --requests 100 --output "$base/residency"
```

The measured forward preparation ran in two processes with disjoint
`--models` lists. The file lease serializes paired clocks on one device.
The [tile and launcher study](dispatch-ablation.md) isolates the FFN
geometry change and the static Triton binding from the complete product.
