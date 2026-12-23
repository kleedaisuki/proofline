# What does inference-specific reuse buy on Stories260K?

A next-token forward and a request for 32 new tokens are different workloads.
The [pinned Transformer](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/model.py)
runs the whole visible prefix at every iteration of `generate`. Doing less
work on a single forward helps, but only the generation loop knows that most
of the next input has already been processed. The [request benchmark](../benchmarks/community/decode.py)
compares both choices on the **author's actual API**, including token
sampling, input growth, cache setup, Python submission and CUDA completion.
The [source rule](source-decode.md) describes the admissible graph and how
the compiler turns that loop into a request-local deployment.

The [source compiler](source-deployment.md) sees the original files and the
prompt dimensions before any model import. Native optimization emits each
candidate as an independent project and Git patch. The benchmark applies
that patch to a fresh copy and compares every file against the direct export.
The exported models see the same 260,032-parameter checkpoint. No harness
rewrite of the model, manual cache, FX graph, staged token index or
`torch.compile` is part of the timed request.

## The choice can flip with prompt length

The private-pool build (`66e24420bb21`, 2026-12-23 UTC) ran on the same
RTX 3070 Ti Laptop as the initial study, with logical CPUs 0, 2, 4 and 6
assigned from startup. The independent pilot observed 64.27 µs per
modeled launch and 2,052.04 µs per capture. The fixed-affinity artifacts
are in `build/community/decode/idle/`; each reported latency below is
for one complete request on new prompts, including sampling and graph
setup. The first experiment measures **allocated** storage above the loaded
model. [Reserved graph storage](#across-requests-who-owns-the-allocator-pool)
answers a separate deployment question.

Consider a single prompt, always generating 32 tokens:

| Prompt | Program | Wall ms | Peak KiB | Speed vs upstream |
|---:|---|---:|---:|---:|
| 32 | Upstream | 234.45 | 178.5 | 1.000× |
| 32 | Matched prefix, same lean FFN as the graph | 179.95 | 152.0 | 1.316× |
| 32 | **Lean graph, smallest measured peak** | **41.19** | **139.0** | **5.797×** |
| 32 | Graph with prepared projections | 39.51 | 729.0 | 6.223× |
| 128 | Upstream | 199.40 | 445.0 | 1.000× |
| 128 | **Recompute prefix, smallest measured peak** | **148.93** | **378.0** | **1.371×** |
| 128 | Lean graph | 33.05 | 460.0 | 5.893× |
| 128 | Graph with prepared projections | 30.85 | 1,050.0 | 6.564× |

With 32 initial tokens the cache consumes 78.75 KiB, yet the lean graph
lowers the **total** peak by 39.5 KiB relative to upstream. Holding all
other source choices fixed isolates 13 KiB of that difference: the prefix
implementation has to process 63 rows at once near the end. At 128 initial
tokens, prefill is closer to the largest prefix. The lean graph then
spends 82 KiB more than recomputing the full prefix, still buying much
lower latency. At both lengths the automatic analytical memory choice
kept the prefix. [Whole-program observations](source-deployment.md#choose-using-a-whole-program-measurement)
changed that decision for the shorter prompt.

A separate start-of-sequence probe made the opposite extreme visible.
For one initial token and 128 generated tokens, upstream and the matched
lean full-prefix program peaked at 357.5 KiB. Lean compact K/V needed
230.0 KiB, and the lean graph needed **175.5 KiB** (50.9% below upstream).
The analytical memory choice and the choice reissued from observed peaks
both selected the lean graph. All seven programs agreed on all 128 greedy
tokens. This was an allocation-only probe (`from-bos/report.json`).

For just **two** generated tokens after a 128-token prompt the extra setup
bought little. Both analytical and measured latency policies retained full
prefixes: 13.89 ms versus 14.10 ms for compact K/V and 21.08 ms upstream.
The two optimized timings were close; compact K/V needed 1,022 KiB rather
than 897.5 KiB. The smallest program used 308 KiB and took 14.76 ms
(`short/report.json`).

## Less work on the device can still take longer

Here all prompts start at 448 tokens and grow by 32. Each speed ratio
is the median of paired within-round ratios. It can differ from a ratio
of the separate wall-time medians.

| Batch | Program | Wall ms | vs upstream | vs optimized prefix | Peak KiB |
|---:|---|---:|---:|---:|---:|
| 1 | Upstream | 187.59 | 1.000× | — | 1,332.5 |
| 1 | Optimized prefix | 131.50 | 1.422× | 1.000× | 1,720.5 |
| 1 | Compact K/V | 134.41 | 1.366× | 0.955× | 2,120.0 |
| 1 | **Graph K/V** | **25.82** | **7.014×** | **4.951×** | 2,120.0 |
| 1 | Minimum peak: recompute prefix | 137.97 | 1.359× | 0.952× | 1,130.5 |
| 8 | Upstream | 213.70 | 1.000× | — | 10,645.5 |
| 8 | Optimized prefix | 145.57 | 1.453× | 1.000× | 9,618.0 |
| 8 | Compact K/V | 158.02 | 1.367× | 0.924× | 12,822.0 |
| 8 | **Graph K/V** | **26.33** | **7.990×** | **5.630×** | 12,822.0 |
| 8 | Minimum peak: recompute prefix | 155.04 | 1.379× | 0.945× | 9,028.5 |
| 32 | Upstream | 479.19 | 1.000× | — | 43,240.0 |
| 32 | Optimized prefix | 321.71 | 1.485× | 1.000× | 37,363.5 |
| 32 | Compact K/V | 222.25 | 2.176× | 1.449× | 49,518.0 |
| 32 | **Graph K/V** | **38.02** | **12.728×** | **8.404×** | 49,518.0 |
| 32 | Minimum peak: recompute prefix | 343.60 | 1.399× | 0.937× | 36,773.5 |

At B8, a separate CUDA activity trace on the calibration prompts summed
78.88 ms for the optimized prefix, 27.58 ms for compact K/V and 11.53 ms
for graph K/V. Median host submission times were 129.62, 136.43 and
18.46 ms respectively. The three programs issued 2,869, 3,189 and
3,544 CUDA activities. Eager K/V cut summed device time by 65% but lost
on the complete request. The captured program ran **more** device operations
and exposed less host work. Its separate execution trace recorded one
prompt, two one-token Python forwards (warm-up and recording), then
30 graph replays. In contrast, the full-prefix version embedded widths
448 through 479. At B32 even eager caching paid off: summed device time
dropped from 289.98 ms to 72.89 ms, and then to 22.86 ms with graph K/V.
The compiler needs costs on both sides of the dispatch boundary, as in
[PyTorch's GPT-fast implementation](https://pytorch.org/blog/accelerating-generative-ai-2/).

The analytical deployment after the launch pilot and the measured latency
choice picked graph K/V at all three sizes. The lean graph released 590 KiB
of projection snapshots; at B8 it was slightly faster on held-out prompts
(26.10 ms) and at B32 slightly slower (39.37 ms). Under the upstream peak
cap the measured policy chose the optimized prefix at B8 and B32, and
the lean prefix at B1.

### Measurement identity

The 2026-12-23 UTC measurements used WSL2 Linux, CPython 3.13.15,
PyTorch 2.11.0+cu128, Triton 3.6.0 and driver 572.61. The initial six-shape
survey (`build/community/decode/report.json`, pre-pool-reuse extension
SHA-256 prefix `7979c34a01f1`) started during concurrent native builds.
CPU affinity changed at 16:24:44 UTC and compilation paused at 16:26:42 UTC.
The results above use the dedicated fixed-affinity rerun, not that survey.
Clock samples are in `build/community/decode/idle/power.csv`. The 32-token
run used two complete cyclic order blocks per prompt set; the bootstrap
intervals in the generated report describe local variation only.

Across the five 32-token workloads and the two-token case, 41 distinct
program/workload pairs ran on two prompt sets. Each repeated its peak on
three warmed calls and on the other set. Excluding the unchanged control,
the exports matched all 16,592 greedy tokens and all 16,592 seeded top-k
tokens; maximum absolute logit difference was 3.65e-5. The random states
agreed. All 18 selected programs were reissued by the native API and the
CLI, matching the measured file and patch bytes. A second CLI reissue
with extension `851be2039b02` reproduced the same 18 patches. The additional CPU
journey (B1 T32, B8 T128, B1 T448, 16 new tokens) also reproduced every
greedy and sampled sequence.

## Reproduce

From the repository root with the [community dependencies](../benchmarks/community/README.md#reproduce-the-earlier-adapter-experiments)
and a native extension built from this checkout:

```sh
export PYTHONPATH="$PWD/.temp/community-deps:$PWD"
py=.venv/bin/python
$py -m benchmarks.community.decode --cpu --backend torch --shapes 1x32 8x128 1x448 --steps 16
taskset -c 0,2,4,6 $py -m benchmarks.community.decode --calibrate-host --inventory --rounds 20 --steps 32
out=build/community/decode
taskset -c 0,2,4,6 $py -m benchmarks.community.decode --calibrate-host --inventory \
  --output "$out/idle" --steps 32 --rounds 14 --shapes 1x32 1x128 1x448 8x448 32x448
taskset -c 0,2,4,6 $py -m benchmarks.community.decode --profile "$out/idle/pilot/profile.json" \
  --inventory --output "$out/short" --steps 2 --rounds 20 --shapes 1x128
# Run the BOS allocation comparison as part of a complete timed request study.
taskset -c 0,2,4,6 $py -m benchmarks.community.decode --profile "$out/idle/pilot/profile.json" \
  --output "$out/bos-timed" --steps 128 --rounds 7 --shapes 1x1
```

The CPU command runs sequence, logit, random-state and publication checks.
The CUDA command records `build/community/decode/summary.md`, `report.json`,
a `pilot/` directory, and a directory for each batch, prompt length and
generation count. Each contains the original competition, every patch,
the calibrated `profile.json`, and the republished `latency`, `small` and
`same-peak` programs. A [source session](source-incremental.md) reuses the
same syntax, definitions and linked workload across the competing policies.
Each measured recipe records its specific site choices, including the
untouched sites, alongside the workload objective. The original source,
weights and tokenizer come from
the [pinned asset manifest](../benchmarks/community/assets.json). The
benchmark uses two CPU threads, eager FP32 with TF32 disabled, and
resident input tensors. CUDA experiments run one at a time.

For example, to publish the fastest measured request for one 448-token
prompt and 32 generated tokens, without running a PyTorch model:

```sh
base=build/community/decode/idle/b1-t448-n32
src=build/community/assets/nlp
.venv/bin/proofline source optimize "$src" --root "$src" \
  --entry Transformer --frozen --semantics numerical --backend auto \
  --decode-steps 32 --input tokens=1,448:int64 \
  --bind params.dim=64 --bind params.n_layers=5 --bind params.n_heads=8 \
  --bind params.n_kv_heads=4 --bind params.hidden_dim=172 \
  --bind params.vocab_size=512 --bind params.multiple_of=4 \
  --bind params.max_seq_len=512 --profile "$base/profile.json" \
  --emit-source "$base/cli/project" --emit-patch "$base/cli/model.patch" \
  -o "$base/cli/plan.json"
git apply --check --directory="$src" "$base/cli/model.patch"
```

Use the same profile with `--objective memory` to minimize measured extra
storage, or `--memory-budget` in bytes for the fastest fitting program.
Substitute `build/community/decode/idle/pilot/profile.json` to use only estimated
device and host costs. The prices and selected programs belong to the
specified machine, workload and backend.

## What changes between arms?

| Name | Operation retained across generation steps |
|---|---|
| `original` | Upstream full-prefix loop and unchanged forward. |
| `prefix` | Normal [inference transformations](row-demand.md), continuing to run a full-prefix forward each time. |
| `compact_kv` | Store the rotated keys and values before head expansion, then process one token at a time over the visible prefix. |
| `graph_kv` | Keep compact storage, issue deterministic one-token work through an in-request CUDA graph, and leave the author's sampling outside the graph. |
| `memory` / `*_lean` | Choose the remaining graph cuts with the memory objective. The cache and the prepared [projection weights](source-weights.md) have distinct lifetimes and compete for storage. |
| `matched_prefix` | If the cache also changes other lean choices, pin those choices and switch off only the cache. |

Identical patches occupy one timing slot. The report's `aliases` maps each
query, including `auto`, to the actual measured program. On CPU the graph
export executes the eager cache path. On GPU the initial prompt produces
the first sample, the first incremental pass warms the stream, and the next
step captures the graph and replays it. The graph, cache and cursor belong
to the request. Model weights and prepared projection snapshots can survive
several requests. A separate trace records Python embedding-call widths,
graph replay counts, the K/V tensor shapes and actual storage.

Stories260K has five layers, eight query heads, four K/V groups and width
eight per head. For a batch of `B` and visible capacity `C`, FP32 K/V
storage is `2 × 5 × B × C × 4 × 8 × 4` bytes. Here
`C = min(512, prompt + generated − 1)`: the last sampled token never
becomes a model input. This footprint is distinct from the whole-request
peak because the prefix implementation also materializes larger temporaries.
For grouped-query attention, the numerical graph implementation can use each
query head in a group as a matrix row against the same key and value
matrices. [Shazeer's analysis](https://arxiv.org/abs/1911.02150) explains
the bandwidth pressure of repeated key/value reads; [FlashDecoding++](https://arxiv.org/abs/2311.01282)
studies the different shape demands of incremental inference. Here the
model parameters and attention semantics stay the same.

## What the measurements mean

* **Host price.** An independent B1, 96-token, 16-generation pilot estimates
  CPU submission time per *modeled* decoder launch from 12 warmed optimized
  full-prefix requests. This is a workload-specific effective rate, including
  Python and sampling overhead, rather than a driver microbenchmark. The
  same pilot measures capture beginning through the return of
  `torch.cuda.CUDAGraph.capture_end` using CPython 3.12+ local monitoring
  events only on those two shim functions. These two medians enter the
  machine profile as `host_launch_us` and `graph_capture_us`. Whole-request
  calibration and replays run after removing the monitoring callbacks.
* **Time.** A synchronized, resident-input wall measurement covers one
  complete greedy request. Original versus export and prefix versus export
  use median within-round ratios. Every program runs in every position once
  per shuffled cyclic block; the requested rounds round up to full blocks.
  Intervals resample those blocks 5,000 times and describe within-run
  variation. The optional profiler captures device activity separately;
  its summed kernel and copy durations exclude idle gaps and can overlap.
* **Storage.** Warm each implementation before strictly reloading the same
  checkpoint. Record a preparation request separately. Peak is the maximum
  of three warmed PyTorch CUDA allocated peaks above the immediate
  post-reload baseline. That includes prepared weights, request-local K/V,
  graph allocations visible to the allocator and the returned token IDs.
  Original weights and input IDs are already resident. The report separates
  the persistent delta after release from the per-request increment.
  Reserved pools and non-PyTorch allocations have a different scope.
* **Reissue.** Actual timings and peaks are attached to a whole-program
  profile. The native compiler selects the fastest program, the smallest,
  and the fastest fitting the **original model's measured peak**. Each new
  export must match the measured patch and project byte-for-byte. Fresh
  imports then run against the odd-numbered stories instead of the even
  calibration prompts. B32 cycles an eight-story bank four times. This
  exercises the actual batch width, not 32 independent documents.
* **Numerics.** A separate greedy run captures step logits through the
  author's sampling frame, checks an uninstrumented repeat, and compares
  logits on identical histories. A second draw uses temperature 0.8, top-k
  32 and a common seed. Full-sequence identity, first differing position,
  and CPU/CUDA RNG agreement are in each arm. Additional requests include
  one generated token and eight draws starting at 508 tokens. Once the
  window shifts the author's model resets positions and recomputes the
  cropped history. The cache must respect the same boundary.

## Across requests: who owns the allocator pool?

The [CUDA caching allocator](https://docs.pytorch.org/docs/2.11/notes/cuda.html#graph-memory-management)
uses graph-private storage for capture. A graph going out of scope makes
its pool releasable. [Returning its idle segments](https://github.com/pytorch/pytorch/blob/v2.11.0/c10/cuda/CUDACachingAllocator.cpp#L3213-L3246)
to the CUDA driver is a separate event. Compare repeated requests in a fresh
process, independently from wall timing:

```sh
$py -m benchmarks.community.decode \
  --residency build/community/decode/idle/b1-t128-n32/graph_kv/project \
  --shapes 1x128 --steps 8 --requests 100 \
  --output build/community/decode/residency-after
```

The probe exercises the exported model with changing prompts, warms four
requests, runs garbage collection and flushes idle segments before the
baseline. It records both allocated and reserved bytes plus the private
pool count and size. After the last request the probe samples once after
garbage collection and once more after `empty_cache()`. All intermediate
requests run without an allocator flush.

After 100 serial requests the initial export held 100 private pools,
200 MiB reserved and zero live private allocations. Garbage collection
left the 200 MiB intact; an explicit flush took total reserved storage
from 246 MiB to 44 MiB. That reference uses the original exported project
from build `7979c34a01f1` (`residency-before/residency.json`).

The revised [graph runtime](decode-graph.md) leases a per-thread, per-device
arena to serial requests and keeps overlapping requests separate. A small
keeper graph retains the arena; each request still owns its K/V and cursor.
The new run held **one private pool, 2 MiB reserved, zero live private
allocations** after 100 requests. Total reserved storage stayed at 48 MiB
and device-wide used storage at 1,245,184,000 bytes across the sampled
boundaries. The idle allocated baseline rose by 1 KiB (19,782,656 to
19,783,680 bytes). Compare `residency-after/residency.json` with the
original run: this difference in reserved capacity is invisible in a
single-request allocated peak.
