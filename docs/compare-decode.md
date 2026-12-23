# Does compiling a forward optimize a complete generation request?

The [request comparison](../benchmarks/community/compare_decode.py) uses the
same [Stories260K checkpoint](../benchmarks/community/assets.json), prompts,
lengths and upstream sampler as the [decode study](decode-benchmark.md).
This differs from timing a [single forward](compare-forward.md): generation
can reuse values across iterations, but also has to pay for initializing
and managing them.

## Which function is compiled?

The upstream [`generate`](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/model.py#L313-L342)
calls `self(idx_cond)` inside a Python loop. In PyTorch 2.11
[`OptimizedModule.__getattr__`](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/_dynamo/eval_frame.py#L551-L554)
forwards the attribute lookup to the author object. Calling
`torch.compile(model).generate(...)` can therefore run on the original
instance, bypassing the compiled wrapper. The forward baselines use
[`model.compile()`](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/nn/modules/module.py#L3045-L3054).
That applies `torch.compile` to the instance's call implementation. The
whole-request alternatives compile the bound `generate` method instead.

On CPython 3.13.15 and PyTorch 2.11.0 a separate CPU capture probe with
a counting backend confirmed the distinction. For B1 T448 plus two
tokens the wrapper's `generate` sent zero graphs to the backend; in-place
module compilation sent two, each with five attention calls. Compiling
`generate` sent one graph with ten attention calls and two top-k operations.
For 32 tokens, the latter captured 12,629 FX nodes including 160 attention
calls and 32 top-k operations. These are counts **before** Inductor
optimization. A separate GPU trace checks actual execution.

On this installation compiling the decorated method inside a second
`inference_mode` raised an AOTAutograd storage weak-reference error at
the first RoPE table slice. Both whole-request routes compile the
original body bound to the same instance with
`inspect.unwrap(model.generate).__get__(model, type(model))`, inside
the experiment's existing `torch.inference_mode()`. This retains the
author's arithmetic, Python loop and sampler. Each completed request
entered one compiled region; the reduced-overhead version launched
one CUDA graph for the complete request.

## Compared routes

- `eager`: run the pinned upstream code and weights.
- `proofline`: price native source alternatives for the prompt and requested
  generation length with the [independent host pilot](decode-benchmark.md#reproduce).
  Export an ordinary project and patch. The request creates its own cache
  and capture when that schedule wins.
- `compile` and `reduce`: compile the original model's call with Inductor,
  using the [default or reduce-overhead mode](https://docs.pytorch.org/docs/2.11/generated/torch.compile.html).
  Let PyTorch choose dynamic shapes, graph breaks and replay eligibility.
- `combined`: ask Proofline for its Inductor-targeted source and apply
  default in-place module compilation. This is a separate target: the
  chosen prefix, weight and activation edits are in its own plan.
- `generate` and `generate_reduce`: give Inductor the entire original
  greedy generation loop, including sampling, concatenation and prefix growth.
- `compact`, `graph` and `prefix` are mechanism controls. They request
  compact K/V on the Inductor target, compile the auto export's model
  calls, or retain full-prefix generation on the auto target, respectively.
- `previous` loads a previously measured compact project. The command
  matches the project and patch to their recorded digests, reapplies the
  patch to the upstream tree, and compiles that exact program afresh.

The same upstream program is the input to each compiler. An inference
engine that already implements a static cache answers a different question:
[PyTorch's GPT-fast implementation](https://pytorch.org/blog/accelerating-generative-ai-2/)
organizes prefill and one-token decode around such a cache before compiling.

## Reproduce

Use the [community environment](../benchmarks/community/README.md#reproduce-the-earlier-adapter-experiments)
and a single CUDA device. To calibrate the pilot afresh, omit `--profile`.

```sh
export PYTHONPATH="$PWD/.temp/community-deps:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TORCHINDUCTOR_COMPILE_THREADS=3
export TORCHINDUCTOR_CACHE_DIR="$PWD/.temp/compare-decode/shared"
export TRITON_CACHE_DIR="$PWD/.temp/compare-decode/triton"
pilot=build/community/decode/idle/pilot/profile.json
taskset -c 0,2,4,6 .venv/bin/python -m benchmarks.community.compare_decode \
    --profile "$pilot" --rounds 20 --workers 2
taskset -c 8-19 .venv/bin/python -m benchmarks.community.compare_decode_memory --workers 4
for route in proofline compile reduce; do
    .venv/bin/python -m benchmarks.community.compare_decode_memory \
        --timeline b32-t448-n32 "$route"
done
base=build/community/compare
taskset -c 0,2,4,6 .venv/bin/python -m benchmarks.community.compare_decode \
    --profile "$pilot" --output "$base/whole" --routes proofline generate generate_reduce \
    --cases 1x128x2 1x448x32 --rounds 21
taskset -c 1,3,5,7 .venv/bin/python -m benchmarks.community.compare_decode \
    --profile "$pilot" --output "$base/hybrid" --routes proofline graph compact \
    --cases 1x448x32 8x448x32 32x448x32 --rounds 21 --workers 2
```

The runner writes `build/community/compare/decode/{report.json,summary.md}`.
The `--resume` option continues a partially completed sweep. Each shape
contains separate source projects, patches, plans and raw samples.
The optimizer uses the rates in the pilot, while the timed prompts are
held out. Every patch is applied to a fresh copy and matched to its project.
Each implementation strictly loads the original state dictionary.
The optional `--timeline CASE ROUTE` replay consumes the original
publication in a new process. It checks the prompts, weights and generated
tokens, then collects a compressed Chrome trace of one warm call under
an exclusive GPU lease. Use `python -S -m benchmarks.community.compare_results`
after the three studies to render the timelines offline.

Setup is a cold compiler cache on a running interpreter with CUDA libraries
initialized. The first model call includes wrapping and any just-in-time
compilation. Static plan time excludes source publication and Git checks.
After warming, every rotation runs all routes in turn on the same resident
input and synchronizes after each complete request. A block rotates the
starting position across all routes. Speedups are medians of ratios of
corresponding observations; the 95% interval resamples 5,000 sets of
whole blocks. The clock includes sampling and capture whenever performed by
the actual program. Compiler counters cover preparation, prompt warm-up
and the measured window separately. Kernel and compiled-region counts
come from a separate trace after the clock.

In an isolated process, warm peak allocation above the loaded model
includes retained preparations and the output. The per-request increment
instead starts at each warm invocation. Reserved allocator segments and
CUDA library allocations have different lifetimes. Greedy generations
use both held-out prompt tensors.
For the in-place routes, an independent seeded top-k call also compares
tokens and GPU RNG state. Whole-loop greedy compilation specializes the
sampling branch, so the seeded branch is a different compilation workload.

## What changed on CUDA, 2026-12-23 UTC

RTX 3070 Ti Laptop, PyTorch 2.11.0+cu128, CPython 3.13.15, native
extension SHA-256 prefix `4029ea79d113`, source baseline `6dd62a9`.
All six input sets matched the held-out prompt hashes from the earlier
study. All six auto patches matched its cold auto choices byte for byte.
The host pilot priced one submission at 64.27 µs and capture at
2,052.04 µs. P = Proofline auto, C = default Inductor, R = Inductor's
`reduce-overhead` mode, P+C = the Inductor-targeted source export plus
default compilation. The optimizer selected full-prefix evaluation for
P+C on these shapes. P selected a request-owned graph on the five longer
requests and full-prefix evaluation on the two-token request.

| Batch | Prompt + new | Eager ms | P ms | C ms | R ms | P+C ms | P vs C | P vs R |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 + 2 | 14.119 | 10.560 | 4.850 | **1.259** | 5.077 | 0.420× | 0.127× |
| 1 | 32 + 32 | 159.134 | 24.400 | 59.411 | **15.684** | 50.182 | 2.526× | 0.635× |
| 1 | 128 + 32 | 224.625 | 27.545 | 82.504 | **21.896** | 69.686 | 2.836× | 0.749× |
| 1 | 448 + 32 | 176.154 | **21.122** | 70.034 | 23.978 | 55.470 | 3.129× | 1.128× |
| 8 | 448 + 32 | 204.584 | **26.820** | 98.000 | 90.940 | 83.289 | 3.662× | 3.402× |
| 32 | 448 + 32 | 449.854 | **33.515** | 350.054 | 347.928 | 291.700 | 10.400× | 10.400× |

For T448 +32, R replayed a captured forward **32 times** while the
visible prefix grew through lengths 448–479. P processed a full prompt
once, used a real one-token warm-up and issued 30 graph replays. R can
amortize captures across requests at already-recorded sizes; P performs
its own capture inside the request and carries much less tensor work
from step to step. The short case favors reuse of existing compiled
graphs; the long batched cases favor reuse of **computed keys and
values**. The transition depends on device, batch and sequence length.

Each route agreed with upstream on all 2,756 greedy tokens and all
2,756 seeded sampled tokens. All timed windows had zero new Dynamo
graphs. The three 448-token shapes ran before the switch to overlapping
preparation. The remaining shapes used two workers, each with two
compiler threads. Preparation can share the GPU with other jobs; paired
timing and trace collection use an exclusive [device lease](../benchmarks/community/compare_metrics.py).
Compare arms **within** a run; the starts and clocks of independent
runs can differ.

### What actually executed on the GPU?

The B32 T448 +32 timeline replays used the exact published projects,
checkpoint and first held-out prompt from the main comparison. Each
compressed Kineto trace includes the GPU name, stream, launch dimensions,
timestamps and durations. The following counts are CUDA **kernel** events
in those separate traces, excluding copies. The main table above measures
uninstrumented synchronized calls, including allocation, sampling and
waiting for completion. Kernel sums count overlapping work individually.

| Route | Kernel events | Sum of kernel durations | CUTLASS fMHA calls | fMHA sum | CUDA graph launches |
|---|---:|---:|---:|---:|---:|
| P | 3,525 | 23.14 ms | 5 | 5.08 ms | 30 |
| C | 2,240 | 321.47 ms | 160 | 247.33 ms | 0 |
| R | 2,272 | 322.53 ms | 160 | 249.19 ms | 32 |

The counts identify `fmha_cutlass*` by the actual kernel name. P uses
that operation for the five layers of prefill, then implements the 155
single-query attention calls with other operations. The two compiled
upstream routes process five full attention layers at each of 32 steps.
R bundles the launches but retains that work. This explains why P wins
the batched request even though it runs **more** kernels. The trace
directory is `build/community/compare/decode/b32-t448-n32/`.

### Can compiling the complete loop close the gap?

In a separate 21-round comparison at B1 T448 +32, whole-loop default
compilation took 65.988 ms. Whole-loop reduced overhead reached 23.619 ms
versus P's 23.675 ms: paired P speedup **1.009× [0.852, 1.042]**.
The same three first calls took 194.04 s, 292.72 s and 2.085 s respectively,
with an additional 22 ms of source planning for P. These setup observations
include concurrent compiler activity. The measurement distinguishes
amortizing a large unrolled graph from lowering the loop to a smaller
incremental program. The two-token case favored the compiled methods:
3.347 ms and 1.234 ms versus 7.877 ms for P.

### Which combination actually preserves K/V reuse?

The `graph` control compiles the model call **after** the ordinary auto
export. Capture and sampling remain in the outer method. The `compact`
control instead pins `decode_cache=compact_kv` on the Inductor target.
These are separate, paired measurements at T448 +32, with 21 rotations.

| Batch | P ms | P graph + C ms | Compact + C ms | Graph + C vs P [95%] |
|---:|---:|---:|---:|---:|
| 1 | 26.361 | 19.087 | 200.266 | 1.430× [1.389, 1.453] |
| 8 | 24.418 | 16.880 | 176.970 | 1.433× [1.326, 1.452] |
| 32 | 25.939 | 26.219 | 165.727 | 0.992× [0.989, 0.996] |

The graph control executed three compiled regions and 30 replays per
request. Compact compilation recorded six graph breaks and 25 setup
graphs per shape. Dynamo reported a symbolic boolean for SDPA's
`is_causal` argument and reached its specialization limit on layer slots
and row counts. The resulting 720–726 profiler regions per request explain
why zero *new* graphs inside a timing window alone says little about
dispatch cost. Every route still matched both banks of sampled tokens.

To compare a later compiler with the archived compact implementation,
keep the earlier `hybrid` directory and use a different output directory:

```sh
export TORCHINDUCTOR_COMPILE_THREADS=1
taskset -c 1,3,5,7 .venv/bin/python -m benchmarks.community.compare_decode \
    --profile "$pilot" --output "$base/compact-fix" --routes proofline previous compact \
    --baseline-compact "$base/hybrid" --cases 1x448x32 8x448x32 32x448x32 \
    --rounds 21 --workers 3
```

### Keeping the causal phase concrete

The earlier `compact` export from `6dd62a9` passed the result of
`position == 0` directly to SDPA. When the prefix length becomes symbolic,
PyTorch 2.11 can produce a `SymBool` where the operator expects `bool`.
The [source emitter](../cpp/src/transformation/decode_runtime.hpp) now
branches on the phase and passes a literal. The [full-graph regression](../tests/source/test_decode_generation.py)
reproduced the exact argument-type error with the old expression. On
CPU the recording backend went from 22 graphs to two; the following
measurements use CUDA Inductor, which has its own specialization behavior.

On 2026-12-23 UTC the old and new compact projects differed only in this
branch and its comment (model file digests `24269098eadb` and
`779c51f969a3`; updated extension `b0e35f808928`). We recompiled the
archived and new exports together with the preceding command, using
three preparation workers and 21 interleaved rounds per shape. Each
worker saw the same held-out prompts as the original sweep. These are
fresh measurements of **both** variants, separate from the table above.

| Batch | Old + C ms | New + C ms | New vs old [95%] | Regions per call | Auto ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 180.859 | 60.545 | 2.973× [2.873, 3.154] | 726 → 32 | 25.178 |
| 8 | 178.119 | 57.137 | 3.026× [2.989, 3.311] | 720 → 32 | 22.407 |
| 32 | 185.993 | 78.943 | 2.341× [2.283, 2.399] | 720 → 32 | 28.478 |

Setup fell from 25 graphs and six breaks per shape to three or four
graphs with zero breaks. Each warm request entered the compiled forward
once per sampled token. All 63 paired rounds favored the new compact
program. Each route matched the author's 2,624 greedy and 2,624 seeded
tokens, including RNG state. Two costs remain visible in this comparison:
the second call specialized for another 14.9–15.6 seconds during shared
setup, and the B32 warm allocation increment rose from 51,392 to 61,248
KiB. Auto retained its separate graph replay schedule and remained the
fastest of these three routes. See `build/community/compare/compact-fix/`.

### Why measure memory in a second process?

PyTorch's [CUDA graph trees clear cuBLAS workspaces](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/_inductor/cudagraph_trees.py#L156-L178)
during warm-up and capture. A process containing several arms can release
another arm's allocations. The [allocator replay](../benchmarks/community/compare_decode_memory.py)
therefore launches a fresh process for each of the 30 shape/route pairs,
reuses the published projects, and checks their output digests against
the timed requests. All three warm peak samples matched in every process.

For B1 T448 +32 the warm request increments were 1,530 KiB (P),
1,288.5 KiB (C) and 9 KiB (R). Total reserved allocations after the calls
were **48, 24 and 26 MiB** respectively, including 2, 0 and 22 MiB
of private graph segments. P retained extra cuBLAS workspace on its
capture stream. At B32, total reservations were **108, 62 and 86 MiB**.
Those are process allocator observations, distinct from both the
incremental request cost and logical K/V size. See
`build/community/compare/decode/allocator.md` for the whole matrix.
