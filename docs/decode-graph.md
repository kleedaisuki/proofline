# Which memory does a one-token graph actually need?

The [source compiler](source-decode.md) can retain a causal prefix while the
original model samples new tokens. It must distinguish logical visibility
from physical capacity. A CUDA graph needs stable tensor addresses and
shapes, but at decode step `i` only the first `prompt + i` entries of each
K/V slot are valid. Padding a sequence with zeros changes the softmax
denominator. Cropping a tensor to the current length would instead change
the recorded kernel arguments.

The [C++ emitter](../cpp/src/transformation/decode_graph.cpp) specializes a
standalone runtime for the chosen implementation. It leaves sampling and
RNG operations in the caller, outside capture. This follows the fixed-address
contract in [PyTorch's CUDA graph documentation](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs).
The distinction between CPU submission and GPU execution also motivates
[hybrid graph decoding](https://arxiv.org/abs/2604.23467). Compare the
[whole-request measurements](decode-benchmark.md) for user-visible timing.

## Lifetime and order

| Step | Host action | Device state |
|---|---|---|
| Prefill | The original forward consumes the complete prompt. | Save the rotated, unreplicated keys and the matching values for each layer slot. |
| First increment | Execute a real single-token step on the capture stream. | Warm the chosen kernels, write one K/V row, advance the position. |
| Second increment | Record the same work, then replay once. | The graph reads a new token from fixed storage and advances the same cursor. |
| Later increments | Copy a token, replay, return a fresh score. | No Python model traversal. All addresses remain fixed during replay. |
| First shifted window | Release the graph and cache. | Recompute with the author's positional coordinates in the new window. |

Each request owns its graph, input slot, additive mask or live lengths,
position, cache slots and score storage. The next request can use different
weights, shapes or prompts. A thread-local, per-device capture stream and
its allocator workspaces survive sequential requests. This also lets cuBLAS
reuse a stream's workspace. The capture stream waits for the caller's
token write and the caller waits for the resulting score. A copied
score remains valid across later replays.
A model hook requesting visibility of each invocation retains ordinary
module evaluation, and short requests can run directly through the eager
cache. [The integration tests](../tests/source/test_decode_graph.py) exercise
a non-default caller stream, a new weight revision, retention of old scores
and the context shift.

### One workspace lease for each overlapping request

The graph has a shorter lifetime than its allocator arena. Destroying
every graph right after use frees the tensors, but the caching allocator
can keep its reserved segments under a pool ID that a later request cannot
use. A fresh capture on every request can thus keep increasing reserved
bytes even if every post-request allocation count is identical. Relying
on the handle alone also fails: both the [CUDA allocator](https://github.com/pytorch/pytorch/blob/v2.11.0/c10/cuda/CUDACachingAllocator.cpp#L2590-L2611)
and [pinned-host allocator](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/core/CachingHostAllocator.h#L754-L777)
need a live reference. A CUDA `MemPool` object alone left the host-side
reference count at zero on PyTorch 2.11.

The emitted helper keeps a tiny graph whose only operation clears a private
scalar. It never replays that graph. Its public `pool()` token keeps both
allocator pools live, without retaining any model pointers. A weak lease
associates the workspace with one active request. An overlapping request
gets a separate workspace; after a request exits or discards its graph at
a window shift, its arena is available for recapture. Recording and
execution use the same stream. The returned score is copied out of graph
storage so that later captures can reuse addresses.

In a 100-request probe on 2026-12-23 (B1, T128, eight generated tokens, RTX 3070 Ti
Laptop, PyTorch 2.11.0+cu128), the previous implementation accumulated 100
inactive private pools and **200 MiB** of reserved storage. Python garbage
collection left this unchanged. Explicitly flushing the CUDA allocator
released those segments, demonstrating that this was reserved workspace
rather than a growing live K/V cache. With leases, the same sequence had
**one 2 MiB arena** throughout and zero active private bytes between calls.
The host can retain different arena sizes for different workloads. See
the [residency experiment](../benchmarks/community/decode.py) for the
allocator snapshots, separate from the per-request peak. The production
path performs no allocator flush between requests.

## Change the matrix, not the sequence

Let `H = G × R` be the query head count for `G` physical K/V groups and
`R` adjacent queries per group. The [source matcher](../cpp/src/transformation/decode.cpp)
recognizes the head replication order. At a single time step:

```text
Original:   Q[B,H,1,D]   × repeated K[B,H,T,D]   → scores[B,H,1,T]
Grouped:    Q[B,G,R,D]   × compact K[B,G,T,D]    → scores[B,G,R,T]
```

Query head `g·R + r` reads row `r` against matrix `K[g]`. The row-wise
softmax and multiplication by `V[g]` preserve that identity. These are
independent heads at **one position**, so there is no triangular mask
between rows. A single visibility boundary applies to every row.

Under numerical semantics, the FP32 CUDA path with TF32 disabled stores
slots physically as `[B,G,T,D]` so flattening the first two axes for
`baddbmm` and `bmm` is a view. An additive bias masks unused columns.
The explicit score and probability tensors each need `B × H × T` elements.
They trade some temporary storage for a small-row GEMM and avoid materializing
two tensors with expanded heads. A wide sequence of queries, in contrast,
would multiply this cost by query length. That is why this implementation
belongs to the one-token branch rather than to general prefill.

## Keep the original attention backend at low precision

An additive mask can change SDPA's backend and rounding. An FP16 or BF16
target also emits a variable-length FlashAttention implementation for
compatible grouped CUDA calls. Its physical K/V layout is `[B,T,G,D]`,
so flattened tokens remain contiguous across batch boundaries. The query
offsets are `[0,1,…,B]`, K/V offsets are `[0,T,…,B·T]`, and the separate
int32 `seqused_k[B]` tensor advances once per step. The three arrays need
`4 × (3B+2)` bytes. Actual K/V addresses stay fixed while the represented
prefix grows.

PyTorch's [variable-length branch](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/transformers/cuda/attention.cu#L1137-L1160)
passes `seqused_k` to [the kernel](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/transformers/cuda/flash_attn/flash_api.cpp#L624-L630).
The dense implementation uses a different length contract. The emitted
path uses the variable-length operator on CUDA SM80+ with FlashAttention
available and enabled, equal head widths divisible by eight and at most
256, unit innermost query stride and a compatible operator schema. The
portable implementation uses masked grouped SDPA. The tests fill invalid
slots with large sentinel values and check every prefix boundary.

## Interpreting a changed token

The [source compiler's numeric contract](source-deployment.md#pick-an-execution-contract)
allows implementation substitutions. One changed next-token decision
can send later steps along different histories, so the first task is to
compare logits at exactly the same prefixes. The benchmark calls the
unmodified upstream sampler to get those prefixes; on a second pass every
program consumes that history, whether it predicts the same token or not.
The benchmark uses the author's `topk(k=1)` operator rather than `argmax`:
for equal logits these can select different token IDs. It records both
the number of decision changes at common prefixes and the total number
of changed tokens under autonomous sampling.

The `compact_kv/graph_kv` comparison isolates the change to fixed-address
replay. The `original/prefix` comparison measures edits applied before
temporal reuse. A third comparison, `original/author_rms`, pins the
author's normalization expression while retaining the other optimizations:

```json
{"vendor": "nvidia", "choices": {"decode_cache": "graph_kv", "rms_norm": "original"}}
```

The measured comparison overlays these choices on the same laptop profile.
The `compact_kv/masked` row exercises the portable implementation of the
published low-precision runtime directly, holding the source, weights,
positions, cache capacity and prompts fixed.

## Observed trade-offs · 2026-12-23 UTC

The [Stories260K model](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/model.py)
ran on an RTX 3070 Ti Laptop (SM86, driver 572.61, WSL2), Python 3.13.15,
PyTorch 2.11.0+cu128 and native extension SHA-256 prefix `851be2039b02`.
Backend `auto`, TF32 off, eight 128-token prompts, 16 greedy decisions
each. Each table cell gives the maximum absolute logit difference and
the number of different decisions out of 128 at common histories.

| Comparison | FP32 | FP16 | BF16 |
|---|---:|---:|---:|
| Author → optimized full prefix | 2.098e-5 / 0 | 0.02832 / 1 | 0.1719 / 0 |
| Optimized prefix → compact K/V | 2.003e-5 / 0 | 0 / 0 | 0 / 0 |
| Compact K/V → replay | 1.335e-5 / 0 | 0 / 0 | 0 / 0 |
| Compact K/V → masked replay | — | 0.03125 / 0 | 0.3438 / 2 |
| Author → replay | 1.729e-5 / 0 | 0.02832 / 1 | 0.1719 / 0 |
| Author → replay with author's RMS | 1.645e-5 / 0 | 0.02344 / 0 | 0.1719 / 0 |

In FP16, prompt 6 at step 5 (zero-based) had top two logits of
`[15.0859375, 15.0859375]`. The optimized full prefix gave
`[15.0859375, 15.078125]`. Breaking this tie changed one decision
at common histories and **ten tokens** in free-running generation.
Preserving the author's RMS expression restored all 128 generated tokens
on this input, while some logit differences remained. The cache and
replay reproduced the optimized full-prefix FP16 and BF16 scores exactly
on this corpus. The separate masked experiment explains why the chosen
low-precision implementation uses the variable-length kernel.

For one FP32 attention call, 464 slots with 463 visible, random seed
1223, each cell below is median device time (µs) / peak temporary KiB.

| Batch | Replicate + SDPA (3 kernels) | Grouped SDPA (2) | Grouped batched products (4) |
|---:|---:|---:|---:|
| 1 | 81.90 / 232 | 81.56 / 0.5 | 12.09 / 29 |
| 8 | 132.20 / 1,856 | 82.69 / 2 | 17.74 / 232 |
| 32 | 390.47 / 8,448 | 197.93 / 8 | 41.87 / 928 |

The four-kernel implementation was fastest here. Replay amortizes host
submission, and the two-row products use each K/V group directly.
Grouped SDPA minimized temporary bytes. At batch 32 the batched products
spent an additional 920 KiB over grouped SDPA for a 4.7× reduction in
device time; their maximum absolute difference from replicated attention
was 5.96e-7. The request-wide memory decision also depends on prefill,
parameter snapshots and persistent K/V storage. The
[whole-program comparison](decode-benchmark.md) measures those together.

## Reproduce the comparison

Use the [community fixtures](../benchmarks/community/README.md) and an
installed native extension. The [precision driver](../benchmarks/community/decode_precision.py)
publishes the upstream model under three policies from C++: optimized
full prefix, eager compact cache and graph replay. Another graph export
pins `choices.rms_norm` to `original` to separate normalization changes from
changes in decoding. It checks every patch against the corresponding
project and compares both autonomous generation and decisions at
identical token histories.

```sh
export PYTHONPATH="$PWD/.temp/community-deps:$PWD"
.venv/bin/python -m benchmarks.community.decode_precision --attention
```

The report and Markdown summary live in `build/community/decode-precision/`.
The optional `--attention` probe requires CUDA bindings; it reuses the actual
emitted attention method on FP32 tensors with Stories260K's geometry, eight
query heads, four K/V groups and width eight. It compares head replication,
grouped SDPA and the emitted batched products at the same logical boundary.
The probe rotates all three variants through each position for 24 rounds;
each CUDA event pair times four graph replays of 12 calls each. Kernels
come from the graph inventory. The temporary peak is measured separately
above the live returned tensor. These single-cut timings complement the
complete sampling loop rather than predicting its latency.
