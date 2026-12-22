# Fusion planning — policies and native contracts

The Python entry point `proofline.plan_fusion_blueprint` turns a successful PyTorch trace into
kernel contracts. The graph and search kernels in [fusion.hpp](../cpp/include/proofline/fusion.hpp)
accept IDs and resource constraints rather than operation strings, model identifiers or GPU names.
Adjust the [catalog](../proofline/config/data/fusion.json) in an overlay, e.g. `proofline.toml`:

```toml
[catalogs.fusion.attention]
rows = [64, 32, 16]
columns = [64, 32]
threads = [128, 256]
preferred_smem_fraction = 0.8
decode_max_splits = 16

[catalogs.fusion.spatial]
tiles = [[32, 16], [16, 16], [8, 8]]
channels = [32, 16, 8]
threads_per_cta = 128
gradient_tile_side = 16
gradient_reduction_elements = 512

[catalogs.fusion.partition]
small_tensor_min_bytes = 2000000
small_tensor_l2_fraction = 0.125
l2_residency_fraction = 0.4
split_smem_fraction = 0.9
```

```bash
proofline blueprint examples/quickstart_models.py:transformer_block --input 1,256,512 --gpu h100 --train --backward --json
```

For scoped experiments use `with proofline.use_config({"catalogs": {"fusion": {"attention": {"rows": [16]}}}}): ...`.
The [decoder](../proofline/compiler/fusion/policy.py) checks dimensions, fractions and register risk thresholds.
It preserves array order. Threads are preferences rounded to whole target warps within the CTA cap.
The first feasible choice under the preferred shared-memory budget wins. The hard-budget pass
follows only when that first domain is exhausted. An empty feasible set returns the terminal
candidate as an **infeasible diagnostic**, preserving its register and memory requirements. The
attention rows and columns govern forward and backward SDPA; the spatial tiles and channels
control backward halo staging. Forward spatial selection uses the scheduling domain's Pareto solver.
These are analytical estimates of a candidate plan, not measurements of compiled kernels.

Forward attention uses the same `work_models` expressions as tracing. The backward pass
uses the `attention_dot` formula with only the required live gradients and reads
`defaults.graph.sdpa_backward_ratio` for the fast-memory floor. Floating-point contracts
for forward attention, split-KV merging and GEMM gradients share
`defaults.verify_ptx.input_bound`. The `approximate_exp` field of each architecture
record governs the exponential roundoff model; extending an existing device inherits
this assumption unless overridden. Spatial workgroups use the resolved architecture's
warp size and CTA limit.

## Where decisions live

* [Blueprint capture](../proofline/compiler/fusion/partition.py) recognizes trace
  conventions and binds payloads for [native blueprint planning](../cpp/include/proofline/transformation/blueprint.hpp).
  [FX lowering](../proofline/compiler/lowering/partition.py) identifies supported
  patterns and binds the [executable plan](../cpp/include/proofline/transformation/fx_partition.hpp)
  to launcher operands. Both use the same host-independent
  [Region](../cpp/include/proofline/semantics/region.hpp) and
  [Partition](../cpp/include/proofline/transformation/partition.hpp).
* [Typed pass records](../proofline/compiler/fusion/passes.py) distinguish a forward partition,
  kernel I/O, liveness, retention, replay, and emitted gradients. [Backward planning](../proofline/compiler/fusion/backward.py)
  binds the inputs to [plan_activations](../cpp/include/proofline/transformation/replay.hpp),
  one native request for the primal, retention and replay decisions. Extra writes are charged to the
  forward producer before computing a training total. Independent Q, K/V and broadcast mask
  reductions share [one emitter](../proofline/compiler/fusion/partial_reductions.py) for graph edges,
  precision status and cost ownership.
* [Timing](../proofline/compiler/fusion/timing.py) lowers two cost assignments onto the same backward
  dependency graph. Native `timeline` uses one topological walk for both assignments. The bound is
  the maximum of the dependency span, the durations assigned to the serialized stream, and four
  resource floors (tensor, ALU, special-function work and memory traffic). Rates are per microsecond
  at this boundary. Policy chooses serial execution when there are no parallel weight gradients.
* [Rendering](../proofline/compiler/fusion/render.py) consumes the completed plan after acyclicity and
  feasibility checks. A failed trace produces a diagnostic before partitioning.

The practice of separating the search procedure from the schedule representation is informed by
[TVM](https://arxiv.org/abs/1802.04799) and [FusionStitching](https://arxiv.org/abs/2009.10924).
The independent applicability and cycle checks are exercised by
[test_fusion_native.py](../tests/compiler/test_fusion_native.py) on every ordered four-node DAG,
including the case in which two convex contractions combine into a cycle.

## CPU comparison (2026-12-22)

Linux x86-64 on a QEMU Virtual CPU, CPython 3.13.5, pybind11 3.1, GCC 14 Release. Compared to 29fd769 on the same host.
Construct one graph per run with nodes 0 through N−1, each depending on its predecessor if present
and every eighth node (index modulo eight equals seven) also depending on node i−5. For each
nonoverlapping block of eight nodes, test its convexity and request the ordered quotient of all
blocks through this one, leaving the suffix unplaced. The measurement includes Python-to-native
conversion of node IDs and group membership, index construction and every prefix query.
Median wall times over seven runs in alternating order; every returned Boolean and group order
was first compared for equality.

| Nodes | Original Python | Native plus binding |
| ---: | ---: | ---: |
| 128 | 2.67 ms | 0.57 ms |
| 1024 | 140.53 ms | 17.35 ms |

These numbers measure graph guards only. Separate differential runs compared the complete returned
dictionaries (including diagrams and prompts) for the example TransformerBlock, manual causal
attention and multi-branch recurrent spatial block, in eval and joint-training modes on the
`rtx5090_measured` preset. Holding the tracer and neighboring domains fixed, all six matched.

## Reusable spatial model (2026-12-22)

[SpatialModel](../cpp/include/proofline/kernels/spatial.hpp) owns geometry, work,
interned stencil-weight identities, device limits and search policies for one
captured graph. The [adapter](../proofline/compiler/fusion/spatial.py) binds those
facts once. A partition trial selects operation IDs; the same snapshot supplies
the accepted forward and gradient tile contracts. A parent outside the selected
region is a boundary input. Each trial resolves its internal dependencies once,
then propagates tile requirements across the selected edges for each tile size.

Forward propagation starts at the outputs and takes per-axis maxima at shared
producers. The inverse stencil computes the required dY coverage of a dX tile
in dependency order. Only entry nodes start with the full dX tile, so a
stride-two contraction survives downstream pointwise operations. Upsampling
uses the interpolation support and clips to the observed output. The native
[branch test](../cpp/tests/kernels/spatial.cpp) exercises both directions and
the [snapshot test](../tests/compiler/test_spatial_contract.py) distinguishes
replaying the captured geometry from importing an edited graph.

A development comparison with the Python solver at 6b2409a used an H100
profile and a CPU-traced BF16 [1,64,128,128] residual block: six iterations
of `x = x + depthwise_conv(x).relu()` with one shared 64-channel 3×3 convolution,
stride one, padding one. For the resulting 18 nodes, 2-byte elements and a
128-register budget, complete forward tile reports agreed. Median process CPU
time per report (nine groups of 100 calls per case, Linux x86-64 VM, concurrent
builds, CPython 3.13.5, GCC 14 -O1): 1777 µs using Python halo propagation,
683 µs including native snapshot creation and 120 µs reusing a snapshot.
These describe analyzer costs, not GPU timings.

## Region partitions (2026-12-22)

The two policies share one contraction ledger, not the same set of admissible
groups. The blueprint estimates an alternative dataflow. An independent mask
initialization between QK and masked fill can precede their hypothetical fused
kernel. Executable FX uses the stronger execution order: an effect fences
neighboring operations even without a direct tensor edge. IDs are capture
ordinals for FX; the blueprint retains source node IDs.

A proposed group may transfer members from existing groups. Its transaction
checks the quotient with residual groups and unclaimed operations left as
singletons. Rejection leaves ownership and schedule intact. In particular,
on edges A→C and B→D, {A,D} and {B,C} are each convex but jointly cyclic.
A single topological sort with minimum-ID tie breaking supplies the emitted
order. [Native scenarios](../cpp/tests/transformation/partition.cpp) exercise
failed moves, interleaved chains, fences and the two ordering contracts.

Two common proposals avoid full quotient reconstruction. Joining complete
adjacent intervals preserves the topological order while all groups remain
intervals. Appending a new consumer whose nonempty active predecessor set
lies wholly inside one group is also legal: a path leaving and reentering
at that consumer would require an outside predecessor. This second case
covers chains interleaved with independent work. Residual dependencies still
require a general check. The result retains every observable exit, including
a reduction input when its residual has a second consumer.

The [FX adapter tests](../tests/compiler/test_fx_partition.py) check these
decisions through actual capture, code generation and CPU replay. In a
development probe on Linux x86-64, CPython 3.13.5, GCC 14 at -O1, one
thread, compare partition calls after FX shape propagation with the 6b2409a
Python adapter. Median process CPU milliseconds over 15 alternating pairs
while other builds were running: MLP 0.13 → 0.31, TransformerBlock 0.46 →
1.00 (both quickstart factories with [1,32,512]), and a 360-node graph
(120 iterations of `x = torch.relu(x + float(i)) * x`, [16,16]) 106.85 →
13.44. The new path includes semantic capture and effect tracking. The
fixed cost matters on small graphs. The three plans agreed in grouping,
order and exits. These measurements concern planning only.

## Which primals does backward need? (2026-12-22)

The [primal planner](../cpp/include/proofline/transformation/primals.hpp)
uses **operand occurrences** to derive each live input and parameter
adjoint's reads. Plain parent edges lose argument positions: the derivative
of `2 / x` needs x, while the derivative of `x / 2` needs no saved value.
A first pass finds values required by downstream readers. A second pass
can then reuse an already materialized sigmoid output instead of saving
its input. Multiple readers share one ordered candidate. Persistent
buffers are charged once per consumer and kept separate from activation
saves. The same captured operations and producer profiles feed retention
and replay. See [native cases](../cpp/tests/transformation/primals.cpp) and
[framework examples](../tests/compiler/test_primal_requirements.py).

A Linux x86-64 development probe (CPython 3.13.5, GCC 14 -O1, CPU PyTorch,
one thread, other builds active) compared collection against 6b2409a using
H100, training, input [2,32,32]. With capture and liveness already available,
median process CPU time per call over 13 alternating batches of five was
2.43 → 1.19 ms for 32 Linear(32,32)/GELU pairs and 3.78 → 1.88 ms for
32 iterations of `x = x + x.sin().relu().sigmoid()`. This measures creating
the native plan including import of operand facts, not GPU execution.
Separate differential replay of 54 backward scenarios from
[test_v19_backward_blueprint.py](../tests/test_v19_backward_blueprint.py)
matched the original candidate order, fields, producer profiles, buffer
reads and side-output writes before retention decisions.

## Activation planning across a memory budget (2026-12-22)

[plan_activations](../cpp/include/proofline/transformation/replay.hpp) is the
shared C++ application entry point. The [capture adapter](../proofline/compiler/fusion/primals.py)
supplies operations and forward kernels, their original charges, a budget
and the hardware rates in one call. Native scheduling charges auxiliary
writes and produces the final readers before Python binds labels or updates
the displayed kernel contracts. The original measurements and the proposed
plan remain distinct.

[RetentionPlan](../cpp/include/proofline/transformation/retention.hpp)
compares saving an activation with recomputing its producer. A saved internal
value costs a forward write in addition to the backward reads. A replay
traces its predecessors to saved roots, non-replayable operations and
cross-kernel anchors, charging parameter and buffer identities once. Under
`auto`, new readers of an existing anchor cost bandwidth too. When over the
memory limit, the selector prefers the lowest replay time per net byte freed,
then the larger saving, then first appearance. Demoting one value invalidates
dependent costs up to the next saved frontier. New anchors invalidate net
capacity estimates and trigger a new accounting pass. This last distinction
matters because a tensor internal to one replay can still be a cross-kernel
anchor for another. [Regression cases](../cpp/tests/transformation/retention.cpp)
include this interaction and a 4,096-operation dependency chain.

On a CPU trace of twelve applications of the same quickstart TransformerBlock
(BF16 [1,128,512], training, target H100), the 132 operations and 97 forward
groups were held fixed. One forward contract copy per run, outside the timer.
Compare the Python primal, retention, replay and write passes from 6b2409a
with the native use case including bindings and result adaptation. Median
process CPU milliseconds over 11 alternating pairs after one warm-up, CPython
3.13.5, GCC 14 -O1, one core (Linux x86-64 VM, concurrent builds):

| Policy | Python | Native |
|---|---:|---:|
| Store all | 7.19 | 8.29 |
| Recompute cheap | 41.59 | 19.65 |
| Automatic | 8.66 | 8.64 |
| Automatic, 0.001 MB stress budget | 130.77 | 12.77 |

The import and result binding cost is visible for store-all. The stress
case forces the planner through eligible demotions down to mandatory saves.
Its replay edges reflect the dependency correction below, so its outputs
differ from the original schedule. These timings describe CPU planning only.

## Replay dependencies (2026-12-22)

The [native replay scheduler](../cpp/include/proofline/transformation/replay.hpp)
takes final retention decisions, direct backward readers and forward prices.
A saved value belongs to the stage that actually reads it. Transitively
discovering a value in a replay closure does not make the last gradient
kernel its reader. Explicit stages are shared by output ID; inline work and
rooted parameter reads are shared within a consumer. The same plan charges
additional forward stores and exposes the updated time and traffic ledger.

For example, consider the [quickstart residual MLP](../examples/quickstart_models.py)
with BF16 input [1,32,512], training, automatic recomputation and a tight
memory budget. In 6b2409a the materialized GEMM replay could list layer
normalization as input without an incoming replay edge, then bill that
normalization again in the later SiLU stage. Traversal now stops at each
materialized producer. The schedule contains both norm → GEMM and GEMM →
SiLU transfers and the SiLU stage bills only its own operation. The
[public blueprint regression](../tests/compiler/test_activation_replay.py) and
[native mixed-consumer scenario](../cpp/tests/transformation/replay.cpp)
check the required edges and work ownership.


## From attention region to paired contracts (2026-12-22)

[Recognition](../cpp/include/proofline/transformation/attention_pattern.hpp)
starts with a semantic region and ordered operands. The transformation
owns probability-axis checks, observable intermediate uses and which
Q/K/V expansions can be absorbed. In particular, replacing a log-softmax
with softmax would change the contraction even though the shapes match.
The [capture regression](../tests/compiler/test_attention_pattern.py)
distinguishes these two graphs all the way through blueprint emission.

The [fusion adapter](../proofline/compiler/fusion/attention_contract.py)
binds the effective architecture, physical resource profile, configured
attention work formulas and ordered tile spaces once per device and dtype
inside the configuration snapshot. The kernel domain prices both passes:

- [Forward](../cpp/include/proofline/kernels/attention_forward.hpp) packs a
  GQA group only if K and V share a head count that divides Q. For short
  queries, KV splitting increases the grid at the cost of writing and
  rereading partial outputs and log-sum-exp values. Its reduction has a
  separate launch and edge. The native SDPA baseline already accounts for
  broadcast reads; a fused epilogue replaces only its output.
- [Backward](../cpp/include/proofline/kernels/attention_backward.hpp)
  schedules row preprocessing, the KV-outer pass, and demanded deterministic
  merges. With unequal K/V sharing factors, each demanded partial has its
  own destination. Broadcast mask writers count independent CTA producers,
  not every query sharing the mask. See the [recipe and gradient regression](../tests/compiler/test_attention_contract.py).
- Both passes share [band counting and allocation](../cpp/include/proofline/kernels/attention_contract.hpp).
  The blueprint preserves catalog order and a preferred then full per-SM
  budget. The [standalone schedule search](../cpp/include/proofline/kernels/attention_search.hpp)
  ranks schedules under a separate ISA occupancy model. The two objectives
  explain why equally valid tiles can differ. The work partition follows
  [FlashAttention-2](https://arxiv.org/abs/2307.08691) and the extra
  producer/merge cost follows [Flash-Decoding](https://pytorch.org/blog/flash-decoding/).

Development comparison against 6b2409a: 1,000 seeded manual graphs, 3,000
forward and 600 backward reports matched across masks, windows, packed and
asymmetric layouts, empty extents, resource limits and decode. On Linux
x86-64, CPython 3.13, GCC 14 -O1, one CPU thread with other builds active,
a 295-node, 32-block graph took 1.35 → 1.03 ms for recognition including
adapter conversion (region prepared, median of 100 process-time samples).
For BF16 native SDPA with batch 1, 32 query and 4 KV heads, head width
64 and 8,192 keys, the forward planner including report assembly took
124 → 110 µs for one query and 90 → 78 µs for 2,048 queries. These are
median process times per call over 13 alternating batches of 12 × 64
requests across H100, B200, MI300X, V100 and CPU AVX-512 profiles.
A random mix containing many empty and zero-width inputs took 72 → 81 µs:
adapter conversion matters when the analytical workload is small. These
are planning measurements, separate from predicted device execution time.

### Precision across the Flash-Decoding edge

The [forward adapter](../proofline/compiler/fusion/forward.py) hands the
producer and merge to **one** numerical study. The input dtype belongs to
Q/K/V; the producer writes both its partial value and log normalizer
in FP32. The merge consumes those intermediate errors and rounds the
final value to the requested output dtype. In a saved blueprint the
merge's `fp_error_bound.partial` retains the producer width, QK dimension,
absolute scale and exponential model. Widening TensorLean's `sigma_range`
therefore re-evaluates both stages. A legacy standalone `lse_reduce`
contract retains its original standalone interpretation.

For a nonempty shard of at most `w = ceil(n_kv / split_kv)` keys and
input magnitude bound `b`, each scaled score has magnitude at most
`M = d_qk × b² × |scale|`. Its log-sum-exp lies in `[-M, M + log(w)]`;
the weighted output lies in `[-b, b]`. The log-sum-exp model uses the
same score error as the producer because log-sum-exp is 1-Lipschitz in
the infinity norm (its gradient is a probability vector). For `b=6`,
`d_qk=128` and `scale=0.125`, the score bound is 576. Reusing the
value bound 6 for the merge's log normalizers would price a different
calculation.

For an input perturbation of at most `δ` per log normalizer, softmax
changes its weights by at most `min(2, δ)` in L1. Its directional
derivative has L1 norm `E|h − E h| ≤ sqrt(Var h) ≤ ||h||∞`, and the
L1 distance of any two probability vectors is at most 2. Thus the
[native merge](../cpp/src/evidence/roundoff.cpp) includes the worst
partial-value error plus `b × min(2, δ)` **before** its own numerical
work. The reported joint producer maximum is the larger of the two
per-output bounds; each uses its own magnitude.

A finite producer contract requires every query row to intersect every
shard. For contiguous shards with monotone band endpoints, test the
first row against the last shard and the last row against the first.
Keep the top-left causal convention distinct from
[FlashAttention's bottom-right alignment](https://github.com/Dao-AILab/flash-attention#21-change-behavior-of-causal-flag).
A potentially empty shard, including one hidden by an arbitrary mask,
has log normalizer `-inf`; both stages report the missing finite domain.
The [split-precision journeys](../tests/compiler/test_split_precision.py)
exercise the edge, including explicit zero scale and wider replay.
