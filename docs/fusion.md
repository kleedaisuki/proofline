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

* [Partition](../proofline/compiler/fusion/partition.py) recognizes patterns, chooses which
  contractions to try, and decides when to cut. For a graph in topological order, the native
  `Graph` checks convexity by propagating out-of-group reachability within the attempted interval.
  Encountering a member from such a path proves a forbidden re-entry. A separate quotient-order
  test catches cycles across multiple individually convex groups. Unplaced active nodes remain
  singleton vertices during the trial. Parallel dependencies are counted on both sides; a
  priority queue breaks readiness ties by minimum operation ID. The compiled adjacency uses
  O(V + E) storage rather than two transitive closure matrices.
* [Typed pass records](../proofline/compiler/fusion/passes.py) distinguish a forward partition,
  kernel I/O, liveness, retention, replay, and emitted gradients. [Backward planning](../proofline/compiler/fusion/backward.py)
  decides which primals to keep before resolving replay anchors. Extra writes are charged to the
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
