# Pipeline planning and cost policies

The optimizer compares eager execution, alternative layouts, compiled stages,
fusion blueprints and persistent kernels. It preserves the distinction between
a whole-model cost, a locally solved kernel and independently measured hardware
evidence. The proof of a schedule applies to its stated search domain.

## Select or override a policy

The [pipeline catalog](../proofline/config/data/pipeline.json) is a set of named
rules. Change `catalogs.pipeline.default` to adjust the default in place, or
inherit a policy and select it through `defaults.pipeline.policy`. For example,
save this as `proofline.toml` in the working directory:

```toml
[defaults.pipeline]
policy = "compact"

[catalogs.pipeline.compact]
extends = "default"

[catalogs.pipeline.compact.launch]
l2_share = 0.25
overlap_efficiency = 0.55

[catalogs.pipeline.compact.search]
gemm_signatures = 12

[catalogs.pipeline.compact.advice]
headroom_resolution_us = 0.25

[catalogs.pipeline.compact.footprints.reduction]
registers = 56
```

```bash
proofline optimize examples/quickstart_models.py:transformer_block \
  --input 1,256,512 --gpu h100 --depth kernel --json
```

In Python, wrap related calls with `with use_config(path_or_mapping):`.
The explicit `overlap_efficiency` keyword on
`analyze_inter_kernel_boundaries` takes precedence over that policy.

| Section | Responsibility |
|---|---|
| `search` | Unique GEMM, attention and reduction signature budgets; scaffold sample limit |
| `tiles` | Geometry for estimating blocks when the DAG supplies shapes or only traffic |
| `footprints` | Estimated per-family shared memory in KiB and registers per thread; `default` handles other families |
| `launch` | L2 admission and overlap shares, scheduling overhead, resource estimates, recommendation thresholds |
| `wave`, `advice` | Wave geometry, starvation thresholds, actionable savings, recurring work, atomic scatter and panel costs |
| `gguf` | Draft-length and dispatch economics; quantization layout identifiers come from the serving catalog |
| `detect` | Ordered pairs of device-name tokens and presets for automatic CUDA/MPS detection |

## Where a decision lives

* A standalone `defaults.schedule` workload fills omitted arguments to the
  scheduler. Once a compiler has a trace or a [Forge](forge.md) workload, it
  supplies those facts explicitly: a flattened linear projection is one GEMM,
  and dense SDPA keeps its actual Q/K/V widths, head counts and tensor layout.
  Search policies still apply. The [integration tests](../tests/compiler/test_launch_policy.py)
  deliberately set conflicting batch, cache layout, dtype and device defaults.
* GGUF advice shares the request's prompt, batch, generation horizon and cache
  format with generation costing. The standalone advisor uses
  `defaults.serving.gen_len` (historically 256). A zero horizon uses the
  prefill floor; speculative decoding costs only apply to generated tokens.
  For file-backed expert placement, `analyze_moe_offload_placement(path,
  gguf_kv_dtype="q4_0")` uses the same GGML block layout as the generation
  report. The advisor supplies this value automatically. Direct callers
  omitting the keyword retain their quantization profile's cache choice.
* The raw trace supplies both stage metering and dependency data. A separate
  canonical trace supplies algebraic alternatives. An incomplete path remains
  diagnostic data; it cannot enter ranking. Diagnostic and optimizer entry
  points avoid replaying the raw path to obtain a second copy of its costs.
* [Kernel signature planning](../cpp/include/proofline/kernels/schedule_signatures.hpp)
  owns eligibility, grouping, epilogues and coverage. The K adapter captures the
  operation facts and work ledger in one pass, calls the configured solver for
  each distinct signature and maps the answer back to every original instance.
  A dimension tuple can have several schedules because epilogues differ.
* [Blueprint capture](../proofline/compiler/plans/comparison.py) converts
  incoming measurements to a typed offer. [Operation coverage](../cpp/include/proofline/transformation/op_coverage.hpp)
  accounts for cached and executed work once. [Training bounds](../cpp/include/proofline/transformation/step_bounds.hpp)
  distinguish exact times from rounded observations. For a live, nonempty
  manifest, the same validated partition and phase supply both pricing and
  publication. Reopening an editable report rechecks its actual contents.
* [Whole-program selection](../cpp/include/proofline/transformation/selection.hpp)
  owns the baseline, effort/latency frontiers and headroom. It consumes
  [budget and speedup assessments](../cpp/include/proofline/transformation/assessment.hpp)
  and the [persistent kernel assessment](../cpp/include/proofline/transformation/persistence.hpp).
  [Python rendering](../proofline/compiler/plans/frontier.py) translates that
  decision to the established plan IDs, units and presentation precision.
  [Evidence](../proofline/compiler/plans/provenance.py) attaches compiled and
  measured observations independently.
* The [stage ledger](../cpp/include/proofline/kernels/stage_demands.hpp)
  derives CTA counts, weights, reads, active times and wave tails. The
  [boundary service](../cpp/include/proofline/kernels/boundaries.hpp) owns
  predecessor priorities, store conservation, reverse readiness, overlap,
  latency sensitivity and recommendation class. It reuses the graph's
  compulsory traffic equation and the [range tree](../cpp/include/proofline/pipeline.hpp):
  a producer occupies the **maximum** demanded prefix across its consumers,
  while each reload separately debits the budget. The [resource wall](../cpp/include/proofline/kernels/resource_wall.hpp)
  uses the shared contraction test to decide whether kernel claims may
  replace estimates, then checks footprint, dual residency and occupancy.
  Native callers can submit a complete prepared chain to
  `plan_persistent_chain`. The [Python adapter](../proofline/compiler/plans/ledger.py)
  supplies framework semantics and instantiates the same ledger over
  host Fraction arithmetic while holding the GIL, preserving exact signed
  gains on extreme inputs. Standalone whole-byte grants retain their
  GIL-released unsigned 64-bit path.
* [Tests](../tests/compiler/test_pipeline_residency.py) compare both numeric
  paths against direct per-time-slot accounting, including fan-out, fractional
  values and traffic exceeding 64 bits. They also exercise policy isolation,
  failed traces and the number of real forward evaluations.

## Native whole-plan comparison

The C++ entry point accepts typed costs, a common scope and optional
implementation evidence. For an inference-only graph with no custom offer:

```cpp
#include <proofline/transformation/selection.hpp>

using namespace proofline::transformation;
SelectionRequest request{};
request.scope.floor_us = request.scope.forward_floor_us = 10.;
request.estimates.eager = {100., 60.};      // microseconds, decimal MB
request.estimates.canonical = {70., 30.};
const PlanSelection result = select_execution_plan(request);
// result.frontier: {PlanKind::Baseline, PlanKind::Compiled}
```

Every candidate owns a matched latency/traffic pair. An unverified layout
saving does not change the baseline, so a tie favors the lower effort.
The unconstrained frontier ignores activation budget only; the primary
frontier requires certification. A training step with no complete manifest
uses `TrainingProxy`, explicitly excluded from comparative speedups. A
persistent implementation keeps its separate sequential reference. See the
[native examples](../cpp/tests/transformation/selection.cpp) for complete,
partial and over-budget steps.

## Choosing checkpoint regions

[Checkpoint planning](../cpp/include/proofline/transformation/checkpoints.hpp)
handles independent training regions with additive retained bytes. Count
shared storage once as a fixed charge, and supply both retained sizes and
the estimated recomputation time of each region. Ineligible regions keep
their original cost. For identical savings, the cheapest prefix suffices;
otherwise a sparse dynamic program merges the two Pareto curves obtained
by using or skipping each region. A dominated partial solution can be
discarded because both solutions have the same possible continuations.
The size of this frontier, rather than a byte-indexed dense table, controls
memory use. The problem can still have exponentially many nondominated
subsets. An infeasible budget returns the smallest achievable activation
size together with its witness and an explicit infeasibility status.

These choices concern retained activations, not total device memory or
general DAG rematerialization. [Checkmate](https://arxiv.org/abs/1910.02653)
describes the broader scheduling problem. The [checkpointing runtime](https://docs.pytorch.org/docs/stable/checkpoint.html)
owns recomputation and RNG behavior; effect and alias assumptions belong to
the [source transformation](source-export.md).

## CPU comparison (2026-12-22)

Linux x86-64, CPython 3.13.5, GCC 14 Release, PyTorch 2.16.0+cpu, one calling
thread. Compared `analyze_inter_kernel_boundaries` from revision `29fd769`
against the refactored implementation in the same interpreter, using identical
current graph and hardware services. Each graph was warmed up once per function
and complete output dictionaries were compared for equality. Eight timed calls
per implementation, alternating AB/BA; median elapsed milliseconds below.
Concurrent compilation on the shared machine adds timing variation.

| Stages | Original | Refactored |
|---:|---:|---:|
| 32 | 13.283 | 9.355 |
| 512 | 240.149 | 152.273 |
| 2,048 | 1,128.975 | 703.403 |

Workload: BF16 residual graph on the H100 profile, one `add` node per stage,
output shape `(1024, 512)`, parents at offsets 1 and 4 when present, one FLOP
per element and one full tensor transfer per input and output. Both graph input
and output sizes are 1 MiB. Times describe host analysis, not GPU execution.
