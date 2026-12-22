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
* [Schedules](../proofline/compiler/plans/schedules.py) assigns each occurrence
  to a unique solved signature. The [manifest](../proofline/compiler/plans/manifest.py)
  checks coverage; [certification](../proofline/compiler/plans/certification.py)
  reconciles claims with numerical and execution-scope constraints. The
  [frontier](../proofline/compiler/plans/frontier.py) compares matched candidates.
  [Evidence](../proofline/compiler/plans/provenance.py) attaches compiled and
  measured observations independently.
* The [C++ kernel](../cpp/include/proofline/pipeline.hpp) accepts dense
  predecessor lists, per-stage output sizes and consumer limits, an on-chip
  capacity and a global traffic budget. The [Python ledger](../proofline/compiler/plans/ledger.py)
  chooses predecessor priority, accounts for stores, and converts released
  traffic into recoverable time. A producer with several consumers occupies the
  **maximum** demanded prefix at each intervening boundary, while each consumer
  separately debits the budget. A lazy range tree tracks concurrent occupancy.
  Whole-byte batches use unsigned 64-bit arithmetic with the GIL released.
  For larger or fractional values, the binding instantiates the same algorithm
  over exact Python arithmetic while holding the GIL.
* [Tests](../tests/compiler/test_pipeline_residency.py) compare both numeric
  paths against direct per-time-slot accounting, including fan-out, fractional
  values and traffic exceeding 64 bits. They also exercise policy isolation,
  failed traces and the number of real forward evaluations.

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
