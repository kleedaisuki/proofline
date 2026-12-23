# Configurable model and serving analysis

The [model front end](../proofline/serving/models.py) resolves a local file or
directory, a named architecture, a Hub ID, or inline fields into an immutable
`LLMConfig`. The [generation adapter](../proofline/serving/generation.py)
combines it with precision, cache, workload and machine parameters. The C++23
[inference kernel](../cpp/include/proofline/inference.hpp) receives numbers and a
routing rule; it has no model-name dispatch or hardware catalog.

## Native deployment study

[Workload planning](domain-map.md) owns the population, economic objective,
SLOs, placement and launch decisions. The resource profile owns physical
capacity and throughput. A rental price belongs to an offer rather than to
the identity of that profile: varying the tariff must change the unit cost
without changing the work or the selected batch.

The [standalone C++ SDK](../cpp/include/proofline/planning/catalog.hpp) is a
consumer of the same installed library as the Python bindings. Bundled model
shapes, serving policies, format conventions, sweep definitions and per-device
prices are generated at build time from the package catalogs. This path
needs no Python runtime, model weights, JSON parser or GPU.

```cpp
#include <proofline/planning/catalog.hpp>
#include <proofline/resources/catalog.hpp>
#include <array>
#include <iostream>

int main() {
    namespace d = proofline::planning::deployment;
    const auto offers = std::array{
        d::builtin_offer("h100", "w4a16"),
        d::builtin_offer("h200", "w4a16"),
    };
    const auto result = d::builtin_fit(
        "llama3-8b", "h100", 1, "w4a16", d::builtin_scenario(), offers
    );
    const auto& choice = result.recommendation.primary;
    std::cout << choice.meets_slo() << " " << result.launch.batch << " "
              << choice.objective.tokens_per_second << '\n';

    // Reprice a deployment on an independently supplied physical profile.
    const auto& profile = proofline::resources::builtin_target("h100");
    const auto repriced = d::fit(profile, d::builtin_model("llama3-8b"), 1,
                                 "w4a16", 1.40);
    std::cout << repriced.recommendation.primary.objective.usd_per_million << '\n';
}
```

The [native example](../cpp/tests/planning/catalog.cpp) and
[Python counterpart](../tests/serving/test_deployment.py) use 4,096 prompt and
512 output tokens. With the bundled H100 profile, both choose batch 111,
5,475.5 modeled output tokens/s and $0.142 per million output tokens. These
are cost-model results. Results for different operating assumptions should
carry their corresponding profile and scenario.

Use a [Study](../cpp/include/proofline/planning/deployment.hpp) directly for
a custom model, rate table or search policy. `assess` handles one offer;
`compare` retains original offer IDs, including duplicates, while ranking;
`sweep` preserves format order. `fit` evaluates all three in one request.
[Encoding](../cpp/include/proofline/planning/encoding.hpp) combines device
capabilities with group metadata, sparsity, unpacking and the effective KV
format. Python resolves arbitrary configuration overlays and invokes the
same service. [Launch planning](../cpp/include/proofline/planning/launch_plan.hpp)
consumes a typed recommendation, optionally evaluating tiered expert placement.
Only the edge renderer formats commands and notes.

## Try a mixed-window deployment

Save this [configuration](configuration.md) as `study.toml`:

```toml
version = 1

[catalogs.models.edge]
extends = "llama3-8b"
name = "GQA mixed windows"
n_layers = 24
sliding_window = 2048
num_sliding_layers = 18
num_full_layers = 6

[catalogs.devices.lab]
extends = "h100"
name = "Lab accelerator"
BW = 2.7e12
hourly_usd = 1.75

[catalogs.serving.small_fleet]
extends = "inference"
tp_degrees = [1, 2]
kv_pool_util = 0.78
allow_pd_disagg = false

[defaults.serving]
policy = "small_fleet"
prompt_len = 32768
gen_len = 128
quant = "w4a16"

[defaults.fit]
target = "edge"
gpu = "2xlab"
prompt_len = 32768
gen_len = 128
quant = "w4a16"
```

```bash
proofline config validate study.toml
proofline --config study.toml fit
proofline --config study.toml fit --gen-len 256 --json
```

In the first fit, each sequence retains
`(6 × 32896 + 18 × 2048) × 8 × (128 + 128) × 2 = 959447040` bytes
of KV state, or 915 MiB. The multiplier 2 is the BF16 cache element size,
independent of four-bit weight storage. Logical retention counts global and
local layers separately, following the distinction in the
[vLLM hybrid cache design](https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/).
The estimate excludes allocator block padding. The two-device rate is
$3.50 per hour in this hypothetical example. A catalog name identifies
architecture parameters; generated launch examples still require the model
checkpoint or repository accepted by the selected runtime.

The equivalent Python calls:

```python
from typing import Any
from proofline import (
    LLMConfig, analyze_llm_generation, analyze_serving_slo,
    resolve_llm_config, use_config,
)

with use_config("study.toml"):
    model: LLMConfig = resolve_llm_config("edge")
    one: dict[str, Any] = analyze_llm_generation(model, "lab")
    fleet: dict[str, Any] = analyze_serving_slo(model)
    assert one["kv_bytes_per_sequence"] == 959447040
    assert fleet["kv_per_seq_MiB"] == 915
    assert fleet["fleet_hourly_usd"] == 3.5
```

The single-replica Python call reads [defaults.serving](../proofline/config/data/defaults/serving.json).
Fleet requests inherit [defaults.fit](../proofline/config/data/defaults/commands.json);
explicit function arguments and CLI flags override their respective request
defaults. Both use the selected serving policy. A nested `use_config` creates a
separate snapshot, including the cache of lowered machine and precision inputs.

## Prompt-only requests

```bash
proofline fit llama3-8b --gpu 4xh100 --gen-len 0 --compare-gpus h100,4xh100
```

With zero generated tokens the work ends at prefill. The native sweep evaluates
each entire input batch and charges its collective latency. The TTFT budget
limits prefill completion time; TPOT and prefill/decode splitting do not apply.
Fleet throughput counts logical input tokens, including cached prefixes:
`batch × replicas × prompt_length / prefill_seconds`. Comparisons rank feasible
devices by input price and input throughput. Single-replica `check` reports
`input_tokens_per_sec`; `fit` and its quantization sweep report
`best_input_tok_per_s`, `best_usd_per_1m_input_tokens` and `best_prefill_ms`.
If no candidate meets the budget, the best latency is null and `fits_vram`
distinguishes a capacity miss from a timing miss.

For compatibility, numeric output rates, output prices and decode timings are
zero placeholders. Consumers should check
`output_metrics_status = "not_applicable_prefill_only"` before displaying them.
In particular, zero here is not a free output-token offer. GGUF uses the
prompt-only context and skips speculative draft loading. MoE offload keeps
residency and host capacity estimates while excluding any hypothetical
decode rates. See the [API, CLI and MCP checks](../tests/serving/test_prefill_economics.py).

## What belongs where

| Editable catalog | Meaning |
|---|---|
| [models](../proofline/config/data/models.json) | Native model dimensions, experts, cache geometry, SSM and vision metadata. |
| [model_formats](../proofline/config/data/model_formats.json) | Field aliases in priority order, activation families, vision and module conventions. |
| [formats](../proofline/config/data/formats.json), [quantization](../proofline/config/data/quantization.json) | Storage and activation bytes, execution rates, default cache type, group metadata, software unpack cost. |
| [quantization_sweeps](../proofline/config/data/quantization_sweeps.json) | Named sequences of formats, group sizes and cache types. Select with `defaults.fit.sweep`. |
| [serving](../proofline/config/data/serving.json) | FLOP coefficients, compressed-cache stride, unpack tile, link latency, batch grid, SLO refinement and deployment preferences. Select with `defaults.serving.policy`. |
| [routing](../proofline/config/data/routing.json) | Top-K layer defaults, padding, gate cost and tiered placement. Select with `defaults.serving.routing`. |
| [ggml](../proofline/config/data/ggml.json), [gguf](../proofline/config/data/gguf.json) | Packed block geometry shared with the graph advisor; header conventions, tensor markers and fallback layout. Select via `defaults.serving.gguf`. |

For example, define an experimental six-bit weight format without adding
device conditionals. The group descriptor contributes four bytes per 64
weights, so the effective size is `0.75 + 4/64 = 0.8125` bytes per weight.

```toml
[catalogs.formats.w6]
storage_bytes = 0.75
activation_bytes = 2

[catalogs.quantization.w6]
extends = "w8a16"
kv_dtype = "fp8"
group_metadata_bytes = 4

[catalogs.quantization_sweeps.mixed]
formats = [{fmt = "bf16"}, {fmt = "w6", group_size = 64}]

[defaults.fit]
sweep = "mixed"
```

An unregistered precision raises a diagnostic instead of charging a guessed
two bytes. Explicit KV types take precedence over a device's default fallback.
The `unpack_cost` values are incremental modeling assumptions: the original
four-bit coefficient comes from the [V100 report](https://github.com/kongtou20070406/proofline/issues/7).
Only the exposed part contributes to prefill latency. The Z3 and Lean
trajectory certificates use the analytical prefill floor before this estimate.

Hub resolution checks local snapshots first, preferring
[refs/main](https://huggingface.co/docs/huggingface_hub/guides/manage-cache#refs).
`--online` allows fetching a missing config. A partially specified HF model
reports which core dimensions came from defaults; an empty object or malformed
dimension raises a source-aware error. Native catalog entries can intentionally
inherit all their dimensions. Legacy module imports and older serialized
`LLMConfig` instances remain readable.

## Mechanisms and interpretation

- [Decode integration](../cpp/src/planning/inference.cpp) counts previous cache reads
  separately from attention on the current token. Between changes of window,
  sparse budget, and resource bottleneck, the work and time curves are affine.
  Their exact real-arithmetic sums follow from the two endpoints. The kernel
  bisects at changes, grouping compressed reads by residue class or compression
  bucket. With a fixed limiter and dense context the cost is constant in the
  number of generated tokens. The formal backend can request the complete
  step stream. [Native tests](../cpp/tests/planning/inference.cpp) replay it against
  integrated estimates, including zero decode steps and mixed windows.
- [Native serving search](../cpp/src/planning/deployment.cpp) chooses candidate
  tensor parallel degrees, prices all grids, and refines the SLO boundary
  within the same call. The [report adapter](../proofline/serving/economics.py)
  preserves the UI schema. The optional prefill/decode split uses the two integer neighbors
  of the intersection of ingress and egress capacity. Equal decode capacities
  within eight floating-point ULPs favor lower latency, then smaller batches.
  This avoids a large batch being chosen solely by summation roundoff.
  [DistServe](https://arxiv.org/abs/2401.09670) motivates separate latency
  objectives; this solver estimates steady-state resource limits, not production
  queueing or an empirical throughput guarantee.
- [Expert routing](../cpp/src/planning/routing.cpp) constructs balanced, collapsed and
  skewed load witnesses. Pass `loads=[8, 3, 0, 0, 5]` to
  `analyze_moe_routing_bounds(MoELayerConfig(n_routed_experts=5, top_k=2), 8, ...)`
  to evaluate a measured histogram as an additional `observed` scenario.
  The sum must equal tokens times top-K; each expert can see each token once.
  Padding and straggler effects depend on the execution strategy; see
  [MegaBlocks](https://arxiv.org/abs/2211.15841). Tiered placement counts a
  tied GGUF embedding/output tensor once.

## CPU solve measurements

On 2026-12-22, a Linux x86-64 checkout with CPython 3.13.5, GCC 14 Release
and pybind11 3.1 compared the public `analyze_llm_generation` call against
revision `29fd769`. The input was `qwen3_8_flash_next_config()`, GPU preset
`rtx5090_measured`, W4A16, prompt 8192, batch 4. Each of six process pairs
alternated execution order. Values are the median of the six within-process
medians from five warm `timeit.repeat` samples, timed with
`time.process_time`. The machine was shared. These measure **CPU analysis**,
not GPU inference.

| Generated tokens | Calls per sample | Original (µs/call) | Native + Python (µs/call) |
|---:|---:|---:|---:|
| 0 | 500 | 105.7 | 82.2 |
| 1 | 500 | 118.3 | 72.0 |
| 256 | 75 | 795.8 | 73.8 |
| 16,384 | 3 | 30,499.4 | 68.1 |

A seeded comparison (9738) exercised 1,280 generation and 320 placement
reports on dense, mixed-window, vision, hybrid, MoE and MLA models. Of the
placement reports, 65 prompt-only deployments intentionally switched to the
input economics above. Other aggregate results agreed at relative tolerance
1e-11 or absolute 1e-7, excluding new status/input fields and the updated
dequantization explanation. Fourteen otherwise tied split-decode
plans selected a smaller batch and lower TPOT with the same reported
throughput and cost. See [policy and workload tests](../tests/serving/test_inference.py).


### Application migration evidence (2026-12-22, baseline 6b2409a)

On a Linux x86-64 CPU host, CPython 3.13 and GCC 14, the migrated serving
path replayed 768 seeded workload/device/precision combinations and three
complete fit requests with matching JSON fields. A separate C++ catalog
probe compared all 7 bundled models × 38 hardware presets × BF16, FP8 and
W4A16 at four devices with the Python SDK: all 798 agreed on TP, DP, KV
capacity, billed fleet price, rounded goodput and unit price. The host SDK
continues to accept runtime overrides; the catalog probe uses defaults.

For the single-replica path, 512 seeded scenarios (seed 434890) varied
built-in models, devices, batch, prompt and generation lengths. Both
`analyze_llm_generation` and three-way quantization sweeps (W4A16 group
metadata, FP8 with an explicit BF16 cache and a BF16 reference in varying order)
matched the baseline JSON byte-for-byte. The Python projection caches
invariant attention metadata per model and matrix-count policy, leaving
activation/weight packing and relative speedups in the native service.
On the shared development host, eight alternating process pairs each took
the median of 12 samples of 50 calls using process CPU time. DeepSeek-V3,
B200, 4096 prompt / 512 output gave 53.4 → 46.9 µs for single generation and
300.8 → 181.6 µs for the default precision sweep (paired median 1.09× and
1.60× respectively). This is analyzer overhead, not model serving time.
