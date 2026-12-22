# Fleet policy and native cost mechanisms

## Run the same deployment through two entry points

[examples/fleet.toml](../examples/fleet.toml) describes a hypothetical 24-rank site.
It derives a new fabric and storage system from named entries, sets failure
assumptions, defines an activation-checkpoint policy and restricts the layout
search to a single candidate. From a checkout after installation:

```bash
proofline config validate examples/fleet.toml
proofline --config examples/fleet.toml cluster train llama3-8b --json
proofline --config examples/fleet.toml cluster recommend-train llama3-8b --json
proofline --config examples/fleet.toml cluster serve llama3-8b --json
```

The training report and the recommendation's `best` contain the same layout
and costs. TP = 2 and PP = 2 leave DP = 6, with four physical nodes and six
ranks per node. The synchronous filesystem has a 4 GB/s aggregate cap.
A 104.70 GiB snapshot therefore stalls training for about 28.11 s. Change
`parallel_fs_cluster_cap_gbs` or switch `checkpoint_mode` to
`"async_local_nvme"` to investigate backpressure. Expand the candidate arrays
in `catalogs.fleet.search` to compare layouts rather than pinning a single one.
For long contexts, add `cp = [1, 2, 3]` and `sequence_parallel = [false, true]`
under `catalogs.fleet.search`. The placement solver requires the product of TP,
PP and CP to divide the world size and the resulting DP degree to fit the global
batch. EP partitions the DP × TP × CP group rather than multiplying world size.
Sequence parallelism is a distinct choice only when TP exceeds one.

The same definition works in Python:

```python
from typing import Any
from proofline import analyze_cluster_training, recommend_cluster_training
from proofline.config import use_config
from proofline.serving.models import LLMConfig, resolve_llm_config

with use_config("examples/fleet.toml"):
    model: LLMConfig = resolve_llm_config("llama3-8b")
    ranking: dict[str, Any] = recommend_cluster_training(model)
    assert ranking["best"] == analyze_cluster_training(model)
```

Explicit call arguments take precedence. [Configuration layers](configuration.md)
are scoped to the current invocation. Tier selection first checks an explicit
topology object or name. Otherwise the first matching `fleet.routing.rules`
entry wins; its `names` (case-insensitive substring), `arch` (exact) and
`arch_prefix` selectors are alternatives. A custom list replaces the shipped
list. Set `fallback` for unmatched devices and `storage` for the default storage
path. A topology's `default_gpu` describes its conventional pairing; selecting
a topology never silently changes an explicit device.

## What to tune

| Quantity | Configuration source |
|---|---|
| Rates, startup and rank locality | [topologies](../proofline/config/data/topologies.json), [storage](../proofline/config/data/storage.json). Decimal GB/s, microseconds except the explicitly named millisecond fields. Capacity and reported large storage sizes are binary GiB. |
| Failure process, rank jitter and checkpoint mode | [reliability](../proofline/config/data/reliability.json). Annual failure rates per device/node, CV and heavy-tail probability as fractions. Use the `default` entry for the CLI or pass a named `CLUSTER_RELIABILITY_PRESETS[key]` to the Python API. |
| Resource prices and placement search | [fleet](../proofline/config/data/fleet.json). `wire` controls congestion and overlap; `training` controls work, retention, pipeline penalties, optimizer and communication reservations; `search` sets candidate lists and constraints; `serving` controls batching, routing, KV transfer and SLO ranking. `latency` vectors are register, shared-memory, L2, DRAM nanoseconds. `roi` controls single-assumption sensitivity experiments. |
| Optimizer state, concurrent packing and saturation | [optimizers](../proofline/config/data/optimizers.json), [training](../proofline/config/data/training.json). State bytes are per parameter. Cluster training adds `master_bytes` to optimizer state when updates are enabled. |
| Distributed module/LLM solver | [interconnects](../proofline/config/data/interconnects.json), [interconnect_rules](../proofline/config/data/interconnect_rules.json), [parallel_policy](../proofline/config/data/parallel_policy.json). Here the highest priority matching rule wins; all its supplied predicates must match. Explicit fabric selection takes precedence. |
| Defaults for standalone custom resources | [fleet defaults](../proofline/config/data/defaults/fleet.json) and [cluster command defaults](../proofline/config/data/defaults/commands.json). Direct Python `analyze_cluster_inference` keeps its historical `defaults.fleet.serve_world_size`; the CLI and MCP share `defaults.cluster.world_size`. |

## Planning workloads from Python

The public planners resolve omitted arguments at call time. An explicit value,
including `False`, `0` or one device, takes priority over the active snapshot.
For example, the following configuration describes the same LoRA workload for
Python, `proofline plan llama3-8b --mode lora` and the MCP plan tool:

```toml
[defaults.plan]
gpu = "h100"
dtype = "fp16"

[defaults.plan_lora]
lora_rank = 24
batch_size = 5
seq_len = 320
base_quant = "fp8"

[defaults.fleet_api]
lora_checkpointing = false
lora_target_modules = 4
post_training_reserve_gib = 0.0
```

```python
from proofline import analyze_lora_training
from proofline.config import use_config
from proofline.serving.models import resolve_llm_config

with use_config("training.toml"):  # the document above
    model = resolve_llm_config("llama3-8b")
    assert analyze_lora_training(model)["lora_rank"] == 24
    assert analyze_lora_training(model, rank=8)["lora_rank"] == 8
```

- `defaults.plan` inherits GPU and dtype from `defaults.analysis`. Mode-specific
  arguments use `plan_lora`, `plan_grpo` (where `batch_size` counts prompts),
  `plan_diffusion` and `plan_parallel`. For parallel search a count such as
  `4xh100` precedes `plan_parallel.world_size`. Explicit `world_size` or GRPO
  `num_gpus` takes precedence over that count. For fixed distributed layouts,
  the strategy itself determines rank count.
- Direct `analyze_grpo_step` historically selects H100. Its device order is
  the call argument, `defaults.plan.gpu`, `catalogs.training.lora.grpo_gpu`,
  then `defaults.analysis.gpu`. Set `grpo_gpu` to JSON `null` to inherit the
  same analysis device as CLI/MCP, or set `defaults.plan.gpu` for all three.
- Shared training accumulation, LLM prompt length, standalone batch size,
  packing workload quantization and background utilization use the
  corresponding `defaults.legacy` fields. The [fleet API defaults](../proofline/config/data/defaults/fleet_api.json)
  keep distinct workload conventions: one token for decode packing, 64 for
  distributed inference, and a global batch of eight for parallel search.
  The standalone packing sweep and the sweep embedded in saturation analysis
  use `fleet_api.packing_max_jobs` and `catalogs.training.saturation.packing_max_jobs`
  respectively. Packing reports and certificates share the mode and reserve.
- `reconcile_cluster_evidence` uses `defaults.cluster.tolerance_pct`. See
  [the executable examples](../tests/fleet/test_api_defaults.py) for replay,
  nested overrides and comparison to the shared command path.

## Boundary and interpretation

- Python resolves catalog entries, validates resource and divisibility
  constraints, and enumerates legal candidates. C++ accepts dimensioned numeric
  requests and typed operations. [Cluster training](../proofline/fleet/cluster_training.py)
  sends a batch to the [pipeline kernel](../cpp/src/fleet/pipeline.cpp) with the
  GIL released, then ranks results using the historical decimal tie-breakers.
  The same evaluation path prices a single layout, the whole search, and the
  winner's one-variable sensitivity experiments.
- [Service curves](../cpp/src/fleet/service.cpp) share the same tiered
  [collective mechanism](../cpp/src/fleet.cpp). Python selects the route,
  candidate batches and prefill/decode split. The [queue kernel](../cpp/src/fleet/queue.cpp)
  integrates the maximum-depth survival function over gaps between observed
  depths in one pass over the sorted support. Memory use is independent of the
  largest depth. Queue and tail estimates remain conditional on the supplied
  arrival and service distributions.
- The [distributed](../cpp/src/distributed.cpp) and [training](../cpp/src/training.cpp)
  kernels handle per-replica communication, pipeline pricing and concurrent
  resource conservation. Prefix aggregation prices a packing sweep through P
  jobs in O(P) work. Actual scheduling and resource sharing depend on the
  platform, including [CUDA MPS](https://docs.nvidia.com/deploy/mps/latest/architecture.html).
- Distinguish application payload and physical bus traffic when calibrating
  with [NCCL tests](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md).
  The overlap and activation multipliers are tunable analytical approximations,
  inspired by [DeepEP](https://github.com/deepseek-ai/DeepEP),
  [DualPipe](https://arxiv.org/abs/2412.19437) and
  [zero-bubble schedules](https://arxiv.org/abs/2401.10241). They should be
  fitted to the deployment using the `cluster reconcile` telemetry path.
  They describe the modeled execution; they do not capture every runtime choice.

## Migration evidence — 2026-12-22

Linux x86-64, CPython 3.13.5, CPU PyTorch 2.16.0, baseline `29fd769`.
The differential run compared 1,366 complete cluster reports (six fabrics,
five operations over different rank counts and strides, dense and MoE
training and serving, and search). The report values agreed exactly.
Another 2,835 distributed reports agreed at relative tolerance 1e-12 and
absolute tolerance 1e-10; 108 packing/concurrency reports agreed exactly.
[Executable site, override and search cases](../tests/fleet/test_cluster_program.py)
also exercise non-power-of-two placements and nested configuration lifetimes.

The following medians measure **host CPU time per public call**, not modeled
GPU performance. Each revision ran in its own Python process; one warm-up and
a pilot set repeat counts for roughly 25 ms per sample (minimum one call),
then seven samples used `time.thread_time`. The host was shared during the
migration. Use [the paired comparison harness](performance.md) for controlled
comparisons.

| Public workload | Reference | Native |
|---|---:|---:|
| `recommend_cluster_training`, DeepSeek-V3, 1,024 GB200, FP8, global batch 2,048, top 3 | 496.12 ms | 10.81 ms |
| `analyze_cluster_inference`, 256 GB200, DeepSeek-V3, EP64, depth probabilities 1:0.70, 4:0.20, 8:0.08, 16:0.02 | 7.63 ms | 1.70 ms |
| `analyze_cluster_inference`, 8,192 H100, Llama-3-70B, default workload | 59.03 ms | 4.18 ms |
| `analyze_adaptive_depth_batching`, depths 1:0.999 and 32,768:0.001, batch 32 | 14.41 ms | 11.55 µs |

For a single collective, Python validation, policy lookup and report construction
are significant. A separate pinned comparison of 24 alternating pairs of
1,000 calls (five operations, ranks 2 through 8,192, varying payloads on
`h100_8gpu_ib_ndr_oversub2x`) was close: 25.47 vs 25.89 µs per call. The native
batch paths avoid building intermediate collective dictionaries during search.
