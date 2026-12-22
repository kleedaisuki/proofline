# Configurable tiling and schedule search

Use the [schedule catalog](../proofline/config/data/schedules.json) for GEMM and spatial tiling, the [non-GEMM catalog](non-gemm.md) for attention, grouped experts and row reductions, and the [layout catalog](layout.md) for address and bank policy. These data files supply the defaults. An [overlay](configuration.md) changes the search space or calibration for one application without rebuilding the kernel.

## Try a different question

A skinny projection on a memory-constrained device may favor a zero-workspace launch. Save this as `study.toml`:

```toml
version = 1

[catalogs.schedules.skinny]
extends = "gemm"
tiles = [[16, 32], [32, 32]]
block_k = [16]
warps = [4]
async_stages = [1]
modes = ["data_parallel", "split_k_two_stage"]
split_k = [2]
ranking = ["workspace", "latency"]
```

```bash
proofline --config study.toml schedule gemm --m 64 --n 128 --k 512 \
  --policy skinny --gpu h100 --top-k 1 --z3 --json
```

The two tiles and two decomposition modes form four feasible points. The report displays the best data-parallel point and an alternative Split-K point. `--top-k` restricts the display only. The same policy is available to the Python application:

```python
from typing import Any
from proofline import solve_gemm_schedule, use_config

with use_config("study.toml"):
    plan: dict[str, Any] = solve_gemm_schedule(
        64, 128, 512, device="h100", policy="skinny", top_k=1
    )
```

An override on `[catalogs.schedules.gemm]` changes the default for all consumers in that configuration, including kernel synthesis and graph planning. Use a named child for a local experiment. The solver caches the numerical search per configuration and problem, independently of target labels and epilogue annotations. Reports own their mutable containers.

### Supply the experiment once

The four direct Python planners, the CLI and the MCP schedule tool resolve omitted workload and admission arguments from [the same settings](../proofline/scheduling/defaults.py). For example, append the following to `study.toml`:

```toml
[defaults.schedule]
gpu = "h100"
gemm_policy = "skinny"
m = 64
n = 128
k = 512
top_k = 1
max_regs = 96
heads = 8
mla_rank = 64
mla_rope_dim = 32
```

In `with use_config("study.toml"):`, calling `solve_gemm_schedule()` selects the named grid and dimensions; `solve_gemm_schedule(m=256, top_k=2)` overrides only those two values. `solve_attention_schedule()` uses the 96-wide absorbed MLA query. Explicit `mla_kv_lora_rank=None` requests ordinary attention; `num_kv_heads=None` and `v_head_dim=None` derive dimensions from the supplied query instead of inheriting experiment-specific values. Explicit `kv_dtype=None` and `weight_dtype=None` likewise use the activation format. This distinction keeps model-derived dimensions authoritative when reusing the planner in a compiler.

The GEMM certificate reads the same problem, family policy and register cap, with a separate minimum occupancy threshold (`proof_min_occupancy_pct` in the GEMM policy, overridden by Python's `min_occupancy_pct`). Spatial planning keeps its own register cap in the selected spatial policy because its input comes from graph halo callbacks, not a dense GEMM. [Cross-interface examples](../tests/scheduling/test_schedule_defaults.py) compare the complete reports under one snapshot.

### Domain fields

- `tiles` gives explicit pairs rather than a Cartesian product of M and N. The caller's order resolves exact ties. K tiles must be divisible by the effective instruction's K atom. An incompatible list admits zero candidates.
- `modes` selects decomposition protocols, not just cost multipliers. Specialization also requires suitable ISA features and producer/consumer resources. The `allow_*` keyword arguments can further restrict a recommendation.
- `ranking` is lexicographic: minimize `latency` (unrounded microseconds) and `workspace` (bytes); maximize `occupancy` (unrounded percent) and `wave` (legacy four-place utilization). The latency certificate separately tests the entire hardware-legal domain under its occupancy and latency requirements. It minimizes latency and then maximizes occupancy, even if the preferred operating point optimizes a different objective.
- The area efficiency table uses inclusive upper bounds; the K-row table uses exclusive byte thresholds. Larger values outside the tables run at unit efficiency. The L2 policy supplies the groups, wave budget, effective capacity, workspace threshold, and fallback bandwidth ratio. An absent L2 budget gives zero reuse.
- `[catalogs.schedules.spatial]` controls halo tile shapes, channel widths, warp counts, and bandwidth/occupancy priors. An application can extend this row and pass `policy="..."` to `solve_2d_tile_pareto`.

## Kernel contracts

[GemmPlanner](../cpp/include/proofline/kernels/gemm_search.hpp) prepares a
typed target, search policy and bank policy once per hardware/precision
combination. [The Python adapter](../proofline/scheduling/gemm_domain.py)
projects the resolved capability profile and scoped catalog; it retains
report labels and the exact device snapshot. The native planner owns
instruction alignment, shared-memory permutation and bank audits, legal
launch strategies, masked tile retention and reference tiles. A request
binds dimensions, register budget, allowed decompositions and selection
mode. The same planner supplies both code generation and the user API.
Search returns a typed ranking and optional dominance witness, so the emitter
can inspect a tile directly without rendering a report. The [binding](../cpp/python/kernels/gemm_search.cpp)
releases the GIL during preparation and batch search.

- [Triton-style grouped launch order](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html) has at most two partial groups and a contiguous middle in one wave. Counting distinct row and column tiles takes constant time per sampled wave, including the last short group.
- [Stream-K](https://arxiv.org/abs/2301.03598) partitions the linear K-iteration space rather than output tiles. Each boundary inside a tile contributes exactly one fixup buffer. Aligned boundaries contribute none. Split-K instead writes a complete FP32 workspace in its first stage and writes the output in the reduction stage.
- For recommendations, each (M tile, N tile, mode, split) signature retains its best launch while the engine enumerates K, stages and warps. Equal costs retain the original winning row's ordinal. Storage scales with displayed signatures, not the full product. For [certificates](../proofline/scheduling/certificate.py) the engine returns every feasible row before presentation filtering; Z3 uses the exact binary64 ratios.
- [Spatial planning](../proofline/scheduling/spatial.py) asks the graph for the halo and register estimate once per distinct clipped footprint. The kernel checks [occupancy](../cpp/include/proofline/occupancy.hpp), scores the full grid, and computes the [Pareto frontier](../cpp/include/proofline/pareto.hpp) over latency, halo ratio and negative occupancy. The graph's per-node coordinate maps remain in Python.

## Standalone C++ clients

The [native catalog adapter](../cpp/include/proofline/kernels/kernel_catalog.hpp)
binds the installed resource, schedule, launch and layout defaults at build
time. A single planner can be shared across independent shapes and threads.

```cpp
#include <proofline/kernels/kernel_catalog.hpp>

int main() {
    const auto& target = proofline::resources::builtin_target("h100");
    const auto planner = proofline::kernels::builtin_gemm(target, "bf16");
    const proofline::kernels::GemmRequest work{
        .m = 192, .n = 2304, .k = 5120, .batch = 1, .max_registers = 255, .top_k = 3
    };
    const auto execution = planner.search(work);
    const auto launch = proofline::kernels::builtin_launch(target, {.kernel_us = 1.0, .count = 5});
    return execution.ranking.selected && launch.recommended().wall_us > 0 ? 0 : 1;
}
```

`execution.ranking.candidates` lists the shortlist followed by representatives
of alternative strategies. An empty set indicates that the declared domain has
no feasible point. `planner.feasibility(work, constraints)` always evaluates
the full legal domain; the caller supplies the lower bound and target
(in microseconds) and the minimum occupancy (percent). Native selection
prioritizes latency then occupancy. The Z3 adapter uses the same full
enumeration, materializing only the schedule of its selected witness.

## Domain migration checks (2026-12-22, baseline 6b2409a)

Linux x86-64, CPython 3.13.5, GCC 14.2 development build. Compared the
standalone preset integration against the same checkout's Python adapter on
38 target records × 8 formats (FP32, FP16, BF16, FP8, INT8, TF32, W4A16 and
the float16 alias) × three shapes M={1,192,4096}, N=2304, K=5120. With
batch=1, top_k=3 and a 255-register cap, all 912 results matched on attempts,
feasible count, winning tile M/N/K, warps, stages, split and three-decimal
latency. The five-kernel launch estimate at one microsecond per kernel
also matched. [SDK regression](../cpp/tests/kernels/kernel_catalog.cpp).

Avoiding a complete Python report per candidate matters for exhaustive
feasibility. Within the same development build (-O1), changing only the
proof path from the previous report-based adapter to the native witness,
all 120 static-fallback reports matched (Z3 absent). Median CPU time per
call after warming the first six requests went from 49.00 to 1.16 ms.
For request i=0…119, use M=16+7i, N=2304, K=5120, BF16, minimum occupancy
25(i mod 3) percent. Cycle H100, V100, B200, measured RTX 5090, A100,
CPU AVX-512, with targets respectively unrestricted, nextafter(1,0),
10, 40, 1, 100 µs. This measures host-side enumeration and report
materialization; symbolic solving is separate.

## Earlier comparison (2026-12-22)

[Independent native oracles](../cpp/tests/kernels/schedule.cpp) enumerate work owners and address sets explicitly, and compare the compact top-K selector with a complete stable sort. [Python journeys](../tests/scheduling/test_gemm_native.py) exercise a TOML overlay through CLI, Python and Z3, invalid policy diagnostics, concurrent cache isolation, caller mutations, and spatial provenance.

Against checkout `29fd769`, all 104 default reports in a mixed CPU sweep matched after sorted-key JSON serialization. On the same Linux x86-64 QEMU host with CPython 3.13.5 and GCC 14 Release, the median CPU cost per sweep changed from **1,191.74 ms to 61.12 ms**. This measures the host planner, not the proposed GPU kernels. See the [benchmark driver](performance.md) for paired CLI, GEMM cache-hit and changing-shape measurements.

Mixed sweep protocol: warm the API once, then measure seven sweeps with `time.process_time()`, clearing the final GEMM plan cache before each sweep and retaining reusable architecture and numerical data. Devices: H100, measured RTX 5090, A100, B200, MI355X, CPU AVX-512, V100 and Apple M4 Pro.

- GEMMs in order (M,N,K): (1,1,1), (17,63,255), (128,4096,4096), (192,2304,5120), (4096,14336,4096), (1,16384,8256), (4096,4096,16384), (512,513,128), (256,1024,128), (5,63,1). With zero-based index i, cycle BF16, FP16, FP8, INT8, FP32 and TF32, set batch to 1+i%3 and top-K to 1+i%4. Enable Stream-K and SiLU epilogue for odd i, Split-K when i%3 is nonzero.
- Spatial (H,W,C): (1024,1024,32), (128,128,64), (9,17,7). Batch 2, three buffers, two bytes per element. A radius-two halo on both axes gives ratio r=(h+4)(w+4)/(hw), register estimate 46 and effective work 2e9 × r.
