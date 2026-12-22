# Precision policy and native cost evaluation

The [recipe catalog](../proofline/config/data/precision_recipes.json) defines the candidates.
A key is `<group>-<recipe_id>`; `gemm` covers matrix products, MLPs, expert projections and
the direct convolution paths, `conv` adds eligible 3×3 implementations, `attention` and
`reduction` have their own sets, and `layer` is the set used by whole-model allocation.
Layer recipes inherit the corresponding GEMM recipe and may override individual fields.

For example, to model an observed 8% conversion cost on FP8, try a separate recipe and
compare it against the default. Place the following in a project `proofline.toml`:

```toml
[catalogs.precision_recipes.gemm-local_fp8]
extends = "gemm-fp8_e4m3_block128"
label = "FP8 with local conversion path"
quant_overhead_ratio = 0.08

[catalogs.precision_policy.search]
operator_budgets = [0.002, 0.02, 0.08]
layer_budgets = [0.001, 0.01, 0.05]
buckets = 640

[catalogs.precision_costs.gemm.shape]
m = 32
```

```python
from typing import Any
from proofline import analyze_operator_pareto

report: dict[str, Any] = analyze_operator_pareto("gemm", "h100", k=4096, n=4096)
for recipe in report["all_recipes"]:
    print(recipe["recipe_id"], recipe["t_total_us"], recipe["active_error"])
```

The same configuration is accepted as a mapping by `use_config`. Each scope owns its
compiled models and decoded recipes. Explicit dimensions and error budgets override
the catalog. The [precision policy](../proofline/config/data/precision_policy.json)
also sets precision-sensitive operation guards, activation and group-scale storage,
operand RMS calibration, and the reported cost of inter-layer casts. The
[sweep catalog](../proofline/config/data/precision_sweep.json) supplies the ordered
formats for `precision_sweep` when the caller omits `formats`.

You can also define a workload variant, instead of changing the base model:

```toml
[catalogs.precision_costs.decode]
extends = "gemm"
traffic = "copies * k * n * weight_bytes"

[catalogs.precision_costs.decode.shape]
m = 1
copies = 3
```

With this file, `proofline pareto op decode --gpu h100 --k 2048 --n 1024 --json`
estimates three reads of the projection weights while using GEMM error semantics.
The same name works in `analyze_operator_pareto("decode", ...)` and the MCP adapter.
The Python API also accepts extra declared dimensions such as `copies=2`.

## Choosing formats and CPU calibration

`PrecisionSpec()` captures the fields of `catalogs.precision_policy.spec`
when constructed. Its default `fmt` inherits `defaults.analysis.dtype`.
A named sweep row overrides individual fields, and an explicit
`PrecisionSpec` is used as supplied, including a zero group size or disabled
sparsity. For example:

```toml
[catalogs.precision_policy.spec]
norm_dtype = "fp32"

[catalogs.precision_sweep.local_int4]
fmt = "int4"
group_size = 32
sparse_24 = false

[catalogs.precision_policy.search]
include_sparse = false
include_low_rank = false
verify_end_to_end_cpu = true

[catalogs.precision_probes.limits]
matrix_k = 512
```

With this configuration, `precision_sweep(model, sample, formats=["local_int4"])`
uses the target in `defaults.analysis.gpu`. A named sweep row takes precedence
over a bare format string. The speedup denominator always uses dense FP32;
the planner adds that reference internally when only quantized formats are
requested. Pareto calls use `defaults.pareto` for their target, input bounds,
error mode and seed. Operator and layer search switches live alongside the
budget grids in `precision_policy.search`. Explicit arguments override these
switches, while `empirical_rms` requires CPU measurements by definition.

The [CPU probe catalog](../proofline/config/data/precision_probes.json)
separates the sampled tensor sizes (`limits`), data generation and numerical
floors (`sampling`), sensitivity and overflow thresholds (`calibration`) and
quantization grids (`formats`). A larger `matrix_k` lets the CPU reference
sample a longer reduction; the latency model still prices the requested
full workload. Floating-point operand aliases use the shared
[binary formats](../proofline/config/data/fp_formats.json), independently of
the hardware throughput key `compute_dtype`.

## Kernel contract

Each [cost model](../proofline/config/data/precision_costs.json) compiles five
[expressions](expressions.md): `work` in FLOPs, `traffic` in bytes, `special` in
special-function operations, `steps` in serial launches, and `throughput` in FLOP/s.
Names come from the operation's `shape` and a recipe frame:

- `weight_bytes`, `act_bytes`, `out_bytes`, `kv_bytes`: effective bytes per element.
- `rank`: truncated rank, zero for the direct path. `winograd_2`, `winograd_4`
  and `fp16_accum` are indicators.
- `peak` is the selected format's effective throughput on the device; `scalar_peak`
  is its FP32 rate.

Separately, `accumulator_tile` determines effective accumulation depth. The
`variance` expression combines `weight_rms`, `act_rms`, `accum_rms`, the FP32
unit roundoff `sfu_u` (zero for ordinary math), and `kv_only` to estimate
squared relative error. The numerical reference `family` governs how CPU
verification and overflow checks are performed.

For example, a custom traffic estimate that includes materialization of an intermediate
may use `traffic = "batch*m*(k*act_bytes + 3*n*out_bytes) + k*n*weight_bytes"` under
`[catalogs.precision_costs.gemm]`. Such an override changes the performance model;
it does not change the tensor implementation or validate numerical equivalence.

The [rounding evidence adapter](../proofline/discovery/accuracy_model.py) evaluates
each distinct bound query once within an operator study. A recipe that needs the
same reference format, accumulation and operand range reuses the result. The
[native noise model](../cpp/include/proofline/transformation/precision_noise.hpp)
applies the variance tape, operand outlier amplification, algebraic conditioning
and sparse/low-rank truncation to the batch. Its statistical envelope and the
original rounding evidence have distinct meanings.

The [C++ kernel](../cpp/src/transformation/precision.cpp) evaluates all recipe frames together,
selects the maximum resource time, and applies the configured conversion overhead.
The [precision selection application](../cpp/include/proofline/transformation/precision_selection.hpp)
receives a latency and optional active error for every recipe. An absent error marks a
cliff. It filters those rows, preserves the first recipe on exact ties, and answers
the whole budget vector by searching the same frontier used for presentation. The
FP32 DAG sweep separately batches
formats against a single lowering of the traced graph, retaining the relative tiled
traffic multiplier while scaling activation and parameter bytes independently.

The whole-model solver measures candidate errors with CPU tensor operations. Its
multiple-choice knapsack problem uses **one candidate per layer** with cumulative
weighted error constrained by the user budget. The native solver keeps the fastest
state for each rounded error bucket and checks the unrounded accumulated error against
the budget (relative tolerance 1e-12). Buckets bound search resolution: the resulting
allocation is a proposal, not a proof of global optimality. The native session
charges boundary casts after the knapsack solve and can request verification of the
composed assignment on the real CPU module. Unlike [cross-layer bit-budget allocation](https://openreview.net/pdf?id=zacNmuCMI5),
this planner optimizes modeled latency under an error budget. The batch interface
amortizes [pybind11 STL conversion](https://pybind11.readthedocs.io/en/stable/advanced/cast/stl.html)
across all budgets; the native search stores predecessor links rather than copying
paths at each candidate transition.

## Host feedback and decision ownership (2026-12-22)

The [PyTorch adapter](../proofline/discovery/accuracy_pareto.py) owns live modules,
weights, inputs and per-trial metrics. It submits calibrated rows once per model.
One row represents a shared layer with costs aggregated over its calls. The
[native session](../cpp/src/transformation/precision_selection.cpp) owns the search:

1. Construct uniform assignments for recipes available on every layer. Compare
   them using the published six-significant-digit effective error and latency in
   microseconds rounded to four decimal places, preserving historical tie order.
2. Try the mixed assignment for each budget. A measured uniform baseline can
   also satisfy a budget when the additive error model finds no candidate.
3. If enabled, tighten failed trials by moving one layer toward lower error.
   The next move has the largest estimated error drop per added microsecond
   among the nearest strictly more accurate options at each layer.
4. Compare the total including casts with the best admissible uniform baseline.
   When switching back to that baseline, replay the actual returned assignment.
   Final feasibility uses the unrounded measured RMS when verification is enabled.

The same session is usable directly in C++ without PyTorch. With verification
disabled the constructor completes the study. Otherwise, `pending()` returns the
session-local trial ID and original option index per layer; `observe(id, rms)`
accepts one matching observation (`std::nullopt` for overflow). Once complete,
`uniforms()` and `allocations()` retain the IDs needed to recover the detailed
observations. See the [cast and overflow scenarios](../cpp/tests/transformation/precision_selection.cpp).
This separates host measurements from the policy for using them, much as
[HAWQ-V3](https://proceedings.mlr.press/v139/yao21a.html) separates precision
selection and deployment, but retains Proofline's bucketed objective and empirical
feedback protocol rather than solving an integer linear program.

**Replay (2026-12-22).** Against the pre-refactor 2.2.0 CPython 3.13 Linux wheel,
`analyze_operator_pareto("gemm", "h100", m=128, k=4096, n=1024)` evaluated
21 recipes with 3 distinct rounding queries instead of 20 calls. Median warm
process CPU time on one pinned vCPU was 3.58 ms vs 6.53 ms per invocation
(nine batches of 30, CPython 3.13.5, GCC 14 integration build with -O1; this
is a host-side observation, not GPU timing). Against the 6b2409a checkout,
39 full JSON reports matched: all nine built-in families under typical,
worst-case and empirical RMS modes, and twelve CPU module runs with 1/3/7
linear-ReLU layers of width 20, input [8,20], seed 55, covering verification,
tightening and casting switches.

## Focused differential run (2026-12-22)

Compared with revision `29fd769` on Linux x86-64, CPython 3.13.5, GCC 14 Release,
H100 as a modeled device. These are **host solver times**, including argument
lowering and Python report assembly for the sweep, excluding tracing, CPU tensor
calibration, and import. Warm medians of seven `timeit` calls on a shared host:
the nine-format sweep took 0.87 ms vs 74.0 ms; allocation over five budgets took
7.38 ms vs 1328 ms. A separate integrated run took 1.88 ms and 8.78 ms respectively;
absolute timings vary with system load. The complete comparison matched the original
records for all nine default operator families, all nine sweep reports and all five
layer assignments.

- Sweep: 512 FP32 DAG nodes cycling through matrix multiplication, layer norm,
  matrix multiplication with bias and residual add. Matrix costs use
  `M=128, K=4096, N=1024`, `2*M*K*N` FLOPs, `4*(M*K+N*K+M*N)` bytes. Norm and add
  each use `M*K` FLOPs and `8*M*K` bytes. Tiled traffic is 1.25× base traffic.
  The trace is reused across calls.
- Allocation: 96 layers, 10 candidates per layer; with `r=random.Random(117)`,
  in layer order, each candidate index `j=0..9` uses error
  `j*r.uniform(.001,.002)` and latency `(11-j)*r.uniform(1,2)` microseconds.
  Budgets `[.01,.05,.1,.25,.5]`, 320 buckets. The baseline uses one call
  per budget and the native interface accepts all budgets at once.
