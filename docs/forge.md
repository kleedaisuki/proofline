# Compiler launch and tuning policies

The compiler lowers user policy to numeric problems. The same
[native mechanisms](../cpp/include/proofline/launch.hpp) handle the CLI,
MCP and Python API. The C++ layer receives rates, costs, numeric search bounds
and samples, never device names or Python callbacks.

## Native launch application

The [dispatch service](../cpp/include/proofline/kernels/dispatch.hpp) receives
a resolved launch target and calibration policy. `plan_launch` owns the six
execution regimes, including capture and synchronization eligibility, the
shared-memory and register union of a persistent kernel, and the return on
launch versus inner-kernel optimization. It ranks feasible estimates at the
published nanosecond resolution in protocol order. `compare_stacks` compares
host/backend implementations of the same chain, respecting static-shape,
CPU and dependent-launch restrictions. Its stable order indexes the input
catalog, including infeasible rows. The [adapter](../proofline/compiler/forge/launches.py)
supplies names, diagnostics and source snippets; it reuses the native stack
catalog within one configuration snapshot.

Initial replay preparation and steady-state launch are different costs.
[CUDA Graphs](https://developer.nvidia.com/blog/getting-started-with-cuda-graphs/)
amortize dispatch across a kernel sequence. The launch comparison estimates
the repeated chain only; it excludes compilation, capture and data transfers.

## Override a host, backend and search domain

Save this as `launch.toml`:

```toml
[catalogs.launch_hosts.static_ffi]
extends = "cpp_aot"
extra_us = 0.125

[catalogs.launch_backends.custom]
extends = "cuda_cpp_cute"
compute = 0.8
memory = 0.74

[catalogs.launch_policy.default]
triton_python_wrapper_us = 42.0
group_descriptor_us = 1.8
pdl_archs = []

[catalogs.tuning.default]
register_cliffs = [160, 100, 96, 72]
tiles = [32, 64, 128]
attention_tiles = [32, 64]
stages = [1, 2, 4]
warps = [2, 4, 8]
split_k = [1, 2, 4]
regularization = 0.01
factor_bounds = [0.0, 6.0]
```

```bash
proofline --config launch.toml forge launch --gpu h100 --exec-us 1 --kernels 1 --json
```

In the six-regime launch plan, the first regime has 42 µs of exposed overhead
and the PDL regime is disabled. A direct keyword such as
`triton_python_wrapper_us=48` overrides the corresponding catalog setting.
For comparing additional host and device implementations use:

```python
from proofline import compare_host_device_stacks
from proofline.config import use_config

with use_config("launch.toml"):
    report = compare_host_device_stacks(
        4.0, "h100", num_kernels_in_chain=5, stacks=[("static_ffi", "custom")]
    )
    print(report["recommended_stack"])
```

At the H100 preset's 1 µs graph step this predicts
`5 × (1 + 0.125 + 4 / 0.8) = 30.625 µs`. The shipped `HOST_LANGS` and
`DEVICE_BACKENDS` tuples retain their original meaning; omitting `stacks`
uses the Cartesian product of the current catalogs, including new rows.
Host timing selects eager or graph dispatch, then optional extra time and a
static-shape factor. CPU implementations use host CPU dispatch instead.
Device efficiency depends on compute vs. memory binding and optionally PDL.
These are estimates; local measurements should inform overrides since graph
replay can vary with GPU, toolkit and chain structure
([NVIDIA graph launch measurements](https://developer.nvidia.com/blog/constant-time-launch-for-straight-line-cuda-graphs-and-other-performance-enhancements/)).

## Choosing an operator portfolio

The [native selector](../cpp/include/proofline/kernels/portfolio.hpp) receives
one batch of candidates, their configuration signatures and the target's
occupancy limits. Only feasible candidates claim a signature. A constrained
precision search reserves slots for error-feasible recipes, then returns all
retained candidates in predicted time, shared memory and input order. Source
text and launch metadata stay with the caller; decisions refer to input rows.
The [timing models](../cpp/include/proofline/kernels/timing_features.hpp)
decompose each family into compute, DRAM, cache and launch microseconds.
For alternative GEMM schedules the same allocation model prices occupancy
before applying wave, pipeline and spill penalties. Neighbor trials reuse
the selector with calibrated times.

## Ownership and measurement

The Python API and command frontends read the same effective settings at each
invocation. Explicit arguments take precedence. For example:

```toml
[defaults.forge]
gpu = "v100"
fx_gpu = "h100"
stack_gpu = "a100"
kernels = 4
rows = 24
steps = 6
hidden = 512

[defaults.autoopt]
gpu = "a100"
dtype = "fp16"
target_eff = 0.94
max_rounds = 7
patience = 4
batch_size = 1
harness_iters = 26
l2_flush_mb = 0
```

The independent `fx_gpu` and `stack_gpu` preserve the historical target for
FX lowering and host comparisons. For attention, an omitted KV-head count
uses the `kv_heads` default, while an explicit Python `num_kv_heads=None`
retains the solver's multi-head behavior. New sessions persist resolved
family dimensions with their device and stopping criteria. Sessions created
before workload defaults were configurable recover omitted dimensions from the
packaged defaults, so a change of project does not alter a saved workload.

- [Launch](../cpp/include/proofline/kernels/dispatch.hpp) owns regime eligibility
  and priority. The chain evaluator computes all exposed costs in one call; each
  boundary contributes `max(step, recurring_dispatch - body) + drain`.
- [Lowering](../proofline/compiler/lowering) translates FX patterns into typed
  requests and renders kernel and module source.
- [Native tuning](../cpp/include/proofline/kernels/tuning.hpp) owns proposals,
  promotion and the decision between median and four-factor calibration. Ladder
  order controls neighboring proposals. The JSON checkpoint pins the tuning
  catalog, including ladder values and solver parameters. Use the same launch
  configuration when resuming. A standalone calibrator captures
  its bounds and convergence criteria at construction and persists them in
  `to_dict()`. C++ prices GEMM neighbors and fits
  `max(a·compute, b·DRAM + c·L2) + d·dispatch` by coordinate descent. Each
  one-coordinate problem scans the breakpoints of a piecewise quadratic;
  convergence is a tolerance test, not a global optimality certificate.
  See [Wright, Coordinate Descent Algorithms](https://arxiv.org/abs/1502.04759).
  Cross-validation holds out each row in turn inside a single GIL-free call.

On 2026-12-22, Linux x86-64, CPython 3.13.5, GCC 14 Release, the old
`29fd769` and native implementations produced matching numeric decisions for
105 launch plans, 3,150 stack rows and 24 calibration fits. A five-call median
for 48-sample leave-one-out was 2,045.5 ms in the original Python solver;
three native runs gave medians from 22.7 to 36.7 ms (shared development
machine). Both reported 1.63% MAPE. This measures solver CPU time. Reproduce
the synthetic calibration workload in each checkout:

```python
import random
from statistics import median
from timeit import repeat
from proofline import MultiFactorCalibrator

rng = random.Random(137)
for _ in range(105):  # preceding launch-plan static/dynamic shape choices
    rng.choice((True, False))
cal = MultiFactorCalibrator()
for _ in range(24):
    samples = []
    for _ in range(48):
        x = [rng.uniform(1, 75), rng.uniform(1, 36), rng.uniform(0, 20), rng.uniform(1, 12)]
        y = max(1.3*x[0], 1.6*x[1] + x[2]) + 1.13*x[3] + rng.uniform(0, 3)
        samples.append((x, y))
    cal.fit(samples)
print(median(repeat(lambda: cal.loo_mape(samples), repeat=5, number=1)))
```

The synthetic data checks portability and relative execution cost, not GPU
prediction accuracy. See [policy journeys](../tests/compiler/test_launch_policy.py)
for catalog isolation, invalid ladder diagnostics and factor recovery.

## Keyed tuning sessions

As of 2026-12-22, a host can execute a whole worker batch with one checkpoint
commit. The design separates candidate ranking from execution, as in the
[Optuna ask-and-tell interface](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.study.Study.html).
It uses [model-guided neighborhood search](https://www.usenix.org/conference/osdi20/presentation/zheng)
with Proofline's calibrated analytical estimates, rather than a learned tree model.

```bash
proofline autoopt init --state gemm.json --family gemm --gpu h100 --max-rounds 12
proofline autoopt next --state gemm.json --batch-size 3 --json
proofline autoopt harness --state gemm.json --out measure.py
proofline autoopt observe --state gemm.json --observations results.json --json
```

The same `next` and `observe` actions are available via `proofline_autoopt` on
MCP. Each proposed candidate includes a `trial_key` with session ID, candidate
ID and implementation revision. The revision identifies the workload,
target, dtype, backend, configuration and source. Bind an implementation
matching that candidate; the harness times callables supplied by the worker.
Pass `trial_key=trial["trial_key"]` to `measure.benchmark_candidate` and write
a JSON array of those returned objects to `results.json` (or use `-` for stdin).
A minimal observation contains `trial_key`, `measured_us` and `parity_passed`.
Optional fields include `max_abs_diff`, `ptx_source`, `ptxas_log`, `sass_dump`,
`ncu_csv`, `bench_report` and `error_report`.

```python
from proofline import OperatorOptSession

session = OperatorOptSession.load("gemm.json")
trials = session.next_batch(3)
# run_on_worker returns a keyed observation as described above.
observations = [run_on_worker(trial) for trial in trials]
if observations:
    result = session.observe(observations)
    print(result["accepted"], result["status"]["stop_status"])
```

Use one coordinator per state file and fan out its batch to workers.
Proposals are repeatable reads rather than exclusive reservations. Commit
observations in the intended order: promotion, patience and mutation IDs
follow acceptance order. The original `propose` remains an exploratory
preview. `next` also honors the stop condition and remaining budget.
In-flight measurements can complete after the stopping decision.
`record_trial` retains strict single-record behavior. `observe` acknowledges
matching retries with their original round, including after reload. A
conflicting measurement, different evidence or stale identity rejects
the whole batch before the state file changes. Pre-keyed session files
acquire an identity on first proposal or successful update.

The [session](../cpp/include/proofline/kernels/tuning.hpp) consumes native
candidates and observations only. Replay an accepted observation log to
restore it. The [JSON adapter](../proofline/compiler/tuning/observations.py)
uses the saved forecast and outstanding candidates as a read projection;
requesting a batch avoids recomputing leave-one-out fits for prior trials.
[Refinement](../cpp/include/proofline/kernels/refinement.hpp) orders PTX,
numerical, launch and microarchitecture findings and emits explicit schedule
moves. The adapter maps those decisions to source and report messages.
Parity failures from diagnostics override an optimistic worker flag;
failed trials never win. See the [native replay](../cpp/tests/kernels/tuning.cpp)
and [transport and checkpoint scenarios](../tests/compiler/test_tuning_dispatch.py).

## Kernel applicability and launch geometry

The [native kernel contract](../cpp/include/proofline/kernels/codegen.hpp)
separates *can this region run?* from the transformation planner's *which
regions are worth specializing?* The frontend supplies typed operand facts
and opcode/literal projections. The resulting guard records numerical
eligibility, target capability, indexing limits and inclusive launch buckets.
The standalone dispatch adapter checks live tensor facts and reads the
same buckets used for fixed shapes. Pointwise kernels bucket by element
count, reductions by row width, and products by flattened left-hand rows
when the right operand is shared. A bucket is a launch choice, not a
prediction of measured speed.

The single-block row specialization follows the [masked power-of-two
tile](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)
pattern for widths through 8192; the older FX row emitter uses the same
geometry through 4096 and handles larger widths in two passes. FX product
emission reads the typed native GEMM winner directly. Its configured
launch fallback, FP8 scale-column ownership and schedule are resolved before
rendering. Repeated projections reuse immutable launches scoped to the
configuration that supplied the ISA and search policy.
