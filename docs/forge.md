# Compiler launch and tuning policies

The compiler lowers user policy to numeric problems. The same
[native mechanisms](../cpp/include/proofline/launch.hpp) handle the CLI,
MCP and Python API. The C++ layer receives rates, costs, numeric search bounds
and samples, never device names or Python callbacks.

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

- [Forge](../proofline/compiler/forge) owns eligibility (shape, synchronization,
  registers and shared memory), priorities, report rendering and code emitters.
  The native chain evaluator computes exposed costs for every candidate in one
  call; each boundary contributes `max(step, recurring_dispatch - body) + drain`.
- [Lowering](../proofline/compiler/lowering) separates FX patterns, partitioning,
  mixed precision, kernel and module emitters, traffic estimation and CPU parity.
- [Tuning](../proofline/compiler/tuning) owns proposals, parity, persistence and
  the decision between median and four-factor calibration. Ladder order controls
  neighboring proposals. Launch and tuning configuration is read from the active
  snapshot; use the same file when resuming an experiment. A calibrator captures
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
