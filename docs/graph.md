# Graph capture, cost plans, and evidence

The [configuration loader](configuration.md) supplies assumptions, operation
recipes and device rates. The torch frontend runs a model to discover tensor
shapes, dependencies, storage identity and gradient participation. The
[analytical frontend](../proofline/graph/analytical.py) gets the same facts
from data. Both produce editable [ComputeDAG](../proofline/graph/ir.py)
objects. The [C++ graph plan](../cpp/include/proofline/graph.hpp) snapshots
only numerical costs; the Python frontend retains names, tensors and optional
proof inputs. There is no PyTorch dependency in the analytical frontend.

## Replay a model

```python
from typing import Any
from torch import nn
from proofline import (
    CompiledDAG, GPU_PRESETS, PartialTrace, Phase, compile_dag,
    report_from_dag, trace_torch_module,
)
from proofline.graph.trace import TraceResult

model: nn.Module = nn.Sequential(nn.Linear(512, 2048), nn.GELU(), nn.Linear(2048, 512))
trace: TraceResult = trace_torch_module(model, (8, 256, 512), dtype="bf16")
if isinstance(trace, PartialTrace):
    raise RuntimeError(trace.error)

plan: CompiledDAG = compile_dag(trace)
reports: list[dict[str, Any]] = plan.sweep(
    [GPU_PRESETS["h100"], GPU_PRESETS["h200"]], Phase.FORWARD
)
print([(r["device"], r["binding"], r["T_abs_floor_us"]) for r in reports])
print(plan.estimate(GPU_PRESETS["h100"], "train_remat").floor)  # seconds
print(report_from_dag(trace, GPU_PRESETS["h100"])["T_stage_fwd_us"])
```

The first two queries price a fixed graph. The third replays its captured
stage summary, including parameter reuse. A plan survives changes to the
Python graph and can be evaluated concurrently. The pybind boundary copies
costs before [releasing the GIL](https://pybind11.readthedocs.io/en/stable/advanced/misc.html#global-interpreter-lock-gil).
This split follows the instantiate/replay pattern of
[CUDA Graphs](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html);
the calculations themselves run on the CPU.

Changing the device in a sweep changes rates and per-step latency. Recreate
the graph for each device when varying the *assumed tile-memory budget*
used to derive the per-operator tiled I/O, or when changing shapes, work
conventions or trace assumptions. A compiled graph is a cost snapshot, not
a mutable reference to configuration files. It retains the precision-to-rate
policy used at compilation, even across nested configuration scopes or threads.
`report_from_dag` can change
storage formats sharing the same trace dtype. It uses captured stage data;
use `compile_dag` for newly constructed or rewritten IR.

### Execution dtype and storage

The [meta frontend](../proofline/graph/meta_inputs.py) preserves strides and
storage offsets on strided examples and weights. For packed formats the
arithmetic representation can differ from the requested format. The
[projection](../cpp/include/proofline/storage.hpp) is shared by the graph
and stage estimators: scale parameter reads by the requested weight width,
and other traffic by the activation width. This is a linear traffic model,
not a packed-kernel simulator. The certificate uses the projected graph and
its negotiated throughput; its `trace_dtype` records the execution proxy.
Stage and graph bounds may still differ because the graph accounts for
critical chains and tiling and the stage estimate models different fusion.

For example, one token through a 4,096 × 4,096 bias-free W4A16 layer has
`4096² × 0.5 + 2 × 4096 × 2 = 8,404,992` boundary bytes. On the built-in H100
that produces a 2.509 µs modeled floor in both views. The meta trace uses FP16:

```bash
proofline check 'torch.nn:Linear(4096,4096,bias=False)' --gpu h100 --input 1,4096 --dtype w4a16 --formal-z3 --json
```

### Execution phases

| Phase | Costs |
|---|---|
| `forward` (`fwd`) | Forward work, boundary traffic, tiled I/O, longest dependency path |
| `train_store` (`train`, `both`) | Forward plus reverse work and stored-activation traffic |
| `train_remat` | Per-node minimum of save/reload time and recomputation time, plus reverse work |

Both DAG evaluation and the Z3 encoder consume [Phase](../proofline/graph/phase.py).
Training assumes a barrier between the forward and reverse passes. Longest
forward and activation-gradient paths may differ. The native kernel computes
both in one topological pass: reversing all edges preserves path weights.
The parameter-gradient tail can overlap activation gradients. Sparse node
IDs and reordered graphs use the [shared topology resolver](../cpp/include/proofline/topology.hpp).
Local rematerialization models an independent save/recompute decision for each
eligible node. A global memory-budgeted schedule such as
[Checkmate](https://proceedings.mlsys.org/paper_files/paper/2020/file/0b816ae8f06f8dd3543dc3d9ef196cab-Paper.pdf)
answers a different question.

### Completion and assumptions

`CompleteTrace.graph` is available for compilation. `PartialTrace.prefix` and
`PartialTrace.error` support investigation of unsupported operations. A partial
prefix cannot be compiled or formally certified. The compatibility API
`analyze` retains existing metrics for diagnostics and exposes `ok`, `error`,
`trace_status`, `trace_assumptions` and `runtime_caveats`. A successful trace can
still depend on placeholder scalar values, assumed mask density or inferred
custom operations. See [trace-policy](trace-policy.md) for executable examples.

Generated Triton kernels can expose a launch signature without Python source.
In that case the [interceptor](../proofline/graph/auto_custom.py) estimates
one ALU operation per output element (at least one per launch), counts the
deduplicated tensor transfers and records `triton_signature_synthesis` in
`auto_inferred_ops`. This estimate supports exploratory comparisons; a formal
certificate requires an explicit `CustomOpSpec` or a traceable implementation.

For example, the following TOML controls the stage estimator and diagnostic
bottleneck labels separately:

```toml
[defaults.graph]
sram_binding_ratio = 1.01
sdpa_backward_ratio = 2.5

[defaults.stages]
recurrent_l2_fraction = 0.85
backward_work_ratio = 2.0
backward_traffic_ratio = 2.0
```

The SRAM ratio only changes the diagnostic label near a tie. The floor uses
the full tiled requirement. `T_stage_l2_recurrent_us` models cached repeated
parameter reads; `phase_report` asks whether the whole working set fits in L2.
Memory hierarchy ceilings are distinct (see
[Nsight Compute](https://docs.nvidia.com/nsight-compute/ComputeTriage/)).
Hot fractions and stage ratios are configurable model assumptions.

## Define a new graph family

An entry in [graph_ops](../proofline/config/data/graph_ops.json) can describe
either an aggregate cost (`let.work`, `let.traffic`, optional `let.steps`) or
an explicit graph. The following example defines two parallel branches,
a repeated refinement and a join. Save as `branches.toml`:

```toml
[catalogs.graph_ops.branches]
parameters = { rows = 128, width = 256, iterations = 2 }
let = { n = "rows*width", input_bytes = "n*element_bytes", output_bytes = "input_bytes" }
stages = [
  { kind = "project", W_fwd = "3*n", Q_fwd = "2*input_bytes" },
  { kind = "shortcut", W_fwd = "n", Q_fwd = "input_bytes" },
  { kind = "refine", repeat = "iterations", after = ["project"], W_fwd = "n*(i+1)", Q_fwd = "2*input_bytes", W_bwd_dx = "2*W_fwd" },
  { kind = "join", after = ["shortcut", "refine"], W_fwd = "n", Q_fwd = "3*input_bytes" }
]
```

```python
from proofline import GPU_PRESETS, ComputeDAG, compile_dag, dag_from_op, use_config

with use_config("branches.toml"):
    dag: ComputeDAG = dag_from_op("branches", rows=512)
assert compile_dag(dag).estimate(GPU_PRESETS["h100"], "forward").steps == 4
```

- `parameters` provides defaults; `let` derives other values. Expressions can
  reference other variables by name, including later declarations. They are
  compiled to the [numeric VM](expressions.md). Built-in variables include
  `element_bytes`, `fast_bytes`, and `sdpa_backward_ratio`.
- `name` defaults to `kind`; `after` names predecessor stages. Omission means
  independently ready. Each repeat extends a chain, using the zero-based
  index `i`. Zero iterations preserve incoming edges. `label` accepts
  `$op`, `$i` (stage labels), and parameter or derived names.
- `W_fwd` and `Q_fwd` give FLOPs and bytes. Other numeric fields on
  `OpNode` can reference these values. `Q_hk_fwd` takes an expression or a
  native tiled I/O operation: `{gemm = ["M","N","K","B"]}` or
  `{sdpa = ["B*H","Nq","Nkv","D","causal"]}`.
- `input_bytes`, `param_bytes`, `output_bytes` describe the external boundary.
  A standalone stage with no explicit boundary counts its traffic once.
  Supply the boundary for multi-stage graphs so internal traffic is distinct.
  Backward work and bytes default to zero. Set the derivative and traffic
  fields explicitly when using a custom training model.

## Local equivalence and timing

On 2026-12-22, Linux x86-64, CPython 3.13.5, PyTorch 2.16.0+cpu, GCC 14,
single-threaded BLAS/OpenMP, compared against `29fd769`. Median process CPU
time over seven repetitions; graph construction and tracing are outside the
timed region. Measurements are host analysis time, not accelerator execution.

| Workload | Original | Native one-shot | Reusing plan or trace |
|---|---:|---:|---:|
| 24 TransformerBlock layers, 264 nodes, 15 reports (30 batches per repetition) | 18.235 ms | 8.719 ms | 0.258 ms |
| 32 tied TransformerBlock layers, 224 stages, one report (200 calls per repetition) | 550.29 µs | — | 132.81 µs |

Both use `examples.quickstart_models.TransformerBlock` at shape `(1,256,512)`
in BF16. The first runs all three phases across H100, H200, V100, calibrated
RTX 5090 and calibrated Apple M4 Pro profiles; the second replays a captured
stage summary on the calibrated RTX 5090. The comparison covered 27,750 DAG
report fields across 1,110 reports (64 seeded graph shapes, nine analytical
cases and the 24-layer model), plus 2,136 stage report values across BF16,
FP32, W4A16 and INT4. Numeric comparisons used absolute and relative tolerances
of `1e-12`. See [the integrated benchmark](performance.md) and
[native graph tests](../cpp/tests/graph.cpp) for related workloads.
