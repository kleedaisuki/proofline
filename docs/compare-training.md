# Do source checkpoints still buy memory after torch.compile?

The [training comparison](../benchmarks/community/compare_training.py)
runs the same forward, loss and backward as the
[fixed-batch training study](../benchmarks/community/README.md#results-2026-12-23).
Both compilers can choose to recompute values. The interesting quantity
for capacity is the largest allocation during the **whole step**, including
the point where backward reconstructs saved values. A smaller forward tape
alone does not settle that question.

| Route | Source | At execution |
|---|---|---|
| `original` | Author's project | Eager |
| `proofline` | Proofline training export for Torch | Eager |
| `compile` | Author's project | Default `model.compile(backend="inductor")` |
| `combined` | Proofline training export for Inductor | Default `model.compile(backend="inductor")` |
| `compile-0.5`, `compile-0` | Author's project | Inductor with the indicated experimental partition budget |

[`Module.compile`](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/nn/modules/module.py#L3045-L3054)
invokes `torch.compile` on the module call. It preserves parameter names
and the author's `last_loss` attribute. Both source routes use
`--training --semantics algebraic`, the [SM86 rates](../benchmarks/community/rtx3070ti-laptop.json),
and the original RMSNorm to isolate the checkpoint schedule. Each
export includes its own plan, project and patch. The runner applies
each patch in a clean tree and compares it with the export.

- Ordinary latency selection yields the author's program in both models.
  Byte-identical trees with the same execution policy share one timing
  slot. Thus the original and the default compiled result also represent
  their respective latency-oriented source exports.
- The `-budget` suffix uses the earlier regional cap: 70,483,968 bytes
  for Stories (one checkpoint covering two blocks), 412 MiB for the MLP
  (four single-block checkpoints). The `-memory` suffix requests the
  lowest regional peak (four and seven singletons, respectively).
- The additional native PyTorch controls set
  `torch._functorch.config.activation_memory_budget` to 0.5 or 0
  during compilation. These are ratios between a full-replay and the
  default partition, **not** byte limits. The regular Inductor routes
  keep the 2.11 default of 1.0, including its own rematerialization.
  See [PyTorch's design](https://pytorch.org/blog/activation-checkpointing-techniques/)
  and [the v2.11 partitioner](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/_functorch/partitioners.py#L2971-L3033).
  The distinction between choosing a schedule and measuring its actual
  runtime and footprint also motivates [Checkmate](https://arxiv.org/abs/1910.02653).

## CUDA results, 2026-12-23 UTC

RTX 3070 Ti Laptop, driver 572.61, PyTorch 2.11.0+cu128, Triton 3.6.0,
FP32, TF32 disabled, native extension SHA-256 prefix `4029ea79d113`.
All ten compiled training routes captured one Dynamo graph each. The two
64-round timing phases triggered zero new graphs. Every route repeated its
step peak exactly in all three isolated-process samples. Every compiled
arm also matched its isolated peak **increment** exactly on the copy
prepared for shared timing. We compared the saved SHA-256 digests with
the [whole-step study](train-programs.md) under `build/community/train-early/`:
both models' inputs, targets and all state tensors matched, as did
the twelve exported patches at their corresponding schedules.

| Route | Stories B16 T256 ms | Peak MiB | MLP 8,192 rows ms | Peak MiB |
|---|---:|---:|---:|---:|
| Author / Proofline latency | 20.311 | 159.62 | 32.774 | 754.29 |
| Default compile / combined latency | **10.694** | 134.25 | **30.074** | 738.29 |
| Proofline budget | 28.213 | 117.81 | 36.662 | 467.29 |
| Combined budget | 11.827 | 105.50 | 32.793 | 443.29 |
| Proofline minimum | 37.595 | **78.00** | 39.389 | **251.29** |
| Combined minimum | 13.027 | 82.10 | 34.580 | 259.29 |

Default compilation won unconstrained latency on both fixtures. At a
112 MiB Stories cap and 384 MiB MLP cap, the fastest fitting standard
routes were respectively combined budget and combined minimum. Compared
with default compilation, the former released 21.4% of peak allocation
for 9.3% more paired step time; the latter released 64.9% for 16.2% more.
The cap uses the observed whole-step peaks; the compiler's regional budget
is an input to constructing the candidate. Preparing the default compiled
steps in fresh processes took 17.18 and 7.77 s respectively, with other
compilation workers active. The paired warm clocks ran exclusively.

An instructive reversal occurs at minimum memory. On Stories, compiling
the checkpointed program reduced private autograd saves from 36.67 to
23.02 MiB and the forward peak from 62.00 to 48.34 MiB. The **backward**
peak rose from 78.00 to 82.10 MiB. On the MLP, compilation similarly
reduced the forward peak from 210.29 to 194.29 MiB while raising backward
from 251.29 to 259.29 MiB. The byte-identical source checkpoints on
each pair isolate the effect of the execution engine.

### Internal PyTorch budget controls

| Fraction | Stories ms / peak MiB | MLP ms / peak MiB | Gradient relative L2 vs default compile, Stories / MLP |
|---|---:|---:|---:|
| 0.5 | 11.255 / 124.08 | 30.840 / 449.29 | 2,516 / 0 |
| 0 | 12.395 / 139.29 | 40.469 / 898.29 | 0.309 / 0.131 |

On the MLP the 0.5 route matched the default compiled outputs, all
gradients, RNG states and updated parameters exactly and won the broader
comparison at 512 MiB. The same setting on Stories gave nearly equal
forward scores and a very different update. At fraction zero both
models saved zero private autograd bytes yet reached **higher** step peaks
than default compilation. In the isolated CUDA dropout probe the zero
setting produced 513 gradient mismatches in 1,024 entries; the default,
0.5 and explicit checkpoint probes all had zero.

The `wrappers.json` files in each case record the SHA-256 digests and
seed-generation sites of the forward and backward wrappers produced
by Inductor. On Stories only the 0.5 and 0 backward wrappers issued
another `aten.randint.low_out` for eleven seeds. On the MLP only the
zero backward wrapper regenerated eight seeds. This matches the location
of the large gradient changes in these experimental controls. The
wrappers also contained 72 versus 97 backward matrix multiplication
sites on Stories (default versus combined minimum), and 32 versus 40
on the MLP. These are generated external call sites, distinct from
device profiler kernel counts.

### Holding the actual stochastic function fixed

The MLP's combined routes reproduce the default compiled output,
gradients, RNG state and updated weights exactly. On Stories, default
Inductor and checkpointed Inductor can have **different forward draws**
at the same public seed. AOTAutograd allocates
[paired private generators](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/_functorch/_aot_autograd/runtime_wrappers.py#L2133-L2170)
for checkpointed attention. We observed four generators for the
two-block budget schedule and eight for the four-singleton schedule.
Repeating a forward on the same weights after resetting only the
public generators changed logits by up to 5.72 and 8.34 respectively.
Restoring the private generators as well reduced both differences to
**zero**. Separately, requesting eager RNG in the compiler produced
full-gradient relative L2 errors of 1.03×10⁻⁶ versus eager for both
default compilation and the compiled minimum-peak export.

The independent derivative check keeps the actual compiled kernels
and their own draws. For a fixed draw, collect the backward gradient
`g` over the five Transformer blocks (embedding and final head excluded)
and set `d = g / ||g||`. Restore all generator states before each
perturbation, then compare `||g||` with
`(L(w + εd) − L(w − εd)) / (2ε)`. At ε = 0.001 the relative errors were
5.01×10⁻⁶ for default compilation, 6.79×10⁻⁶ for combined budget and
2.66×10⁻⁵ for combined minimum. This measures a directional derivative,
complementary to the full-parameter comparison at matched eager RNG.

The same probe at the **experimental** 0.5 partition budget gave a
backward norm of 8,053.38 and a finite difference of −0.09936, with
the forward scores exactly repeatable under reset. All five perturbation
sizes in `stories/derivatives.json` gave the same disagreement in sign.
At fraction zero the backward norm was 3.07321 against a finite
difference of 2.94852, a 4.06% discrepancy. All five perturbations
gave 4.05–4.08%. Treat these arms as diagnostic measurements, separate
from the default compiled routes in the main comparison.

## Reproduce

From the repository root with the [community fixture dependencies](../benchmarks/community/README.md#reproduce-the-earlier-adapter-experiments)
and an installed native extension:

```sh
export PYTHONPATH="$PWD/.temp/community-deps:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TORCHINDUCTOR_COMPILE_THREADS=2
export TORCHINDUCTOR_CACHE_DIR="$PWD/.temp/compare-training/initial"
export TRITON_CACHE_DIR="$PWD/.temp/compare-training/triton"
taskset -c 8-19 .venv/bin/python -m benchmarks.community.compare_training \
    --workers 2 --rounds 64 --seed 1223
taskset -c 8-19 .venv/bin/python -m benchmarks.community.compare_training \
    --derivatives combined-memory compile combined-budget compile-0.5 compile-0
```

See `build/community/compare/training/summary.md` and `report.json`.
Use `--models stories` or `--models mlp` to select one workload,
`--resume` to reuse completed workload and isolated setup observations,
or `--summary-only` to render a saved run. The second command reads the
published Stories projects and writes `stories/derivatives.json`; with
`--resume` it computes only missing probes at the requested seed.
It uses the private generator initialization hook in PyTorch 2.11
for diagnosis only. The separate `--cpu` journey
uses full-size inputs and full-graph `aot_eager_decomp_partition` for
numerical diagnosis. Its output belongs to `training/cpu/`. That backend
executes decomposed AOTAutograd graphs; it is a separate experiment
from the CUDA Inductor numbers.

## Measurements and dropout

Stories260K uses the pinned [checkpoint](../benchmarks/community/assets.json),
16 sequences of length 256 and cross-entropy over every token. The
[eight-block MLP](../examples/source_export.py) uses 8,192 rows, width
256, expansion width 1,024 and MSE. All arms retain real dropout (0.05
or 0.1) and the original parameter ties. The runner records input, target,
weight and file digests.

1. For each distinct arm a fresh process starts with its own empty
   Inductor, Triton and CUDA driver cache directories. The first step
   includes compiler wrapping and backward compilation, starting after
   imports, device setup and loading the **same** model and input.
   The two preparation workers and other suites may run concurrently.
   First-step wall times therefore describe **shared startup**, not
   the duration of a dedicated compilation. Each process owns independent
   allocator statistics. Native source analysis is a separate timer. After five warm-ups, three
   steps measure forward and backward allocated peaks on one resident
   model. The step peak is the maximum across both phases and all three
   samples. This includes the model, inputs, outputs, workspaces and gradients;
   the reserved pool is separate. A later saved-tensor hook counts
   distinct private autograd storage and stays outside the timers.
2. A shared process prepares another copy of each arm and reuses the
   corresponding isolated cache for compilation. The [GPU phase lock](../benchmarks/community/compare_metrics.py)
   gives this process exclusive execution during six warm-up rounds
   and the paired clock. The arms rotate through every position in
   each block, with the same seed per round. Time includes Python,
   forward, loss, backward and CUDA completion. Gradient clearing,
   seeding and the SGD update are outside the clock. Reported speed
   ratios divide the upstream compiled time by the candidate time
   **within** a round. A 95% interval resamples 5,000 sets of whole
   rotation blocks. The clock records Dynamo counter changes separately.
3. For an independent training update, roll inputs and targets together
   and change the dropout seed from 1223 to 101223. Compare outputs,
   loss, all 47 or 32 parameter gradients, MLP input gradients, RNG state
   and a real SGD update (learning rate 0.01). First compare each source
   program against its own execution engine. Equal seeds on different
   engines can select different dropout masks. The separate
   [eager RNG diagnostic](https://docs.pytorch.org/docs/main/torch.compiler_faq.html)
   uses `options={"fallback_random": True}` on the original and the
   memory export, outside the performance run.
4. To distinguish different forward draws from a backward replay using
   a different draw, a one-layer probe computes
   `y = Dropout(0.5)(x) + 1` at `x = ones(1024)`. The analytical
   gradient of `sum(y)` equals `y - 1` elementwise, **for that draw**.
   This compares no values across engines and needs no tolerance.
   [PyTorch issue #190758](https://github.com/pytorch/pytorch/issues/190758)
   describes a related effect under the internal memory-budget setting.
   The [v2.11 graph split](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/_functorch/partitioners.py#L3532-L3566)
   and [random-operation marking](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/_functorch/partitioners.py#L176-L184)
   distinguish partitioner-chosen replay from explicit checkpoints.

### AOTAutograd control on CPU, 2026-12-23 UTC

On the WSL2 host, CPython 3.13.15 and PyTorch 2.11.0+cu128,
`--cpu` captures the full forward of each compiled arm as one graph.
The source budget and minimum-peak schedules match both their own
eager and decomposed AOTAutograd references exactly, including gradients,
the SGD update and random states. The two references themselves draw
different masks.

The experimental partition budgets give a distinct result. Holding the
backend fixed, both reproduce every forward value of the default compiled
reference, yet change the backward gradients. With seed 101223:

| Model | Parameter gradient relative L2, fraction 0.5 | Fraction 0 |
|---|---:|---:|
| Stories, 47 parameter tensors | 0.221 | 0.320 |
| MLP, 32 parameter tensors | 0.129 | 0.131 |

With seed 1223, the isolated derivative identity detects 534 mismatches
in 1,024 entries at fraction zero. RNG advances during that backward
call. The ordinary eager, default compiled, fraction 0.5 and explicit
checkpoint controls have zero mismatches on the one-layer probe and
leave RNG unchanged. The full workloads thus expose an additional
problem at 0.5 that the one-layer probe misses. These measurements
apply to this **CPU decomposition backend**; CUDA Inductor uses its own
[random operation lowering](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/_inductor/fx_passes/replace_random.py).
