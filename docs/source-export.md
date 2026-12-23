# Turn a PyTorch implementation into editable source

This guide covers `proofline compile` and the live Python API. To work
from Python files without loading the author module or constructing a
model, use [`proofline source optimize`](source-deployment.md).

A source plan has two uses: **bind** optimized methods to the author's live
module, or **publish** an importable package and a reviewable Git patch.
Both consume one fixed set of regional edits. A published model needs
PyTorch, the model's declared dependencies and any selected accelerator
backend. Proofline itself is a build-time dependency.

## Try it on a data-dependent branch

From the checkout, after installing Proofline:

```bash
proofline compile examples/source_export.py:DynamicProjection \
  --input 256,16 --gpu h100 --dtype fp32 --backend triton \
  --semantics algebraic --specialize hybrid \
  --output build/projection --emit-patch build/projection.patch
git apply --check build/projection.patch
python build/projection/validation.py --device cpu
python build/projection/benchmark.py --device cpu --rounds 10
```

[DynamicProjection](../examples/source_export.py) branches on
`x.sum().item() > 0`. One arm can use a fused pointwise kernel; the other
is a matrix chain. The original predicate still runs once. The dispatcher
checks whether its selected arm can use an optimized implementation.
Alternating the sign of the input while keeping shape and dtype fixed
must change the path. On a CPU, ordinary PyTorch executes accelerator
fallbacks. A device run records actual dispatch hits and misses.

[Command options](commands.md) also work through
`proofline optimize ... --emit-source DIR` and the `proofline_compile` MCP
tool. Model selectors support project files, importable modules, literal
constructor arguments and configured `@target` recipes. Loading a model
executes trusted Python code, including its constructor.

### Route flags, optional arguments and loops

The [routed activation](../examples/routed_activation.py) keeps a boolean
gate, a string selector and a loop count as ordinary Python arguments.
The host can supply their values directly or as named JSON scalars:

```bash
proofline compile examples/routed_activation.py:RoutedActivation \
  --input 'x=8,16:float32;enabled=@true;route=@"positive";repeat=@2;residual=@null' \
  --gpu h100 --backend triton --output build/routed
```

```python
import torch
import proofline as pl
from examples.routed_activation import RoutedActivation

x = torch.ones(8, 16)
observed = {"x": x, "enabled": False, "repeat": 0, "residual": None}
program = pl.capture(RoutedActivation(), observed, target="h100")
run = program.optimize(backend="triton").compile()
assert run(x, enabled=False) is x
print(run(x, enabled=True, route="negative", repeat=2, residual=x))
```

In the CLI, `repeat=@2` is an integer; `repeat=2` would be a length-two
tensor. Scalar examples are recorded in the manifest for synthetic replay
and never replace a live branch predicate. A saved `--inputs` file can
exercise a different mix of tensor values, optional arguments and routes.
With the boolean gate initially off, a CPU Triton interpreter replay
on 2026-12-22 hit the positive, negative and residual sites 4, 2 and 1
times across three calls (3 positive iterations with a residual, 2 negative
iterations, then 1 positive iteration). The disabled path returned the
original tensor by identity. This exercises dispatch, not GPU speed.

Use `--dtype` to request a specific execution format. In the absence of an
explicit precision policy, the compiler first considers the typed floating
inputs, then the live model's parameters and buffers. An untyped file
selector uses the configured default. A signature controls synthetic
inputs; the live guards check the real tensors again.

### One decision, two materializers

```python
import torch
import proofline as pl
from examples.source_export import DynamicProjection

model = DynamicProjection().eval()
plan = pl.plan_source(
    model, (256, 16), gpu="h100", dtype="fp32",
    backend="triton", semantics="algebraic", specialize="hybrid",
)
print(plan.plan_id, plan.explain()["decisions"])
optimized = plan.compile()
assert optimized.up is model.up
with torch.no_grad():
    for x in (torch.ones(256, 16), -torch.ones(256, 16), torch.ones(8, 16)):
        torch.testing.assert_close(model(x), optimized(x), atol=1e-4, rtol=1e-4)

artifact = plan.export("build/projection_sdk", patch="build/projection_sdk.patch")
print(artifact.manifest["source_sha256"])
```

For shared analysis and source planning, use
`pl.capture(model, inputs, target="h100").optimize(backend="triton")`.
A lexical plan retains alternative branches even when costing observes a
single path.

The shortcuts are `pl.compile(model, inputs, target="h100", ...)` and
`pl.export_source("file.py:Class(...)", inputs, output=..., patch=...)`.
Inputs may be shape tuples, tensors, multiple tensors, keyword tensors,
a mixed (args, kwargs) pair or a CLI-style signature. Input-independent
rules can also run without an example. Pass a signature for shape-driven
rules. For a live module, an explicit API or configuration dtype wins,
then a floating input, parameter or buffer, then the PyTorch default.
A framework selector like `torch.nn:Linear(16, 8)` exports a reference
to that dependency, rather than copying the framework. For instance
exports supply the matching constructor arguments when replaying.
The model's source must be readable Python. A local class can be
compiled live; a disk package needs a public, importable class or factory.

A live plan borrows its model and preserves its parameters, hooks and
buffer references. Parameter updates are visible through both views.
A selector plan can construct a fresh instance when bound; file selectors
capture the statically discoverable local import closure under a private
module identity. Source edits after planning invalidate publication against
that revision. A different configuration or source revision warrants a
new plan; `explain()` returns detached JSON-ready evidence.

## Artifacts and replay

| Output | How to use it |
|---|---|
| `__init__.py`, `model.py` and local sources | Import the original public symbol, call its ordinary constructor and use `load_state_dict(..., strict=True)`. |
| `_proofline_kernels_*.py` beside edited source | Inspect specialized kernels, launch code, applicability checks and fallback counters. |
| Unified diff | Apply at the original checkout root. The diff includes new helpers. `patch_changed: false` identifies an empty diff. |
| `optimization.json` | Read site IDs, source hashes, target revision, assumptions, guard domains, applied and skipped decisions, estimated costs and file dependencies. |
| `validation.py` | Compare outputs, aliases, input mutations, buffers and RNG. Training also compares gradients, an SGD update and the next forward. |
| `benchmark.py` | Validate before alternating paired measurements. Report cold calls, warm samples, synchronized execution times, dispatch and CUDA peak extra allocation. |

Import the public symbol through the generated package root. The `entry`
field in `optimization.json` identifies the edited file. Self-importing
projects retain their original entry filename so a re-export and an
internal import share one class identity. Existing `model.py` and `model/`
dependencies also keep their original names.

The manifest records source paths relative to the project root. When run
from a subdirectory, replay can locate that original in a parent directory
within the checkout by its captured digest. Use `--original DIR` or
`--original FILE` to explicitly select another source revision.

Either package or patch may be requested alone. Patch-only replay files
and manifest go next to the patch. Run them with
`--original ORIGINAL_CHECKOUT --candidate PATCHED_CHECKOUT`. Generated
files preserve user edits on re-export: use a fresh destination when a
managed file was edited. Keep checkpoints and external data assets outside
the package. Project imports are relocated from Python syntax, so dynamic
imports, native extensions and runtime asset paths still require the
author's environment. Inspect `dependencies` and `relocated_imports`.
Use a file selector for reproducible project-local imports.

For validation with actual inputs, provide a saved state dictionary and
a tensor, tuple of tensors, keyword dictionary or `{"args": ..., "kwargs": ...}`
saved with `torch.save`. For example:

```bash
python build/projection/validation.py --original . \
  --checkpoint weights.pt --inputs positive.pt --device cuda --output positive.json
python build/projection/benchmark.py --original . \
  --checkpoint weights.pt --inputs negative.pt --device cuda \
  --compiled-baseline --warmup 10 --rounds 50 --output timings.json
```

Both scripts preserve each saved tensor's `requires_grad` flag. Synthetic
inputs use the flags from tensor examples; shape-only training signatures
enable input gradients for floating-point and complex tensors. Use
`--input-grad` or `--no-input-grad` to override those flags explicitly.
For example, use `--no-input-grad` with a shape-only training model that
normalizes its raw input in place. Parameter gradients still participate.
Reports list `input_requires_grad` in positional then keyword tensor order
and record whether replay actually ran backward in `backward_executed`.

A selector such as `model.py:Chain(width=64)` records its constructor
arguments. When exporting a prebuilt module, use `--constructor '((), {"width": 64})'`
and, if needed, `--factory` to reproduce non-default initialization.
Select both branch outcomes, realistic layouts and a shape outside the
planned mix. Inspect the reported device, executed variant and the paired
measurements before claiming speedup. `generated`, validation and timing are
separate evidence, scoped to a plan and input. This follows the motivation
of [KernelBench](https://arxiv.org/abs/2502.10517) and the project's
[experiment contracts](experiments.md).

## What can change?

The [source adapter](../proofline/export/rewrites.py) identifies eligible
expressions, repeated arithmetic, assignment chains and direct module
calls in a selected `forward`. It keeps the original syntax outside edited
spans, including branch predicates. Native [rewrite decisions](../cpp/include/proofline/transformation/edit_policy.hpp)
evaluate policy, cost and disjointness. Source spans are UTF-8 byte offsets
against the input to each pass. `line_basis` distinguishes an original
line from a generated expression. A kernel's `site` key indexes dispatch
counters; `site_id` identifies a decision in the plan.

- **Exact** is the default. Reuse pure common subexpressions within the
  admitted arithmetic grammar. Keep the reference path when gradients,
  hooks, side effects or alias exposure make a rewrite inapplicable.
- **Algebraic** also permits real-arithmetic identities with floating-point
  differences, including reassociation of dense 2-D products, packed
  sibling projections, inference Conv/Linear + BatchNorm folding, and
  recognized unmasked attention. Use `--rewrite-policy` to select an
  existing [rewrite catalog](compiler.md). A matched expression with a
  losing cost or an unsupported contract retains its reference path.
- **Numerical** admits backend-specific numerical approximations.
  `--atol` and `--rtol` are validation criteria on replayed samples, not a
  universal error bound. See [guarded specialization](specialization.md)
  for supported operators, workload profiles, Triton and CUDA requirements,
  and AOT, JIT and hybrid variant policies.

For X[256,16], B[16,256] and C[256,16], the original
`(X @ B) @ C` costs 4,194,304 FLOPs at two FLOPs per MAC. Rewriting
to `X @ (B @ C)` costs 262,144 FLOPs. The FP32 intermediate falls from
256 KiB to 1 KiB. These are arithmetic and logical storage counts, not
timings. The generated guard checks the operand domain; other shapes
can take the original route. A [CPU test](../tests/export/test_rewrites.py)
also exercises branch-local rewrites and changed shapes.

For a Q/K/V group, the original projection weights remain the sole
checkpoint state. Concatenation is differentiable and takes place on the
current parameters. A split can require independent copies or a reference
route to preserve output storage and gradient participation. The native
decision prices packing and copies. BatchNorm folding reads current
statistics and weights in evaluation with gradients disabled. Module hooks
or incompatible state retain the ordinary calls.

Under a PyTorch dispatch or function mode the original operations are
observable, even on ordinary dense tensors. Portable rewrites, activation
checkpointing and accelerator dispatch check these contexts before tensor
metadata. Forward-mode AD and autocast also retain the reference route.
The [execution-mode scenarios](../tests/export/test_execution_modes.py)
exercise the live view and a reimported package with per-call operator
overrides.

## Training: trade retained activations for recomputation

```bash
proofline compile examples/source_export.py:TrainingStack \
  --input 64,32 --gpu h100 --dtype fp32 --mode training \
  --objective training-throughput --memory-budget 150KB \
  --output build/stack --emit-patch build/stack.patch
python build/stack/validation.py --device cpu
```

For an eligible unary stack (`for block in self.blocks: x = block(x)`
or direct block calls), the [adapter](../proofline/export/checkpoint.py)
tracks the meta tensors saved by autograd. It excludes parameter storage,
charges shared cross-block storage once, and estimates forward-stage
recomputation time from the captured block. The [native planner](../cpp/include/proofline/transformation/checkpoints.hpp)
selects an exact subset for those block costs: minimize recompute time
subject to the retained-activation budget, or use `--objective memory`
to minimize retained bytes. An infeasible budget reports the minimum
candidate and leaves the original computation in place. These estimates
concern activation storage for backward, not total GPU memory. Allocator
peaks, workspace, optimizer state and backend-specific saved formats can
differ. The policy covers one independent checkpoint per eligible block,
with the original execution as the reference; this is a narrower problem
than arbitrary [chain rematerialization](https://arxiv.org/abs/1911.13214).

The exported calls use [PyTorch non-reentrant checkpointing](https://docs.pytorch.org/docs/stable/checkpoint)
with RNG preservation. A shape, dtype, train-mode, module or hook mismatch
uses the original path. Stateful blocks and uncertain effects produce a
skipped-site explanation. The four-block example on 2026-12-22 (PyTorch
2.16.0+cpu, Python 3.13, FP32) selected blocks 0, 1 and 2. Meta accounting
predicted 425,984 → 131,072 bytes. Counting unique nonparameter storages
via saved-tensor hooks in the CPU run gave the same pair. The generated
training replay matched outputs, gradients, RNG, SGD state and next output.
[Reproduce the comparison](../tests/export/test_checkpoint.py) or inspect
`blocks` and `extra_forward_seconds` in the manifest.

## Boundaries for maintainers

The [capture adapter](../proofline/export/capture.py) owns Python source,
model state and input hints. Native planners decide legal rewrites, kernel
specialization portfolios and checkpoint subsets. The [compilation bridge](../proofline/export/compilation.py)
preserves plan identity across [live materialization](../proofline/export/live.py)
and [publication](../proofline/export/packaging.py). Generated artifacts
contain ordinary PyTorch expressions and optional helper modules, rather
than a runtime conversion of the cost DAG. Native decisions cover recognized
regions, not global optimality over arbitrary Python programs. Source
capture is separate from cost-only [tracing](trace-policy.md); in
particular, no trace proxy is used to erase an arm of a dynamic branch.
