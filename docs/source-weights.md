# Frozen weights in source deployment

The [source compiler](source-ir.md) derives tensor recipes in C++ from
source locations, resolved members and the linked graph. It can publish
the application before the checkpoint exists. For a project containing a
`Stack` such as the [projection example](../tests/source/test_deploy_weights.py):

```sh
proofline source optimize ./project --entry Stack --input x=2,50,12 \
  --semantics algebraic --frozen --backend torch --objective memory \
  --emit-source ./build/optimized --emit-patch ./build/optimized.patch
```

`--frozen` opts into stable weights between loads and implies inference.
`--semantics algebraic` permits floating-point rounding changes. In the
published project, construct the original class and load the original
state dictionary with `strict=True`. The first call under `eval()` and
`torch.inference_mode()` or `torch.no_grad()` prepares the chosen weights.
The [snapshot code](../cpp/src/transformation/weights.cpp) belongs to the
generated project; running it requires neither Proofline nor FX.

## What executes per call?

| Source expression | Derived once | Activation path |
|---|---|---|
| [Residual adapter or affine chain](../cpp/src/transformation/weight_merge.cpp) | For `base(x) + s * up(down(x))`, form `W_base + s W_up W_down` and compose the biases. | One linear operation. Transposition and scaling belong to the recipe when the algebra permits. |
| [Q/K/V or gated projections](../cpp/src/transformation/weight_pack.cpp) | Concatenate output rows and, if any branch has a bias, a complete bias vector. | One wider linear operation. A matching last-axis concatenation consumes its result directly. Internal read-only consumers can use views; returned aliases, incompatible views and mutation boundaries get independent contiguous storage. |
| [Convolution or linear plus BatchNorm](../cpp/src/transformation/weight_fold.cpp) | With running statistics, multiply output channels by `gamma / sqrt(var + eps)` and transform the bias. Transposed convolutions partition the filter by group first. | Apply the folded filter. Batch statistics still require a reduction, including evaluation with `track_running_stats=False`. |

Original parameters and buffers remain the checkpoint authority. A reload
clears the owning module's derived state. Eager calls also compare tensor
identity, available version counters, configuration, dtype and device before
reuse. Compiled calls rely on the stable-weight contract. Use a checkpoint
reload for changes to compiled weights or tensors without version counters.
Training, enabled gradients and module forward hooks use the live path.
Derivation runs outside autocast; the activation operation inherits the
caller's precision policy.

## Interpreting a decision

The machine model charges `setup_us` once per receiver and amortizes it
over the requested reuse. The per-call work and time are averages when a
single definition has several linked uses. Its persistent storage sums
across distinct receivers, including statically sized module lists. An
unresolved container extent is reported per slot. There is one function
definition throughout.

`cost.peak_bytes` estimates **additional steady-state** storage. It includes
`cost.retained_bytes` (new snapshots), overlapping temporary tensors and
matrix workspace. Existing model state, common inputs and outputs, allocator
reservations and transient setup allocations are outside this metric.
The effective `peak_bytes` can instead come from a supplied observation.
When both the original and the snapshot are unpriced, eliminating a launch
is evidence for the latency heuristic only. A memory-aware deployment keeps
the original rather than assuming the persistent matrix is free. The
alternative remains in the report for measured profiles or an explicit
choice.

For example, the test's bias-free `Reader` joins two equal-width projections.
The first reader (width 12) runs twice and the second (width 24) runs once.
FP32 snapshots occupy `4 * (12 * 24 + 24 * 48) = 5,760` bytes. The original
last-axis concatenation keeps up to `4 * rows * 48` bytes of branch results
live. The memory objective favors the original at 10 rows (1,920 bytes) and
packing at 100 rows (19,200 bytes before packing). Both forms perform the
same useful matrix arithmetic. See the [projection](../tests/source/test_deploy_weights.py),
[merge](../tests/source/test_deploy_merge.py) and [normalization](../tests/source/test_deploy_fold.py)
journeys for executable examples (2026-12-23, CPython 3.13, PyTorch 2.11 CPU).

The recipes build on [LoRA](https://arxiv.org/abs/2106.09685), PyTorch's
[packed projections](https://docs.pytorch.org/tutorials/intermediate/transformer_building_blocks.html)
and [Conv–BN folding](https://docs.pytorch.org/tutorials/intermediate/torch_compile_conv_bn_fuser.html).
The trade-off changes for dynamic multi-adapter serving: [S-LoRA](https://arxiv.org/abs/2311.03285)
keeps heterogeneous low-rank adapters separate to share a base efficiently.
Use the live path for that workload.
