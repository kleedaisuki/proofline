# Configuring traced work

The trace records one path of a module. The operator catalog assigns modeling
rules to that path; the [expression VM](expressions.md) evaluates the arithmetic.
Changing a rule affects the next trace in that configuration, not a graph
already captured under a different convention.

## Which operation produced a tensor?

During one dispatch trace the host owns tensor handles, view extents and
role flags. [TraceAccess](../cpp/include/proofline/semantics/access.hpp)
owns the producer and outstanding readers of each storage root. A view
inherits its storage root. A read observes the latest writer even when
the view was created before that write. A subsequent write depends on all
readers since the last write (a write-after-read hazard). Only the latest
writers of externally visible storage are reported as final mutations.
The FakeTensor and meta attempts have separate sessions.

In `torch.add(source, 1, out=x)` the destination is `x`, not `source`.
The dispatch and FX adapters consult the same [ATen schema](../proofline/semantics/overload.py).
The traced node records `write_inputs` as indices in the flattened tensor
operands, including tensor-list writes that return no tensors. Its
`input_parents` retain operand occurrences, while `parents` also includes
ordering constraints. The [dispatch examples](../tests/semantics/test_semantic_dispatch.py)
exercise read/write aliases, multiple destinations and random draws.

An isolated 2026-12-22 comparison substituted this ledger into the live
frontend versus the 6b2409a Python ledger with other dependencies shared
(CPython 3.13, Linux x86-64 VM, logical CPU 11). Each pair captured a
BF16 1 × 256 × 512 meta input, alternating order for 40 warm pairs.
Baseline/new process CPU time per capture, median [Q1, Q3], was
0.982 [0.924, 1.056] for six consecutive
[TransformerBlocks](../examples/quickstart_models.py) and
0.985 [0.776, 1.227] for 24 repetitions of read, in-place scale by 0.5
through a flattened view and reread. The benefit is tracking real write
destinations and sharing a native dependency contract; the intervals span
parity. These figures isolate capture and exclude later stage accounting.

## Reproduce a scenario

Save this as `proofline.toml` in the working directory:

```toml
[defaults.trace]
nonzero_ratio = 0.125
scalar_default = -1

[catalogs.operators.relu]
work = "3 * outputs"

[catalogs.work_models.contraction]
work = "factor * macs + adds"
```

For `if x.sum().item() > 0: return x.relu()` with fallback `return x @ x.T`
on an 8 × 8 real matrix:

| Branch | Default FLOP accounting | Accounting above |
|---|---:|---:|
| Positive | 64 + 64 | 64 + 192 |
| Otherwise | 64 + 1,024 | 64 + 512 |

This example deliberately changes the accounting convention to one operation
per multiply-accumulate. Compare like conventions across devices and runs.
The installed assumptions select the positive branch; the file selects the
matrix multiplication. Override only the scalar with
`with dynamic_trace_context(scalar_default=1): ...` to hold all other choices
fixed. Contexts restore their outer values upon exit, including on exceptions.

`nonzero_ratio` controls boolean selection and nonzero cardinality. A positive
ratio retains at least one entry on nonempty inputs; a zero ratio selects zero.
File values lie in [0, 1]; the Python context accepts finite values outside
that range and saturates at the endpoints for compatibility. The scalar is
converted to the requested scalar type. Inspect `trace_assumptions` on each
report to see which proxies were actually used. These are assumptions, not
branch probabilities or measured sparsities.

## Extend the model

The [packet catalog](../proofline/config/data/operators.json) matches the
short name of an ATen packet, ignoring the overload suffix. Exact keys take
precedence over aliases, then prefix and substring matches are considered in
catalog order. A rule can specify a direct work expression or delegate to its
family's shape adapter. For example:

```toml
[catalogs.operators.frac]
kind = "pointwise"
work = "ceildiv(outputs, 48) * 48"
```

Direct expression inputs are the element counts of the first tensor input
and output (`inputs`, `outputs`), whether any argument or the first result is
complex (`complex_values`), and whether the first two tensor inputs are both
complex (`complex_pair`). Booleans are 0 or 1. Counts passed to ATen's integer
work accounting are truncated after expression evaluation. A view or primitive
represents metadata only. For unmodeled packets the adapter also consults
[PyTorch's FLOP registry](https://docs.pytorch.org/docs/stable/utils.html#torch-utils-flop-counter).

[Named work models](../proofline/config/data/work_models.json) bind semantic
facts instead: e.g. `contraction` takes the number of MACs, complex factor and
additional additions. The Python adapter owns the available fact names. Edit
`work` to change the formula. Inputs bind by name; the expression compiler checks
symbol references and caches the native tape. Negative or nonfinite work
invalidates the trace. A work formula alone supplies no output shape; for a
custom kernel also supply an appropriate `CustomOpSpec` when needed.

## Configure a fused extension

[Custom operator profiles](../proofline/config/data/custom_operators.json)
describe callable aliases, shape defaults, kernel counts, serial steps and
backward work ratios. The [registry](../proofline/graph/handlers/registry.py)
binds a snapshot's names to its trusted Python shape adapters once, before the
traced call. Each concrete call can still supply explicit shape arguments.

For example, a three-direction spatial scan with a local name can use the
existing scan adapter:

```toml
[catalogs.custom_operators.three_way]
extends = "cross_scan_fn"
aliases = ["private_scan"]
kernels = 2
serial_steps = 1.5
shape.directions = 3
```

In this scope, `private_scan(x)` for a channel-first tensor of shape
`(1,8,8,8)` produces a virtual `(1,3,8,64)` tensor; the ordinary
`cross_scan_fn` retains its default four directions. Canonical names take
precedence over aliases. Set an explicit alias list on derived profiles to
choose new names. Explicit process registrations and per-trace custom specs
take precedence over the catalog. For a callable with different semantics,
register a new shape and cost handler through the Python API.

The scan, attention and deformable-convolution adapters supply shape facts to
the shared work VM. For example, `deform_extent` takes one spatial axis
(`size`, `kernel`, `stride`, `pad`, `dilation`) and must return an integer.
Attention's `alignment` controls both the recorded mask metadata and the
integer domain counted below. The setting `bwd_dx_ratio = "sdpa_backward_ratio"`
uses the graph-wide default; a numeric value specializes it. See
[extension scenarios](../tests/graph/test_configured_extensions.py).

## Exact attention domains

The [integer kernel](../cpp/src/performance/operators.cpp) counts a matrix band as the
diagonal plus two strict triangular regions. Each region is a rectangle plus
an arithmetic progression. Rotating by 180 degrees exchanges left and right
widths to handle the [FlashAttention bottom-right anchor](https://github.com/Dao-AILab/flash-attention/blob/main/README.md#23-2023-08).
This keeps rectangular masks exact without iterating over sequence positions.
The kernel measures active pairs, not tile utilization or achieved throughput.

The [native test](../cpp/tests/performance/operators.cpp) compares every matrix up to
13 × 13 and half-widths −1 through 15 against explicit enumeration and checks
64-bit overflow. The [Python tests](../tests/graph/test_trace_policy.py) exercise
catalog overrides, nested contexts, invalid work and custom handlers.

On 2026-12-22, a Linux x86-64 QEMU guest with CPython 3.13.5 returned
identical pair counts for all 256 cases comparing the `_windowed_valid_pairs`
implementation in `29fd769` to the new wrapper around the native primitive.
The Cartesian sweep contained query lengths {1, 64, 512, 8192}, key lengths
{64, 4096, 32768, 131072}, windows {(4095, 0), (127, 127), (32767, −1),
(−1, −1)}, both causal modes and both anchors. The median of seven
`time.process_time()` readings, each covering 200 full sweeps with Python
list construction, fell from 5.96 to 0.76 microseconds per call. This
measures only host-side domain counting.
