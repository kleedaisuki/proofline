# Compiler: from rewrite policy to executable graphs

The transformation context owns algebraic and regional decisions. A host
adapter translates PyTorch objects into observations on a
[semantic region](../cpp/include/proofline/semantics/region.hpp). The
[native planner](../cpp/include/proofline/transformation/rewrites.hpp)
receives that snapshot and the symbol table of operator traits. It
returns edits against stable region IDs. The host retains framework
objects, weights and source locations and can render a graph or an
explanation without re-solving the optimization.

| Request | Native decision | Host responsibility |
|---|---|---|
| Canonical cost graph | [Canonical plan](../cpp/include/proofline/transformation/canonical.hpp): live roots, attention, inference normalization, product forests and projection groups | Capture ATen effects and publish editable OpNode metadata. |
| Analytical alternatives | [Alternatives](../cpp/include/proofline/transformation/alternatives.hpp): enumerate products, shared projections, convolution variants and training recomputation | Project domain results to the existing reports and symbolic solver. |
| FX execution | [Rewrite plan](../cpp/include/proofline/transformation/rewrites.hpp): value reuse, folding, reassociation, projection packing and observable outputs | Bind concrete module state and replace FX uses. |
| Source editing | [Site policy](../cpp/include/proofline/transformation/edit_policy.hpp): check the numerical contract, rank a product or projection, select compatible source spans | Resolve AST expressions and state, insert runtime guards and emit reviewable code. |

An analytical alternative describes a cost opportunity. An executable edit
also needs legal operands, mode, state, effects and a materializable backend.
Both consumers share [identity algebra](../cpp/include/proofline/transformation/identities.hpp),
[projection grouping](../cpp/include/proofline/transformation/projections.hpp)
and the [ordered product solver](../cpp/include/proofline/compiler.hpp) where
those contracts agree.

## Inspect and materialize an FX plan

```python
import torch
from torch import fx, nn
from torch.fx.passes.shape_prop import ShapeProp
from proofline.compiler.fx_rewrites import optimize_fx_module, plan_fx_rewrites

class Chain(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.b = nn.Parameter(torch.randn(16, 256))
        self.c = nn.Parameter(torch.randn(256, 16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x @ self.b) @ self.c

torch.manual_seed(7)
model = Chain()
x = torch.randn(256, 16)
gm = fx.symbolic_trace(model)
ShapeProp(gm).propagate(x)
edit, = plan_fx_rewrites(gm, semantics="algebraic")
assert edit.steps == ((1, 2), (0, 3))
assert (edit.original_work, edit.replacement_work) == (4194304, 262144)
optimized, counters = optimize_fx_module(model, x)
torch.testing.assert_close(optimized(x), model(x), atol=1e-4, rtol=1e-4)
```

The inspector consumes existing metadata without executing the model. Its
default exact policy admits pure expression reuse; the legacy optimizer
defaults to algebraic evaluation. Reassociation preserves real arithmetic
and can change rounding. Numerical mode allows algebraic edits, with
tolerance evidence collected separately. An FX result is a detached,
shape-specific evaluation snapshot. Use the [source exporter](source-export.md)
for runtime specialization and a loadable replacement with live parameters.

For native callers, `transformation::rewrites::plan_rewrites` operates on a
single region and its traits in topological order. Operator signatures intern
the operator and literal argument structure; value IDs are compared separately
after substitution. Reads across writes, opaque calls and RNG transitions
belong to distinct epochs. Observed outputs and escaping views keep their
storage identity; side effects remain live even without explicit data users.
These conditions matter because [FX dead-code removal](https://docs.pytorch.org/docs/2.16/fx.html#torch.fx.Graph.eliminate_dead_code)
relies on supplied effect knowledge.

The [source-site planner](../proofline/compiler/source_plans.py) compares
actual source product trees against the configured objective. Projection
planning includes per-call parameter packing, optional output copies,
device throughput, bandwidth and eager launch cost. Cold packing for a
cached implementation is a separate setup expense. Selection uses weighted
interval scheduling over half-open byte ranges in one source revision;
equal scores keep the earlier finishing set. A source rewrite is a scoped
modeling decision, independent of streamed accelerator measurements.

For profiled matrix chains the native planner first combines repeated
input shapes, then evaluates each distinct shape under the same policy.
The budget buys the largest positive values of
`profile_weight × (score_before − score_after)`; a zero-weight, incompatible
or already optimal shape consumes no slot. The emitted guards check the
selected shapes in frequency order, falling back to the original expression
for every other input. For example, with `max_variants=1` for the chain
above, ten observations of [1,16] and one of [256,16] select [256,16].
The first shape is already optimal; the second saves 3,932,160 units at
zero write cost. The plan retains the scores, weighted gain and reasons
for skipped choices. [Executable examples](../tests/compiler/test_native_rewrites.py)
exercise repeated observations, zero budget, changing shapes and a nonzero
write penalty.

## One product, two policies

In `proofline.toml`, add a profile alongside the shipped
[rewrite catalog](../proofline/config/data/rewrites.json):

```toml
[catalogs.rewrites.compact]
extends = "default"
write_cost = 10.0

[catalogs.rewrites.no_algebra]
extends = "default"
enabled = ["cse", "shared_input"]
```

```python
from proofline import ChainPlan, plan_matrix_chain

plan: ChainPlan = plan_matrix_chain((1, 2, 8, 2), rewrite_policy="compact")
print(plan.work, plan.written_elements, plan.steps)
# 72.0 6.0 [(1, 2), (0, 3)]
```

For input matrices A, B and C, start with slots `[A, B, C]`. The first
instruction appends B @ C as slot 3; the second appends A @ slot 3. The last
slot holds the result. Single-factor and empty-dimension matrices are valid.

| Policy | Product | Arithmetic work | Elements written | Score |
|---|---|---:|---:|---:|
| Default, cost 0 | (AB)C | 64 | 10 | 64 |
| Compact, cost 10 | A(BC) | 72 | 6 | 132 |

Under the compact policy (AB)C would cost 164. The penalty is a strategy
weight in units of work per result element, **not** a prediction that every
intermediate reaches HBM. Work remains separately reportable. Both alternatives
include the same final output. On each interval the native solver computes
the minimum of child scores plus contraction work plus the current output
charge. It resolves ties by the first split. The contraction uses the
[formula catalog](../proofline/config/data/work_models.json) shared with ATen
tracing, linked to the ordered `macs, factor, adds` frame. For real pure matrix
products the last two values are 1 and 0, and MACs include the batch count.

The [Python pass policy](../proofline/compiler/rewrite_policy.py) is scoped to
the loaded configuration. Use the same `rewrite_policy=` name in
`trace_canonical_dag`, `canonicalize_dag`, `canonical_report`,
`enumerate_rewrite_candidates`, and `optimize_fx_module`. To select one
for all callers, including CLI commands:

```toml
[defaults.pipeline]
rewrites = "compact"
canonical_dtype = "fp32"

[defaults.optimize]
gpu = "h200"
depth = "graph"
max_regs = 88
```

The `canonical_dtype` convention preserves FP32 for direct canonical tracing
when no dtype is supplied. The optimization entry point, like the CLI, resolves
`defaults.optimize` over `defaults.analysis` and passes the effective dtype
to both raw and canonical traces. Explicit arguments take precedence.
Pass names in `enabled` select supported
transformations; the compiler owns the dependency order. A pre-canonicalized
graph records its policy and contains the transformed nodes. Start from the
original graph to compare policies. The direct `plan_matrix_chain` API
explicitly requests a solve even if a policy disables automatic reassociation.

## Boundaries and invariants

- [Value numbering](../proofline/compiler/value_numbering.py) gives tensors
  stable identities and records dynamic assumptions. A failed trace preserves
  the prefix for diagnosis; bounds and candidate enumeration require a complete graph.
- [Canonical passes](../proofline/compiler/canonical_passes.py) and
  [executable FX rewrites](../proofline/compiler/fx_rewrites.py) keep operand
  order, model outputs and shared results as graph boundaries. Each submits
  a whole region and native planning extracts single-use products. FX applies a
  plan on strict improvement; algebraic candidate reporting applies
  `candidate_min_gain` as a relative threshold. A changed parenthesization
  preserves real arithmetic, with usual floating-point rounding differences.
  The algebraic traits in a profile are semantic assertions, not a way to
  establish purity for an arbitrary operator.
- [Fusion](fusion.md) prices regions and activation lifetimes.
  [Optimizer plans](optimizer.md) compare feasible timelines. [Launch and tuning](forge.md)
  turn decisions into candidates, generated code and calibration experiments.
- For the design rationale compare [MLIR canonicalization](https://mlir.llvm.org/docs/Canonicalization/)
  on keeping correctness independent of optional passes, and
  [Barthels et al.](https://arxiv.org/abs/1804.04021) on varying cost objectives in
  matrix-chain compilation. Here the exact interval search assumes additive
  local costs and fixed output dimensions.

## Measurement

FX integration probe, 2026-12-22, CPython 3.13.5, CPU PyTorch, GCC 14
development build (`-O1`). A model repeated eight blocks over FP32
`[128,64]`: add zeros and multiply by ones, sum four calls to three
shared-input 64×64 bias-free linear modules (one repeated), then apply
a 64×256 and 256×64 matrix pair. Seed 7, one Torch thread and one pinned
logical CPU, both implementations using the same installed native library.
Two one-call pilots were noisy enough to reverse the ranking on this busy
host. After one warm batch, alternate FX adapters from 6b2409a and this
revision in 24 pairs of six calls under no-grad with cyclic collection
outside timed batches. Median process CPU milliseconds per call [Q1, Q3]
for capture + plan + materialization: 40.01 [38.21, 42.71] before and
35.59 [33.95, 38.61] after. The new adapter won 22/24 pairs (median
paired ratio 1.10×). Its pipeline consumes one ShapeProp result across
all passes; profiling the baseline showed two shape propagations here.
Plan inspection on the already shape-propagated 108-node FX graph took
3.21 [2.96, 3.65] including host conversion (60 calls/batch). Both adapters
passed output comparison and returned
16 identities, 8 expression reuses, 8 reassociations and 8 packs.
This isolates the adapter change, rather than comparing release builds
or timing accelerator execution.

Separate analytical probe on the same host, pinned to logical CPU 10,
compared 6b2409a against the integration build. Each input DAG had 32
sets of three [64,1024] × [1024,256] projections followed by a join
(128 nodes in total), H100 target, one warmup, 20 batches of 50 calls
to `canonicalize_dag` with cyclic GC disabled. Median process CPU
milliseconds per call were 1.959 → 1.181 with shared inputs, and
1.428 → 1.166 with packing disabled via the linear trait. Both probes
ran alongside other builds and measure the analyzer only.

On 2026-12-22, Linux x86-64, CPython 3.13.5, GCC 14 Release, the public
`canonicalize_dag` call was measured against checkout `29fd769` in the same
process. Each run used an H100 preset and a BF16 graph of single-use, unbiased
`mm` nodes with 512 rows, batch 1, and matrix dimensions cycling through
4096, 32, 512, 16, 2048 and 64 after the initial 512. Each node used
`2*M*K*N` FLOPs and `2*(M*K+K*N+M*N)` bytes. The collapsed graphs agreed
on work, traffic, tiled traffic and step count. Numbers are median host process
CPU microseconds per call, nine alternating batches, excluding model tracing.

| Factors | Calls/batch | Original | Native-backed |
|---:|---:|---:|---:|
| 3 | 500 | 57.37 | 57.73 |
| 8 | 300 | 149.05 | 96.71 |
| 24 | 50 | 1,098.19 | 237.82 |
| 64 | 10 | 16,739.42 | 909.09 |

Short chains are dominated by graph conversion and reporting. Longer adapter
chains reuse many dimensions. The solver caches only reached triples within
one solve, when their storage fits the quadratic DP space bound. A 64-factor
native-only comparison changed from 1,733 to 209 µs under this policy.
The [executable scenarios](../tests/compiler/test_product_policy.py) compare
against exhaustive parenthesization for small inputs and execute FX outputs
under independent policy scopes.

## Source export

[From a performance diagnosis to an editable PyTorch program](source-export.md)
connects executable FX rewrites to reviewable patches and standalone packages.
It specifies the CLI, source mapping, checkpoint and training
contracts, backend selection and replay evidence. The
[conditional projection](../examples/source_export.py) combines a
shape-dependent matrix rewrite and a guarded pointwise GPU kernel.
