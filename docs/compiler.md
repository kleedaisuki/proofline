# Compiler: from rewrite policy to executable graphs

The compiler separates **which transformations are admissible** from **how to
solve the resulting numerical problem**. The Python frontend owns PyTorch
objects, value identities, effect and shape checks, and FX code generation.
The [native product planner](../cpp/include/proofline/compiler.hpp) handles
conformable product forests and interval optimization. It takes dimensions,
ordered operands, a cost expression, and a write penalty. It never imports
PyTorch or looks up a GPU name.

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
  order, model outputs and shared results as graph boundaries. They send a
  forest of single-use products across the binding in one call. FX applies a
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
