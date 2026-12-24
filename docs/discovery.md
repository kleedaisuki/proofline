# Algorithm discovery: configuration and native search

The [discovery package](../proofline/discovery) maps named workloads and live
PyTorch graphs to a shared set of cost and stability policies. The numerical
engine consumes dimensions, hardware rates and compiled arithmetic. Neither GPU
names nor a list of supported networks appears in the contraction kernel.
Related systems: [precision planning](precision.md), [indexed reductions and
checkpoint selection](monoids.md), [configuration precedence](configuration.md).

## Native transformation boundary (2026-12-22)

The [equality search](../cpp/include/proofline/transformation/equality.hpp)
accepts a source-ordered tensor expression, a snapshot of compiled cost and
amplification formulas, a target and a numerical budget. Labels and optional
Python witnesses stay with the host. A native request owns the private
[equivalence classes](../cpp/src/transformation/equivalence.cpp), rewrite
budget, merges, and extraction. In each round it collects equations before
restoring congruence, following the [rebuilding principle](https://arxiv.org/abs/2004.03082).
A selected DAG has fresh, topological value IDs. The extraction freezes
the chosen node for each dependency so shared terms are charged once and
the host evaluates the same DAG that was priced.

The [extractor](../cpp/src/transformation/equality.cpp) compares stable
choices by the wall time returned by the [kernel launch
planner](../cpp/include/proofline/kernels/dispatch.hpp), then work. It retains
a best local DAG per class, a heuristic for shared expressions rather than
a global minimum proof (see also [e-boost](https://arxiv.org/abs/2508.13020)).
When every feasible expression exceeds the numerical budget the result
preserves the original expression and its failing stability verdict. The
editable Python `TensorEGraph` remains compatible for callers constructing
individual equivalence classes. Normal discovery submits one request and
releases the GIL for search; the renderer formats class counts, reasons and
expression text.

The [scan application](../cpp/include/proofline/transformation/scans.hpp)
prices serial launch regimes, a Blelloch scan and chunked implementations in
one request. Chunks preserve configured order for ties. An input shorter
than the smallest chunk still gets a single padded block. A candidate that
exceeds the scratch budget remains visible in the report but cannot beat
a feasible algorithm. Checkpoint selection uses the same native boundary;
[the host](../proofline/discovery/monoid_synth.py) maps result indices back
to user-defined boundary names.

## Transposed, scaled projections (2026-12-23)

The expression language's `.T` exchanges the last two axes, including for
batched matrices. Under `transpose_matmul`, two such transposes cancel by
uniting existing classes. This takes no new search slot. A transpose created
while expanding a product also reuses the inverse directly. That detail lets
the [common-factor rule](../cpp/src/transformation/equivalence.cpp) recognize
the same activation on both sides of an addition. As in
[XLA's permutation simplifier](https://github.com/openxla/xla/blob/main/xla/hlo/transforms/simplifiers/algebraic_simplifier.cc),
the identity comes from composing axis maps, not from equal tensor shapes.
Reassociation also carries the batch prefix of either operand through a
shared rank-two weight. With live weights and `X[3,2,1,784]`, this lets
`X @ (B @ A).T` use the 8-wide intermediate, computing 99,840 instead of
5,619,712 FLOPs for `B[256,8]` and `A[8,784]`.

Under `absorb_scale`, the native planner lifts scalar factors once over the
input DAG's products and eligible transposes. Each maximal region can offer
its scale at the output, or push it onto either operand during saturation.
This keeps a scale on a precomputed weight when it is already free and avoids
repeatedly permuting the same factors on every generated product. The
original spelling remains the baseline. Runtime factors still incur cost.

For the [frozen MNIST adapter](../benchmarks/community/lora.py), omitting
the common output bias, these inputs select the same single runtime product:

```text
X @ W.T + s * ((B @ A) @ X.T).T
X @ W.T + X.T.T @ (s * (B @ A).T)
X @ W.T + X @ (s * (B @ A).T)
    → X @ (W.T + s * (B @ A).T)     # right operand folded in evaluation
```

In the development tree based on `27d329c` (GCC 13.3, CPython 3.13,
FP32, H100 analytical profile), the selected plan for the original B128
first layer dropped from 102,793,216 to 51,380,224 runtime FLOPs. These
are analytical counts, not measured device time. Replaying all three
selected constant DAGs on the benchmark's seed-42 checkpoint with PyTorch
2.11 on CPU, restoring the original biases and ReLUs, matched all 10,000
class predictions at both B1 and B128. Maximum absolute differences were
9.54e-6 and 1.53e-5. The [native study tests](../tests/discovery/test_native_studies.py)
exercise the three layer widths, distinct input symbols and policy switches.

## Describe a new operation in a project

Save this as `projection.toml`, then run
`proofline --config projection.toml discover egraph projection --gpu h100 --json`.

```toml
[defaults.discover]
batch_tokens = 8
hidden = 16
rank = 4

[catalogs.egraphs.projection]
expr = "Integrate(X) @ W"
let.inner = "hidden_dim // 2"
tensors.X.shape = ["batch_tokens", "inner"]
tensors.W.shape = ["inner", "rank"]
tensors.W.const = true

[catalogs.egraph_costs.Integrate]
elementwise = true
work = "3 * out"
traffic = "2 * item * out"
kernels = 2
algorithm = "generic"
```

In the default BF16 model this describes a shape-preserving operation on
8 × 8 elements followed by an 8 × 8 by 8 × 4 product. The report charges
704 FLOP (192 + 512), 512 bytes (256 + 256) and three kernels. The declared
cost alone supplies no numerical implementation of `Integrate`; the numerical
witness is marked unavailable. An actual implementation can be checked using
the FX/CPU path. Changes take effect independently in each `use_config(...)`
scope. Reading `proofline.EGRAPH_PRESETS` returns the names in that scope.

- [Tensor expressions](../proofline/config/data/egraphs.json) and
  `discover_egraph_from_expr` share a lowering path. Dimensions may use
  `batch_tokens`, `seq_len`, `hidden_dim`, `latent_dim`, `rank`, `kernel_size`,
  `mean_to_std_ratio` and earlier `let` definitions. The dimensions are
  bound when a workload runs. Tensors marked constant can be folded at eval
  time. Supported operations include matrix multiplication, addition,
  scalar multiplication, transpose, normalization, Kronecker products, and
  configured unary elementwise costs.
- [Node models](../proofline/config/data/egraph_costs.json) express work in FLOP,
  traffic in bytes and dispatch count in whole kernels. `out` counts output
  elements, `width` is the final dimension, and `item` is bytes per element.
  Established operators expose additional shape inputs (see
  [the decoder](../proofline/discovery/policies.py)). Numeric expressions run
  on the shared [native arithmetic tape](expressions.md). Catalog inheritance
  allows a recipe to reuse another recipe's formulas.
- [Amplification models](../proofline/config/data/amplification.json) use
  matrix size `n`, condition estimate `kappa`, mean-to-standard-deviation
  `ratio`, `max_finite` and `leaf_size`. They combine an amplification factor
  with the operand or accumulator epsilon from [binary formats](../proofline/config/data/fp_formats.json).
  They are estimated numerical budgets, distinct from the shape and algebra
  checks on rewrite eligibility.
- [Discovery policy](../proofline/config/data/algebra.json) controls the
  rewrite set, search budget, scan candidates, and FX pass sequence. For
  example `[catalogs.algebra.fx]` with `passes = ["linear_chain"]` and
  `chain_canonical = false` restricts the live model experiment to linear
  collapse. Empty passes are valid, and repeated passes operate on the
  current graph. The original model is retained when the candidate fails
  parity or exceeds the configured promotion ratio. Partial traces are
  rejected before comparing costs. [Scan recipes](../proofline/config/data/recurrence_costs.json)
  give the work, traffic, scratch bytes and additional microseconds of each
  recurrence scheme. The configured chunk sweep uses the native scan planner
  with the same Roofline and launch models as the other plans.

## Calling discovery from Python

The public functions resolve omitted arguments against the active snapshot at
call time. This lets two requests choose different target workloads in the same
interpreter. For example:

```python
from typing import Any
from proofline import discover_egraph_rewrites, solve_einsum_and_hbl_io
from proofline.config import use_config

with use_config({"defaults": {
    "discover": {"atomic_dims": "k", "rank": 16},
    "discovery_api": {"preset": "lora_linear", "verify_numeric": False},
}}):
    report: dict[str, Any] = discover_egraph_rewrites()
    sizes: dict[str, int] = {"i": 128, "k": 256, "j": 64}
    coupled: dict[str, Any] = solve_einsum_and_hbl_io("ik,kj->ij", sizes)
    free: dict[str, Any] = solve_einsum_and_hbl_io("ik,kj->ij", sizes, atomic_dims=())
```

The configured comma-separated axes bind the first contraction. The explicit
empty sequence releases all axes on the second. The same precedence applies
to explicit `False` for `verify_numeric`, `verify_z3`, `eval_mode`,
`fp32_accum` and `emit_scaffold`. [API defaults](../proofline/config/data/defaults/discovery.json)
also select the template and recurrence kind. The standalone stability check
uses `stability_matrix_size`, `stability_ratio` and
`defaults.pareto.condition_number`; a variance workload instead supplies
its own `defaults.discover.mean_to_std`. Template saturation and direct
`TensorEGraph` construction share `catalogs.algebra.egraph.max_nodes`.
Free-form expressions have a separate `max_expression_nodes` budget.

## Contraction search and exact projection prices

For `proofline discover einsum 'ijk,jr,kr->ir' --dims i=256,j=256,k=256,r=64`,
the [Python front end](../proofline/discovery/contractions.py) parses the index
language, resolves the target and renders exact rational prices. The
[native projection study](../cpp/include/proofline/transformation/projection_study.hpp)
assembles one shared set of axis projections and atomic widths, verifies the
asymptotic and capped LP certificates, prices memory levels, balances tiles
and optionally plans all three contraction paths. The optional Z3 check
remains independent. The
[C++ search](../cpp/src/transformation/discovery.cpp) represents the live axes of a subset
by the intersection of its own indices with the union of the complement and
the requested output. Their volume is independent of the order of earlier
contractions. One pass over binary splits therefore suffices for two separate
objectives: minimizing arithmetic and minimizing modeled latency. It charges
unary reductions of private or repeated indices before the subset search.
The evaluation order preserves axis order and stable tie breaking during
reconstruction. The left fold remains a separate baseline.

The default exhaustive cutoff is ten inputs; change
`catalogs.algebra.hbl.exact_operand_limit` to trade exponential search time
for plan quality. Exhaustive search includes outer products and uses
O(3^n) split visits and O(2^n) subset states. Above the cutoff the solver
uses greedy pairwise decisions. This distinction matters for large sparse
networks, where [opt_einsum](https://optimized-einsum.readthedocs.io/en/stable/dp_path.html)
also exposes search-policy choices and
[alternative greedy objectives](https://arxiv.org/abs/2405.09644) can
change the selected contraction order.

The [projection LP](../cpp/include/proofline/projection_lp.hpp) maximizes
the sum of tile exponents subject to tensor projection capacities. It uses
a fraction-free dictionary of nonbasic columns, with one common denominator.
Pivots exchange original variable IDs so Bland's tie rule remains independent
of dictionary layout. Checked word arithmetic releases the GIL; if a product
needs more headroom the *same C++ template* is instantiated with an
arbitrary-precision integer adapter under the GIL. The study verifies packing,
covering and equality of objective values using exact integers. For capped
tiles the certificate is exact for the outward-rounded log capacities
(millionths of a bit); physical tile alignment is a subsequent heuristic.

## Native application replay

Against `6b2409a`, run the discovery benchmark below with
`PYTHONHASHSEED=0`. The 2026-12-22 replay (Linux x86-64, CPython 3.13.5,
GCC 14, candidate -O1, modeled H100) produced the same selected plans,
costs and witnesses across 118 reports. Only two diagnostic lists differed:
`mla_output` ordering and the representative of a same-time rejected
`mla_decode` product. Native candidate traversal follows insertion order
rather than the Python hash order of alternatives.

With numeric witnesses disabled, seven warmed groups of ten API calls
(median process CPU microseconds per call) measured `lora_linear` 2614→565,
`mla_decode` 6045→890, and `softmax_scale_absorb` 6621→586. The same setup
for `discover_egraph_from_expr("A@B@C@D@E@F", tensors, "h100", verify_numeric=False)`
with six 64×64 variables measured 9387→913. These local host observations
include parsing, policy dispatch, native planning and report construction;
accelerator execution is outside the measurement. See the [integration
cases](../tests/discovery/test_native_studies.py) for shared-term costing,
budget failures and projection/scan edge cases.

## Reproduce the earlier contraction comparison

2026-12-22, Linux x86-64, CPython 3.13.5, GCC 14 Release, pybind11 3.1,
modeled H100 BF16. From a checkout containing the built extension,
with a second checkout of revision `29fd769` at `$BASE`:

```bash
export PYTHONHASHSEED=0
python -S -B benchmarks/discovery.py --source "$BASE" --reports .temp/old.json
python -S -B benchmarks/discovery.py --source . --reports .temp/new.json
cmp .temp/old.json .temp/new.json
```

The [benchmark](../benchmarks/discovery.py) compared all 118 sorted JSON
records byte for byte: 11 graph templates, seven semiring cases, 40 stability
probes and 60 contraction problems (including seed 107 randomized cases).
The table gives median **host CPU time**, seven calls after a warmup, for
the complete solver, including three capped levels and Python report
assembly. Matrix chains alternate extents 512 and 128. These times measure
search and certification rather than GPU execution; absolute values depend
on host load.

| Operands | 29fd769 | Native |
|---:|---:|---:|
| 2 | 2.528 ms | 0.599 ms |
| 4 | 6.294 ms | 0.926 ms |
| 8 | 90.539 ms | 1.521 ms |
| 10 | 1026.750 ms | 2.930 ms |
