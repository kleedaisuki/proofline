# Indexed reductions: sweep shapes and compare checkpoints

The Python front end parses and rewrites named-index expressions, binds candidate
boundaries, emits source and performs optional symbolic and CPU checks. The C++23
[traffic and checkpoint kernels](../cpp/src/transformation/monoids.cpp) operate on axis projections,
dimensions, transfer multiplicities and machine rates. They receive no expression
names, preset IDs, Torch objects or target-specific heuristics. The
[checkpoint application](../cpp/include/proofline/transformation/scans.hpp)
selects the least-time cut in configured order and reports its speed and
traffic ratios against the designated reference boundary.

## One expression, many shapes

```python
from proofline.discovery.loop_ir import IRNode, parse_index_expr, sweep_hbm_bottlenecks

ir: IRNode = parse_index_expr("x=sum_k(A[i,k]*B[j,k]); sum_j(exp(x)*C[j,d])/sum_j(exp(x))")
shapes: list[dict[str, int]] = [
    {"i": 256, "j": 128 * n, "k": 16, "d": 32} for n in range(1, 129)
]
for dims, report in zip(shapes, sweep_hbm_bottlenecks(ir, shapes), strict=True):
    print(dims["j"], report["naive_hbm_bytes"], report["bottleneck_axes"][0]["exceeds_sm_sram"])
```

Each result has the same fields as `find_hbm_bottleneck_tensors`. The native call
evaluates all shape points together with the GIL released. Each input name
contributes the maximum volume of its accesses; each shared intermediate costs
one write plus one read per use. The per-SM capacity test compares an entire
intermediate with fast memory, not the occupancy of a specific proposed tile.
For indirect accesses the shape represents the accessed slice rather than the
extent of a backing allocation. The CPU evaluator is optional.

## Configure a new boundary

The shipped [policy](../proofline/config/data/monoids.json) compares full
materialization, retaining the reduced summary, and replay from inputs. Add
an alternative in `proofline.toml` or via `use_config`:

```toml
[catalogs.monoids.policy]
block_r = 128
seed = 19
num_splits = 8
rank_fractions = [0.125, 0.25]
window_fractions = [0.25, 0.5]
precision_probes = ["bf16"]

[catalogs.monoids.policy.cuts.fused_summary]
save = "summary"
moves = 2
input_moves = 2
output_moves = 3
work_passes = 2
replay_passes = 1
```

For input bytes I, output bytes O, retained state S, and work W, this proposes
a modeled time in seconds of `max((2 I + 3 O + 2 S) / BW, (2 + 1) W / F)`.
`save` selects `intermediates`, `summary` or `none`; the last requires zero
state moves. The `intermediates_full` entry supplies the reference for cost
ratios. Python selects the cheapest configured cut in declaration order on ties.
The emitted kernel reads the chosen saved tensors from the report, including
after that report leaves its original configuration scope. A custom cost model
is a hypothesis: the emitter supports summary retention, not synthesis of
arbitrary replay schedules. Compare the interpretation with the broader
[PyTorch rematerialization model](https://dev-discuss.pytorch.org/t/min-cut-optimal-recomputation-i-e-activation-checkpointing-with-aotautograd/467)
and [Checkmate](https://arxiv.org/abs/1910.02653), which solve different
optimization problems.

Explicit tile arguments override the catalog. Sampling extent, tile and split
counts, parity tolerance, and proof timeouts are also configurable. Polynomial
coefficients run from constant to highest power; the feature probe evaluates
degrees one through three, bounded by the supplied coefficient count.
`defaults.discover` supplies the device, dtype and input scale; a null device
or dtype inherits `defaults.analysis`.

## Probe controls and precedence

`catalogs.monoids.policy` supplies omitted Python arguments. An explicit
`seed=0` or `verify_cpu=False` takes precedence even when that value is
falsey. The `seed` drives discovery, approximation and tiled CPU probes.
`tile_input_scale` controls the tiled parity fixture (default 0.25), distinct
from the discovery workload input scale. `verify_cpu` and `verify_z3`
select parity and algebra checks; `split_axis` and `emit_backward_remat`
select generated entry points. `num_splits` is the split launcher's default
shard count, which can still be overridden at launch. CPU fold validation
uses `fold_shards` separately.

The fallback error budget is `max_rel_error` in the same catalog; an explicit
`None` on `discover_approximate_fallback` allows unbounded error. For a rank
fraction `r`, the dense factorization estimate adds
`cells × min(rows, columns) × (factorization_work + projection_work × r)`
to the original work. The default coefficients are 4 and 2, respectively.
They affect the ranking only; errors still come from the sampled expression.

## Measurement

2026-12-22, Linux x86-64 QEMU, CPython 3.13.5, GCC 14 Release, pybind11 3.1.
Median CPU time of seven warmed repetitions (`timeit.repeat` with
`timer=time.process_time`), single process, parsing excluded, default H100/BF16.
The workload is the expression and dimensions above. Compare commit `29fd769`
using a Python loop over `find_hbm_bottleneck_tensors` with the native batch API;
all 128 returned reports compared equal. A single lookup is point 1, repeated
128 times per repetition. Discovery is point 64 with CPU and Z3 verification
disabled, repeated 16 times. Values are per call.

| Operation | Baseline | Native + Python |
| --- | ---: | ---: |
| 128-point sweep | 73.34 ms | 2.33 ms |
| Single point, same IR | 523 µs | 96 µs |
| Discover and price cuts | 2.14 ms | 1.65 ms |

These times measure the analyzer, not a GPU. The changes include avoiding
repeated structural walks of immutable IR nodes; a sweep also amortizes
lowering and binding calls. [The integration tests](../tests/discovery/test_monoids.py)
exercise the capacity threshold, overrides, and metadata lifetime.
