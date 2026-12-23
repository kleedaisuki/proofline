# Paired measurements, localization and calibration

A measurement answers a different question from an analytical bound. It binds a pair
of implementations, an input layout, precision, hardware and an execution policy.
Reuse a saved result only after those identities and the reported statistics agree.
The public entry points are `benchmark_pair`, `validate_bench_report`,
`locate_operator_error`, `OnlineResidualCalibrator` and `OptimizationSession`.
The original modules `proofline.bench`, `proofline.error_locator` and
`proofline.autoloop` remain aliases of the corresponding `proofline.experiments`
modules, including their module-level test hooks.

## Configure an experiment

A project can put this in `proofline.toml`, bind an equivalent Python dictionary
with `use_config`, or supply a file via `--config`. Explicit call options win over
the scoped settings. Profiles are merged by field; omitted choices retain the
[packaged defaults](../proofline/config/data/defaults/commands.json).

```toml
[defaults.bench]
warmup = 4
iters = 30
seed = 71
dtype = "fp32"
history_bytes = 67108864
parity_chunk_elements = 1048576

[defaults.locate_error]
dtype = "fp32"
seed = 71

[defaults.autoloop]
session_min_speedup = 1.02
notes = "operator comparison"

[catalogs.tolerances.float32]
rtol = 0.0001
atol = 0.00001

[catalogs.measurements.paired]
cache_multiplier = 2.0
free_memory_fraction = 0.25
stream_drain_us = 200.0

[catalogs.measurement_devices.matching]
extra_models = ["orion12"]

[catalogs.error_localization.diagnosis]
causal_probes = 4
causal_reduction_pct = 50.0

[catalogs.residuals.online]
min_loo_gain_pct = 0.000001
```

Python, CLI and MCP resolve options from the active configuration at call time.
The benchmark and error locator each inherit `defaults.analysis.dtype` when their
own dtype is unset. Their seeds and trial budgets are independent. For instance,
the following call uses the configured localization seed but explicitly selects FP64:

```python
import torch
from proofline.config import use_config
from proofline.experiments import locate_operator_error

with use_config({"defaults": {"locate_error": {"seed": 71}}}):
    discrepancy = locate_operator_error(
        torch.nn.Identity(), torch.nn.ReLU(), (2, 16), backend="cpu", dtype="fp64"
    )
print(discrepancy["worst_output_witness"])
```

`OptimizationSession.create` pins the resolved GPU, dtype and thresholds to the
session. The Python creation threshold uses `autoloop.session_min_speedup`
(shipped: 1.02); standalone ranking and CLI/MCP initialization use
`autoloop.min_speedup` (shipped: 1.0). Each local evaluation resolves its own
warmup, iterations and seed from `autoloop`. Local and externally recorded trials
both take the current `autoloop.notes`; pass `notes=""` to clear the note for
one trial. See [scoped options](../tests/experiments/test_scoped_options.py).

For a first CPU run use two implementations of the same operation. The resulting
distribution shows the cost of the comparison and ordinary timing noise, rather
than an expected speedup.

```bash
proofline bench torch.nn:ReLU torch.nn:ReLU --input 32,512 --backend cpu --json
```

The cache and drain policies apply to accelerator measurements. The cache request
is bounded by the configured cap and free-memory share. Drain times are heuristics
for asynchronous work, not per-kernel measurements. The tolerance catalog applies
to benchmark parity and error localization. Per-call `atol` and `rtol` can override
it separately. `extra_models` extends the list of model tokens accepted for
workload identity checks; variants such as PCIe and SXM still have to match.
The [measurement policy](../proofline/experiments/policy.py)
contains the decoders; [measurement defaults](../proofline/config/data/measurements.json)
and [tolerances](../proofline/config/data/tolerances.json) are data.

## Isolating Python models across interpreter versions

The measurement and localization paths share a [receiver analysis](../proofline/experiments/measurement/bytecode.py).
An instance write such as `self.calls += 1` belongs to the clone if `self`
still names its original parameter. CPython 3.14 introduced
[borrowed local loads](https://docs.python.org/3.14/library/dis.html#opcode-LOAD_FAST_BORROW);
the receiver is the same as for an owning load. Fused loads preserve stack
order, while a fused store/load can also rebind a parameter. The regression
[examples](../tests/experiments/test_bytecode_provenance.py) exercise the
running interpreter's compiler, including rebinding and dynamic lookups.

Starting in 3.14, [deferred annotations](https://peps.python.org/pep-0649/)
can run user code on the first read. Inspection must distinguish cold resolvers
from cached dictionaries edited in place. The [metadata reader](../proofline/experiments/measurement/annotations.py)
uses the direct references visited by CPython's function object rather than
requesting annotation evaluation. The class inspector verifies the standard
NamedTuple resolver, dataclass metadata and lazy documentation descriptor by
identity or contents. Session fingerprints preserve existing values for inert
annotation declarations, and include resolver code and captures for dynamic
expressions. These interpreter-specific cases were exercised on CPython 3.14.7
and 3.15.2 on Linux x86-64 on 2026-12-22.

## Where decisions live

| Owner | Contract |
|---|---|
| [Trial and template](../proofline/experiments/measurement/trial.py) | Resolve device, input graph and aliases; a concrete trial pins the settings for the paired run. |
| [Probe](../proofline/experiments/measurement/probe.py) | Check initial mutation and output behavior on isolated targets; compare against an FP32 reference where applicable. |
| [Collector](../proofline/experiments/measurement/timing.py) | Own timed clones, order, RNG alignment, cache perturbation and retained history. Warmup and the post-warmup check precede timed samples. |
| [Native statistics](../cpp/include/proofline/statistics.hpp) | Resample adjacent AB/BA observations as a unit. Compute block-weighted order statistics from presorted observations and retain exact median operands. |
| [Observation adapter](../proofline/experiments/measurement/statistics.py) | Preserve bench.v2's seeded draws and rational quantiles. Derive a typed pair for native assessment and separately format the wire record. |
| [Paired study](../cpp/include/proofline/evidence/paired.hpp) | Determine timing exclusions, parity, exact block signs and significance, conflicting metrics, regression gates and workload-scoped evidence tiers. |
| [Replay](../proofline/experiments/measurement/validation.py) | Independently reconstruct environment, sample protocol, inference, workload binding and parity from persisted evidence, then apply the same decision function. |
| [Error localization](../proofline/experiments/error_locator.py) | Capture layer outputs, compare identity-preserving trees and run controlled substitutions. [Native parity](../cpp/include/proofline/parity.hpp) and [witness scans](../cpp/include/proofline/witness.hpp) consume contiguous buffers. |
| [Diagnosis](../cpp/include/proofline/evidence/diagnosis.hpp) | Plan the intervention budget by invocation, test [direct versus upstream effects](../cpp/include/proofline/evidence/intervention.hpp) and choose the primary witness. |
| [Optimization sessions](../proofline/experiments/autoloop.py) | Bind and resume experiments. The [native session rules](../cpp/include/proofline/evidence/autoloop.hpp) own shortlisting, drift-capped paired promotion and stopping; [residual selection](../cpp/include/proofline/evidence/residual.hpp) compares identity, median and affine models on held-out observations. |

## Native evidence boundary (2026-12-22)

`evidence::paired::assess_pair(Study)` consumes prepared observations. The
producer and replay reader submit the same typed facts; replay derives them
from raw samples rather than trusting verdict fields. An isolated pair can
support a speedup estimate yet bind only the baseline of a proposed plan.
The consumer's tier records this restriction separately from the original
experiment. A missing timing estimate and a short but valid measurement are
different cases: the latter still supports a point comparison.

The sign test compares each AB/BA block using the exact residual of an
ordered two-term sum, halving both sums first if both overflow. Ties stay
outside the binomial tail. The native accumulator uses integer coefficients
and rounds the final dyadic probability once. For a rational regression
observation `r` and any binary64 limit `t`, `r <= t` exactly when the least
binary64 number at or above `r` is at most `t`. Carry that ceiling for the
point and interval gates and the nearest value for display. See the
[boundary scenarios](../tests/experiments/test_paired_decisions.py).

The residual model is a snapshot of a sample revision. A new measurement
invalidates the cached fit; a previously acquired result retains its
coefficients and observed range. Session persistence records samples and
fit policy, rebuilding the native snapshot upon restoration.

### Error localization

A module path is not a unique intervention target: the same layer can run
many times. `diagnosis::ProbePlan` accepts aligned invocation rows and returns
indices into that snapshot. Its substitution budget includes failed or
unobserved attempts. An amplifier with a small incoming discrepancy can pass
a tolerance check yet magnify earlier error. If a probe attributes the effect
to its inputs, the plan uses remaining probes on earlier discrepancies,
including those below tolerance. Resolving every earlier hooked discrepancy
is a prerequisite for attributing the error to an unhooked operation.

Only the host holds modules, tensors and hook handles. It reports bypass,
input substitution, output substitution and quantized-reference observations
to the [intervention rules](../cpp/include/proofline/evidence/intervention.hpp).
The [native cases](../cpp/tests/evidence/diagnosis.cpp) exercise backtracking,
evidence precedence and thresholds immediately before display rounding.

### Timing protocol

The report schema fixes statistical semantics. In `proofline.bench.v2`, inference
requires at least six balanced blocks (12 paired trials). A nonzero sign on each
of six independent exchangeable blocks can reach a two-sided p-value of 0.03125.
A percentile interval for the median ratio and a sign test for block-mean
dominance answer different questions; disagreement is recorded, not averaged.
The 2,000 replicates, bootstrap seed 0, and interval definition belong to the
wire protocol. The trial seed controls input generation, separately. Changing
the replay protocol requires a new report version with a compatible reader.

The C++ kernel requests random words in batches. The Python adapter supplies
the [seeded Random stream](https://docs.python.org/3/library/random.html);
taking the high bits with rejection keeps the existing
[CPython randrange behavior](https://github.com/python/cpython/blob/3.13/Lib/random.py).
A weighted histogram of the four midpoint operands avoids repeated rational
allocations. The exact regression interval uses integer ratios and refines tied
order-statistic windows. Extremely large intermediate sums are represented by
block multiplicities for exact reconstruction. Tests compare against independent
draws and exact boundary cases in [test_measurement.py](../tests/experiments/test_measurement.py).

New reports retain measurement and idle policies. Historical v2 reports that
omit those fields use the shipped defaults, not ambient project overrides.
New optimization sessions persist the fit policy; old files recover the original
defaults. A model that runs correctly but cannot be fully traced may still be
measured explicitly: the session identifies the trace error and excludes partial
analytical estimates from pruning. See the [session replay cases](../tests/experiments/test_autoloop_calibration.py).

For the broader rationale behind recording replication units and effect estimates,
see Kalibera and Jones, [Rigorous Benchmarking in Reasonable Time](https://kar.kent.ac.uk/33611/).
AB/BA pairing controls local order effects; different processes or hardware can
still introduce variability outside the measured sample.

## Evidence migration replay (2026-12-22)

Compared with `6b2409a` on Linux x86-64, CPython 3.13.5, GCC 14.2
(`-O1 -DNDEBUG`). The Python and native decisions agreed on 500 paired
histories (1–63 pairs, 86 resamples per eligible history), including exact
and rounded thresholds. Separate checks compared 10,000 positive binary64
blocks against exact rational sums and 286 binomial tails against Python
integer combinations. The [paired scenarios](../tests/experiments/test_paired_decisions.py)
retain difficult boundaries. Diagnosis replay compared 12,000 combinations
of deterministic and unstable replays, finite and nonfinite errors and
static evidence; 1,500 layer hierarchies matched the previous probe order
and localization. Another 50,000 intervention scores agreed at protocol
precision, including the unrounded attribution decision.

For the generated lognormal histories described below, nine alternating
pairs comparing the old and new inference adapters over the **same**
bootstrap engine yielded median process CPU times of 3.79 → 3.44 ms
(12 pairs), 7.86 → 8.78 ms (30), 71.08 → 68.94 ms (300) and
228.22 → 198.55 ms (1,200). Shared-host variability and identical bootstrap
work support interpreting these as integration costs rather than an overall
speedup claim.

## Host-side comparison, 2026-12-22

Reference: `29fd769`; candidate: native-engine migration. Linux x86-64, CPython
3.13.5, PyTorch 2.16.0+cpu, GCC 14 Release. These are elapsed times for **analyzer
work**, not GPU application latencies. The host was shared during the run.

For each row, use a fresh `random.Random(n)`, draw `n` baseline lognormal
latencies (μ=3.0, σ=0.12) then `n` candidate latencies (μ=2.8, σ=0.12).
After one warmup, alternate reference and candidate order over nine pairs and
compare all returned fields including exact rational bounds. Wall-time medians:

| Paired trials | Reference (ms) | Native-backed (ms) |
|---:|---:|---:|
| 12 | 69.467 | 2.584 |
| 30 | 94.036 | 6.361 |
| 300 | 583.491 | 42.231 |
| 1,200 | 2,735.345 | 135.904 |

To time the same input in either checkout with a matching CPU environment:

```python
import random
import statistics
import timeit

from proofline.bench import _paired_bootstrap_stats_with_exact as infer

n: int
for n in (12, 30, 300, 1200):
    data: random.Random = random.Random(n)
    base: list[float] = [data.lognormvariate(3.0, 0.12) for _ in range(n)]
    cand: list[float] = [data.lognormvariate(2.8, 0.12) for _ in range(n)]
    infer(base, cand)
    runs: list[float] = timeit.repeat(lambda: infer(base, cand), repeat=9, number=1)
    print(n, statistics.median(runs) * 1000, "ms")
```

Additional differential checks covered 82 timing histories (including subnormal
and overflow cases), 482 old/new reader comparisons on real CPU reports and
missing fields, 1,200 residual fits, and 200 candidate sets with partially known
memory. A fresh affine fit on 512 observations took 331.43 → 2.48 ms (five-run
median, x uniform on [1,1000], y = 1.15x + 20 + Gaussian noise with σ=0.04x).
A 1,024-candidate all-frontier stress case took 201.02 → 1.24 ms for both
dominance sets (latency 100 + 2.25i, memory 10000/(i+1), domain i mod 2).
Those gains depend on sample count and how quickly dominated candidates can be
discarded. Inputs with unknown memory are tracked separately per domain.
