# Describing a cost program

A program describes work and the resources it consumes. The same interpreter can price
matrix products, a sequence of service requests, or two producers sharing a network.
Resource names have no intrinsic meaning to C++. Capacities, formulas, constraints
and optimization directions come from the document.

## A complete example

Save this as `copy.toml`. It models two transfers which overlap in time but share
one bus, followed by a synchronization point.

```toml
version = 1

[program]
name = "copy_and_join"

[program.inputs]
copies = [1, 2, 4]
payload = 1048576

[program.resources]
bus = 32e9
event = { seconds_per_unit = 2e-6 }

[[program.stages]]
name = "left"
demand = { bus = "payload" }

[[program.stages]]
name = "right"
demand = { bus = "payload" }
repeat = "copies"

[[program.stages]]
name = "join"
after = ["left", "right"]
demand = { event = 1 }

[program.metrics]
payload_per_s = "demand_bus / latency_s"

[program.constraints]
deadline = "latency_s <= 0.00015"

[program.objectives]
latency_s = "min"
payload_per_s = "max"
```

```bash
proofline config validate copy.toml
proofline solve copy.toml --json
proofline solve copy.toml --set 'copies=[1,4,8]' --frontier --json
proofline solve --schema
```

For `copies=1`, each transfer needs 32.768 µs of bus time. A dependency path
through one transfer and the join requires 34.768 µs. The combined bus demand
requires **65.536 µs**, which sets the bound. Four right-hand copies bring
the total to 163.84 µs and violate the deadline. The join can start only after
the transfers. The capacity bound by itself does not place that join on a
timeline: both numbers are lower bounds, not a simulated completion time.

For a more detailed study, run:

```bash
proofline solve examples/offload.toml
proofline solve examples/offload.toml --gpu h200 --dtype bf16 --set tokens=256 --json
proofline solve examples/checkpoint.toml
proofline solve benchmarks/split_k.json --frontier --json
```

[Offload](../examples/offload.toml) compares residency, price and throughput
as a parameter fetch overlaps local routing. [Split-K](../benchmarks/split_k.json)
searches 32,768 tile and partition choices, excludes 160 configurations exceeding
the double-buffer limit, and retains 18 equal minima under the supplied H100 model.
These equations are a user workload, separate from the richer built-in
[schedule applications](scheduling.md).

## Named cases and independent axes

The [checkpoint study](../examples/checkpoint.toml) asks which storage tier and
number of writers can flush 32 GiB within ten seconds. Each tier quotes a
specific **combination** of per-writer rate, total rate, startup cost and price.
Putting four lists in `inputs` would create a Cartesian product, inventing
offers that a provider never made. Put correlated fields in `cases` instead:

```toml
[program.cases.shared]
writer_Bps = 0.5e9
aggregate_Bps = 6e9
setup_s = 0.003

[program.cases.reserved]
extends = "shared"
writer_Bps = 1.5e9
aggregate_Bps = 16e9

[program.inputs]
writers = [1, 4, 16, 64]

[program.resources]
storage = "min(writers * writer_Bps, aggregate_Bps)"

[[program.stages]]
name = "flush"
demand = { storage = "32 * 2**30" }
```

Each named row binds the same set of numeric fields, in any order. Forward
inheritance works exactly as in the catalog language. Cases without `device`
or `dtype` use only the resources declared in the program, independent of the
default GPU. Add either selector to cross the rows with hardware profiles.
Enumeration order is device, format, case, then the input axes. Each record
exposes the label as `case` and the resolved row as `case_values`.

The full example includes a third tier, serialized setup, a deadline, and a
price objective. Seven of the twelve choices meet the deadline. The four
nondominated choices include 16 writers on the archive tier (8.942 s, $0.0688)
and 16 reserved writers (2.195 s, $0.3856). These are predictions under the
example's illustrative assumptions.

## Evaluation order and units

The CLI accepts a standalone program or a complete [configuration](configuration.md)
with a `program` table. Use the latter to carry an overlay of catalogs and defaults.
In Python, pass either shape as a mapping, or pass a TOML/JSON path.

| Field | Role |
|---|---|
| `name` | Optional diagnostic label. |
| `device`, `dtype` | One name or an array of names. Hardware studies inherit omitted selectors from `defaults.analysis`. |
| `cases` | Optional named numeric records. Explicitly select a device or format to combine cases with hardware fields. |
| `inputs` | Named scalar constants and nonempty numeric arrays. Each array is an independent axis. |
| `let` | Named [expressions](expressions.md). References within the table can point forward. |
| `require` | Named predicates evaluated after `let` and before scheduling. Excluded rows have diagnostic inputs and no time estimate. |
| `resources` | Named rates in work units/s, or `{seconds_per_unit = expression}`. An explicit table replaces the default resource set. |
| `stages` | Nonempty array. Each stage has a unique name, a `demand` mapping and/or per-iteration `latency` in seconds. |
| `metrics` | Additional formulas over the frame, including built-in results. |
| `constraints` | Named predicates evaluated on completed cases, retaining diagnostic metrics. |
| `objectives` | Names of slots to minimize or maximize. Directions are `min` or `max`. The shipped default minimizes `latency_s`. |

Inputs, stage names, resource names and calculated variables are identifiers. A
stage can use `after = ["a", "b"]` for direct dependencies; the default is an
independent root. The linker resolves forward references and rejects cycles.
`when` is a numeric predicate or a boolean. A false predicate or a zero
`repeat` bypasses charges while preserving dependency order. A positive repeat
is a sequential integer count. Formulas use binary64; exact large integer
counting belongs in a dedicated mechanism. Use `require` for structural
constraints and guarded expressions for operations with a limited mathematical
domain. A calculation error names the candidate, field and failing expression.

The frontend binds the following **per-device** inputs from the selected
[hardware and numeric format](hardware.md). It supplies `devices` separately
for specifications such as `8xh200`; the formula determines how resources scale.

- `peak_flops` (FLOP/s), `bandwidth`, `host_bandwidth`, `interconnect_bandwidth` (bytes/s).
- `tau_graph`, `tau_eager` (seconds), `element_bytes`, `activation_bytes` (bytes per element).
- `vram_bytes`, `usable_vram_bytes`, `sram_bytes`, `sm_sram_bytes`, `sm_count`, `hourly_usd`.

The [default resources](../proofline/config/data/defaults.json) are
`compute = peak_flops`, `memory = bandwidth`, and `dispatch` with
`seconds_per_unit = tau_graph`. Supply a demand explicitly to charge it.
A zero-cost operation can use `seconds_per_unit = 0`. A capacity is evaluated
on its first positive use. A disabled path can therefore refer to a transfer
link that is absent on a particular candidate.

## The native reduction

For each active stage, scale all demands and its optional latency by its repeat
count. Its duration is the maximum of the resulting resource times and the
latency floor. Stage finish is duration plus the latest parent finish. A second
reduction charges all uses of each resource across the entire graph, even if they
are on parallel paths.

| Slot | Units and meaning |
|---|---|
| `duration_X`, `finish_X` | Seconds at stage X, before shared-capacity reconciliation. |
| `demand_R`, `time_R` | Total demand and minimum service seconds for resource R. |
| `critical_path_s` | Latest finish across all dependency paths. |
| `resource_bound_s` | Largest resource service time. |
| `latency_s` | Maximum of the two lower bounds above. |
| `serial_s` | Sum of modeled stage durations, a separate serial reference. |

The [C++ plan](../cpp/src/performance/program.cpp) evaluates all contexts and the Cartesian
product with the last input axis varying fastest. JSON contains zero-based case
IDs. `frontier` lists the IDs of all nondominated feasible rows, in enumeration
order. A row is dominated when another is at least as good on every objective
and strictly better on at least one. Ties are retained. The human-readable CLI
prints those witnesses. JSON includes every row unless `--frontier` is supplied.
One row may violate several predicates, so rejection counts need not sum to
the number of rejected points. An empty feasible set returns `infeasible`
(CLI status 1). Invalid documents and arithmetic errors use CLI status 2.

## Compile once and reuse

```python
from typing import Any
from proofline import CompiledProgram, compile_program

plan: CompiledProgram = compile_program("examples/offload.toml")
report: dict[str, Any] = plan.solve(frontier_only=True)
assert report["evaluated"] == 36
assert report["feasible"] == 21
for row in report["rows"]:
    print(row["device"], row["dtype"], row["inputs"], row["objective_values"])

# Change the input axes, retaining the machine and policy snapshot.
subset: dict[str, Any] = plan.solve({"tokens": [64, 128], "resident": 1})
assert subset["evaluated"] == 8
```

`compile_program` freezes machine values and resolves references to frame slots.
Each call owns its native evaluation scratch; independent calls may overlap.
Use `frontier_only=True` to skip constructing full diagnostic records for all
losing candidates. For a single objective the interpreter tracks just the
running winners. For multiple objectives it first retains objective columns
and case IDs, then replays frontier points for their detailed records.
See the [independent cost and ordering checks](../tests/engine/test_interpreter.py).
The [checkpoint differential](../tests/engine/test_resource_programs.py)
generates 512 dependency graphs and checks 36,864 candidate records against
direct resource arithmetic, including shuffled stage declarations, duplicate
objectives, early exclusions and replay of the nondominated cases.

## Native application contract

The [resource study](../cpp/include/proofline/performance/resource_study.hpp)
is the performance context's native use case. Python resolves configuration,
machine profiles and inherited case rows and translates formula syntax into
symbolic instruction tapes. The study orders the definitions, stages and
metrics, binds the tapes to those columns, links named objectives and crosses
machine samples with the case rows. A document containing only cases has no
machine requirement. Calling `solve` with named overrides replaces only the
specified axes for that invocation.

The [C++ example](../cpp/tests/performance/resource_study.cpp) builds a
two-machine study with two correlated service levels. It uses first-use
expression symbols rather than precomputed slot numbers. The same API works
in a standalone consumer linking `proofline::kernel`:

```cpp
#include <proofline/performance/resource_study.hpp>

using namespace proofline::performance;

StudyResult best_copy(ResourceProgram description) {
    const ResourceStudy study(std::move(description));
    return study.solve({{"bytes", {4096, 8192}}}, true);
}
```

A result retains its schema after the study is destroyed. For each
`record` in `result.points().rows`, use `result.scenario(record.id)` to
recover the machine, precision and case. A frontier can omit arbitrary
rows, so the position of a witness in the returned vector is distinct from
its candidate ID. Resolve a column once with `result.layout().slot("latency_s")`.
When that slot lies beyond a row's frame, a failed requirement skipped
the measurement. The original positional `program::Plan` API remains
available when a caller already has an ordered numerical model.
