# Configuring Proofline

The Python front end resolves a configuration **once per invocation**. It turns
named entries into typed inputs and compiles formulas before submitting work to
the native engine. The same configuration can describe multiple workloads,
hardware assumptions, and search policies. Changing data does not require a
rebuild.

## Try it

From the checkout, after installing Proofline:

```bash
proofline config validate examples/lab.toml
proofline config show examples/lab.toml --catalog devices --entry lab_h100
proofline --config examples/lab.toml check --json
proofline --config examples/lab.toml schedule gemm --policy lab
proofline --config examples/lab.toml solve --json
proofline solve examples/lab.toml --set m=1024
proofline --config examples/lab.toml fit
proofline --config examples/lab.toml fit lab_decoder --gpu 2xh200 --quant bf16
```

[lab.toml](../examples/lab.toml) assumes a particular sustained bandwidth and
hourly rate. The first fit evaluates a 24-layer decoder on the new device; the
second keeps the model and context lengths and changes the device and precision.
The projection inherits `torch.nn:Linear`, its input width and bias choice from
[targets.json](../proofline/config/data/targets.json). Its new output width and
batch size give `2 × 1024 × 512 × 2048 = 2,147,483,648` FLOPs. The schedule
command searches a named subset of tile shapes at the same dimensions. The
program models a single cold-weight matrix product for three batch sizes. Its
middle point charges the same FLOPs. The native solver uses the configured
resource rates for a bound, whereas the schedule search evaluates explicit
candidate tiles and their memory behavior. Their times can differ.

For ongoing work, put just the differences in `proofline.toml` in your working
directory. For example:

```toml
version = 1

[defaults.analysis]
gpu = "lab_h100"
dtype = "bf16"

[catalogs.devices.lab_h100]
extends = "h100"
name = "Lab H100"
BW = 2.8e12
hourly_usd = 2.50

[catalogs.schedules.gemm]
tiles = [[64, 64], [64, 128], [128, 128]]
```

Run `proofline schedule gemm --m 1024 --n 2048 --k 512`. The candidate search
will use the supplied tile list with the remaining options inherited from
[schedules.json](../proofline/config/data/schedules.json). For an existing named
entry such as `gemm`, supply its changed fields directly. Use `extends` to derive
a **different** entry from a parent.

## Resolution and replay

1. Shipped [defaults](../proofline/config/data/defaults.json), [command
   conventions](../proofline/config/data/defaults/commands.json) and
   [catalogs](../proofline/config/data).
2. `./proofline.toml`, if present in the process working directory.
3. The TOML or JSON file named by `PROOFLINE_CONFIG`, if set.
4. An explicit `--config PATH`, a positional file for `config show|validate`,
   or the corresponding Python overlay.
5. Explicit command arguments for that operation.

Files use UTF-8. Version 1 accepts four top-level keys, all optional: `version`,
`defaults`, `catalogs` and `program`. TOML tables and JSON objects merge
recursively; scalar values and arrays replace earlier values. Inheritance is
resolved **after** the layers merge, so changing a parent updates its children
where they have not overridden it. A row can extend one row in the same catalog.
Keys are case-sensitive; quote dotted identifiers in TOML, for example
`[catalogs.models."qwen3.8-flash-next"]`.

Command settings sit under `defaults.<command>`. A null GPU or dtype convention
in the shipped command table inherits `defaults.analysis`. A concrete command
value wins over this general convention. Thus `defaults.fit.quant` controls
LLM serving precision while `defaults.check.dtype` sets the PyTorch trace dtype.
Use `defaults.trace.nonzero_ratio` and `defaults.trace.scalar_default` for
assumptions about data-dependent masks and scalars. A trace describes the path
selected by these assumptions.

The [workloads example](../examples/workloads.toml) uses `defaults.check.target`,
`defaults.diff.target_a` and `defaults.diff.target_b` to select named recipes. It
also defines a custom quantization sweep and a comparison device list for `fit`.
Use an explicit positional target or `--input` for one-off changes.

```bash
proofline config show --catalog formats --entry nvfp4
proofline config show examples/lab.toml --defaults fit
proofline config show examples/lab.toml --defaults fit --field gpu
proofline config show examples/lab.toml --catalog targets --entry projection --field params --field out_features
proofline --config examples/lab.toml config show --json > resolved.json
proofline config validate resolved.json --json
```

Plain output shows the source chain; selecting one entry also shows the last
source to patch that row. Repeat `--field` to descend through nested keys and
locate the source of one value, including inherited values. In the example above
`out_features` comes from `lab.toml`, while `in_features` comes from the
packaged `targets.json`. JSON output contains only the requested data.
Selecting one `--defaults` section resolves inherited values for its own keys.
Use `snapshot.setting_source("fit", "gpu")` to identify the layer supplying
the effective selector, and `snapshot.has_override("fit", "gpu")` to ask
whether any layer assigned that specific field, even when equal to its default.
The full document expands inheritance, retaining null conventions for command
fallbacks. It records configuration, not external files, CLI arguments, model
weights or runtime measurements. To replay against just the package and an
exported document, use `load_config("resolved.json", discover=False)` in Python.

## Which data to edit

| What changes | Entry points |
|---|---|
| Devices, rates and occupancy | [devices](../proofline/config/data/devices.json), [formats](../proofline/config/data/formats.json), [architectures](../proofline/config/data/architectures.json) |
| Models, serving and cache precision | [models](../proofline/config/data/models.json), [serving](../proofline/config/data/serving.json), [quantization](../proofline/config/data/quantization.json) |
| Trace work and operator classification | [work models](../proofline/config/data/work_models.json), [operators](../proofline/config/data/operators.json) |
| Search, fusion and compilation | [GEMM and spatial](../proofline/config/data/schedules.json), [other kernels](../proofline/config/data/nongemm.json), [fusion](../proofline/config/data/fusion.json), [launch policy](../proofline/config/data/launch_policy.json) |
| Distributed experiments | [topologies](../proofline/config/data/topologies.json), [interconnects](../proofline/config/data/interconnects.json), [storage](../proofline/config/data/storage.json), [reliability](../proofline/config/data/reliability.json) |
| Paired experiments and interpretation | [tolerances](../proofline/config/data/tolerances.json), [reconciliation](../proofline/config/data/reconciliation.json), [comparison metrics](../proofline/config/data/metrics.json) |

Use `config show --catalog NAME --json` to see the expanded rows. A calibrated
hardware profile remains a standalone input to `--gpu`. A model directory's
`config.json` remains a model input. Both differ from a Proofline overlay:
the overlay names and combines policies for multiple commands.

The `program` table describes a workload with input axes, expressions, stage
demands and dependencies. See [numeric formulas](expressions.md). Solver resource
names and objectives are user-defined. A program's explicit resource or
objective table takes the place of the corresponding `defaults.solver` table.

## Python and concurrent workloads

```python
from proofline.config import Configuration, load_config, settings, use_config, validate_config
from proofline import GPU_PRESETS

lab: Configuration = load_config("examples/lab.toml", discover=False)
validate_config(lab)
with use_config(lab):
    assert GPU_PRESETS["lab_h100"].BW == 2.8e12
    with use_config({"catalogs": {"devices": {"lab_h100": {"BW": 2.5e12}}}}):
        assert GPU_PRESETS[settings("analysis")["gpu"]].BW == 2.5e12
    assert GPU_PRESETS["lab_h100"].BW == 2.8e12
```

`current_config()` lazily pins a snapshot on first use. A new CLI invocation
discovers files afresh unless its caller has bound a snapshot explicitly.
`use_config(snapshot)` binds that exact snapshot; passing a path or mapping
overlays the active scope. Exiting restores the prior binding, including on an
exception. A single imported catalog follows the active context. Python
[context variables](https://docs.python.org/3/library/contextvars.html) isolate
async tasks. Pass the snapshot to a new worker thread and enter
`use_config(snapshot)` there when the worker should share it.

The raw, read-only view is available through `snapshot.catalog(name)` and
`snapshot.settings(section)`. Arrays become tuples and objects become immutable
mappings. `snapshot.effective_settings(section)` gives the command a private
copy with analysis conventions applied. `snapshot.to_dict()` creates detached,
JSON-compatible data.
Typed decoders and derived lookup tables cache their values within a snapshot;
a new overlay gets an independent cache.

## Validation boundaries and extensions

- **Load** parses the document, checks finite values, schema version, known
  sections, default types and structural rules, and resolves changed catalog
  inheritance. A missing parent or a cycle reports the catalog path.
- **Lookup** decodes a row with the domain's typed adapter. A configuration
  that only selects a GPU does not require importing unrelated domains.
- **Validate** decodes all catalog entries, runs cross-entry checks and compiles
  a supplied program. Model tracing, searches and hardware calibration are
  separate operations. In particular, validating a factory recipe checks data;
  running `check` imports the specified Python module and constructs its model.
- **Run** executes with that context. Changing a file affects a new acquisition,
  not an already-running calculation.

[Numeric field domains](../proofline/config/schema/numeric.json) are shared by
the configuration reader and CLI. For check, fit, diff and schedule the MCP
descriptions and numeric request decoders use those same domains. For instance,
`gen_len = 0` is a prefill-only workload; `prompt_len` is a positive integer;
`prefix_hit` for fit is a fraction from zero to one. An inherited typo reports
the field and the source that supplied it.

Use a catalog name for a known model, `@recipe` for a named target, or a
qualified path such as `./future-model` for an artifact supplied later. Validation
checks bare names, inline architecture fields and Python factory syntax without
calling the factory or fetching a Hub repository. A referenced GPU JSON file
is checked if present. A missing profile can be mounted on the execution host;
a program that binds that device already needs the file at compilation time.

A resource accepts a nonnegative literal or a [formula](expressions.md). A
literal below zero is invalid whether written as a number or a signed numeric
string. A formula may refer to program inputs. The interpreter evaluates it
on the first positive demand: an unused link can have a rate of zero, while a
positive demand requires a positive rate. A `seconds_per_unit` value of zero
models a free operation. See the [program language](program.md) for units.

For a new policy domain, put plain records in `proofline/config/data/NAME.json`
and expose a module-level `Catalog("NAME", decode)`. Its decoder takes the entry
key and a read-only mapping, and returns a typed value. For relationships among
rows, supply a module-level `validate_catalogs() -> None`. Register the module in
[validation.py](../proofline/config/validation.py). Only shipped adapter modules
participate. The [snapshot tests](../tests/config/test_snapshots.py) cover
precedence, late inheritance, JSON replay and nested task isolation.

### Why snapshot-local caches?

The composition rule follows the familiar [Hydra convention of ordered
dictionary overlays](https://hydra.cc/docs/1.3/advanced/defaults_list/), but
the application supplies a finite typed catalog instead of executable plugins
in the input document. A process-global cache keyed only by device name would
mix estimates from two concurrent experiments overriding the same device.
Use `current_config().memoize(factory)` for a derived lookup shared within one
snapshot; use a stable, side-effect-free, zero-argument function as the key.

Development measurement, Dec 22 2026, configuration v1, Linux x86-64, CPython
3.13.5, warm package data, [lab.toml](../examples/lab.toml), 64 catalogs and
646 entries in that checkout. Median per operation from five `timeit.repeat`
runs. The numbers describe frontend costs during development, not end-to-end
speedups or hardware measurements.

| Operation | Calls per run | Median |
|---|---:|---:|
| Decode the same raw `lab_h100` row with `decode_device` | 300 | 47.7 µs |
| Retrieve `GPU_PRESETS["lab_h100"]` in the same scope | 100,000 | 0.24 µs |
| Merge `analysis` and `forge` dictionaries on each call | 10,000 | 4.93 µs |
| Resolve `effective_settings("forge")` from the same scope | 10,000 | 0.43 µs |
| `load_config("examples/lab.toml", discover=False)` | 50 | 1.17 ms |
| Same load followed by `validate_config` on each new snapshot | 3 | 26.4 ms |
