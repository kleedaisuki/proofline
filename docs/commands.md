# Configured commands and transports

The CLI and MCP translate input to **the same application requests**. A request
can identify a model, a hardware or search policy, or a program for the native
interpreter. Command handlers own presentation. A catalog, rather than a
specific CLI invocation or prompt, can pin the workload a team compares in CI.

## Run a whole experiment from one file

From the repository root, after installation:

```bash
proofline config validate examples/workloads.toml
proofline --config examples/workloads.toml check --json
proofline diff --config examples/workloads.toml --markdown
proofline --config examples/workloads.toml fit
```

[The example file](../examples/workloads.toml) defines two linear projections
and a serving comparison. Both projections use a 32 × 768 input. Only the
candidate output width changes from 768 to 384, so its multiply-add work
halves. The modeled latency depends on the limiting resource. The serving job
compares H100 and H200 at a fixed prompt length and uses two KV cache formats.

To try a variant without editing the shared experiment:

```bash
proofline check @narrow --input 64,768 --dtype fp32 --config examples/workloads.toml
proofline --config examples/workloads.toml diff --gpu h100 --gpu-b h200
proofline --config examples/workloads.toml fit --gpu 4xh100 --sweep default
```

In the absence of a configured target, the positional argument is required as
before. `--config` may appear before or after a verb. A command snapshots its
configuration for the entire invocation. See [configuration resolution](configuration.md)
for working-directory, environment, explicit file, and Python scope precedence.

## Target recipes

A leading `@` explicitly selects an entry in `catalogs.targets`. Example:

```toml
[catalogs.targets.block]
target = "examples/quickstart_models.py:TransformerBlock"
params = { dim = 512, heads = 8 }
input = "1,256,512"

[catalogs.targets.long]
extends = "block"
input = "1,2048,512"

[defaults.check]
target = "@block"

[defaults.diff]
target_a = "@block"
target_b = "@long"
fail_on_regression = 5.0
```

- `target` follows the existing argument syntax, including importable factories,
  explicit file paths, named LLMs and model metadata. A target path is interpreted
  from the caller's working directory, just as on the command line.
- For Python constructors provide either literal arguments in the target string,
  or `args` (an array) and `params` (a table). For instance, `target = "torch.nn:Linear"`,
  `args = [24, 48]`, `params = { bias = false }`. The catalog decoder checks the
  syntax without importing model code. Execution imports the selected Python
  module and calls its factory, so use trusted model code.
- Explicit Python files are executed afresh for each load. The [file loader](../proofline/commands/models.py)
  registers the module during execution, as in the
  [Python import recipe](https://docs.python.org/3/library/importlib.html#importing-a-source-file-directly).
  This supports dataclass decorators with postponed annotations. If the file
  name is already in use, the loader takes a distinct name and releases it on
  success or failure. Use a package import for long-lived module identity.
- `input` uses the ordinary shape grammar, e.g.
  `input_ids=1,512:long;attention_mask=1,512:bool`. An explicit `--input` takes
  precedence over the command's input setting and then the recipe's input.
  If a diff specifies a common input it applies to both sides. Otherwise each
  target contributes its own input. For paired live benchmark commands, supply
  an explicit common `--input`.
- Use `extends` to specialize a parent; use a direct string in `target` rather
  than another `@` reference. Existing direct target strings continue to work.
- Use `--dtype` for traced PyTorch operators and `--quant` for LLM generation.
  The flat `--model` entry retains its own `defaults.legacy` convention.

## Policy and explicit decisions

Editable command defaults live in [commands.json](../proofline/config/data/defaults/commands.json).
The command's section uses its verb with underscores, e.g. `defaults.verify_ptx`.
When a command's `gpu` or `dtype` is null, it inherits `defaults.analysis`. A
command-specific value takes precedence; an explicit option always wins.
Use `proofline config show --json` to inspect the configuration snapshot.
Policies do not opt the process into network access, writing HTML, or measuring
hardware. Those actions remain explicit.

| Intent | Configuration | Invocation |
|---|---|---|
| Compare deployment precisions | `catalogs.quantization_sweeps.NAME.formats` and `defaults.fit.sweep` | `fit --sweep NAME` |
| Compare devices | `defaults.fit.compare_gpus` array | `fit --compare-gpus h100,h200` |
| Set a performance budget | `defaults.diff.fail_on_regression` percentage | `diff --fail-on-regression 5` |
| Tune a specific training plan | `defaults.plan_lora.lora_rank`, `defaults.plan_grpo.group_size`, `defaults.plan_parallel.world_size` | `plan --mode lora` etc. |
| Search a custom domain | `defaults.schedule.gemm_policy` selects `catalogs.schedules.NAME`; `attention_policy`, `moe_policy`, `reduction_policy` select entries in `catalogs.nongemm` | `schedule gemm --policy NAME --z3` |
| Describe a new resource model | `program` table | `solve [PROGRAM.toml] [--set NAME=VALUE]` |

For example, the following overlay fixes the reduction search to a single
thread-block width while preserving the other schedule families' domains:

```toml
[catalogs.nongemm.compact]
extends = "reduction"
threads = [128]

[defaults.schedule]
reduction_policy = "compact"
```

`proofline schedule reduction --json` and the MCP request
`{"family":"reduction"}` both select this domain. An explicit
`--policy reduction` selects the packaged domain for one invocation.

### Override a policy switch in either direction

Omission keeps the current policy. An explicit `--flag` or `--no-flag`
overrides it for this request, just as a JSON boolean does on MCP. For example:

```toml
[catalogs.precision_policy.search]
include_sparse = false
include_low_rank = false
use_cuda_graph = false

[defaults.discover]
atomic_dims = "k"

[defaults.schedule]
causal = false
gated_mlp = false
```

- `proofline pareto op gemm --sparse --use-cuda-graph` adds sparse recipes
  and models graph launch costs, leaving low-rank recipes disabled.
- `proofline discover einsum 'mk,kn->mn' --dims m=8,n=16,k=32` keeps the
  `k` reduction together. Pass `--atomic-dims ''` or MCP `"atomic_dims":[]`
  to let this request tile every dimension.
- `proofline schedule attention --causal` and `proofline schedule moe --gated-mlp`
  opt these requests back in. The existing `--ungated` spelling still works.
  `defaults.schedule.kv_dtype` controls attention cache precision;
  `weight_dtype` controls MoE weights.

The `verify_z3` field has a separate default for each discovery action:
`catalogs.monoids.policy.verify_z3` governs monoid laws (`--z3` / `--no-z3`),
while `defaults.discovery_api.verify_z3` governs Einsum cross-checks
(`--verify-z3` / `--no-verify-z3`). MCP `tools/list` publishes each default
in its action's schema. For semiring discovery, requesting an output file
with `--out` also requests scaffold generation.

## Diagnostics and compatibility

`check --json` includes the model, device, effective input specification and trace status for PyTorch modules. A partial trace
retains prefix diagnostics in JSON and exits 1. Text output identifies the
failure instead of printing a whole-model latency. A comparison involving an
incomplete trace returns `gate_status="UNEVALUABLE_INCOMPLETE_TRACE"`, with the
affected sides in `trace_errors`, no numeric deltas, and a failing gate.
Malformed command input exits 2. A completed trace can still use explicit
assumptions about dynamic values: inspect `trace_assumptions` and
`runtime_caveats`. With `check --formal-z3`, the stage estimate and forward
certificate share one traced DAG; the certificate describes that DAG under
the configured device and scheduling assumptions.

The [numeric domains](../proofline/config/schema/numeric.json) drive typed command
validation and the corresponding `check`, `diff`, `fit`, and `schedule` wire fields.
For example, the CLI option `--max-regs`, `defaults.schedule.max_regs` and the
MCP field `max_regs_per_thread` share the same lower and upper bounds. An omitted
MCP number inherits the active default; an explicit null reports a type error.

MCP names retain their existing wire shapes, including explicit target fields.
Use `tools/list` under the selected snapshot for current schemas and
`tools/call` with `proofline_check`, `proofline_fit`, `proofline_diff`, or
`proofline_solve` (a JSON `program` object). Failed traces are marked
`isError` with machine-readable diagnostics. CLI and RPC test journeys are in
[tests/commands](../tests/commands/). See [MCP requests and responses](mcp.md)
for an end-to-end wire example.

## Metadata-only startup

A model preset already describes an LLM; reading it can bypass the PyTorch
tracer, NumPy, SymPy and Z3. The
[entry tests](../tests/commands/test_entry_policy.py) exercise this import
boundary in a separate interpreter. On 2026-12-22 we timed fresh
`python -S -m proofline.cli check llama3-8b --json` processes using the
[isolated runner environment](performance.md#timing-and-checks), CPython
3.13.5 pinned to CPU 13, warm filesystem and bytecode caches, one warm-up per
tree and six alternating reference/candidate pairs:

| Tree | Median wall time (IQR), ms | Wall samples, ms, in pair order |
|---|---:|---|
| `29fd769` | 3567.6 (3391.1–3713.7) | 3939.6, 3456.6, 3369.3, 3725.4, 3678.7, 3202.4 |
| Native engine + lazy commands | 238.4 (214.5–253.5) | 236.4, 240.4, 257.9, 275.8, 197.7, 207.2 |

The paired median ratio was 14.92× for **CLI wall time** on this host.
Device, model, quantization label, batch and sequence sizes, prefill and decode
work, first-token, per-token and total latency estimates, VRAM and fit status
matched (float tolerance `1e-9` absolute and relative). This measures
startup and report generation, not GPU inference throughput.
