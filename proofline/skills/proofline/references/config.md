# Explain a setting or pin a reusable workload

Use `config show` to resolve an unexpected value before changing it.
Precedence, low to high: bundled data -> `./proofline.toml` ->
`PROOFLINE_CONFIG` -> explicit file -> command arguments. Tables merge;
arrays replace. A command-specific GPU or dtype overrides the general
`defaults.analysis` convention.

In a scratch directory, derive a new device from a preset and name a
repeatable PyTorch invocation. Here `BW` is an assumed rate in bytes/s.

```bash
cat > study.toml <<'TOML'
[catalogs.devices.lab]
extends = "h100"
name = "Lab H100"
BW = 2.8e12

[catalogs.targets.proj]
target = "torch.nn:Linear"
args = [128, 64]
input = "32,128"

[defaults.check]
target = "@proj"
gpu = "lab"
TOML
proofline config validate study.toml --json
proofline config show study.toml --catalog devices --entry lab --field BW
proofline config show study.toml --defaults check --field gpu --json
proofline --config study.toml check --json
```

Validation reports `valid` and ordered `sources`. It checks references;
the actual `check` imports the factory and exercises the input. File
targets resolve from the command's working directory. Keep that directory
and pass the overlay on each invocation.

For provenance, read `Field source:` in text mode. With `--json`, the
selected field itself is the payload (here `"lab"`). Repeat `--field` to
descend nested tables. To isolate one change, rerun the final command
with `--gpu h100` or `--input 64,128`. See `proofline skill check` for
interpreting the trace.
