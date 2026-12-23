# Decide between launch changes and kernel synthesis

Use `forge launch` to decide where to spend optimization effort. Supply
the **per-kernel** execution floor in microseconds, excluding host launch
overhead. This example models eight equal kernels:

```bash
proofline forge launch --exec-us 1 --kernels 8 --gpu h100 --json
```

Here `kernel_exec_floor_us` is 8 for the chain. Check
`kernel_vs_launch_roi.priority_verdict`, then compare `recommended_regime`
and `recommended_wall_us` with feasible entries in `regimes`. Include
`--dynamic-shapes` or `--host-sync` when applicable: capture eligibility
can change the ranking. These are predictions.

For an individual operator, generate a starting implementation in a
fresh directory:

```bash
proofline forge scaffold gemm --m 2048 --n 32 --k 32 --gpu h100 --dtype bf16 --backend triton --out proj.py --json
```

Inspect `static_audit`, `schedule_summary` and `falsification_checklist`.
Parsing the generated source and estimating shared memory establish only
static properties. Compile it with the target backend, compare outputs
against a trusted reference including boundary shapes, then benchmark
with matching launch conditions. Use `proofline skill autoopt` to track
multiple measured candidates.

Choose `forge fx-codegen` for a traceable PyTorch graph; for editable
model source preserving Python branches, read `proofline skill compile`.
