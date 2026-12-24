---
name: proofline
description: Use Proofline to analyze PyTorch or LLM workloads, plan GPU capacity, generate editable optimized source and guarded kernels, or interpret benchmark and compiler evidence.
---

# Proofline

Read **one** relevant guide with `proofline skill TOPIC`. For example, run
`proofline skill source` for a Python checkout or `proofline skill compile`
for a live model factory. A link below is also a
valid argument, e.g. `proofline skill references/compile.md`. Use
`proofline skill --list` for one-line descriptions and `proofline VERB --help`
for the installed flags.

| User wants | Start here |
|---|---|
| Find a bottleneck or compare revisions | [check](references/check.md), [diff](references/diff.md) |
| Supply a model, shapes, controls or shared settings | [inputs](references/inputs.md), [config](references/config.md) |
| Plan changes or inspect fusion | [optimize](references/optimize.md), [blueprint](references/blueprint.md) |
| Extract classes, optimize IR, export a project or patch without importing it | [source](references/source.md) |
| Export and validate a live model or factory | [compile](references/compile.md), [replay](references/replay.md) |
| Specialize dynamic paths or reduce saved activations | [dispatch](references/dispatch.md), [training](references/training.md) |
| Size a deployment, training run or fleet | [fit](references/fit.md), [plan](references/plan.md), [cluster](references/cluster.md) |
| Choose an algorithm, precision or kernel | [discover](references/discover.md), [pareto](references/pareto.md), [schedule](references/schedule.md), [forge](references/forge.md) |
| Tune one operator or iterate on a model | [autoopt](references/autoopt.md), [autoloop](references/autoloop.md) |
| Measure a change, explain a trace or calibrate | [bench](references/bench.md), [gap](references/gap.md), [calibrate](references/calibrate.md) |
| Investigate kernel code or numerical drift | [lint-triton](references/lint-triton.md), [verify-ptx](references/verify-ptx.md), [locate-error](references/locate-error.md) |
| Model custom resources or integrate a host | [solve](references/solve.md), [python](references/python.md), [mcp](references/mcp.md) |

Use the user's workload and constraints. A local first check:

```sh
proofline check 'torch.nn:Linear(128,64)' --input 32,128 --gpu h100 --dtype fp32 --json
```

Report the target, input and precision together. Separate a **modeled**
estimate, **generated** implementation, **validated** result and **measured**
timing. Selecting a GPU preset describes a machine; only measurements
on that device establish its runtime performance.
