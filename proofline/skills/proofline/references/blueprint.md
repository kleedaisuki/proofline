# Explain fusion boundaries and backward work

Choose `blueprint` when the question is **where to cut the graph**:
which values cross kernels, which operations can run together and which
activations backward needs. Replace the small projection with the user's
actual module and its input signature.

```sh
proofline blueprint 'torch.nn:Linear(128,64)' --input 32,128 \
  --gpu h100 --dtype fp32 --backward --mem-budget-mb 1 --json
```

For inference, omit the backward and budget flags. `--backward` implies
training mode unless `--eval` is explicit. `--train` alone models the
training forward pass.

- Compare `n_ops_unfused` with `n_kernels_fused`. Read `kernels` and
  `cut_edges` to identify the actual data crossing each boundary.
  Compare `HBM_unfused_MB` and `HBM_fused_MB` with `est_speedup_x`;
  lower traffic can leave another resource limiting latency.
- For training, inspect `backward_kernels`, `saved_activations` and
  `training_step_summary`. Report `saved_activations_planned_mb`,
  `memory_budget_exceeded` and `recompute_extra_gflop` together. The
  activation budget is in decimal MB, separate from total device memory.

The blueprint describes a partition. Use `proofline skill training` to
materialize checkpoint decisions in editable Python; that planner operates
on eligible source blocks.
