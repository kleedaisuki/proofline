# Choose precision under an explicit error budget

Use `pareto op` for one operator or `pareto module` for a mixed-precision
assignment across a trusted PyTorch model. Use `proofline skill schedule`
for launch choices once the arithmetic is settled.

```bash
proofline pareto op gemm --m 1024 --n 4096 --k 4096 --gpu h100 \
  --max-rel-error 0.01 --error-mode worst_case --json
proofline pareto module 'torch.nn:Linear(128,64)' --input 4,128 \
  --gpu h100 --max-rel-error 0.01 --verify-cpu --json
```

Specify the acceptable relative error as a fraction (0.01 means 1%)
or use `--min-sqnr-db` for a minimum signal-to-quantization-noise ratio.
An explicit budget populates `requested_budget`; inspect its `feasible`
flag before quoting a recipe or a time.

- **Operator:** compare `recommended_recipe_id`, `active_error` and
  `t_total_us` within `requested_budget`. The chosen `error_mode` matters:
  passing a typical RMS estimate can still exceed the worst-case target.
  Supply representative input magnitude, outliers and conditioning.
  Inspect `cliff_rejected` for overflow risk.
- **Module:** inspect `requested_budget.layer_assignments`,
  `cast_boundary_us` and `mixed_vs_uniform_speedup_x`. Prefer the simpler
  uniform plan when conversion costs erase the gain. Compare
  `measured_e2e_cpu.rms_rel_err` with the budget and check
  `overflow_detected` in that same object.

Times are modeled microseconds. CPU verification tests numerical behavior
on sampled inputs; validate the chosen implementation on representative
data before reporting application accuracy or device speed.
