# Compare two revisions or devices under the same workload

Pass the baseline first, candidate second. Keep dtype, input and device fixed
for a model change; repeat the model and change only `--gpu-b` for a hardware
comparison. This example compares two GPU models without running on either.

```sh
proofline diff 'torch.nn:Linear(128,64)' 'torch.nn:Linear(128,64)' \
  --input 32,128 --gpu h100 --gpu-b h200 --dtype fp32 \
  --fail-on-regression 5 --json
```

Capture stdout **and** exit status. Inspect `gate_status` and
`primary_metric` before using `primary_regression_pct`. The threshold
applies to the primary metric; equality at printed precision can hide a
difference in raw values. Use the gate's decision rather than rounding
and recomputing it. Compare each row of `metrics` with its `unit` and
`higher_is_better` flag.

- Exit 0: a passing comparison. Check the estimated improvement is relevant:
  e.g. switching to a higher-bandwidth GPU can leave a launch-bound layer tied.
- Exit 1: a failed gate. Distinguish a regression from an incomplete trace or
  invalid metric using `gate_status`, `rejected_invalid_metrics` and
  `runtime_caveats`. Use `proofline skill check` on each failing target.
- For a runtime speedup or output parity, follow `proofline skill bench`.
