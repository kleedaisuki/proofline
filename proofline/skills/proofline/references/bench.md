# Measure a candidate against a baseline

Use `bench` for a paired **live** comparison on the execution host. For a
hypothetical device use `proofline skill diff`. Start with a noise control:

```sh
proofline bench torch.nn:ReLU torch.nn:ReLU --input 32,512 --dtype fp32 \
  --backend cpu --warmup 5 --iters 40 --json > pair.json
```

Replace the first selector with the reference and the second with the
candidate. Keep shape, precision, weights and mode comparable. Matching
seeds replay initialization; factories with different parameter orders may
need to load the same checkpoint. Use an idle target for accelerator runs.

1. Read `gate_passed` even on exit 1. Check `parity_status` and
   `speedup_valid` before citing timings. On `PARITY_FAILED`, use
   `proofline skill locate-error` with the same inputs.
2. Report `baseline_us.median_us`, `candidate_us.median_us` and
   `paired_comparison.speedup_median_x` (baseline / candidate) with
   `speedup_ci95_x` from the same object. Follow `verdict`: a passing gate
   can coincide with `INCONCLUSIVE_NOISE`. Use at least 12 paired iterations
   for six balanced AB/BA blocks.
3. For a regression budget, add e.g. `--fail-on-regression 5` (percent).
   Preserve the full JSON, including raw samples and the environment.
