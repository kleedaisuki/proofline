# Isolate a numerical discrepancy between two implementations

Run the reference first and the candidate second. This CPU example
intentionally changes the negative branch:

```bash
proofline locate-error torch.nn:ReLU torch.nn:LeakyReLU --input 4,16 --backend cpu --dtype fp32 --seed 7 --json
```

Substitute trusted `file.py:Factory` targets for real comparisons. The
command executes both models on generated inputs. Initialization repeats
the seed for each factory; when construction order differs, load the same
weights in each factory. Match the failing device, dtype, mode (evaluation
by default) and acceptance tolerances.

Read `passed` first. The example exits 0 with `ok: true` and
`passed: false`: the diagnostic ran and identified a mismatch. A
`trace_error` exits 1. Save `worst_output_witness.path`, `worst_index`,
`ref_value` and `cand_value` with the seed.

- Compare `summary.vs_same_dtype` with `summary.vs_fp32_ref` to separate
  disagreement between implementations from drift shared at lower precision.
- Check determinism and `fp32_promotion_passed` in `summary`. For repeatable
  errors surviving promotion, inspect the formula and state at
  `primary_culprit_op` when available. Use `layer_localization` to distinguish
  first divergence from later amplification.
- Treat `summary.primary_root_cause` as a hypothesis. If repeats disagree,
  isolate randomness and mutable state before investigating a kernel race
  with `proofline skill verify-ptx`.
