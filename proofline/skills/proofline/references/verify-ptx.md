# Check a compiled kernel and interpret a witness

Prefer the PTX from the exact shape, precision, tile and warp count under
investigation. Keep its `.target` or select the intended SM explicitly:

```bash
proofline verify-ptx kernel.ptx --arch sm_90 --perf --strict --json
```

PTX encodes operand types. With only a Triton symbol, use
`proofline verify-ptx ops.py:copy_kernel --arch h100 --dtype fp32 --json`.
That inspects source; `--perf` and `--ptxas-log` require PTX. Supply the
matching verbose assembler log for compiled register and spill evidence.

1. Read `status`, `solver_backend` and coverage (`analysis_complete`,
   `budget_exhausted`, per-kernel records where present). `--strict` exits 1
   for failure, parse error, inconclusive or incomplete analysis, and high
   severity findings including those in `perf_audit`. Preserve the JSON.
2. Locate a finding by `kernel`, `line` and `code`. Check any
   `counterexample` against the real launch. For `PTX-SMEM-RACE`, establish
   whether both lanes execute and write overlapping bytes. A symbolic stride
   can exceed the launcher's allowed range.
3. Keep dimension bounds (`--max-dim`) separate from input magnitude
   (`--input-bound`). A missing runtime reduction length can leave a
   floating-point bound inconclusive. A pass covers the executed rules;
   use `proofline skill locate-error` to investigate observed discrepancies.
