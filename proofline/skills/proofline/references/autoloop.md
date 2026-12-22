# Resume a measured optimization search

Use a session to evaluate successive candidates against one fixed baseline.
Use `proofline skill bench` for a single comparison. The following CPU
control exercises the full state transition; choose fresh output paths:

```sh
proofline calibrate --measure --device cpu --out cpu.json
proofline autoloop init --state relu.json --baseline torch.nn:ReLU \
  --input 32,512 --gpu ./cpu.json --dtype fp32 --json
proofline autoloop eval --state relu.json --id control --baseline torch.nn:ReLU \
  --candidate torch.nn:ReLU --input 32,512 --backend cpu --warmup 5 --iters 40 --json
proofline autoloop status --state relu.json --json
```

Resume with `status`, then `eval` with a distinct ID and candidate. Keep
the baseline file unchanged, including unrelated functions: its source
hash participates in session identity. Put new candidates in separate
files. A new baseline, input signature, device or precision warrants a
separate state file.

Read `record.status`, `record.detail` and `record.evidence_tier` before
reporting results. Distinguish `est_latency_us` from `measured_median_us`.
`ACCEPTED_NO_SIGNIFICANT_GAIN` records a trial; check `best_candidate`
for promotion. Follow `stopping_decision.should_stop` and `stop_reason`
in the status summary.

For an unavailable GPU, rank candidates offline with `autoloop prune`
(`--baseline`, `--candidates`, `--input`, `--gpu`). Treat `kept` as a
shortlist. Live `eval` requires a backend matching the session device.
