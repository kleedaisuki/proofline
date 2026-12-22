# Compare fleet layouts under fabric and workload constraints

Use one device preset with `--gpu` and the **total GPU count** with
`--world-size`. Pin the physical topology separately. Put `--json` after
the action.

```bash
proofline cluster recommend-train llama3-8b --gpu h100 --world-size 64 \
  --topology h100_8gpu_ib_ndr_rail --seq-len 2048 \
  --global-batch-seqs 512 --top-k 3 --json
proofline cluster serve llama3-8b --gpu h100 --world-size 64 \
  --topology h100_8gpu_ib_ndr_rail --prompt-len 2048 --gen-len 256 \
  --arrival-qps 64 --json
```

**Training:** check `num_fitting`, then compare `best.strategy` and
`top_candidates`. Rank by `best.tokens_per_sec_cluster_goodput`, which
accounts for interruptions. Inspect `best.step_breakdown_ms`,
`best.straggler_tax_pct` and `best.ettr_pct` to explain lost time.
Use `cluster train` for one specified layout. Tensor x pipeline x context
parallel degrees must divide world size; the data-parallel degree must
fit the global batch in sequences.

**Serving:** compare `colocated` and `pd_disaggregated` under the same
arrival rate (requests/s). Check `selected.feasible` and
`selected.meets_p99_slo` before comparing cost. Contrast `evaluated_qps`
with `fleet_capacity_qps` and inspect `TTFT_p99_ms` and `TPOT_p99_ms`
inside `selected`. These are modeled tails. For observed logs or traces,
see `proofline cluster reconcile --help`; for a simpler capacity screen
read `proofline skill fit`.
