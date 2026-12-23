# Decide which changes are worth implementing

Use `optimize` for a **ranked plan**. For edited files go directly to
`proofline skill compile`. Start at `graph` for layout and fusion; increase
to `kernel` for tile choices, `warp` for lane behavior or `instruction` for
instruction-level evidence.

```sh
proofline optimize 'torch.nn:Linear(128,64)' --input 32,128 \
  --gpu h100 --dtype fp32 --depth kernel --top-k 3 --json > plan.json
```

1. Read `execution_contract`, `workload_identity` and `bounds_summary_us`.
   Check phase, budget scope and whether the baseline is a proxy. A
   structural workload match can leave weight values unbound.
2. Join `pareto_frontier` IDs to `counterfactual_plans[].plan_id`.
   Compare `changes`, `effort`, `est_latency_us` and `est_hbm_mb` with
   the baseline. Use `bounds_consistent` and `activation_budget_status`
   to distinguish a useful prediction from an infeasible one.
3. Inspect `kernel_schedules` or `non_gemm_schedules` for the costly
   region. `--emit-triton` provides a tuning scaffold. To edit an actual
   PyTorch file and analyze the same request, specify both an explicit
   `--depth` and `--emit-source DIR`. The plan then includes `source_export`.
   Export alone returns the export manifest directly.

A schedule choice is a hypothesis. Confirm parity and obtain paired
timings before attributing a speedup (`proofline skill bench`).
