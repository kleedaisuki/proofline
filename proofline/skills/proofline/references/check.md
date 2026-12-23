# Identify the limiting resource for one workload

Use `check` for a single target and device. Work from the user's directory.
For multi-input signatures and constructors see `proofline skill inputs`.

```sh
proofline check 'torch.nn:Linear(128,64)' --input 32,128 --gpu h100 --dtype fp32 --advise --json
proofline check llama3-8b --gpu h100 --prompt-len 512 --gen-len 128 --quant fp8 --json
```

**PyTorch:** read `ok`, `trace_status`, `trace_assumptions` and `runtime_caveats`
first. Exit 1 with a partial trace means the numbers describe a prefix.
Locate the failing operation in `error`, check the target and inputs, then
re-run. A complete trace with scalar extraction still describes a sampled
branch. Price the other paths separately.

Report `binding` alongside `T_stage_fwd_us`. Compare `T_compute_us`,
`T_memory_us` and `T_serial_us`; explain how the limiting term relates to
`W_GFLOP`, `Q_fused_MB` or launch count. `T_abs_floor_fwd_us` is a lower
bound under model assumptions. Use `prescriptions` from `--advise` to pick
a candidate. For independent changes compare them with `proofline skill diff`.

**LLM:** check `fits_vram` and `vram_total_min_GiB` first. Separate prompt
time (`TTFT_ms`) from generation (`TPOT_mean_ms`) and their respective
`prefill_bound_by` and `decode_bound_by`. Use `--gen-len 0` for prefill alone.
For capacity under explicit latency targets, use `proofline skill fit`.
