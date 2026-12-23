# Size an LLM deployment against latency and cost targets

Use `fit` to choose a device count, quantization and serving mode for a
specific prompt/output mix. For fleet queueing at a given arrival rate,
read `proofline skill cluster`.

```bash
proofline fit llama3-8b --gpu h100 --compare-gpus h100,2xh100 \
  --prompt-len 2048 --gen-len 256 --quant bf16 \
  --ttft-slo-ms 500 --tpot-slo-ms 30 --json
```

Lengths are tokens per request. Set the time to first token (TTFT) and
time per output token (TPOT) in milliseconds. Use a preset or a local
model configuration; a remote Hub lookup requires `--online`.

1. The top-level result and `launch_configs` describe **`--gpu`**.
   Identify offers in `economics` by both `device` and `num_gpus`.
   Re-run with the winning offer as `--gpu` to obtain its launch settings.
2. Require both `fits_vram` and `meets_slo`. For memory pressure, inspect
   `vram_weights_GiB`, `kv_per_seq_MiB` and `max_kv_batch_per_replica`.
   A model can fit yet yield zero throughput under a tight latency target.
3. Rank feasible rows by `best_usd_per_1m_output_tokens` and report
   `best_output_tok_per_s`, `recommended_mode` and `fleet_hourly_usd`.
   For prefill only (`--gen-len 0`), use `best_input_tok_per_s`,
   `best_usd_per_1m_input_tokens` and `best_prefill_ms` instead.

Read `TTFT_ms` and `TPOT_ms` in the selected mode's `colocated_best` or
`pd_disaggregated_best`. Cost per token at full throughput and hourly
cost at low demand can favor different choices. For `launch_configs.vllm`,
substitute the actual model path and match the modeled precision.
