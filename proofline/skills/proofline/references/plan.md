# Budget fine-tuning memory or choose a parallel layout

Choose `--mode` first: each mode has its own inputs and report schema.
For serving cost use `proofline skill fit`; for topology, checkpoint
stalls and failures use `proofline skill cluster`.

```bash
proofline plan llama3-8b --mode lora --gpu h100 --base-quant w4a16 \
  --lora-rank 16 --batch-size 4 --seq-len 2048 --json
proofline plan llama3-8b --mode parallel --gpu h100 --world-size 8 \
  --dtype bf16 --json
```

- **LoRA/QLoRA:** compare `vram_total_GiB` against `usable_vram_GiB`.
  If `fits_vram` is false, target the largest term: base quantization
  for `vram_frozen_base_GiB`, rank for `vram_lora_and_opt_GiB`, or batch
  and sequence length for `vram_activations_GiB`. Report
  `activation_checkpointing` with the modeled `T_step_ms`.
- **Parallel:** check `num_fitting_candidates` before using
  `best.strategy`. Compare `best.latency_us` and
  `best.peak_vram_per_gpu_GiB` with alternatives in `pareto_frontier`.
  Read `best.phase`: a language-model generation estimate describes a
  different workload from a PyTorch training step.

For a trusted Python factory, give `--input` and use `--mode train`
for saturation, `diffusion` for repeated denoising, or `fuse` for a
fusion blueprint. Use `grpo` for grouped rollout and update costs;
`--batch-size` then counts prompts. Check `proofline plan --help` for
mode-specific options before reusing a command.
