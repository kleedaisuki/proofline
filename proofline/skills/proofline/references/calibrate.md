# Measure the local device and reuse its profile

Use calibration when estimates should reflect a particular machine's
sustained rates and launch costs. For an existing profile, start at
`--inspect`. Run live probes on an idle machine, with the same power mode
and CPU thread settings as the intended workload.

```sh
proofline calibrate --measure --device cpu --out cpu.json
proofline calibrate --inspect cpu.json
proofline check torch.nn:ReLU --input 32,512 --dtype fp32 --gpu ./cpu.json --json
```

For an accelerator, choose `cuda` or `mps` and name the file accordingly.
Parse the file written by `--out`: measurement stdout also contains a
human-readable summary. Pass the file as `--gpu`, even for CPU measurements.
Reserve `--config` for application settings and catalog overrides.

- Use the matching precision (`F_fp32`, `F_bf16`, etc.) in FLOP/s,
  `BW` in bytes/s and `tau_eager` / `tau_graph` in **seconds**. Read
  `vram_unit` with `vram_gb`.
- Check `spread_pct` for unstable probes and `tau_graph_measured` before
  treating graph launch cost as measured. The CPU graph value is heuristic.
- Keep each profile with its results. A calibrated `check` still estimates
  the model; use `proofline skill bench` to time it.
