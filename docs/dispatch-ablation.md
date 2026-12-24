# Stories260K: launch binding vs. packed projection geometry

On 2026-12-24 the dispatch working tree (base `feecac7`) ran the
[greedy request](compare-decode.md) on an RTX 3070 Ti Laptop GPU (SM 8.6,
8 GiB, driver 572.61, WSL2), Python 3.13.15, Torch 2.11.0+cu128, Triton
3.6.0, FP32 with TF32 disabled. Two independently adjustable costs explain
why fewer Python branches can still take more time.

* **Launch binding.** The archived static code calls Triton's `kernel[grid]`
  launcher directly. Even with a hot compilation cache, this still goes through Triton's
  Python launch path. Multiversion prepares a runner on first use. Reusing the
  same compiled runner inside static code isolates this difference.
* **Geometry.** A fixed 64×64 tile with four warps covers only eight useful
  rows at decode. A 16×16 tile with two warps changes how much work is
  masked, how many independent tiles can run, and the per-block resource
  demand. This matters even during CUDA Graph replay, when neither Python
  dispatch nor launch binding executes per layer.

## Full requests

[dispatch_ablation.py](../benchmarks/community/dispatch_ablation.py) times a
fresh batch of eight 448-token prompts generating 32 tokens each. The clock
includes request-local KV state, graph capture, 30 replays and final CUDA
synchronization. Compilation and the separate call-site probe are warm-up.
Seven shuffled blocks rotate the seven arms through all positions, yielding
49 paired rounds on two alternating held-out prompts. All 12,544 generated
token IDs per arm matched eager exactly, including each timed result.

| Arm | Median ms | Paired speedup over multiversion (95% interval) |
| --- | ---: | ---: |
| Previous runnable export | 24.913 | 1.041 [1.019, 1.084] |
| Multiversion | 26.135 | 1.000 |
| Multiversion + tile only | 23.937 | 1.070 [1.044, 1.127] |
| Multiversion + tile + three stages | 23.124 | 1.127 [1.055, 1.209] |
| Adaptive | 23.779 | 1.094 [1.071, 1.165] |
| Static | 28.337 | 0.920 [0.894, 0.978] |
| Static + bound runner | 25.695 | 1.038 [0.995, 1.075] |

The tile-only patch copies just the packed projection's cold selection table
from adaptive: (block width, warps) = (16, 2) for M ≤ 16, (32, 4) for
M ≤ 32 and (64, 4) above that. It won 40/49 paired rounds against multiversion.
Changing the small tile's pipeline depth from one to three **in addition**
gave 1.028× [0.975, 1.104] over tile-only. These observations support the tile
change and leave the extra staging effect unresolved. Binding static launches
gave 1.112× [1.057, 1.146] over static (43/49 wins). Against the runnable
previous export, tile-only measured 1.029× [0.982, 1.092].

The untimed probe observed forward widths 448, 1, 1 and 30 replays. The
final prefill layer narrows to the last position. Of 160 logical packed
projections per request, **four** use M = 3,584 and **156** use M = 8
(one prefill tail plus 31 decode steps × five layers). The probe reads
Triton metadata on cold launches and records the actual cached closures
during subsequent Python forwards. Replays use the captured kernels.

| Rows | Variant | Width × warps | Stages | Shared bytes | Registers/thread |
| ---: | --- | ---: | ---: | ---: | ---: |
| 3,584 | All three multiversion variants | 64 × 4 | 1 | 32,768 | 144 |
| 8 | Multiversion | 64 × 4 | 1 | 32,768 | 160 |
| 8 | Tile only, adaptive | 16 × 2 | 1 | 2,048 | 70 |
| 8 | Tile + stage | 16 × 2 | 3 | 7,168 | 68 |

## Region evidence

[dispatch_regions.py](../benchmarks/community/dispatch_regions.py) supplies
first-layer inputs from the same prompt and greedy extension, preserving
packed Q/K strides and K offset. Issue is elapsed host time until a region
returns. Wall extends the same timer through stream synchronization. Replay
uses CUDA events across two consecutive graph launches containing 16 region
calls each, normalized per call. This measures repeated device work and
graph execution overhead, with different cache conditions from generation.
The three clocks overlap; adding or subtracting them would misattribute work.

| T=1 region, arm | Issue µs | Wall µs | Replay µs |
| --- | ---: | ---: | ---: |
| RMSNorm, static | 35.07 | 54.48 | 2.05 |
| RMSNorm, bound static | 19.47 | 38.95 | 2.05 |
| Paired rotary, static | 320.88 | 338.37 | 9.98 |
| Paired rotary, bound static | 202.40 | 221.25 | 10.14 |
| FFN, eager | 93.71 | 108.27 | 10.53 |
| FFN, previous runnable | 99.47 | 112.45 | 8.74 |
| FFN, previous default | 82.61 | 97.51 | 9.79 |
| FFN, previous with one stage | 79.09 | 97.75 | 12.32 |
| FFN, multiversion | 58.03 | 98.24 | 25.60 |
| FFN, adaptive | 60.50 | 85.34 | 12.32 |

These are medians from the second window (16 balanced blocks). T=1 FFN
adaptive versus multiversion replay measured 2.080× [2.077, 2.081], versus
2.075× [2.070, 2.076] in the first window (12 blocks). The second window's
wall ratio was 1.171× [1.154, 1.196] at T=1 and 1.003× [0.990, 1.024] at
T=448. The previous runnable export uses the original linear backend and
still has the lowest T=1 FFN replay time among these arms. At T=448 the
archived default requires 114,688 bytes of shared memory on a 101,376-byte
device limit; the standalone one-stage control changes just this pipeline
depth. The previous runnable path and one-stage control are different arms.

Bound static retains live arguments, allocation and grid work, and caches
one compiled runner per kernel and first-operand shape on this fixed device,
layout and dtype. Bound multi directly calls the warmed region operations
on identical tensors. Both are benchmark controls for these exact inputs.
Subsequent [static exports](graph-fusion.md#what-survives-a-warm-call) reuse
the compiled grid inside the direct launcher, including the operand alignment
and stride distinctions that the fixed-input control holds constant.
The graph inventory checks matching generated kernel names and counts.
Maximum region absolute error against eager was 7.75e-7 across both windows.
For paired rotary the static-to-bound wall ratio moved from 1.388× to 1.422×
across windows while replay stayed at 1.002× and 1.000× respectively.
Host latency varies with scheduling; compare within each balanced experiment.

## Historical controls and data

For a fresh comparison of the compiler's current exports and upstream
PyTorch, use the [current runner](dispatch-benchmark.md#run-on-a-fresh-checkout).
The controls below operate on the original experiment's archived exports.

Use the repository's community environment, the four Stories exports at
`build/dispatch-demo/{multiversion,adaptive,static,diagnostic}/stories`, and
the two archived `build/live-demo/{generation,default}/b8-t448-n32/proofline/project`
trees. The runners read the same original checkpoint. From the project root:

```bash
export PYTHONPATH="$PWD/.temp/community-deps:$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TRITON_CACHE_DIR="$PWD/.temp/live-triton"
export LD_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/nvidia/cuda_nvrtc/lib:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
taskset -c 0,2,4,6 .venv/bin/python -m benchmarks.community.dispatch_regions
taskset -c 0,2,4,6 .venv/bin/python -m benchmarks.community.dispatch_ablation
taskset -c 0,2,4,6 .venv/bin/python -m benchmarks.community.dispatch_regions \
  --out build/dispatch-bench/regions-isolated --blocks 16 --seed 31415
```

All timed windows use the exclusive community GPU lease. Under
`build/dispatch-bench/{regions,regions-isolated,ablation}/report.json`, the
reports retain identities, order, raw samples and comparisons. Each speedup
is the median of same-round baseline/arm latency ratios, with percentile
intervals from 5,000 resamples of entire balanced blocks. Independent median
latencies therefore need not divide to the reported speedup. The ablation
directory includes `probes.json`, `tile_only/control.patch` and
`tile_stage/control.patch`; model exports remain unchanged.
