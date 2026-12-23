# Choose a training program by measured step peak

A 320 MiB budget for **activation storage** and 320 MiB for **the
complete training step** select different source patches on the eight-block
MLP. The regional planner chooses five single-block checkpoints. They peak
at **304 MiB** in the model and **395.29 MiB** across the measured step.
Feeding whole programs back to the same command selects one pair and four
singles: **224 MiB** for activations and **315.29 MiB** for the step.
This was the fastest measured program under that cap at calibration.

The [training experiment](../benchmarks/community/train_programs.py) builds on
the [activation scheduler](train-memory.md), [whole-program selector](source-deployment.md#choose-using-a-whole-program-measurement)
and [pinned community fixtures](../benchmarks/community/README.md). It makes
the scope of the budget an explicit part of the measurement.

## Reproduce from the checkout

Use the [community benchmark dependencies](../benchmarks/community/README.md#reproduce-the-earlier-adapter-experiments)
and an installed native extension from this checkout. Run CUDA jobs sequentially.

```sh
export PYTHONPATH="$PWD/.temp/community-deps:$PWD"
out=build/community/train-early
.venv/bin/python -m benchmarks.community.train_programs \
  --rounds 60 --seed 1223 --output "$out"
.venv/bin/python -m benchmarks.community.train_programs \
  --diagnose --rounds 48 --seed 1223 --output "$out"
```

The first command writes `build/community/train-early/summary.md`,
`report.json`, and one directory per workload. Each contains the original
frontier, each pinned site's patch and exported project, `calibration.json`,
a reusable `profile.json`, and the native winners. Each recipe pins a
specific **site and cut**. A complete-program cap applies to measured
alternatives and stays separate from the local estimates used to generate
them. Keep the profile with its source revision, weights, dimensions,
execution mode and machine. The report records their identities and the
native extension digest.

The second command reads the published MLP arms and writes a separate
`diagnosis/report.json` plus four profiler traces. For a CPU smoke run,
use `python -m benchmarks.community.train_programs --cpu`. It reuses three CUDA readings per model
from an earlier `python -m benchmarks.community.rematerialize` run. It
matches source and patch digests, republishes the winners and runs training
parity on CPU under `build/community/train-programs/cpu/`.

For example, to apply a 320 MiB measured cap to the original MLP:

```sh
out=build/community/train-early/mlp
.venv/bin/proofline source optimize "$out/author/source_export.py" \
  --entry TrainingStack --training --backend torch --semantics algebraic \
  --dtype fp32 --input x=8192,256:fp32 --bind depth=8 --bind width=256 \
  --profile "$out/profile.json" --memory-budget 320MiB \
  --emit-source "$out/feedback-320/project" --emit-patch "$out/feedback-320/model.patch" \
  -o "$out/feedback-320/plan.json"
```

For the calibration above, `deployment.program.selected` is
`checkpoint_0_2_2_3_3_4_4_5_5_6`: [0,2), [2,3), [3,4), [4,5), [5,6).
Replacing the profile with `benchmarks/community/rtx3070ti-laptop.json`
asks about regional activation storage on the same machine. Inspect
`deployment.program` for the whole-program decision and
`deployment.decisions` for its source-level realization.

## Measured program selection, 2026-12-23

RTX 3070 Ti Laptop (8 GiB), driver 572.61, PyTorch 2.11.0+cu128, CPython
3.13.15, eager FP32 with TF32 disabled. The native extension SHA-256 begins
`1e845a8f42b0`. Stories260K uses B16 × 256 tokens with next-token loss
at every position. The MLP uses 8,192 rows, width 256, hidden width 1,024,
eight blocks, GELU, dropout and MSE. The machine profile keeps the author's
normalization on both sides to isolate recomputation.

The runner published **five Stories and twenty MLP programs**, including
the originals. Each arm ran 60 rounds for calibration and 60 more for
held-out evaluation. All 25 programs were measured again with the same
weights and dimensions, a new dropout seed (101223 instead of 1223), and
inputs and targets rolled together by one batch position. The step times
below are synchronized wall medians. Compare alternatives within a column:
the MLP control itself moved from 31.90 to 37.05 ms across the two runs.

| Model | Request | Intervals from block 0 | Regional peak MiB | Step peak MiB | Calibration ms | Held-out ms |
|---|---|---|---:|---:|---:|---:|
| Stories | Latency | Original | 108.03 | 159.62 | 14.40 | 13.97 |
| Stories | 128 MiB | [0,2) | 66.22 | 117.81 | 18.39 | 17.57 |
| Stories | 112 MiB | [0,2), [2,3) | 45.81 | 97.40 | 21.21 | 19.91 |
| Stories | Memory | Four singles | 26.41 | 78.00 | 23.91 | 22.87 |
| MLP | Latency | Original | 664.00 | 754.29 | 31.90 | 37.05 |
| MLP | 512 MiB | Four singles | 376.00 | 467.29 | 35.76 | 41.36 |
| MLP | 384 MiB | Six singles | 232.00 | 323.29 | 37.48 | 43.16 |
| MLP | 320 MiB¹ | One pair, four singles | 224.00 | 315.29 | 38.03 | 43.86 |
| MLP | Memory | Seven singles | 160.00 | 251.29 | 38.37 | 44.26 |

¹ The 320 MiB row uses the additional CLI query above against the same
profile. The runner's four intermediate caps are 112/128 and 384/512 MiB.
All ten automatic policy re-exports, including one byte below the smallest observed peak for each
model, matched their measured patches and file trees byte for byte. The
below-minimum requests reported `feasible: false` and selected the smallest
observed program. Both measurement phases gave zero maximum absolute
error against the corresponding original for outputs, loss, all 47 Stories
and 32 MLP parameter gradients, MLP input gradients and SGD
updates. RNG states matched.

Each allocation sample includes one resident model, its inputs, visible
outputs, loss, replay, temporaries and gradients. The metric is the maximum
of three warmed PyTorch CUDA **allocated** peaks across forward and backward.
Five warm-ups precede these samples. Each arm's three samples agreed. The
held-out run reproduced 24 of 25 peaks exactly. The MLP original went
from 754.29 to 755.29 MiB as its measured resident baseline rose by 1 MiB.
The cap describes the observed workload rather than a bound on future runs.

The separate wall clock includes Python and CUDA completion. Weight loading,
input transfers, gradient clearing, seeding and the SGD parity update are
outside it. A randomized cyclic order puts every variant in every position
once per block; a round has a common dropout seed. The requested 60 rounds
cover 12 complete rotations for Stories and 3 for the MLP in each phase.

## Early stopping changes the options

The [source scheduler](../cpp/src/transformation/train_memory.cpp) keeps
both the full-replay and early-stop candidates, then prices each distinct
cut using the requested profile. The benchmark measures every legal option,
including alternatives outside the modeled Pareto frontier. In this run,
13 of 20 MLP programs were nondominated by **measured** time and peak.
The [regional planner](train-memory.md#what-actually-replays) can charge
explicit checkpoint overhead via `checkpoint_us`; a complete-program
measurement already includes host overhead.

| MLP cut | Extra launches, full → early | Replay work, early GFLOP | Saved MiB | Step MiB | Calibration / held-out ms |
|---|---:|---:|---:|---:|---:|
| Four singles | 16 → 12 | 17.25 | 344 | 467.29 | 35.76 / 41.36 |
| One interval [0,4) | 16 → 15 | 30.13 | 320 | 443.29 | 37.44 / 43.44 |
| Five singles | 20 → 15 | 21.56 | 272 | 395.29 | 36.58 / 42.30 |
| Three pairs | 24 → 21 | 38.76 | 176 | 299.29 | 39.07 / 45.50 |
| Seven singles | 28 → 21 | 30.18 | 128 | 251.29 | 38.37 / 44.26 |

Launches and arithmetic are the planner's incremental `replay` fields;
memory and time come from the CUDA runs. At a **352 MiB regional cap**,
five singles and one [0,4) interval both incur 15 extra launches. The five
singles save three projection GEMMs at the price of an extra expansion,
GELU and dropout, so they win on both memory and time here.

**Historical comparison.** The earlier run in
`build/community/train-programs/report.json` (extension `eec9759040b9`)
priced full blocks and published 13 programs: five Stories and eight MLP
arms. It ran 35 and 32 rounds per phase, respectively. It chose [0,4) at
a measured 512 MiB cap and [0,3), [3,5) at 384 MiB. The newer choices above
come from the expanded search; the original timings belong to that earlier
experiment. The four-arm diagnosis below used its published cuts, archived
at `build/community/train-programs/diagnosis/report.json`. Both cuts also
exist in the 20-arm set, so the reproduction commands can reuse that set.

## Why can replaying seven blocks beat replaying six?

Compare three two-block checkpoints over [0,6) with seven one-block
checkpoints over [0,7). For these blocks, backward needs the input to the
last projection in each interval. Once autograd has saved it and the
other required tensors, PyTorch's [non-reentrant early stop](https://docs.pytorch.org/docs/main/utils/checkpoint.html)
can [end replay at the save hook](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/utils/checkpoint.py#L1117-L1120).
In this experiment the CPU entered the final `aten::addmm`, but CUDA never
launched that matrix multiplication. Counting CPU operators alone gives
the opposite prediction.

Joining GPU kernels to CPU input shapes via the profiler's `External id`
shows exactly one skipped projection per checkpoint. The counts below
include the eight expansions and eight projections of the original forward.
The 32 backward gradient GEMMs were common to all arms.

| Schedule | Early stop | Host projection entries | CUDA expansion / projection GEMMs | GELU / dropout kernels | Submit ms | CUDA stream ms | Synchronized wall ms |
|---|---|---:|---:|---:|---:|---:|---:|
| Three pairs | On | 14 | 14 / 11 | 14 / 14 | 6.85 | 38.24 | 38.46 |
| Seven singles | On | 15 | 15 / 8 | 15 / 15 | 8.84 | 37.52 | 37.73 |
| Three pairs | Off | 14 | 14 / 14 | 14 / 14 | 6.98 | 39.82 | 40.02 |
| Seven singles | Off | 15 | 15 / 15 | 15 / 15 | 8.77 | 41.31 | 41.49 |

Seven singles execute one extra expansion, GELU and dropout. They skip four
more checkpoint tails, so they launch three fewer projections. This leaves
**21 extra device launches in both schedules**: 6 + 6 + 6 + 3 for pairs
versus 7 + 7 + 7 + 0 for singles. Both schedules used the same
`ampere_sgemm_128x64_tn`, vectorized GELU and fused vectorized dropout
kernel families. Disabling early stop with
`torch.utils.checkpoint.set_checkpoint_early_stop(False)` restored every
terminal projection and reversed the observed time ranking.

The traces were separate from the timed run: eight warm-ups and 48 paired
rounds per arm, with all four arms interleaved. The median wall-time ratio
(pairs / singles) was **1.0194×** with early stop (48/48 singles wins,
95% block-bootstrap interval 1.0181–1.0235), **0.9623×** without (0/48,
0.9587–0.9678). CUDA event ratios were 1.0194× and 0.9617×. The extra host
submission time overlaps device execution. It does not explain the reversal.

Early stop left the measured memory levels unchanged within each schedule.
Pairs versus singles saved 176 versus 128 MiB for backward, peaked at
258.29 versus 210.29 MiB during forward and **299.29 versus 251.29 MiB**
during backward, with the same 50.29 MiB baseline. The measured frontier
therefore excluded the three-pair schedule: it took more time and memory.
This result concerns the observed PyTorch implementation and these block
boundaries; the last required save determines the work actually replayed.
