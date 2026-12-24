# When does spatial recomputation pay off at inference?

The [ESPCN ×3 model](https://github.com/yjn870/ESPCN-pytorch/blob/ab84ee1bccb2978f2f9b88f9e0315d9be12c099e/models.py)
is a useful control for the [source compiler](source-deployment.md): three
convolutions and two tanh activations form a local image operator. The
final PixelShuffle turns nine feature planes into one image three times
as tall and wide. [The native strip planner](source-spatial.md) changes
the execution schedule while keeping the original weights and architecture.

Which dimension to split matters. Splitting a batch trades parallelism for
fewer live activations. It reuses all convolution work. A single image instead
admits a spatial cut. Each output row before the final shuffle depends on
four input rows above it and four below it: the radii of the three kernels
are 2, 1 and 1. Adjacent strips share these inputs. Re-evaluating the overlap
allows one strip's activations to be retired as soon as its output is ready.
The [NIST tiled inference study](https://www.nist.gov/publications/exact-tile-based-segmentation-inference-images-larger-gpu-memory)
explains why this overlap matters for agreement at the joins.
[MCUNetV2](https://arxiv.org/abs/2110.15352) also examines the memory versus
arithmetic trade-off. [Real-ESRGAN's tiled deployment](https://github.com/xinntao/Real-ESRGAN/blob/master/realesrgan/utils.py#L107-L167)
is a production example of writing tile interiors to a common image.

A 160 × 160 FP32 input yields a 480 × 480 output (0.879 MiB). Two simultaneously
live 64-channel planes at the first tanh require 12.5 MiB. For a batch of
eight, those figures become 7.031 and 100 MiB. A 360 × 640 input instead
produces a 1080 × 1920 image (7.910 MiB) and has a 112.5 MiB first tanh.
These are different points on the timeline; adding the original output
allocation to the first tanh would overcount the original peak.

## Run on the upstream application

Use the [community benchmark environment](../benchmarks/community/README.md#reproduce-the-earlier-adapter-experiments)
and an installed native extension from the checkout. Run CUDA jobs sequentially.

```sh
export PYTHONPATH="$PWD/.temp/community-deps:$PWD"
.venv/bin/python -m benchmarks.community.spatial --cpu
.venv/bin/python -m benchmarks.community.spatial --pairs 20 --seed 1223 --graphs
```

The [benchmark](../benchmarks/community/spatial.py) accepts
`--cases single batch hd` and `--output DIR`. The default CUDA destination is
`build/community/spatial`; CPU parity runs use `build/community/spatial-cpu`.
See `summary.md` for artifact links and `report.json` for per-pair
observations, input and weight identities, schedules and allocator samples.

* The benchmark imports the [pinned source and state dictionary](../benchmarks/community/assets.json)
  and its C++ exports as separate packages. Every patch is applied at a fresh
  project root and compared byte for byte with the directly published tree.
  Each exported model is warmed with different initial weights and then
  receives the upstream weights through strict checkpoint loading.
* The eight photos use bicubic resampling to the requested output size
  and then to one third of that size. The network receives the upstream
  normalized luminance channel. Single-image calibration and replay use
  disjoint even- and odd-indexed images. The eight-image batch is flipped
  horizontally for replay. Differences against the complete original
  output are also checked in the two rows straddling every strip join.
* Each candidate is paired with the original on the same input. Groups
  of four randomized pairs balance which side runs first. The eager
  clock includes Python dispatch and waits for CUDA completion. Median
  paired ratios and four-pair block-bootstrap intervals compare like
  calls. The original's displayed latency pools all reference samples.
  The optional `--graphs` adds [interleaved graph replay](../benchmarks/community/programs.py)
  on the held-out inputs. A whole block rotates every program through
  every position. Each graph output is rechecked on changing inputs.
* The CUDA allocation metric is the maximum of three warmed single-forward
  [allocated peaks](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management)
  above the post-reload baseline. It includes the returned image; common
  model weights and inputs stay resident. The allocator's reserved pool
  and external allocations are separate. A later profiler pass counts
  dense-equivalent convolution FLOPs from the actual ATen call shapes,
  independently of the compiler's arithmetic estimate.
* Local byte budgets select a representative set of schedules; batch-only
  controls expose the cost of spatial overlap. The compiler receives one
  measured `profile.programs` entry per distinct program, with an explicit
  site choice to regenerate each alternative. Fresh native decisions then
  compare latency, minimum peak and whole-forward allocation caps.
  Their re-exported file trees and patches must match the measured ones.
  A cap below the smallest observed peak selects that minimum and reports
  `feasible: false`. Profiles apply to the particular shape, execution mode
  and device used in the run. `profile.json` uses calibration eager times;
  `profile-graph.json` selects on the separate graph replay sample. Both
  use the eager allocation protocol. CUDA graph-private pool reservation
  is a different quantity.

## What changed on the RTX 3070 Ti Laptop, 2026-12-23 UTC

WSL2, 8 GiB, driver 572.61, FP32, TF32 disabled, CPython 3.13.15, PyTorch
2.11.0+cu128. Development tree based on `27d329c`. The eager run used the
spatial branch extension (`146b8f3b0d8d`); the follow-up CUDA Graph run
used the same published model files and integrated build (`0e820767bcb1`).
The two processes are recorded separately in `report.json`. All 28 native
policy re-exports (14 per clock) matched the measured programs byte for byte.
All 44 sets of three allocation samples agreed, and every held-out peak
reproduced its calibration counterpart. The maximum absolute error across
eager and graph runs was 9.54e-7, including the rows bordering strip joins.
CPU runs of all 22 schedules matched the original outputs exactly.

Each row below is for a **complete output**. Conv work is the ratio of
dense FLOPs at the shapes seen by ATen; the ratios matched the compiler's
work estimates across all 22 programs. These counts describe the requested
convolutions rather than the internal cuDNN algorithm. The two speed columns
give the median of paired original/candidate ratios. Graph comparisons used
24, 27 and 21 rounds respectively; the eager ones used 20 pairs per candidate
in each phase.

| Input | Program | Conv work | Eager peak MiB | Eager speed | Graph µs | Graph speed |
|---|---|---:|---:|---:|---:|---:|
| 1 × 160² | Original | 1.000× | 12.500 | 1.000× | 252.31 | 1.000× |
| 1 × 160² | Two 80-row strips | 1.050× | 7.441 | 0.484× | 253.84 | 0.993× |
| 1 × 160² | One-row strips | 8.875× | 1.582 | 0.009× | 8,355.67 | 0.030× |
| 8 × 160² | Original | 1.000× | 100.000 | 1.000× | 2,307.07 | 1.000× |
| 8 × 160² | One image at a time | 1.000× | 20.000 | 0.960× | 2,040.32 | 1.133× |
| 8 × 160² | One image, two 80-row strips | 1.050× | 13.594 | 0.564× | 2,034.18 | 1.135× |
| 8 × 160² | One image, four-row strips | 2.950× | 7.969 | 0.025× | 15,062.02 | 0.152× |
| 1 × 360 × 640 | Original | 1.000× | 112.500 | 1.000× | 2,524.16 | 1.000× |
| 1 × 360 × 640 | Two 180-row strips | 1.022× | 65.410 | 0.922× | 2,541.47 | 0.991× |
| 1 × 360 × 640 | Six 60-row strips | 1.111× | 29.160 | 0.730× | 2,820.10 | 0.899× |
| 1 × 360 × 640 | One-row strips | 8.944× | 10.723 | 0.020× | 36,763.14 | 0.069× |

**Separate the source of the speedup from the memory gain.** At B8,
changing only the batch geometry already yielded 1.133× graph speed and
cut peak by 80%. Dividing each image into two strips then reduced that
20 MiB peak by another 32.0%. The eight overlapping rows increase the
160-row convolution domain by 5%. The second change's direct paired speed
was 1.0010× [0.9988, 1.0060], with 16 wins in 27 rounds. These are
within-run intervals for the fastest sampled one-image strip schedule.
The speedup relative to the original (1.135× [1.120, 1.150]) is largely
explained by batch geometry. Recomputing halos bought extra memory
headroom at very similar device time. In eager execution, many Python
calls can dominate; the same split retained 56.4% of original throughput.

**Choose for the execution mode and a real budget.** At B8, 32 MiB admits
the single-image eager schedule; a two-image chunk measured 32.03125 MiB.
At 16 MiB the two-strip variant fits at 13.594 MiB. An 8 MiB request chose
four-row strips (7.969 MiB). For a single 1080p output, even the smallest
observed implementation needs 10.723 MiB. A 32 MiB request selected six
60-row strips and returned pixels identical to the full-frame result.
The unrestricted eager timing choice at B8 (`batch_4`) was 0.936× on
new inputs, illustrating the variability of host timings. Reuse a profile
on the execution path on which it was measured.

To reproduce the B8 graph choice from the generated profile:

```sh
src=build/community/assets/vision/yjn870
dst=build/community/spatial/espcn-b8-160x160
.venv/bin/proofline source optimize "$src" --root "$src" --entry ESPCN \
  --input x=8,1,160,160 --bind scale_factor=3 --bind num_channels=1 \
  --backend torch --semantics numerical --frozen --profile "$dst/profile-graph.json" \
  --emit-source "$dst/cli-graph/project" --emit-patch "$dst/cli-graph/model.patch" \
  -o "$dst/cli-graph/plan.json"
cmp "$dst/cli-graph/model.patch" "$dst/graph-fast/optimized.patch"
```

## What stays resident after CUDA graph capture?

Run the [private-pool probe](../benchmarks/community/spatial_pools.py)
after the `--graphs` run above:

```sh
.venv/bin/python -m benchmarks.community.spatial_pools --samples 3
```

The probe keeps the reloaded model and input resident, warms the chosen
schedule on a side stream, and creates a new graph for each sample. It
records the capture-time increase in `max_memory_allocated`. After replay
it requests a [snapshot](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/cuda/memory.py#L549-L570)
of the **specific pool returned by `graph.pool()`**. The output remains
live. The probe sums `active_size` and `total_size` separately over those
segments, drops the output and graph, then repeats the experiment.

The [pool lifetime](https://github.com/pytorch/pytorch/blob/v2.11.0/docs/source/notes/cuda.rst#L1522-L1534)
is longer than one invocation. A replay uses the same addresses for
temporaries, even when the allocator marks their blocks inactive after
capture. The [native allocator](https://github.com/pytorch/pytorch/blob/v2.11.0/c10/cuda/CUDACachingAllocator.cpp#L2913-L2920)
reserves storage in segments, so a lower allocated peak can still leave
the same number of segments resident. This experiment uses an isolated
pool per graph and reports PyTorch allocations, with model weights,
inputs, CUDA driver graph metadata and library-external allocations outside
that budget.

The new `pools.md` and `pools.json` reports preserve the earlier readings.
Each `profile-graph-pool.json` combines the same graph replay times with
the **maximum private reservation** across fresh captures. Such a profile
is appropriate when a serving process budgets the persistent inventory of
captured shapes. Shared graph pools have a different lifetime model.

On the same device and software stack, 2026-12-23 UTC (native extension
`2ca9250622eb`), all **66 distinct private pools** gave stable results
within each three-capture group. The compiler regenerated all 21 selected
programs byte for byte. Here are representative rows; the last column
shows the actual sizes of the reserved segments in MiB:

| Input | Program | Capture peak MiB | Reserved MiB | Segments |
|---|---|---:|---:|---|
| 1 × 160² | Original | 12.501 | 22 | 2 + 20 |
| 1 × 160² | 80-row strips | 7.442 | 22 | 2 + 20 |
| 1 × 160² | 40-row strips | 4.630 | 24 | 2 + 2 + 20 |
| 1 × 160² | 16-row strips | 2.755 | 4 | 2 + 2 |
| 8 × 160² | Original | 100.001 | 102 | 2 + 50 + 50 |
| 8 × 160² | One image at a time | 20.001 | 22 | 2 + 20 |
| 8 × 160² | One image, 80-row strips | 13.595 | 22 | 2 + 20 |
| 8 × 160² | One image, one-row strips | 7.735 | 22 | 2 + 20 |
| 1 × 360 × 640 | Original | 112.501 | 118 | 2 + 58 + 58 |
| 1 × 360 × 640 | 180-row strips | 65.411 | 92 | 2 + 30 + 30 + 30 |
| 1 × 360 × 640 | 60-row strips | 29.161 | 46 | 2 + 10 + 10 + 12 + 12 |
| 1 × 360 × 640 | 16-row strips | 15.411 | 22 | 2 + 20 |

Two effects change the winner. For one 160² image, narrowing the strip from
80 to 40 rows **lowers active demand but raises the reservation** by a whole
small segment. At B8, the one-row implementation minimizes eager peak, yet
its private reservation ties 80-row strips. The latter replayed in 2.034 ms
versus 67.798 ms, a 33.3× improvement at the same pool size. The native
memory objective therefore chose 80 rows. A 16 MiB pool cap reported
`feasible: false`, whereas a 16 MiB allocated-peak cap accepted that same
implementation. For the 1080p output, 16-row strips likewise beat one-row
strips at equal reservation.

Use the graph command above with `--profile "$dst/profile-graph-pool.json"`
and `--objective memory` to reproduce the B8 pool choice. The selected
program and patch are in `$dst/pool-small/`.
