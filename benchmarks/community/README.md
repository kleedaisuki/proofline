# Small upstream models on CUDA

These benchmarks measure **whole-model inference and training**, separately
from the [cost of running the analyzer](../../docs/performance.md). They ask
when a rewrite speeds up a program, how much storage it releases, and what
fits under a fixed allocation cap.

Start with [direct source deployment](#direct-source-deployment) for the
production `proofline source optimize` path. The earlier adapter experiments
and the [follow-up ablation](#isolating-optimization-decisions-2026-12-23)
measure individual layer choices and alternative implementations using the
same weights, including how to recover the two Inductor regressions.

## Proofline versus torch.compile on the same calls

For the current defaults, see the [automatic replay comparison](../../docs/dispatch-benchmark.md).
The [fresh-checkout commands](../../docs/dispatch-benchmark.md#run-on-a-fresh-checkout)
compare this compiler's defaults with `cuda_graphs=False` on pinned
upstream models. The historical comparison also uses archived projects.
It pairs ordinary calls on the published projects with the preceding exports,
explicitly disabled CUDA graphs, static dispatch and both Inductor modes.
An independently captured device clock is a diagnostic rather than a
substitute for the call a user receives.

These are paired comparisons on the **same inputs in the same round**.
The [single-forward study](../../docs/compare-forward.md) compares the
upstream model, Proofline auto, torch.compile, and the Inductor-oriented
Proofline export passed to torch.compile. The
[generation study](../../docs/compare-decode.md) runs the full upstream
token loop and also tests compiling the loop itself. The
[training study](../../docs/compare-training.md) includes loss and
backward, checkpoint placement, isolated peak allocation, and gradient
comparisons under matching dropout draws.

Use the [community dependencies](#reproduce-the-earlier-adapter-experiments)
and a CUDA device. From the repository root on Linux:

```sh
export PYTHONPATH="$PWD/.temp/community-deps:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TORCHINDUCTOR_COMPILE_THREADS=2
py=.venv/bin/python
$py -m benchmarks.community.compare_forward --workers 2
$py -m benchmarks.community.compare_forward --workers 2 --mode reduce-overhead
$py -m benchmarks.community.compare_decode --workers 2
$py -m benchmarks.community.compare_decode_memory --workers 4
$py -m benchmarks.community.compare_training --workers 2 --rounds 64
# Optional: collect GPU kernel intervals from the exact published programs.
for route in proofline compile reduce; do
    $py -m benchmarks.community.compare_decode_memory --timeline b32-t448-n32 "$route"
done
$py -S -m benchmarks.community.compare_results
```

Independent compiler workers prepare different workloads concurrently.
On the single-GPU harness [shared preparation and exclusive timing](compare_metrics.py)
use the same advisory lock under `.temp/compare-device`. One timing lease
covers a complete set of rotations, so each competing implementation
sees the same device conditions. Setup wall times can include competing
compiler activity. Choose `--workers 1` for one preparation at a time.
The allocator replay uses one fresh process per implementation and shape.
Run it after the generation comparison, as it consumes the published
programs and verifies their generated token digests.

Open `build/community/compare/summary.md` and `comparison.svg` for the
overview. The offline renderer reads JSON and optional compressed Chrome
traces with the Python standard library. The [kernel timeline](compare_timeline.py)
aligns the first CUDA kernel of each route and shows the measured event
intervals; the separate synchronized clocks include host work as well.
Individual reports retain all samples, startup calls, prompts
or input identifiers, compiler counters, selected plans and exported
patches. The `compare` directory is independent of the earlier studies.

## Direct source deployment

The [source compiler](../../docs/source-deployment.md) sees the upstream
files and workload dimensions. The C++ backend publishes the complete
applications and their patches before the benchmark imports the models.
[The runner](deploy.py) applies each patch in a fresh checkout, compares
file contents with the direct export, strictly reloads the same checkpoints
after a warm call, and evaluates the actual published modules. No FX
printer, benchmark-specific model rewrite or Proofline installation is
part of the deployed application.

Use the CUDA environment and benchmark dependencies below. The
[machine profile](rtx3070ti-laptop.json) supplies rates for this particular
46-SM GPU, a graph launch estimate and 1,024 reuses of a derived weight.
It contains no observed site times. Keep all timed jobs sequential.

```sh
export PYTHONPATH="$PWD/.temp/community-deps:$PWD"
export TORCHINDUCTOR_CACHE_DIR="$PWD/.temp/community-inductor" TORCHINDUCTOR_COMPILE_THREADS=1
profile=benchmarks/community/rtx3070ti-laptop.json
py=.venv/bin/python
$py -m benchmarks.community.deploy --backend auto --profile "$profile" --inventory
$py -m benchmarks.community.deploy --backend auto --profile "$profile" --inventory --objective memory
$py -m benchmarks.community.deploy --backend auto --profile "$profile" --inventory --memory-budget 1MiB
$py -m benchmarks.community.programs
$py -m benchmarks.community.deploy --backend torch --inventory
$py -m benchmarks.community.deploy --backend inductor --inductor --inventory
$py -m benchmarks.community.deploy --backend triton --inventory --instrument-dispatch --models cora v3 stories
$py -m benchmarks.community.deploy --backend cuda --inventory --instrument-dispatch --models cora v3 stories
$py -m benchmarks.community.hardware --rounds 80 --output build/community/hardware-final
$py -m benchmarks.community.rematerialize
$py -m benchmarks.community.capacity --cap-mib 512
$py -m benchmarks.community.train_programs --rounds 60 --output build/community/train-early
$py -m benchmarks.community.spatial --pairs 20 --graphs
$py -m benchmarks.community.panels --rounds 24
$py -m benchmarks.community.panels --prefill --rounds 15
$py -m benchmarks.community.decode --calibrate-host --inventory --rounds 20 --steps 32
$py -S -m benchmarks.community.source_results
```

`build/community/source-results.md` and its linked SVG cover timings,
peak allocations, optional dispatch counters, numerical agreement, plans, patches
and training capacity. `build/community/programs/summary.md` compares
[complete measured alternatives](programs.py), independently of the
analytical model. The last command renders the results offline. It adds
links to the whole-program, spatial, generation and training studies as
their summaries become available. For portable loading and numerical checks use
`python -m benchmarks.community.deploy --cpu`.

The [deployment runner](deploy.py) keeps counters out of timed exports.
Direct host calls use the published model's native replay policy; the
legacy `eager` JSON key identifies this clock. `replay_entries` lists
eligible methods, distinct from observed graph launches. The separate
graph clock captures both routes externally. With `--inductor` the
harness owns replay for both compiled models.
Its `--instrument-dispatch` flag publishes a second copy under each case's
`diagnostic/` directory after timing and allocation measurements. The
runner checks that the same implementations and replay entries won,
loads the same weights, and runs one pass over the inputs on the selected
device. Counters reflect Python calls during setup, capture and fallback;
graph replay itself executes the recorded kernels directly. Read
`diagnostic.dispatch_calls` in the report for that pass. Older reports
recorded counts on the measured project itself under `dispatch_calls`.
Empty statistics on an uninstrumented export say nothing about which path
executed. For the straight-line [hardware probes](hardware.py), the CUDA
graph inventory checks emitted Triton kernel names directly, including
cuts that also call a library GEMM.

### What changed on a complete deployment, 2026-12-23

The initial single-forward study on the RTX 3070 Ti Laptop used the hardware
profile above (native SHA-256 prefix `62559c5148db8c04` for `auto`,
`auto-memory` and `auto-budget`). FP32, TF32 disabled, 80 balanced pairs per shape. Latencies below
are median CUDA graph replay times for the complete forward; the speedup
is the median of paired ratios. The unchanged ESPCN control and ResNet20
show why an edit or a lower launch count alone is not a speedup claim.

| Model, workload | Original → auto (µs) | Paired speedup | Captured kernels |
|---|---:|---:|---:|
| Cora dense, 2,708 nodes | 2,364.26 → 249.50 | 9.440× | 8 → 8 |
| MNIST LoRA B128 | 79.83 → 33.55 | 2.383× | 20 → 6 |
| MobileNetV2 B8 | 4,449.26 → 3,967.74 | 1.120× | 178 → 161 |
| MobileNetV3 B8 | 1,517.03 → 1,157.12 | 1.311× | 239 → 153 |
| ResNet20 B8 | 351.04 → 349.68 | 1.004× | 88 → 88 |
| ESPCN B8 | 2,391.81 → 2,398.98 | 0.999× | 11 → 11 |
| Stories260K T128 | 514.23 → 314.16 | 1.638× | 219 → 88 |
| Stories260K T512 | 963.83 → 712.16 | 1.355× | 219 → 88 |

These are cold **choices**, measured after warm-up. In a separate
48-round calibration and replay experiment, 13 workloads produced 33
distinct programs after deduplicating equal patches. All 39 re-exports
matched the chosen files and patch bytes. The two Cora reassociations
had the same measured whole-forward peak (339 KiB), so the lower-latency
library epilogue won the memory query too. For MobileNetV2 the memory
winner changed from the original at B1 (10,488 vs 15,596.5 KiB) to
folded weights at B8 (62,218.5 vs 81,536 KiB). See [full-model accounting](#whole-model-inference-memory-after-native-source-export)
and [training capacity](#capacity-under-a-common-measured-allocation-cap)
for the measurement baselines.

The initial search predates `spatial_tile` and `row_stream`. To replay
its cold policies on the newer compiler, set both rules to `original` in
the machine profile's `choices`. To reuse the whole-program observations,
run `python -m benchmarks.community.programs --phase reissue` with the
archived deployment plans and program report. This binds each measured
site, keeps newly discovered sites at their original implementation, and
checks the exact deployed files and patch. The timing samples stay with
the original binary and machine metadata. A fresh timing run can use the
expanded search directly.

### ESPCN: batch geometry versus spatial recomputation

The [spatial experiment](../../docs/spatial-benchmark.md) revisits the
unchanged ESPCN control above. The native exporter now partitions independent
images and can also compute overlapping strips of each image. These are
separate decisions: a batch cut changes the convolutions' batch dimension;
a strip cut also recomputes neighboring input rows to preserve the output
at each seam. The [runner](spatial.py) uses the upstream weights, held-out
images or horizontally flipped batches, and a resident full output.
See `build/community/spatial/summary.md` for plans, timings and seam errors.

| Eight 160 × 160 inputs | Conv calls | Conv work | Eager ms | CUDA graph ms | Peak including output (MiB) |
|---|---:|---:|---:|---:|---:|
| Original batch | 3 | 1.00× | 2.619 | 2.307 | 100.000 |
| One image at a time | 24 | 1.00× | 2.527 | 2.040 | 20.000 |
| One image at a time, 80-row strips | 48 | 1.05× | 4.589 | 2.034 | 13.594 |

Most of the graph speedup came from **batch geometry**. The strips ran
1.135× faster than the original batch on replay, but just 1.0010×
(95% interval 0.9988–1.0060) against the same one-image batch cut.
Their incremental benefit was memory: 20.000 → 13.594 MiB at similar
graph time. The eager caller paid for repeated submission, with a paired
speed ratio of 0.564× versus the original batch. The peak is measured
separately in eager mode above the post-reload baseline; it includes
7.031 MiB for the output and excludes graph-private pools.

### Stories260K: a complete generation request

The Stories rows in the first table time a **single next-token forward**.
The [generation runner](decode.py) instead calls the author's `generate`
for 32 new tokens, comparing a recomputed prefix, a request-local compact
key/value cache and captured decode steps. Wall time includes prefill,
cache setup, sampling, Python submission and CUDA completion. Calibration
selects by latency, minimum peak or latency under the original request's
measured peak; replay uses new prompts. See the [request study](../../docs/decode-benchmark.md)
and `build/community/decode/idle/summary.md` for the individual programs, token
agreement, cache allocations and observed graph replays.

`decode --steps 1` and `decode --prefix-only` both request an explicit
one-token plan. The latter still generates the requested number of tokens
by recomputing each growing prefix. Omitting `decode_steps` at the source
API instead lets the generated model choose by request length at runtime.

With the request-pool implementation and fixed CPU affinity, at batch
one with a 32-token prompt and 32 generated tokens, the original request
took 234.45 ms. Optimizing the prefix took 166.60 ms; the compact cache
took 179.55 ms. Capturing decode steps with that cache took 39.51 ms
(6.223× paired speedup, 729.0 KiB allocated peak above the post-load
baseline). The variant that drops the 590 KiB persistent snapshot took
41.19 ms (5.797×; 139.0 KiB), fitting under the original 178.5 KiB
peak. The graph arena separately reserved 2 MiB after 100 serial
requests with the T128 fixture. See the [precision comparison](../../docs/decode-graph.md)
for FP16, BF16 and FP32 observations at common token histories.

### How far should an inference panel shrink?

The [panel runner](panels.py) applies the [row-local analysis](../../docs/row-demand.md#stream-all-rows-under-a-working-set-limit)
when the caller needs every output row. At 8,192 rows, streaming an MLP
in panels of 2,048 reduced the measured peak from 72 to 26 MiB for
9.056 → 10.555 ms. On a 512-token prefill, earlier attention already
set the peak once the FFN reached 128 rows. Reducing the panel further
to one row preserved the same 896 KiB and increased wall time from 5.257
to 243.669 ms. The automatic memory policy chose 128. See
`build/community/panels/summary.md` and `build/community/panels/prefill/summary.md`.

### When latency and temporary storage favor different programs

[The hardware runner](hardware.py) compared 54 executable alternatives on
15 diagnostic shapes with the same FP32 GPU stack. It calibrated with seed
1223, then re-exported the selected programs and evaluated fresh inputs
with seed 1224. The table shows median CUDA graph time per forward over
80 or 81 balanced rounds and temporary storage in KiB. Storage comes from
a separate warmed eager call: peak allocation above the resident baseline,
minus the allocation retained by the output tensors.

| Workload | Original (µs / KiB) | Latency (µs / KiB) | Memory (µs / KiB) |
|---|---:|---:|---:|
| Three factors, 8 × 48 × 4096 × 15 | 39.49 / 128 | 11.01 / 3 | 11.01 / 3 |
| Six factors, 1024 × 32 × 1024 × 16 × 2048 × 16 × 64 | 83.46 / 8,000 | 23.94 / 64 | 35.55 / 8 |
| Shared producer, two consumers, 256 × 1024 | 23.25 / 3,072 | 7.47 / 0 | 7.47 / 0 |
| ReLU + projection, 256 × 1024 × 64 | 21.08 / 1,984 | 13.56 / 1,024 | 25.25 / 0 |
| ReLU + projection, 4096 × 4096 × 64 | 1,092.10 / 130,048 | 497.86 / 0 | 497.86 / 0 |

The three-factor rewrite moves the 4,096-term reduction from an 8 × 15
output to a 48 × 15 output, exposing six times as many output elements
at that depth. It performs 43.1% more FLOPs and launches three kernels
instead of two, yet runs 3.590× faster by paired median. The six-factor
case offers ten product trees. A 36 KiB temporary cap selected the 8 KiB
tree, trading time for seven-eighths less storage than the latency winner.

For the smaller projection the fastest program stores a fused ReLU result
and lets the library multiply it. A 512 KiB cap selects a single kernel
that recomputes the ReLU inside each output tile. With 4096 × 4096 inputs
that same strategy wins both objectives: the peak increment falls from
128 MiB to the 1 MiB output allocation alone. Identical choices share a
single held-out measurement. The raw samples and choices are in
`build/community/hardware-final/report.json`.

For the 2026-12-23 run (native SHA-256 prefix `eec9759040b9d000`), each
of the 100 hardware exports was independently reconstructed from a fresh
copy of its case's `source/`. Applying the 89 nonempty diffs with `git apply`
and keeping the source for 11 empty diffs reproduced all 156 published
files byte-for-byte, including generated kernel companions. The comparison
covered relative paths and file contents, excluding Git and Python caches.

## Reproduce the earlier adapter experiments

This section and the layer ablations below describe the **historical FX
and benchmark-adapter paths**. They predate direct project publication.
The [training results](#training-what-does-replay-buy-in-memory) return
to the native source path.

From the project root, use a CUDA-enabled PyTorch environment with this
checkout's native extension. The measured environment used PyTorch 2.11.0+cu128,
Triton 3.6.0, Pillow 13.0.0, SentencePiece 0.2.3, NumPy 2.5.5 and CPython 3.13.15.
The benchmark dependencies and upstream artifacts stay outside the package.

```bash
uv pip install --python .venv/bin/python --target .temp/community-deps Pillow==13.0.0 sentencepiece==0.2.3 numpy==2.5.5
export PYTHONPATH="$PWD/.temp/community-deps:$PWD"
.venv/bin/python -m benchmarks.community.run --pairs 80
export TORCHINDUCTOR_CACHE_DIR="$PWD/.temp/community-inductor" TORCHINDUCTOR_COMPILE_THREADS=3
.venv/bin/python -m benchmarks.community.run --inductor --pairs 80 --seed 123 \
  --models cora mnist stories v3 v2 resnet espcn
.venv/bin/python -m benchmarks.community.run --pairs 80 --seed 707 \
  --models stories espcn resnet v3 v2 mnist cora --report build/community/reverse.json
.venv/bin/python -m benchmarks.community.run --inductor --pairs 80 --seed 909 \
  --models espcn resnet v2 v3 stories mnist cora --report build/community/inductor-reverse.json
```

For just the two direct source rewrites, add `--models cora mnist` and
`--report build/community/chains.json`. [The runner](run.py) caches downloaded
assets and the two locally trained checkpoints. `build/community/ir/` holds
the source documents and executable graph listings. `kernels/` contains the
generated Triton modules. The default `cuda.json` and `inductor.json` include
all timing pairs in [reference, candidate] order, which side ran first,
shape, transformation metadata, parity metrics and machine configuration.
For a separate kernel inventory, run
`.venv/bin/python -m benchmarks.community.launches` with `cuda-bindings`
(12.9.11 here). This inspects each captured graph via the CUDA driver,
recording kernel node counts and function names in `build/community/launches.json`.
After the four runs and the inventory, `.venv/bin/python -m benchmarks.community.summarize`
writes the pooled timing tables and agreement counts to `build/community/summary.md`.

## What ran

The largest checkpoint is 14.2 MB. [The manifest](assets.json) records the
upstream revisions, weight URLs, SHA-256 digests and image identities.
[Cora](cora.py) and [MNIST](mnist.py) pin their sources and datasets alongside
the code reproducing those projects' training settings.

| Model | Parameters | Workload and model origin |
|---|---:|---|
| [renH2 GCN](https://github.com/renH2/GCN-GateGCN-model/blob/146a77010f75d4921c12dc3f601d070e3299af40/GNN_model.py#L73-L103) | 23,040 | Full Cora graph, 2,708 nodes, 1,433 → 16 → 7. Original dense model trained locally for 200 epochs, seed 42. |
| [biondiLeo LoRA MLP](https://github.com/biondiLeo/kd-lora-mnist/blob/6e0deaa7fcea040404783c37d1c62e2c4041c9a2/src/lora.py#L28-L33) | 283,866 | MNIST, rank 8, original three frozen base layers plus trainable adapters. Trained locally for 10 epochs, seed 42. B1 uses a stride-79 test subset, B128 uses all 78 full test batches. |
| [tonylins MobileNetV2](https://github.com/tonylins/pytorch-mobilenet-v2/blob/99f213657e97de463c11c9e0eaca3bda598e8b3f/MobileNetV2.py) | 3,504,872 | Published 1.0 weights, eight photos from the PyTorch Hub and torchvision galleries, 224², batches 1 and 8. |
| [d-li14 MobileNetV3-Small](https://github.com/d-li14/mobilenetv3.pytorch/blob/3e6938cedcbbc5ee5bc50780ea18e644702d85fc/mobilenetv3.py) | 2,542,856 | Published Small weights, same images and batches as V2. |
| [chenyaofo ResNet20](https://github.com/chenyaofo/pytorch-cifar-models/blob/786c16252c0fc58ee9adac063f8337cc4a7a497a/pytorch_cifar_models/resnet.py) | 272,474 | Published CIFAR-10 weights and 40 test JPEGs, 32², batches 1 and 8. |
| [yjn870 ESPCN](https://github.com/yjn870/ESPCN-pytorch/blob/ab84ee1bccb2978f2f9b88f9e0315d9be12c099e/models.py) | 22,729 | Published ×3 super-resolution weights, eight 160² luminance inputs → 480², batches 1 and 8. Unchanged FX control. |
| [Karpathy Transformer](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/model.py) | 260,032 | [Stories260K weights and tokenizer](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K), 16 deterministic synthetic prompts, B1, 128 and 512 tokens, full prefill to next-token logits. |

### Transformation ownership

- **Source SSA.** [The bridge](chains.py) binds the loaded operand dimensions
  for each layer to the same extracted definition. The C++ [source optimizer](../../docs/source-ir.md)
  chooses the product tree under algebraic semantics. The bridge translates
  the returned instructions into ordinary tensor calls before timing, using
  FX only as a code printer. The original top-level model still calls its
  layers; both sides use the same weights. Each forward computes both products.
- **FX.** The existing [automatic optimizer](../../proofline/compiler/fx_rewrites.py)
  folds 52, 34 and 21 evaluation BatchNorms for V2, V3 and ResNet20 respectively.
  ESPCN has zero edits. These results belong to the FX path.
- **Experimental kernels.** [The benchmark adapter](activation.py) translates
  the two V3 activation definitions, including the nested sigmoid, to Proofline
  pointwise programs (numerical semantics). It also recognizes the Stories
  row group and includes the surrounding square and learned scale in the
  weighted RMSNorm emitter (algebraic semantics, FP32). These hand-written
  bindings predate the [native source deployment](#direct-source-deployment)
  measurements above. The adapter's fixed-shape launchers
  bypass the general dispatcher's capture-time reference path. V3 measures
  folding only, 19 H-Swish + 9 H-Sigmoid fusions only, and the two together.
- **Controls.** The CSR experiment reuses both GCN product trees with identical
  sparse adjacency on both sides. The LoRA merge computes a fixed affine
  snapshot once, following the [deployment strategy in loralib](https://github.com/microsoft/LoRA#additional-notes).
  It is an independent manual baseline for a fixed adapter, separate from SSA.

### Measurement

[The paired driver](measure.py) compares evaluation-mode FP32 with TF32
disabled for both BLAS and cuDNN. It runs in inference mode with resident
inputs. Compilation, training, data preparation, host-to-device transfers
and capture are outside both clocks. Synchronized host time includes Python
and launch costs for one forward. GPU time uses CUDA events around repeated
replay of a [CUDA graph](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs)
containing one full forward. Both sides use the same number of replays.
For uncompiled Stories capture only, a device-resident index replaces the
CPU list in the last-token gather on **both** sides. Replayed results are
checked against the original eager forward with changing inputs.

Each group of four pairs randomly orders two AB and two BA pairs. Speedup is
the median of within-pair latency ratios; the two latency medians are reported
separately. The 95% intervals resample four-pair blocks 5,000 times and describe
within-run variation. The Inductor comparison applies the same
`torch.compile(backend="inductor", fullgraph=True, dynamic=False)` to both
sides of each dense case with internal graph replay switched off. It measures
the incremental effect of a rewrite **on top of** Inductor. Compare variants
within a pair; laptop clock changes can affect separate runs.

## What changed on the RTX 3070 Ti Laptop, 2026-12-23

Development checkout based on `27d329c`, native extension SHA-256 prefix
`840ecf546348df8e`, 8 GB, WSL2, driver 572.61, CUDA 12.8. Each measurement
uses two fresh processes in opposite model orders, 80 pairs per process.
The table pools the 160 pair ratios for each configuration. Host times include
the wait for one result. GPU columns use graph replay. The final column compares
the same transformation **within** the Inductor pipeline.

| Case | Eager host speed | GPU µs: original → candidate | GPU speed | GPU speed with Inductor |
|---|---:|---:|---:|---:|
| `cora-dense` | 7.769× | 2,321.25 → 248.32 | 9.293× | 9.424× |
| `cora-csr` | 1.950× | 308.01 → 89.02 | 3.463× | — |
| `mnist-ssa-b1` | 0.958× | 39.10 → 35.05 | 1.115× | 1.125× |
| `mnist-merged-b1` | 2.552× | 37.55 → 15.05 | 2.506× | 1.940× |
| `mnist-ssa-b128` | 0.996× | 79.50 → 63.78 | 1.246× | 1.290× |
| `mnist-merged-b128` | 2.404× | 80.69 → 33.65 | 2.400× | 2.025× |
| `v2-fx-b1` | 1.452× | 985.77 → 906.52 | 1.089× | 1.027× |
| `v2-fx-b8` | 1.124× | 4,444.92 → 3,962.59 | 1.122× | 1.007× |
| `v3-fx-b1` | 1.209× | 649.78 → 612.13 | 1.062× | 1.036× |
| `v3-activation-b1` | 1.055× | 650.47 → 547.68 | 1.190× | 0.873× |
| `v3-joint-b1` | 1.242× | 650.52 → 509.21 | 1.280× | 0.903× |
| `v3-fx-b8` | 1.197× | 1,516.52 → 1,447.94 | 1.047× | 1.026× |
| `v3-activation-b8` | 1.026× | 1,518.93 → 1,223.00 | 1.242× | 0.870× |
| `v3-joint-b8` | 1.295× | 1,518.93 → 1,154.87 | 1.317× | 0.895× |
| `resnet-fx-b1` | 1.278× | 287.69 → 286.38 | 1.007× | 1.010× |
| `resnet-fx-b8` | 1.264× | 351.35 → 340.33 | 1.031× | 1.013× |
| `espcn-fx-b1` | 1.003× | 253.62 → 253.53 | 1.001× | 1.000× |
| `espcn-fx-b8` | 1.001× | 2,365.44 → 2,366.72 | 0.999× | 1.000× |
| `stories-t128` | 1.111× | 516.95 → 437.33 | 1.181× | 0.918× |
| `stories-t512` | 1.082× | 963.58 → 884.57 | 1.091× | 0.907× |

### Reading the results

1. **GCN changes work, not launch count.** The same eight GPU kernel nodes
   operate on very different shapes. Replacing `(A @ X) @ W` by `A @ (X @ W)`
   makes the first graph aggregation operate over 16 features rather than
   1,433. The two dense product chains drop from 21.377 to 0.462 GFLOPs
   (two FLOPs per multiply-add). With CSR, both reference and candidate use
   13,264 nonzeros. CSR is faster in absolute time and the reordering still
   helps. This is the same dimensional trade-off used by
   [DGL GraphConv](https://github.com/dmlc/dgl/blob/master/python/dgl/nn/pytorch/conv/graphconv.py).
2. **LoRA has two deployment regimes.** The chosen `B @ (A @ x.T)` avoids
   constructing the full adapter matrix per input. The original, unchanged
   base projections and Python dispatch still matter. At B1 the kernel count
   even rises from 18 to 20. A deployment with fixed weights can instead
   merge the update into the base weights and reach five kernel nodes.
3. **Counting folded nodes alone overstates the opportunity.** For ResNet20
   B1 the CUDA inventory shows 21 cuDNN normalization kernels replaced by
   21 elementwise bias additions. Both graphs still contain 82 GPU kernels.
   The host benefit is much larger than the device benefit.
4. **Choose the fusion boundary with the backend.** V3 B1 drops from 239
   to 153 GPU kernels when folding and binding the activation kernels directly.
   With Inductor the same bindings increase the count from 140 to 181.
   Stories goes from 219 to 164 directly, but 68 to 79 through Inductor.
   The generated Inductor wrappers contain 27 vs 38 Triton calls at both
   sequence lengths, with the same 36 external matrix calls. The original
   fused embedding/residual + normalization becomes a producer followed by
   one explicit RMSNorm launch at each of 11 sites. Preserve that expression
   for Inductor; prefer the explicit kernel when targeting ordinary PyTorch.

Top-1 agreed on all compared classification and next-token outputs, including
all 2,708 Cora nodes and a separate 10,000-image MNIST check of the B128 SSA
model. Cora had 253/270 correct on the upstream split, and MNIST had
9,396/10,000 correct under the upstream best-epoch policy. The largest
absolute output difference from the original eager program was 3.74e-5
or less. These are execution comparisons, not estimates of generalization.

## Isolating optimization decisions, 2026-12-23

[The ablation runner](ablate.py) uses the same checkout, machine, checkpoints
and FP32 policy as above. Each row is a new, directly paired comparison of
complete models, with **80 pairs per backend**. The baseline changes between
rows as indicated. In particular, the second GCN row measures only the
incremental effect of the second rewrite. Each JSON includes the CUDA kernel
inventory for both graphs and the host-call distribution. All compared
top-1 results agreed; maximum absolute differences were 2.47e-5 directly
and 3.53e-5 through Inductor. These are experimental bindings, separate from
automatic source optimization.

With the same dependencies as above, including `cuda-bindings`:

```bash
export TORCHINDUCTOR_COMPILE_THREADS=1
.venv/bin/python -m benchmarks.community.ablate --models cora v3 mnist stories --seed 1223
.venv/bin/python -m benchmarks.community.ablate --inductor --models stories mnist v3 cora --seed 1551
```

The reports are `build/community/choices-direct.json` and
`build/community/choices-inductor.json`. Both runs completed with one
compiler worker. A preliminary multi-worker run stopped with
`std::bad_alloc` during compilation of the last-query case; its partial
measurements are excluded.

| Complete-model comparison | Direct GPU µs | Paired speed | Inductor GPU µs | Paired speed |
|---|---:|---:|---:|---:|
| Cora dense: original → first layer reordered | 2,252.19 → 241.66 | 9.346× | 2,275.98 → 241.15 | 9.422× |
| Cora dense: first → both layers reordered | 237.20 → 239.43 | 0.991× | 235.71 → 238.41 | 0.989× |
| MNIST B128: discovery on upstream → discovery on linear branches | 63.50 → 33.66 | 1.890× | 56.94 → 35.69 | 1.597× |
| V3 B1: explicit Triton → native activations, both BN-folded | 504.22 → 509.61 | 0.988× | 532.17 → 465.17 | 1.149× |
| Stories T128: original → packed projections | 512.68 → 452.78 | 1.133× | 301.85 → 244.88 | 1.233× |
| Stories T128: packed QKV copies → views | 479.91 → 452.95 | 1.059× | 245.02 → 243.71 | 1.004× |
| Stories T128: original → packed projections, native RMSNorm, last query | 513.02 → 374.70 | 1.370× | 301.65 → 236.26 | 1.281× |
| Stories T512: original → same three changes | 957.79 → 789.74 | 1.213× | 725.11 → 626.38 | 1.156× |

### Why the distinctions matter

- **Work versus time.** Layer two drops from 235.27 to 103.27 MFLOPs
  and saves one kernel, while each order still multiplies the same dense
  2,708² adjacency. Its narrow 16 → 7 projection gives almost no latency
  benefit. [The source path](../../cpp/src/transformation/tensor_ir.cpp)
  supplies operation traits for matrix products and expression reuse.
  [The product objective](../../cpp/src/transformation/edit_policy.cpp)
  charges arithmetic and an optional per-element cost (zero by default).
  This score can select a slower order. The CSR control explicitly transfers
  the dense decisions to sparse operands; the source planner itself excludes
  products marked sparse.
- **Spelling versus meaning.** [The LoRA probe](lora.py) passes the original
  network and a frozen, equivalent `base(x) + B_scaled(A(x))` network through
  the same [FX discovery API](../../proofline/discovery/fx.py). It changes
  three reassociations and zero merges to zero reassociations and three
  merges. Both outputs matched the unmodified model's classes on all 10,000
  test images. A separate [e-graph](../../cpp/src/transformation/equivalence.cpp)
  probe originally left `X.T.T` after distributing transpose, hiding the
  shared input. [The subsequent normalization change](../../docs/discovery.md#transposed-scaled-projections-2026-12-23)
  makes all three expression spellings recover the shared factor. These probes
  use the H100 profile for analytical discovery only. The table measures the
  executable FX graphs on the laptop, independently of e-graph extraction.
- **Native operators versus opaque launches.** Replacing the 28 custom V3
  sites with `nn.Hardswish` and `nn.Hardsigmoid` gives 153 kernels on each
  direct graph. The native version trades 1.2% GPU time for 1.285× faster
  synchronized Python calls at B1. Inductor emits 134 instead of 181 kernels.
  It can also integrate `nn.RMSNorm` with its neighboring operators.
- **Demand versus declaration.** [The Stories probe](projections.py) exposes
  the Q/K/V and paired feed-forward projections to the existing FX packer.
  Read-only consumers can use views for the private Q/K/V results. The
  final block of this unpadded next-token workload needs just the last
  attention row. It retains all keys and values and slices Q **after** rotary
  positioning. That row sees the entire prefix, so its one-row SDPA uses all
  keys. The output projection, residual, FFN and final norm then process one
  token. This specialization is for next-token inference only. With everything
  else held fixed it improves T512 replay by 1.052× directly and 1.057× through
  Inductor; the host-call effect is smaller.

These observations support keeping equivalent choices available until a
target can price them, as in [TENSAT](https://proceedings.mlsys.org/paper_files/paper/2021/file/cc427d934a7f6c0663e5923f49eba531-Paper.pdf).
The relevant cost includes downstream fusion opportunities. For comparison,
[Inductor's scheduler](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/_inductor/scheduler.py)
can benchmark competing fusion choices. Proofline already has a
[profile-based selector](../../cpp/src/transformation/specialization.cpp)
accounting for setup, reuse and dispatch in its executable export path.

## Training: what does replay buy in memory?

[The training runner](rematerialize.py) exports two independent Python projects
and patches directly from the native source command, then applies each patch
to a fresh copy and compares it byte-for-byte with the export. One policy
minimizes the modeled activation peak; the other minimizes latency at a byte
budget halfway between the original and the minimum modeled peaks. Set
`--memory-budget` to supply a different budget in bytes. Both use the
[SM86 planning profile](hardware.py) unless overridden with `--profile`.

```bash
export PYTHONPATH="$PWD/.temp/community-deps:$PWD"
.venv/bin/python -m benchmarks.community.rematerialize --cpu
.venv/bin/python -m benchmarks.community.rematerialize --pairs 32 --seed 1223
```

Stories260K runs its original five layers, tied embedding and output,
dropout (0.05), and cross entropy over **every** token. The targets are
the 16 prompts shifted by one token. The second case scales the repository's
[TrainingStack](../../examples/source_export.py) to eight 256 → 1024 → 256
blocks with GELU and dropout (0.1). For each export the runner compares
outputs, loss, all parameter gradients, MLP input gradients, RNG state and a
real SGD update from the same weights and seed.

Three memory numbers answer different questions:

1. The planner's per-region estimate accounts for simultaneous activation
   lifetimes during forward and replay. It excludes common endpoints and
   weights. The estimate drives the policy.
2. A separate forward with saved-tensor hooks counts unique storage saved
   by autograd across the **whole model and loss**, excluding inputs,
   targets, visible outputs, parameters and buffers. Aliases count once.
3. Each CUDA peak uses a single resident model, five warm-up passes and
   the median of three complete forward/loss/backward passes. The runner
   records both phase peaks, including gradients and transient storage, via
   [PyTorch allocated memory](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management).
   The larger phase peak is the whole-step high-water mark. The reserved
   pool and allocations external to PyTorch are outside this metric.

Synchronized wall times include Python, kernel launches and backward replay.
Transfers, gradient clearing, seeding and the SGD parity step are outside
the clock. Each comparison uses eight warm-up pairs followed by balanced
AB/BA pairs. `build/community/rematerialize/{cpu,cuda}/report.json` retains
the decisions, parity errors and, on CUDA, allocator samples, timing pairs,
throughput and paired speedup intervals. The CPU run uses reduced shapes for
parity and storage accounting.

### Results, 2026-12-23

RTX 3070 Ti Laptop (8 GiB), PyTorch 2.11.0+cu128, eager FP32 with TF32
disabled. The fixed-batch and whole-step feedback runs used native SHA-256
prefix `1e845a8f42b0e106`, including [non-reentrant early stop](../../docs/train-memory.md).
Each fixed-batch row has its own baseline over 32 pairs. Throughput
divides tokens or rows per step by median step time.
The speed ratio is the median of per-pair original/export times with a
95% block-bootstrap interval.
The benchmark pins `rms_norm` to `original` on both sides: allowing the
additional native RMSNorm rewrite changed Stories logits by up to 3.52e-5 in
the initial run and would also change which tensors autograd saves.

| Training workload and policy | Private saves (MiB) | CUDA peak (MiB) | Peak saved | Forward + backward (ms) | Throughput | Paired speed ratio |
|---|---:|---:|---:|---:|---:|---:|
| Stories B16 T256, memory | 118.30 → 36.67 | 159.62 → 78.00 | 51.1% | 18.51 → 33.67 | 221,320 → 121,659 tokens/s | 0.539 [0.521, 0.582] |
| Stories B16 T256, budget | 118.30 → 76.48 | 159.62 → 117.81 | 26.2% | 17.39 → 24.89 | 235,519 → 164,544 tokens/s | 0.762 [0.703, 0.799] |
| TrainingStack 8192 rows, memory | 632 → 128 | 754.29 → 251.29 | 66.7% | 32.27 → 38.78 | 253,875 → 211,243 rows/s | 0.831 [0.830, 0.835] |
| TrainingStack 8192 rows, budget | 632 → 344 | 754.29 → 467.29 | 38.0% | 33.30 → 37.48 | 246,032 → 218,591 rows/s | 0.891 [0.889, 0.895] |

Memory mode replayed the first four Stories blocks and first seven MLP
blocks individually. The 70,483,968-byte Stories budget selected one
two-block prefix. The 412 MiB MLP budget selected **four single-block
checkpoints**, each of which can stop replay before the final projection.
Together they cost 376 MiB in the activation model and 467.29 MiB at the
whole-step peak. Keeping the last block avoids paying for replay at a
point where its own working set already needs to fit. The full backward
peak exceeded the forward peak in every arm. For example, the MLP's 128 MiB
of private saves in memory mode translated to 201 MiB of peak allocation
above the resident model/input baseline and 251.29 MiB overall.

All three peak samples agreed byte-for-byte in every arm. The CPU and CUDA
comparisons each had zero maximum absolute error for the output, loss, all
47 Stories and 32 MLP parameter gradients, MLP input gradient and updated
weights. The RNG states matched. The benefit in all four comparisons was
additional memory headroom; every policy spent more time on the same batch.

### Select a schedule from measured whole-step peaks

The [training program runner](train_programs.py) calibrates every published
checkpoint schedule, feeds whole-step measurements back to the native
compiler, then replays the winners with shifted inputs and another dropout
seed. The complete [measurement protocol](../../docs/train-programs.md)
separates step peaks from the estimates above.

```sh
export PYTHONPATH="$PWD/.temp/community-deps:$PWD"
py=.venv/bin/python
out=build/community/train-early
$py -m benchmarks.community.train_programs --rounds 60 --output "$out"
$py -m benchmarks.community.train_programs --diagnose --rounds 48 --output "$out"
$py -m benchmarks.community.train_programs --summary-only --output "$out"
```

`build/community/train-early/summary.md` reports five Stories and twenty
MLP programs. Each policy re-export reproduced its calibrated patch and
project. With a **512 MiB whole-step cap**, the MLP used four single-block
checkpoints (467.29 MiB, 41.36 ms on replay); 384 MiB selected six singles
(323.29 MiB, 43.16 ms). The minimum used seven (251.29 MiB, 44.26 ms).
The cap constrains the maximum of three warmed full-step measurements.
These rotating comparisons have their own baselines, separate from the
32-pair fixed-batch table.

The earlier 13-program run under `build/community/train-programs/` retains
`build/community/train-programs/diagnosis/report.json` and four profiler
traces. The controls isolate the mechanism:
seven single-block checkpoints launched eight projection GEMMs with early
stop, versus eleven for three two-block checkpoints. With full replay the
counts were fifteen and fourteen. The wall-time ranking reversed: singles
won 48/48 rounds with early stop and 0/48 with full replay. The diagnosis
command above writes the same four controls under the specified output.

### Capacity under a common measured allocation cap

The [capacity runner](capacity.py) asks how large a training batch each
program can process when the **whole forward/loss/backward peak** must
fit in 512 MiB of PyTorch allocations. This external cap is distinct from
the planner's per-region `memory_budget`. Every grid point publishes its
own memory-minimizing project and patch. The sweep compares that export
with the upstream code using identical FP32 weights across sizes and arms.

```bash
.venv/bin/python -m benchmarks.community.capacity --cap-mib 512 \
  --batch-step 8 --rows-step 1024 --sequence 256 --pairs 8 --steps 4
```

Stories batches cycle the same 16 prompts at a fixed context of 256
tokens. The MLP scales the number of input rows. The runner visits each
grid size from one increment through the first over-cap measurement for
each arm. A size fits when **all three** warm peak measurements fit.
Capacity denotes the last passing grid point. A separate correctness run
compares both programs at each winning shape, including the larger batch
where the upstream program can require more than the cap.

Throughput uses one model and one batch resident at a time. Within each
of eight balanced AB/BA pairs, each arm gets three warm-ups and four timed
steps at its own winning shape. Timing blocks also record their maximum
allocation. Reported rates divide work per step by the median of block
medians. `build/community/capacity/report.json` includes the full sweep,
weight digests, parity checks and all timed blocks.

On the same RTX 3070 Ti Laptop and FP32 stack (2026-12-23, earlier capacity
run with native SHA-256 prefix `eec9759040b9d000`), the capacity
gain was **2.67× for Stories260K** and **3.40× for TrainingStack**:

| Model | Program | Largest fitting batch | Peak (MiB) | Next grid point (MiB) | Step (ms) | Throughput |
|---|---|---:|---:|---:|---:|---:|
| Stories T256 | Original | 48 × 256 | 453.46 | B56: 515.61 | 30.91 | 397,554 tokens/s |
| Stories T256 | Memory | 128 × 256 | 504.14 | B136: 534.57 | 86.60 | 378,373 tokens/s |
| TrainingStack | Original | 5,120 rows | 487.29 | 6,144: 575.29 | 19.48 | 262,885 rows/s |
| TrainingStack | Memory | 17,408 rows | 494.29 | 18,432: 519.79 | 79.90 | 217,863 rows/s |

Every timed block reproduced its corresponding peak. All 35 patched trees
matched the published projects. At both winning sizes for each model, the
same-shape controls matched exactly for outputs, loss, gradients, SGD updates
and RNG state. Stories processed 32,768 instead of 12,288 tokens in one step
while retaining 95.1% of the original throughput by paired median (95%
block-bootstrap interval 93.2–95.9%); the MLP retained 82.8% (82.0–84.1%).
These ratios compare throughput at each program's largest fitting batch,
separate from the fixed-batch latency measurements above.

## Whole-model inference memory after native source export

[The deployment runner](deploy.py) applies and compares each patch against
the published tree, then imports the complete upstream and exported models.
Run the three policies with the same [device profile](rtx3070ti-laptop.json):

```bash
profile=benchmarks/community/rtx3070ti-laptop.json
.venv/bin/python -m benchmarks.community.deploy --backend auto --profile "$profile" --pairs 80 --inventory
.venv/bin/python -m benchmarks.community.deploy --backend auto --profile "$profile" --pairs 80 --inventory --objective memory
.venv/bin/python -m benchmarks.community.deploy --backend auto --profile "$profile" --pairs 80 --inventory --memory-budget 1MiB
```

In `build/community/deployed/{auto,auto-memory,auto-budget}/report.json`,
each case records `memory.reference` and `memory.candidate`. The direct CUDA
memory pass runs after all timing pairs, with fresh imports to isolate
graph-only input staging. Each arm warms three times,
strictly reloads the same checkpoint, and measures one preparation call
followed by three single forwards on the first input batch. The output is
released between calls. The [PyTorch CUDA allocator](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management)
reports allocated bytes; reserved cache and external allocations are separate.

| Field | Bytes measured above the indicated baseline |
|---|---|
| `preparation_peak_bytes` | First forward peak above the post-reload baseline, including snapshot construction |
| `persistent_bytes` | Net retained after releasing that first output, including prepared weights |
| `increment_bytes` | Warm forward peak above the allocation immediately before that call |
| `output_bytes` | Allocation released with the result, including allocator rounding |
| `temporary_bytes` | Peak minus allocation with the result still live |
| `inclusive_peak_bytes` | Warm forward peak above the **post-reload** baseline, including snapshots and output |

Warm summaries are maxima over the three calls. `reproducible` compares all
three raw samples byte-for-byte; `preparation` and `samples` include the
absolute allocator readings. Compare the inclusive deltas across arms: both
models and the inputs already reside on the device. The native planner's
`memory_budget` and `plan.json` estimates concern extra storage at the
modeled sites, a different scope from the measured whole-forward peak.
