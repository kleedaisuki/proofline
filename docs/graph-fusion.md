# GPU graph cuts: when to keep a tensor and when to recompute it

Source optimizer design and initial observations, 2026-12-23, based on
`27d329c` plus the native source deployment changes. See also
[source IR and linking](source-ir.md).

## Run a cut

Save this as `example/model.py`:

```python
import torch

class Branch(torch.nn.Module):
    def forward(self, x, y):
        h = torch.relu(x + y)
        t = h * 2.0
        return torch.softmax(t, dim=-1), torch.sigmoid(t - 1.0)
```

```sh
proofline source optimize example/model.py --entry Branch \
  --input x=256,1024:fp32 --input y=256,1024:fp32 \
  --inference --semantics numerical --backend triton --gpu h100 \
  --emit-source build/branch --emit-patch build/branch.patch -o build/branch.json
```

In the report, `optimization.functions[].gpu_choices` describes the physical
alternatives in terms of SSA IDs. The native `graph_fusion::assess` entry
compares these options for any normalized frontend, using the unqualified
strategy names. `deployment.decisions` records which cut
was actually selected after considering other edits to the same source.
In particular, the presence of a GPU choice in the IR does not imply a
change to the Python file. Inspect the selected site's `alternatives`,
including the original.

```text
Materialize: x,y ──► [add relu scale] ──┬──► [softmax]
                                        └──► [sub sigmoid]

Recompute:   x,y ──┬──► [add relu scale softmax]
                   └──► [add relu scale sub sigmoid]
```

Brackets denote launches. Both consumers in the last plan evaluate the
same SSA producer. A single kernel with a diamond-shaped expression instead
shares that value in a local slot. Neither case duplicates a source
definition or invents a context-dependent ID. If an operand is itself an
expression, such as `x @ w` in `h = relu((x @ w) + y)`, only the operations
inside the cut repeat. The external product stays at the original binding.

The `triton.library_consumers` alternative keeps singleton calls such as the
softmax in PyTorch and generates only multi-operation groups. Price that
combination against the same multi-output cut. Pricing the two branches
independently would classify the shared tensor as an output on one side
and an input on the other, omitting it from *both* temporary peaks. To
replay one implementation, pass `--profile` a JSON file such as
`{"choices":{"gpu_fanout":"triton.library_consumers"}}`; use the full
deployment site string instead of the rule to select one occurrence.

## Three levels of ownership

1. [Tensor SSA](../cpp/src/transformation/tensor_ir.cpp) owns tensor
   identity, effects, block boundaries and origins. It can select a new
   matrix tree or expose a helper body before launch planning.
2. [The cut planner](../cpp/src/transformation/graph_fusion.cpp) partitions
   a block backwards. A producer joins a compatible consumer group when
   all of its uses agree. If the uses lead to different groups, compare a
   common materialized value with in-consumer evaluation. A returned
   intermediate or a host effect can make the original value necessary.
   An unsupported operation splits the island; its neighbors can still be
   lowered. The [kernel IR](../cpp/src/transformation/graph_fusion_kernels.cpp)
   binds tensor ports, scalar instructions, row reductions, matrix
   accumulators and broadcasts. This stage accepts tensor SSA from any
   normalized frontend.
3. [Source projection](../cpp/src/transformation/graph_fusion_source.cpp)
   maps each chosen cut to its original AST operands. A [single slot
   binding rule](../cpp/include/proofline/semantics/python/arguments.hpp)
   orders both the frontend IDs and their source occurrences, so even
   `torch.addmm(mat2=w, input=b, mat1=x)` binds the expected matrix ports.
   The projection preserves
   single evaluation of an external expression, rewrites internal uses
   and removes private assignments as a group. A reassociated product
   supplies its two new operand expressions directly to a fused epilogue.
   The [region linker](../cpp/src/transformation/dispatch_regions.cpp)
   works on the **selected** edits, with their ordered ports still attached.
   Source reachability runs first: an inner helper can remain callable from
   a Python fallback without bringing another GPU binding into the package.
   Identical launch programs share a physical kernel in the sibling module.
   Both the project and the patch carry that file; the deployed Python
   imports neither Proofline nor FX.

Use the PyTorch/Inductor backends to leave kernel choice to the framework.
Auto deployment considers generated kernels for priced NVIDIA inference.
The [execution contract](source-deployment.md#what-the-compiler-knows)
controls which runtime decisions an explicit GPU export keeps.

## What survives a warm call

The boundary is the largest consecutive group of supported pure assignments
and tuple/return expressions whose input bindings can be read together. A
branch, write, intervening Python statement or observable operand evaluation
can create another boundary. In the example above a materialized producer
and its two consumers can use one region, not three dispatchers. The launch
order and physical kernel IDs in `deployment.device_regions` distinguish
bundling from fusion. A packed Linear entry checks the owner and producers
before computing the activation; a device miss uses the same activation.

[Native specialization](../cpp/src/transformation/dispatch_specialization.cpp)
uses [source proofs and workload facts](source-refinement.md) to prune
unreachable kernel domains, choose tiles, and determine the remaining tensor
ABI. [Code generation](../cpp/src/transformation/dispatch_codegen.cpp)
substitutes the dimensions of intermediate results into the downstream
requirements. A mismatch at the last consumer costs zero device launches.
Only after the entire domain matches does the cold path launch each kernel
once and retain the ordered executable schedule.

* **Static** calls the target launcher directly. A fixed-width reduction
  and an affine view can pass literal geometry into the device program.
  Single-shape products receive literal tiles. When a selected decode or
  row-demand rewrite changes the rows reaching a product, the launcher
  binds its tile with the executable, without a region dispatcher.
* **Multiversion** has one lookup on the live inputs of the region. It
  retains the last schedule for each of up to eight first-input shapes.
  Ordinary masked pointwise grids can reuse a workload-selected tile.
  Open row widths, matrix row counts and paired rotary extents select
  from the target's finite tile table on a miss.
* **Adaptive** also selects tile size by the actual extent on a miss. It
  retains up to four schedules per shape for 64 first-input shapes, e.g.
  alternating layouts. The hardware planner for a symbolic matrix chain
  is a [separate decision](machine-plan.md).

Each reuse supplies fresh tensor addresses, the live epsilon where present,
fresh outputs and the current stream. **Static Triton** keeps up to eight
bound grids per physical kernel. The key contains the device, operand types
and alignments, and the dimensions and strides that contribute to the grid
or its compiled arguments. This distinguishes Q from K even when their grid
sizes coincide. A hit calls the bound launcher directly; a miss runs the
selected kernel once through the [Triton JIT](https://github.com/triton-lang/triton/blob/v3.6.0/python/triton/runtime/jit.py)
and retains only code and scalar geometry. The [binding test](../tests/source/test_static_launch.py)
changes weights, epsilon, row count and input offset while retaining earlier
outputs. [Launcher and tile controls](dispatch-ablation.md) measure these
two effects separately on the earlier exports.

In **multiversion** and **adaptive** modes a shape lookup predicts a hit;
[PyTorch's native tensor checks](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/csrc/dynamo/guards.cpp#L167-L219)
confirm dispatch keys, size, stride, dtype, device and gradient metadata
in one call over the boundary inputs. Execution mode and required pointer
alignment are separate facts. Where the API is absent the cold path remains
available. Warm the region before CUDA graph capture. During capture a cold
region, like an autograd call or an enclosing `torch.compile`, uses the
original expression in the two reusable modes.

The [support definitions](../cpp/src/transformation/dispatch_runtime.cpp)
are linked on demand. Add `--instrument-dispatch` (Python:
`instrument_dispatch=True`) to emit
`module._proofline_gpu.proofline_dispatch_stats()` and
`reset_proofline_dispatch_stats()` with the usual generated alias. Records
are per logical launch: Q and K can share an entry and a kernel yet have
different head counts in `hot_shapes`. Reset clears counts and the last
path while preserving prepared schedules. Ordinary exports omit the
statistics API, state, locks and recording calls entirely.

* [Triton emission](../cpp/src/kernels/emit_triton.cpp) retains the compiled
  grid on 3.3+ in the 3.x series. The 3.6.0 NVIDIA path can bind the
  [driver launcher](https://github.com/triton-lang/triton/blob/v3.6.0/third_party/nvidia/backend/driver.py)
  directly if there is no scratch allocation. Attaching a profiler switches
  the call to the [compiled runner](https://github.com/triton-lang/triton/blob/v3.6.0/python/triton/compiler/compiler.py)
  so hooks still run. The interpreter and other ABIs use the normal JIT call.
* [CUDA emission](../cpp/src/kernels/emit_cuda.cpp) retains the device
  function in its loading context. Argument slots are thread-local because
  the driver call can release the GIL. Each invocation refreshes all input
  and output pointers. A captured graph records those actual launches;
  replay does not execute Python or increment the site counters.

These are different costs. As [PyGraph](https://arxiv.org/abs/2503.19779)
illustrates, replay can amortize submission across a GPU graph. It cannot
tell us the per-call price paid by a user running ordinary eager Python.

### From five bindings to three regions

On 2026-12-24 the Stories260K source from the
[community fixture](../benchmarks/community/fixtures.py) was exported on
an RTX 3070 Ti Laptop (PyTorch 2.11.0+cu128, Triton 3.6.0), comparing
`feecac7` with this source path. The same [decode workload](../benchmarks/community/decode.py)
used a batch of eight 448-token prompts, 32 new tokens, FP32, numerical
semantics, frozen weights, the local NVIDIA pilot profile and automatic
selection including the packed FFN. These are counts in the generated GPU
sibling, not execution-time measurements:

| Export | Dynamic selection entries | Physical Triton definitions | Python lines | Bytes |
|---|---:|---:|---:|---:|
| Previous default | 5 | 4 | 895 | 37,632 |
| Multiversion | 3 | 3 | 497 | 20,388 |
| Static | 0 | 3 | 89 | 4,629 |

Three different mechanisms account for the difference:

1. The weighted RMSNorm in `forward` absorbs its helper. Only one
   normalization kernel is live; the original Python helper remains.
2. Q and K are separate rotations with different numbers of heads. They
   share one regional selection over six distinct inputs and one physical
   executable. The fixed-rank ABI encodes the two broadcast axes while
   supplying live token counts and strides. The same module runs both the
   448-token prefill and one-token decode.
3. For the packed FFN, the linked inner width is 172 and the output width
   is 64. The direct launcher uses a 344-element row pitch for its two
   panels. `M` remains live. The first call no longer chooses the feature
   dimensions, the tile, or the number of pipeline stages.

In all four new configurations (including adaptive and instrumented
multiversion), the CUDA graph inventory for a prefill contained 11 weighted
normalizations, 10 rotations and 5 packed FFN launches out of 88 total.
Greedy generation and sampling at seed 1224 each matched 256/256 new
tokens, including 30 graph replays per request. Counts in a CUDA graph
and calls to the Python instrumented entry are different quantities.
The [rotary](../tests/source/test_rotary_fusion.py),
[Linear](../tests/source/test_linear_fusion.py) and
[region](../tests/source/test_dispatch_regions.py) cases isolate the three
boundaries with smaller examples.

### Prefill and decode can share code without sharing geometry

The [target table](../cpp/src/kernels/codegen.cpp) uses the product's row
count M, independent of K, the packed pitch and the output width N. For
Triton, the block edge and warp count are (16, 2) through M=16, (32, 4)
through M=32 and (64, 4) above that. In Stories260K, M is 3,584 for a full
8×448 prefill but 8 for the last prefill layer and every 8×1 decode step.
The [paired request experiment](dispatch-ablation.md) found that 156 of
160 launches used the small domain. An always-64 tile covers them, but
most work is masked. Both sizes keep the single-stage prelude.

The [region linker](../cpp/src/transformation/dispatch_regions.cpp) propagates
the selected row-changing rewrites down their existing call edges. A fixed
row count from the source still folds; a linked prefill shape alone cannot
fix M across a generation. The [static launcher](../cpp/src/kernels/emit_triton.cpp)
chooses the tile after a binding miss and retains the resulting grid and
runner. RMSNorm instead depends on the trailing width, 64 in both phases.

### A fixed row width and a padded tile

The logical width controls row addressing and the reduction. A launch tile
only controls how much work a block can cover. For a known width of 37,
[Triton](../cpp/src/kernels/emit_triton.cpp) launches 64 lanes of logical
work, masks columns 37–63, and divides the RMS sum by 37.
[CUDA](../cpp/src/kernels/emit_cuda.cpp) uses a constant loop bound and
allocates a static shared row of 37 floats. Both launch `numel // 37`
blocks, so the batch and sequence lengths can still vary. Both omit the
width argument from the kernel and any bound launch; broadcast spans and
a live epsilon retain their own slots. A static export with a completely
open reduction width retains the general PyTorch implementation: one
fixed block cannot cover an arbitrarily wide row. In multiversion mode
the same input can select a target reduction tile at entry.

On 2026-12-24 UTC, direct and bound launches on an RTX 3070 Ti Laptop
matched PyTorch 2.11.0+cu128 for FP32 softmax and broadcast-add RMSNorm
with shapes `(2, 3, W)` at fixed W=37 and W=8192 and dynamic W=37.
The [emission regression](../cpp/tests/kernels/emission.cpp) also checks
the Triton dynamic-epsilon ABI for a fused broadcast.

### Folding a non-dense address

The default static input contract is dense; this says nothing about internal
views. For `z = x.transpose(-2, -1)` on a dense `[7, 37]` input, the
logical tensor `z` has shape `[37, 7]` and element strides `[1, 37]`.
A logical output offset `i` therefore reads `i // 7 + (i % 7) * 37`,
not `i`. The [shared address projection](../cpp/src/kernels/emission.cpp)
folds contiguous runs, singleton dimensions and broadcast axes directly
into Triton/CUDA code. A slice's starting displacement already belongs
to the tensor pointer. For a matrix tile, row and column coordinates
already exist and can be used without flattening and unflattening them.

Only the static contract consumes `dense_input_strides`. A view whose
physical map remains symbolic can be converted at the affected port
instead. Reusable code keeps the actual stride in its region domain.
Compare the [source-to-device cases](../tests/source/test_dispatch_views.py)
with the [operator inference](../cpp/src/semantics/refinement_strides.cpp).

### A two-output cut with real strides

The [complex product matcher](../cpp/src/transformation/graph_fusion_rotary.cpp)
binds `a*c - b*s` and `a*s + b*c` together by their SSA operands. Both
outputs reuse four loads. A rotary embedding in a transformer often gets
`a` and `b` by unbinding interleaved components of a packed projection.
Even the Q and K views can have different head counts at the same row
stride. Copying these tensors to contiguous buffers would consume the
storage and bandwidth the cut is meant to save.

For logical output offset `i`, the shared layout projection computes
`row = i // period`, applies `row %= wrap` when the frequency table repeats
across a batch, and loads offset `row * rowstep + (i % run) * step`.
The coefficients specialize the Triton indexing expression and the NVRTC
source. `step=2` models interleaved components; a larger `rowstep` traverses
packed QKV records. A head-wise frequency table has `run=D`,
`period=H*D`, `rowstep=D` and `wrap=T` for repeated batches. Layouts outside
that representation retain the Python expression. See the [packed view
scenarios](../tests/source/test_rotary_fusion.py) and [stream and capture
journey](../tests/source/test_deploy_runtime.py).

## A matrix tile changes the trade-off

For `torch.relu(x + y) @ z`, shapes `[M,K], [M,K], [K,N]`, the planner can:

| Implementation | Matrix path | Prefix evaluations per element | Explicit prefix storage |
|---|---|---:|---:|
| Original | library | 1 | up to two M×K tensors |
| `triton.library_gemm` | library after fused prefix | 1 | one M×K |
| `triton.materialize` | generated GEMM after fused prefix | 1 | one M×K |
| `triton.tile_recompute` | prefix inside each K loop | ceil(N/B) | zero |

The last row uses a [tile-local prelude](../cpp/src/kernels/emit_triton.cpp)
on the left-hand tile before `tl.dot`. Masking after the prelude matters:
a padded lane can become nonzero, or even infinite, before multiplication.
The output epilogue consumes the register accumulator. The corresponding
[Linear lowering](../cpp/src/transformation/graph_fusion_linear.cpp) also
supports projections packed into one wider matrix whose lanes are addressed
directly. A typical gated feed-forward block uses `--frozen --backend triton
--semantics numerical`.

The actual emitted block edge B and warp count enter
[fixed-tile pricing](../cpp/src/transformation/machine_gemm.cpp). A library
product can pick a different tile or a split reduction. Treating both as
the same GEMM hides the cost of the new schedule. In particular the prefix
now has at most ceil(M/B) × ceil(N/B) independent workgroups. A narrow
output can idle most of the machine. The planner accounts separately for
repeated scalar work, cache requests, DRAM traffic and the matrix path.
They are estimates, not device counters.

**Pipeline storage.** On 2026-12-24 UTC, the Stories260K prefill on an RTX
3070 Ti Laptop (PyTorch 2.11.0+cu128, Triton 3.6.0) exposed a second
dimension of the launch plan. Packing the two SiLU-gate inputs into a
single pointer still issues two independent panel loads. At M=3584, K=172,
N=64, a 64-wide FP32 tile with three [software pipeline stages](https://triton-lang.org/main/python-api/generated/triton.Config.html)
required 112 KiB of shared memory per block, above the 99 KiB limit.
The [emitter and cost model](../cpp/src/kernels/emission_internal.hpp)
use a single stage for tile-local preludes, so the scalar producer feeds
the dot directly. The same tile required 32 KiB in FP32 and 16 KiB in
FP16/BF16. FP32 preludes with one through four tensor inputs all used
32 KiB. Plain products keep their three-stage schedule. The [resource
boundary test](../cpp/tests/transformation/graph_fusion.cpp) checks
eligibility at the two-panel capacity and one byte below it.

**A tiled prelude can run just once.** The [native regression](../cpp/tests/transformation/graph_fusion.cpp)
checks the selected tile boundary and the first column beyond it. For
`relu((relu(x) * y) @ z)` with M=128 and K=64, each extra column tile adds
16,384 scalar operations. Only the two input operations repeat; the
matrix product and final ReLU still cover the same output elements.

On 2026-12-24 UTC, combining this change with the
[updated Triton launch table](https://github.com/kongtou20070406/proofline/pull/9)
selected B=64 for this input. We forced `triton.tile_recompute` and profiled
the exported FP32 program on an RTX 3070 Ti Laptop with PyTorch 2.11.0+cu128,
Triton 3.6.0 and TF32 disabled. At N=64, 65, 128 and 129, CUDA recorded one
kernel per call with 2, 4, 4 and 6 thread blocks respectively. With two row
tiles, this gives 1, 2, 2 and 3 prefix evaluations per element. Three input
sets per shape matched PyTorch exactly. This checks the launch geometry;
the earlier timing study below used the preceding launch table.

**Temporary peak** is the high-water mark of tensor allocations attributable
to the cut. Inputs, resident weights and common visible outputs are excluded.
Allocate each result before releasing inputs at their last use. Count a
shared tensor once, include per-operation workspace and keep a library
suffix in the same comparison. A fused scalar is never a separate tensor.
This is distinct from traffic (`bytes`), per-workgroup fast memory
(`scratch`), allocator reservation and the peak of an entire process.
Concrete shapes and dtype suffice for a tensor-size calculation even in the
absence of a GPU profile. A symbolic extent can leave an estimate unknown.

Tensor SSA releases an input at its last use. Source deployment additionally
charges CPython's local ownership: for the branch example, `h` and `t` can
both remain live when the subtraction allocates its result. At 256×1024
FP32 the original SSA peak is 2 MiB and the original source peak is 3 MiB.
Reusing the name `h` for the scaled value releases the previous tensor
after evaluation of the right-hand side and restores the 2 MiB peak.

Select `--objective memory` to minimize temporary peak, or
`--memory-budget 512KiB` to bound it while optimizing latency. For the FP32
example M=256, K=1024, N=64, the explicit prefix peaks are 2 MiB, 1 MiB,
1 MiB and zero respectively. A measured 25 µs one-kernel candidate can
therefore be preferable to a measured 14 µs library plan under a 512 KiB
cap. The [source regression](../tests/source/test_graph_fusion.py) supplies
paired timings to exercise both choices and executes published multi-output
and reassociated kernels with the Triton interpreter.

## Evidence behind the choices

The FP32 [hardware study](../benchmarks/community/hardware.py) at 14:33 UTC
on the 46-SM RTX 3070 Ti Laptop used PyTorch 2.11.0+cu128, Triton 3.6.0,
Python 3.13.15, TF32 disabled, CUDA graph replay, eight calls per graph,
72 paired calibration rounds, and inspected the captured kernels.
Median µs/call:

| Cut | Original | Fused prefix + framework | Materialized, all generated | Recomputed |
|---|---:|---:|---:|---:|
| Branch above, 256×1024 | 23.11 | 16.57 | 14.58 | 7.37 |
| Matrix, 256×1024×64 | 21.30 | 13.72 | 20.86 | 25.57 |
| Matrix, 4096×4096×64 | 1094.34 | 770.30 | 843.07 | 498.30 |

The branch traded six launches for two. The small matrix traded four
launches for one but lost to a library product. This case motivated
explicit library competition and pricing the emitted grid. Held-out
medians on that matrix were 13.77 µs with the library product versus
25.51 µs with tile recomputation; the latter saved 1 MiB. On the larger
matrix recomputation instead won both metrics: 1098.56 → 503.36 µs in
held-out replay, and 128 MiB → 1 MiB in peak incremental allocator
storage including the output. The 1 MiB result remained live. Allocator
high water minus retained outputs can differ from simulated temporary
peak if an output is allocated after the peak, or the library picks a
different workspace. Run
`python -m benchmarks.community.hardware` to produce the plans, emitted
sources, kernel inventories, paired calibration and held-out comparisons;
allocator sampling is separate from replay timing.

### Eager launcher calibration

On the same machine (2026-12-23), the original explicit Triton export
was slower in eager mode even where replay was faster. Stories' original
four rotary sites reported `reference:layout` on every call. In a separate
calibration, the median host cost of the old one-input domain check was
4.10 µs versus 0.19 µs for just the native tensor check. The latter is
only one part of warm dispatch. For CUDA, a warmed FP32
`relu(x + b)` launcher on [32,512]+[512] measured 25.28 → 13.22 µs
(seven interleaved batches × 1,000 calls after 100 warm calls, synchronized
at batch boundaries, including output allocation and stream selection).

Whole-model eager medians below are **paired speedups over each upstream
model**. The calibration used 36 randomized rounds per Triton workload
and 24 for CUDA, five forwards per arm per round with synchronization at
each boundary. The single-output arm uses
`{"choices":{"gpu_rotary":"original"}}` with the warm launcher; the
Triton arm supports strided single-output kernels, while the CUDA arm
uses the original expressions for those views.

| Model / backend | Prior explicit export | Torch deployment | Single-output | Paired outputs |
|---|---:|---:|---:|---:|
| Stories T128 / Triton | 0.858× | 1.200× | 1.390× | 1.434× |
| Stories T512 / Triton | 0.826× | 1.204× | 1.267× | 1.352× |
| Stories T128 / CUDA | 1.060× | 1.265× | 1.069× | 1.362× |
| MobileNetV3 B1 / Triton | 0.952× | 1.566× | 1.317× | — |

MobileNetV3 still prefers the framework's named activations for eager
execution. Reproduce current-vs-upstream timing and kernel inventories via
the [community setup](../benchmarks/community/README.md), then run
`python -m benchmarks.community.deploy --models stories v3 --backend triton --inventory --pairs 80`
or switch to `--backend cuda`. The two-output device probe additionally
checked both backends × FP32/FP16/BF16 × four packed layouts, including
non-default streams, new input addresses and graph replay. The driver
reported one kernel per pair in all 24 cases and both outputs matched the
original tensor formula element-for-element.

The search is intentionally over concrete executable cuts. [Welder](https://www.usenix.org/conference/osdi23/presentation/shi)
and [Mirage](https://www.usenix.org/conference/osdi25/presentation/wu-mengdi)
motivate examining where a value lives across graph and tile boundaries.
[FlashAttention](https://arxiv.org/abs/2205.14135) illustrates why additional
arithmetic can buy lower external I/O. [OpenXLA's GPU architecture](https://openxla.org/xla/gpu_architecture)
and the upstream [Triton softmax](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)
and [matrix multiplication](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)
tutorials illustrate the physical distinction between row-local, tile-local
and externally materialized results. Here recomputation occurs inside a
single forward pass; [PyTorch activation checkpointing](https://pytorch.org/blog/activation-checkpointing-techniques/)
addresses the related problem of retaining values across the forward/backward boundary.
