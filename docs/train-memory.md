# Choose activation recomputation by peak storage

The static source compiler can spend time to save device memory during
training. It reads syntax, links definitions, estimates tensor lifetimes and
selects checkpoint intervals in C++. The exported model uses ordinary PyTorch;
planning needs neither a live model nor an FX trace.

## Try a budget

From the repository root:

```sh
proofline source optimize examples/source_export.py --entry TrainingStack \
  --bind depth=8 --bind width=256 --input x=8192,256:fp32 --backend torch \
  --training --memory-budget 352MiB --emit-source build/stack \
  --emit-patch build/stack.patch -o build/stack.json
```

In `deployment.decisions`, find `rule: activation_checkpoint`. The default
eager plan at 352 MiB is **five separate checkpoints**:
`checkpoint_0_1_1_2_2_3_3_4_4_5`. It replays blocks 0–4 independently
and keeps the ordinary tape for blocks 5–7. Its estimated peak is **304 MiB**.
One interval [0,4) would fit exactly, yet the five singletons require less
arithmetic: each can stop before its final matrix multiplication.

| Eight-block MLP, FP32 | Saved after forward | Modeled activation peak | Extra launches, early stop / full replay |
|---|---:|---:|---:|
| Ordinary | 632 MiB | 664 MiB | 0 / 0 |
| Four singles, [0,4) | 344 MiB | 376 MiB | 12 / 16 |
| One interval [0,4) | 320 MiB | 352 MiB | 15 / 16 |
| Five singles, [0,5) | 272 MiB | 304 MiB | 15 / 20 |
| Three pairs, [0,6) | 176 MiB | 208 MiB | 21 / 24 |
| Seven singles, [0,7) | 128 MiB | 160 MiB | 21 / 28 |

With just `--training`, the same alternatives are visible and latency remains
the default. Replace the budget with `--objective memory` to minimize peak.
The [machine selector](machine-plan.md) accepts paired time and peak observations
by site and variant. An explicit `profile.choices` entry can reproduce a cut.

## What actually replays

Each block executes expansion, GELU, dropout and projection. Under PyTorch's
default [non-reentrant early stop](https://docs.pytorch.org/docs/stable/checkpoint.html),
the final projection's input and weight can be saved before its CUDA kernel
launches. Each interior block must produce the next block's input. Only
the **last block of each interval** can take that shortcut. Thus `k` blocks
in `p` intervals cost **4k − p** extra launches for this MLP. A later
mask or output save can move the stop beyond the projection in other models.
The [CUDA traces](train-programs.md#why-can-replaying-seven-blocks-beat-replaying-six)
show why counting host-side operator entries gives a different answer.

The [scheduler](../cpp/src/transformation/train_schedule.cpp) charges a full
interior plus the recognized replay prefix of the last block. The
[candidate builder](../cpp/src/transformation/train_memory.cpp) also keeps
cuts found by full-replay pricing, deduplicates interval lists and reprices
them under the active profile. Read `alternatives[].pareto` for the current
frontier. Other legal cuts remain available for measurement and host-bound
deployments.

* `replay.intervals` lists half-open block ranges, and `replay.blocks` counts
  their blocks. `replay.work`, `bytes`, `launches` and `us` are **increments**
  over the original per visit. `us` is null without a time model. The total
  `cost` includes the forward and this extra work; ordinary backward kernels
  are common to the alternatives.
* `cost.saved_activation_bytes` describes private tape after forward.
  `cost.peak_bytes` also covers transient storage and tape reconstruction.
  A large interval can retain very little after forward yet rebuild all its
  activations together. `cost.retained_bytes` is reserved for persistent
  storage across calls, such as prepared weights.
* The profile field `checkpoint_early_stop` defaults to true for eager Torch
  and false for the Inductor backend. Setting it to false in this example
  selects `checkpoint_0_4`, **352 MiB** and 16 replay launches. This changes
  pricing; use PyTorch's `set_checkpoint_early_stop(False)` around the forward
  to request full replay at runtime. With a time model, `checkpoint_us`
  adds a calibrated per-interval overhead. Inspect both settings under
  `deployment.target`.

## What the planner prices

1. [Region discovery](../cpp/src/transformation/train_regions.cpp) walks
   assignments and nested expressions. A use crossing a prospective cut can
   keep a whole residual branch and its join in one block.
   [Container discovery](../cpp/src/transformation/train_memory.cpp) also
   reads direct Sequential calls and loops carrying one activation through
   a Sequential or ModuleList. Repeated slots share one linked definition.
   PyTorch's built-in [TransformerEncoderLayer](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/nn/modules/transformer.py)
   has a tape summary for pre- and post-normalization, packed QKV,
   fused attention and the feed-forward path with ReLU or GELU.
   Adjacent assignments, nested calls and loops that pass one live tensor
   directly to the next container share a schedule. Its indices run across
   container boundaries. A direct Sequential exposes child operations;
   iterating a ModuleList of Sequential blocks exposes one block per iteration.
   The tape stays live across each join, and each call keeps its own operands.
   A skip value used again outside the chain remains a source-level boundary.
   Invariant operands such as rotary frequency tensors travel with the
   activation. Bind input dimensions and constructor values for the workload.
2. The [storage analysis](../cpp/src/transformation/train_retention.cpp)
   follows views, tuples and calls. Last use releases a private allocation
   unless a derivative needs it. For instance, GELU saves its input; ReLU
   saves its output. Their boundary can share one physical allocation. The
   model uses a byte per element for native dropout masks and a row statistic
   for fused scaled dot-product attention. Other backends can materialize
   different temporaries. See PyTorch's
   [derivative definitions](https://github.com/pytorch/pytorch/blob/v2.11.0/tools/autograd/derivatives.yaml).
3. The [scheduler](../cpp/src/transformation/train_schedule.cpp) keeps
   nondominated pairs of replay price and peak for each suffix. For a
   candidate prefix with local peak `P`, saved bytes `S` and replay price
   `R`, and a suffix with price `T` and peak `M`, the combined pair is
   **(R + T, max(P, S + M))**. A boundary pin tells the suffix if the previous
   operation already needs the boundary tensor. An ordinary block adds its
   private saves; a checkpoint pins its input and prices reconstruction of
   the interval's ordinary tape. Disjoint intervals can abut. Early stop
   changes the replay price; storage still includes the reconstruction peak.
   A uniform stack admits a faster exact partition by balancing interval
   heights. A machine profile supplies projection and operation prices;
   otherwise the ordering uses work, traffic, then launches.
4. The winning intervals become edits at the original byte offsets. Explicit
   expressions become functions with explicit operands. A loop passes frozen
   layer slices to [non-reentrant checkpoint](https://docs.pytorch.org/docs/stable/checkpoint.html)
   with RNG preservation. Evaluation, disabled gradients and module hooks
   use ordinary execution. Writes, training BatchNorm updates and inputs
   overwritten before backward bound replayable regions. PyTorch preserves
   RNG state for CPU and one inferred device type; moving tensors to a new
   device inside a replay is outside that contract.

For several cuts, `deployment.memory.checkpoint_saved_bytes` and
`checkpoint_peak_bytes` compose their tapes in execution order. Total modeled
deployment storage also accounts for other priced regions and persistent
additions. Common inputs and final outputs, pre-existing parameters,
optimizer state, gradient buffers and allocator reservation have separate
lifetimes. Use [whole-step measurements](train-programs.md) to select against
a cap on `torch.cuda.max_memory_allocated()` across forward, loss and backward.

The search space is a chain of complex blocks with disjoint single-replay
intervals. [Heterogeneous chain checkpointing](https://arxiv.org/abs/1911.13214)
and [Rockmate](https://arxiv.org/abs/2307.01236) motivate separating block
structure from scheduling. [Checkmate](https://arxiv.org/abs/1910.02653)
studies schedules on more general graphs. Here the original Python
evaluation order and source-representable cuts define the search space.

## One definition, multiple visits

Calling the same module twice shares parameters and code. Its first call's
private activations stay live during the second. For `n` equal visits with
local peak `P` and saved tape `S`, the site reports **nS saved** and
**P + (n−1)S peak**. Its [invocation price](../cpp/src/transformation/deployment_cost.hpp)
still averages arithmetic, traffic and time per visit. A wrapper or a
ModuleList can multiply visits. A library query with independent roots
does not imply a joint training step.

For differing input dimensions, the compiler prices the same source cuts
on the [linked call edges](../cpp/src/transformation/train_memory.cpp)
where the dimensions resolve. One schedule is installed in the original
definition. The [training timeline](../cpp/src/transformation/train_timeline.cpp)
evaluates each visit in program order: a visit's peak includes the saved
tapes of its predecessors, not their transient workspaces. A whole-region
checkpoint can therefore win across visits even when it rebuilds the
entire ordinary peak during one replay.

For example, the [reuse tests](../tests/source/test_train_reuse.py) run
`A(32 rows), B(32 rows), A(8 rows)`. The ordinary visit peaks are 23,552,
44,032 and 5,888 bytes; the corresponding tapes are 19,456, 35,840 and
4,864 bytes. The step's modeled checkpoint peak is **63,488 bytes** during
B. Grouping the two calls of A together would incorrectly charge B another
4,864 bytes. On 2026-12-23, PyTorch 2.11.0 CPU FP32 saved-tensor hooks
observed 60,160 bytes before replay and 11,264 with the memory objective;
outputs and gradients agreed exactly.

## Reproduce the distinction

On 2026-12-23 with PyTorch 2.11.0+cu128, eager FP32 and an RTX 3070 Ti
Laptop GPU, the [paired benchmark](../benchmarks/community/rematerialize.py)
used a **412 MiB** regional budget for the MLP, halfway between 664 and
160 MiB. This selects four singles, distinct from the 352 MiB example.

| MLP policy | Saved, hooks | Modeled region peak | Measured step peak | Paired median wall, original → candidate |
|---|---:|---:|---:|---:|
| Ordinary | 632 MiB | 664 MiB | 754.29 MiB | — |
| 412 MiB, four singles | 344 MiB | 376 MiB | 467.29 MiB | 33.30 → 37.48 ms |
| Minimum peak, seven singles | 128 MiB | 160 MiB | 251.29 MiB | 32.27 → 38.78 ms |

Run `python -m benchmarks.community.rematerialize --pairs 32 --seed 1223`
with the [community fixtures](../benchmarks/community/README.md#training-what-does-replay-buy-in-memory).
Each comparison has its own control. The raw report at
`build/community/rematerialize/cuda/report.json` includes allocator samples,
gradient, SGD update and RNG comparisons. Add `--cpu` for smaller saved-storage
and parity runs. The [full program study](train-programs.md) measures all
20 MLP candidates, including the five-singleton plan above.

The [joint-container tests](../tests/source/test_train_joint.py) compare the
reported private tape with distinct CPU allocations seen by PyTorch's
`saved_tensors_hooks`. For two Sequential calls with 3 and 4 operations,
the default selects [0,3) and [3,5); full-replay pricing selects a single
[0,4) checkpoint across the Python call boundary. At 32 rows of FP32 both
cuts reduce saved tape from 28,672 to 18,432 bytes. In a separate
256-row chain of two ModuleLists followed by two projections, the tape
fell from 401,408 to 90,112 bytes. Both observations matched the static
totals on PyTorch 2.11.0. CPU dropout may instead use a floating-point
mask, versus the CUDA byte-mask model.

See the [measured time and memory trade-off](../benchmarks/community/README.md#training-what-does-replay-buy-in-memory),
[benchmark driver](../benchmarks/community/rematerialize.py),
[source journeys](../tests/source/test_train_memory.py) and
[exhaustive schedule comparison](../cpp/tests/transformation/train_memory.cpp).
