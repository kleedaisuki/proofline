# Tensor optimization: reading a joint rewrite

The [semantic program](../cpp/include/proofline/semantics/semantic_program.hpp)
answers which values, definitions, calls and effects the frontend observed.
Its mathematical work expressions and the
[optimization projection](../cpp/include/proofline/transformation/tensor_ir.hpp)
answer different questions about the same definitions. Changing a replacement
leaves the semantic program and analysis available for comparison. A saved
image can therefore be studied again under a different numerical policy.

## A product split across two files

Save this helper as `helpers.py`:

```python
def apply(x, w):
    return x @ w
```

In `network.py`:

```python
from helpers import apply
import torch
from torch import nn

class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.u = nn.Parameter(torch.randn(16, 256))
        self.d = nn.Parameter(torch.randn(256, 16))

    def forward(self, x):
        return apply(x, self.u) @ self.d
```

```sh
proofline source optimize network.py helpers.py --entry network.Network --input x=256,16 --semantics algebraic --json
proofline source optimize network.py helpers.py --entry network.Network --input x=8,16 --semantics algebraic
```

Neither file alone contains a product chain. At 256 rows, the caller's
`optimization.functions[].inlines` records the helper and its call ID.
The [ordered product solver](../cpp/src/transformation/compiler.cpp) now
sees both products. The transformed caller computes `u @ d` (16 × 16)
then `x @ result`. Two FLOPs per multiply-accumulate give 4,194,304 before
and 262,144 after. At eight rows the original work is 131,072 versus
135,168, so the call remains. These are counts, not timings. The default
exact policy retains the original accumulation order.

The [cross-file journey](../tests/source/test_joint.py) puts both calls
in a single caller and exchanges their input sizes. Only the 256-row
call is expanded in either order. The helper stays a single definition.
The same journey replays a fused elementwise group for both signs of the
input and traces a shared ReLU to both files.

The [multi-unit sample](../examples/source_ir/model.py) also checks the
matrix case with an inherited constructor. On 2026-12-23, CPython 3.13.15,
PyTorch 2.11.0+cu128 on CPU, seed 33, initialize one `Projection().eval()`,
then draw `torch.randn(n,16)` for `n=8,256` in order. Interpreting the
caller's FP32 `argument`, `parameter`, `call`/`matmul` and `return` instructions
using the same parameters and `torch.mm` produced intermediate shapes
`[8,256]` and `[16,16]`. Maximum absolute differences against the original
model were zero and `3.814697265625e-6` respectively. This is a sample of
the arithmetic change, not GPU performance evidence.

## When doing more work lowers the peak

The eight-row case reverses the decision if we optimize for device
storage. From the repository root, ask for a different objective while
keeping the same mathematical contract:

```sh
proofline source optimize examples/source_ir --entry Projection --input x=8,16:fp32 \
  --semantics algebraic --objective memory --project-root examples \
  --emit-patch build/small-peak.patch -o build/small-peak.json
git apply --check --directory=examples build/small-peak.patch
```

| Evaluation order | Intermediate | FLOPs | Peak temporary FP32 storage |
|---|---|---:|---:|
| `(x @ up) @ down` | `[8,256]` | 131,072 | 8,192 B |
| `x @ (up @ down)` | `[16,16]` | 135,168 | 1,024 B |

Both orders are on the work–memory frontier: 3.125% more arithmetic
buys an eightfold reduction in temporary storage. The matrices on
entry and the common output stay outside this comparison. With no
hardware rates or timings, work is the speed proxy. Replacing
`--objective memory` by `--memory-budget 8KiB` keeps the original;
`--memory-budget 1KiB` selects the smaller intermediate. At 512 bytes
even that intermediate exceeds the allowance: the decision identifies
the lowest peak and reports the unmet budget.

The caller's `optimization.functions[].decisions` records the alternative
order. The corresponding `deployment.decisions` selects `product_tree`;
the [source planner](source-deployment.md) writes one edit in
`source_ir/model.py`. These numbers come from the native planner, not
an allocator trace. For a longer chain the [memory solver](../cpp/src/transformation/machine_memory.cpp)
keeps the left result alive as it evaluates the right subtree, then counts
both operands, the new intermediate and the multiplication workspace
together before releasing the operands.

## How to read the IR

- One function per definition. An eligible, directly named, pure tensor
  helper can be [expanded in the replacement](../cpp/src/transformation/tensor_inline.cpp)
  to expose cross-call reuse, reassociation or fusion. Module calls retain
  dispatch and hook boundaries. An inline site's `arguments` and `results`
  are pairs of callee and expanded caller IDs. Resolve an instruction's
  `origins` through the latter pairs to recover callee locations and
  through `call` to recover the original caller location.
- Lexical `scopes` retain the condition tree. A scheduling `block` is a
  straight-line island within one scope with explicit captures and exits.
  Sibling arms are alternatives. A scope can resume in a later island.
  Each SSA instruction has a result, including aggregates. A repeated
  operand remains repeated. `fences` order execution separately from
  tensor operands. Region-local storage IDs, versions and input versions
  track writes through aliases.
- [Native rewrite planning](../cpp/src/transformation/tensor_ir.cpp) uses
  the existing Region and rewrite contracts. It materializes live
  instructions, redirects uses of duplicate values and rebuilds winning
  product trees in dependency order. A product whose intermediate also
  escapes requires that result to stay available. The edit ledger uses
  expanded caller IDs; private replacement intermediates get fresh IDs.
- [Launch groups](../cpp/src/transformation/tensor_launch.cpp) are candidate
  GPU mappings, not binaries. The partitioner checks contraction ordering,
  retaining all escaping results. Read `mapping` and `cooperation` together
  (e.g. matrix/subgroup); `storage` names boundary and internal placements;
  `scratch` describes workgroup staging. An input may occupy both global
  storage and a staged tile. `dependencies` name predecessor anchors or
  reference values, while `requirements` state remaining target conditions.
  A device body that already uses GPU instructions stays a device body.
- [GPU choices](../cpp/include/proofline/transformation/graph_fusion.hpp)
  describe alternative implementations of a subgraph. A repeated member
  in separate launches can mean that each consumer recomputes its input
  instead of sharing a tensor in device memory. A tile prelude computes a
  matrix input locally; a library suffix keeps a framework operation in
  the same cost comparison. See [the GPU graph-cut example](graph-fusion.md).
  Read the chosen variant's `peak_bytes`
  separately from `cost.bytes` (traffic), `cost.scratch` (fast memory
  per workgroup) and `cost.retained_bytes` (persistent data already
  included in the modeled peak). A null score or peak denotes a missing
  estimate, while `measured_us` and `measured_peak_bytes` identify observations.

The separation of graph and SSA regions follows the design rationale of
the [MLIR language reference](https://mlir.llvm.org/docs/LangRef/);
address spaces and cooperation reflect the
[GPU dialect](https://mlir.llvm.org/docs/Dialects/GPU/). Storage versions
are local to each block rather than a whole-CFG
[MemorySSA](https://llvm.org/docs/MemorySSA.html) construction. The native
types reuse Proofline's contracts and require no LLVM build dependency.

Verified with the source frontend based on `27d329c`, Linux x86-64,
CPython 3.13 and the C++23 kernel, 2026-12-23.
