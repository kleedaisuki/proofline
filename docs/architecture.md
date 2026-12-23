# Proofline architecture

Proofline is an in-process C++23 engine with a Python host. The
[domain map](domain-map.md) assigns each decision to one of seven bounded
contexts. The [SDK](../cpp/include/proofline/proofline.hpp) and the
[Python API](../proofline/sdk.py) expose whole use cases. A CLI command, an
MCP tool and a notebook can consume the same decision. Reports and generated
source are outputs; a planner never needs to parse either to recover a choice.

```text
 C++ application       Python library          CLI / MCP
        │                     └───────────────┬─────┘
        │                          host: model objects, source, I/O
        │                                     │ typed snapshots
        │                           pybind11 context adapters
        └───────────────────────┬─────────────┘
                       application services
         ┌──────────────────────┴───────────────────────┐
         │ S semantics     R resources    C performance  │
         │ T transformation               K kernels     │
         │ D planning                     E evidence    │
         └──────────────────────┬───────────────────────┘
                 generic graphs, formulas, frontiers
```

[Native infrastructure](../cpp/src/infrastructure/components.cmake) projects
packaged catalogs into typed C++ initializers and embeds the standalone
Triton/CUDA launch runtime as source data. Python supplies the adapters for
Python factories, tensor identity and execution, AST edits, filesystem
publication, optional symbolic tools and presentation. A native-only build
uses CMake and a C++ compiler. It can select a target, analyze work, choose
edits, plan a deployment and generate an importable kernel module without
starting a Python interpreter. Executing a generated Python model still
requires its framework and dependencies.

## Follow one model

```python
import proofline as pl
from examples.source_export import DynamicProjection

study = pl.Engine("h100")
program = study.capture(DynamicProjection().eval(), (256, 16))
print(program.region.assumptions)
print(program.estimate().binding)
print([row["device"] for row in program.sweep(["h100", "h200"])])
plan = program.optimize(backend="triton", semantics="algebraic", specialize="hybrid")
print(plan.plan_id, plan.explain()["decisions"])
optimized = plan.compile()
result = plan.export("build/projection", patch="build/projection.patch")
assert result.manifest["plan_id"] == plan.plan_id
```

1. **Resolve once.** An engine pins a [configuration](configuration.md)
   and a [device selection](../proofline/hardware/devices.py). The same
   bytes supply a calibrated device's measurements and its manifest digest.
   A physical revision excludes rental prices. An explicit target override
   starts a new selection; a different dtype can reuse the same device.
   One [model invocation](../proofline/host/invocation.py) binds recipe inputs,
   named controls and precision. A combined `optimize` and export request uses
   the very same factory instance, input signature, device and activation budget.
2. **Capture two views.** The [host](../proofline/export/capture.py) retains
   source hashes, live objects and their original names. A virtual-tensor
   execution records one path and its assumptions. The semantic region keeps
   value, storage and effect identity. A cost DAG projects the path to work
   and traffic. A stage report can explain a partial path; whole-graph
   bounds and comparison require a complete capture. Source editing uses
   the original lexical branches, including arms absent from the sample.
   [Project-local imports](../proofline/host/project.py) keep package and
   lazy imports in their original checkout even when two checkouts use
   identical module names.
3. **Decide in the appropriate context.** The native
   [site planner](../cpp/include/proofline/transformation/edit_policy.hpp)
   compares portable rewrites under the requested numerical contract.
   For a GPU region, the host translates operands and workload observations.
   [Engine::compile](../cpp/src/application/engine.cpp) groups sites by
   workload, prices and selects variants, and emits one helper. Decisions
   return in site order, with a reason for every retained reference.
   Native progress and cancellation occur at workload boundaries.
4. **Materialize once per destination.** Checkpointing, portable rewrites
   and accelerator lowering produce the same [SourceEdits](../proofline/host/source.py):
   a new source revision, its helper files and the decisions for that pass.
   The [source adapter](../proofline/export/compilation.py) feeds that revision
   into the next pass and maps decisions back to original lines. A [SourcePlan](../proofline/export/api.py)
   can explain, bind and publish those same edits. Live methods share the
   author's parameters. A package reconstructs the original public classes
   and accepts their state dictionaries. Publication checks the original
   file revisions before building the patch.
5. **Observe.** The source predicate picks the arm. A guard inside that arm
   checks actual metadata, execution mode and backend availability; the
   original expression covers a miss. [Replay](source-export.md) compares
   values, gradients, state, RNG and an optimizer step as appropriate.
   The manifest records generation separately from validation and timing.
   [Guard and cache behavior](specialization.md) is visible in per-site counters.

For a source-free live model use `study.analyze(model, inputs)` or capture
once and call `program.sweep(...)`. The `program.has_source` flag separates
analysis from source editing. A generated FX graph can use
[FX rewrites](compiler.md#inspect-and-materialize-an-fx-plan) directly.
For edits alone, `pl.plan_source(...)` reads editable source directly. To model an
arbitrary resource workload, use the [program linker](../proofline/engine/lowering.py)
and [compiled program](program.md). That representation is independent of
tensor semantics. Fleet users can ask
`pl.Engine("8xh200").fit("deepseek-v3", quant="fp8")` directly.

## Context and dependency boundaries

The service manifests under [cpp/src](../cpp/src) associate one implementation,
public header, binding and native journey with each use case. The directory
names recur under [cpp/python](../cpp/python) and [cpp/tests](../cpp/tests).
The original flat header paths and `proofline::kernel` remain available.
[Architecture checks](../tests/test_context_boundaries.py) track cycles
between published contexts and keep command dependencies out of the host.

| Context | Authoritative result | Where to change a rule |
|---|---|---|
| S · [semantics](../cpp/src/semantics/components.cmake) | Region and memory effects | [Access](../cpp/include/proofline/semantics/access.hpp), [region](../cpp/include/proofline/semantics/region.hpp) |
| R · [resources](../cpp/src/resources/components.cmake) | Versioned physical rates, capacity and ISA | [Profile](../cpp/include/proofline/resources/profile.hpp), [capabilities](../cpp/include/proofline/resources/capability.hpp) |
| C · [performance](../cpp/src/performance/components.cmake) | Scoped estimate, comparison or resource study | [Analysis](../cpp/include/proofline/performance/analysis.hpp), [comparison](../cpp/include/proofline/performance/comparison.hpp), [resource study](../cpp/include/proofline/performance/resource_study.hpp) |
| T · [transformation](../cpp/src/transformation/components.cmake) | Legal replacements, partition and portfolio | [Rewrites](../cpp/include/proofline/transformation/rewrites.hpp), [selection](../cpp/include/proofline/transformation/selection.hpp), [specialization](../cpp/include/proofline/transformation/specialization.hpp) |
| K · [kernels](../cpp/src/kernels/components.cmake) | Feasible schedules, launch domains and code | [GEMM](../cpp/include/proofline/kernels/gemm_search.hpp), [emission](../cpp/include/proofline/kernels/emission.hpp), [trial session](../cpp/include/proofline/kernels/tuning.hpp) |
| D · [planning](../cpp/src/planning/components.cmake) | Placement, throughput, deadlines and tariffs | [Deployment](../cpp/include/proofline/planning/deployment.hpp), [cluster training](../cpp/include/proofline/planning/cluster_training.hpp) |
| E · [evidence](../cpp/src/evidence/components.cmake) | Comparable observations, diagnosis and calibration | [Paired runs](../cpp/include/proofline/evidence/paired.hpp), [PTX](../cpp/include/proofline/evidence/ptx_program.hpp), [diagnosis](../cpp/include/proofline/evidence/diagnosis.hpp) |

**Why partitioning is a native decision.** With edges 0→2 and 1→3,
contracting {0,3} alone is legal; adding {1,2} creates a two-way cycle.
A sequence of independent per-candidate checks loses that invariant.
The [contraction primitive](../cpp/src/foundation/contraction.cpp)
provides the graph operation. [Partitioning](../cpp/src/transformation/partition.cpp)
owns trial groups, rollback and final order for both FX and blueprint
consumers. Backend compatibility stays a separate question.

**Why activation is lazy.** A new CLI process pricing a model should pay for
the bindings it actually uses. The [registry generator](../tools/native_registry.py)
reads cross-module signatures from the shipped type stubs during the build.
[Module initialization](../cpp/python/module.cpp) registers dependencies before
use without parsing files at runtime. Batched numerical work can release the
GIL once host values have been translated. A native session retains IDs and
numeric state; torch tensors, Python callbacks and mutable model objects
belong to the originating host.

**Why two graphs may need different edge order.** A dependency set can be
sorted for reachability. Operand position is still part of the operation:
`copy_(destination, source)` is directed regardless of tensor creation order.
The [layout planner](../cpp/include/proofline/transformation/layout_study.hpp)
uses the captured operand identities to credit a removable layout copy to
the right producer. Likewise the [roundoff study](../cpp/include/proofline/evidence/roundoff.hpp)
keeps partial accumulation precision separate from final output precision.
See [layout attribution](layout.md) and [split attention](fusion.md#precision-across-the-flash-decoding-edge).

## Public APIs and lifetime

Use the root Python API or a domain facade, for example
`from proofline.graph import compile_dag`. The [public map](../proofline/_api.py)
drives lazy imports and generated type declarations. The [compatibility
directory](../proofline/_compat) is a secondary package search path: a previous
import such as `proofline.devices` resolves to the same module object as
`proofline.hardware.devices`. This also keeps old module references in pickles,
plugin patches and the `-m proofline.calibrate` invocation usable. Internal imports
use the canonical domain paths. No global import finder is installed by the package.

The [record declarations](../proofline/_compat/__init__.py) retain the original
serialization names for existing classes. This works in both directions for
shared record types: an older worker can read an object written back by a newer
one. A serialized catalog contains the dictionary the writer observed, including
its overrides, rather than a live reference to the reader's settings. See
[wire compatibility](../tests/journeys/test_record_compatibility.py). To save an
editable configuration for later use, prefer `proofline config show --json`.

| Object | Lifetime and invalidation |
|---|---|
| `Configuration` | One snapshot; `use_config` temporarily binds it to a context. Read files again to acquire a different snapshot. |
| `Catalog[T]` | A typed view. Lookup uses the active snapshot, including when the view was imported before the override. |
| `Expression` | Immutable tape; reuse across values with the same ordered variable layout. |
| `CompiledProgram` | Captures machines, expressions and policies; `solve` accepts fresh values or axes for the declared inputs. |
| `CompiledDAG` | Compiles a graph snapshot once for reuse across rates and phases. Rebuild if a shape or graph assumption changes. |
| `Engine` | Configuration and selected machine for a study. A new engine or explicit target rereads the selector. |
| `CapturedProgram` | One source and path snapshot, bound to the live model. Recapture after a source or input-contract change. |
| `SourcePlan` | Fixed decisions and generated code, live weights. Model instances own their buffers and optimizer state. |
| Measurement sessions | Retain the previous on-disk contract. A failed model estimate can be diagnosed independently from a valid measurement. |

### C++ without Python

```bash
cmake --preset kernel
cmake --build --preset kernel
ctest --preset kernel
cmake --install build/kernel --prefix build/prefix
```

Set `CMAKE_PREFIX_PATH` to that prefix. An out-of-tree consumer needs only:

```cmake
find_package(Proofline CONFIG REQUIRED)
target_link_libraries(my_application PRIVATE proofline::engine)
```

A complete consumer is [study.cpp](../tests/packaging/native_consumer/study.cpp).
It estimates a graph, ranks GEMM schedules, sizes a model and writes a
standalone kernel module when given an output filename. For example:

```cpp
#include <proofline/proofline.hpp>

int main() {
    const proofline::Engine engine("h100");
    const proofline::kernels::GemmPlan plan = engine.gemm("bf16").search({4096, 11008, 4096, 1, 128, 4});
    return plan.ranking.candidates.empty() ? 1 : 0;
}
```

The [original consumer](../tests/packaging/native_consumer/main.cpp) still
links `proofline::kernel`. Both CMake targets link the same static library.
This is a C++ source interface: compile against matching headers and library.
The CPython extension and Python adapters are built and shipped together.
For binding development, install the package in editable mode, or run
`python -m pip install "pybind11>=3"`, `cmake --preset dev` and
`cmake --build --preset dev` in the intended environment. The dev preset
accepts an explicit `pybind11_DIR` and can find a pip installation through
the selected Python interpreter. [Release checks](release.md) exercise isolated wheels.

## Design and measurement references

- The separation of a workload from decisions about computing it follows the
  [Halide algorithm/schedule distinction](https://commit.csail.mit.edu/papers/2012/ragan-kelley-siggraph12-halide.pdf)
  and the independently interpreted transformation programs in
  [MLIR's Transform dialect](https://mlir.llvm.org/docs/Dialects/Transform/).
  The [MLIR overview](https://arxiv.org/abs/2002.11054) is a useful reference
  for distinct, purpose-specific representations. Proofline uses typed C++
  values for region semantics, resource models, rewrites and executable kernels.
- The general solver bounds abstract resource use. Tile occupancy and reuse
  belong in a richer schedule model, a distinction also explored in
  [TileSight](https://arxiv.org/abs/2607.22432). Use the detailed solvers for
  those questions. Use measured traces to judge their fit to real hardware.
- [pybind11 GIL ownership](https://pybind11.readthedocs.io/en/stable/advanced/misc.html#global-interpreter-lock-gil),
  [scikit-build-core](https://scikit-build-core.readthedocs.io/en/latest/configuration/index.html)
  and [CMake target requirements](https://cmake.org/cmake/help/latest/command/target_compile_features.html)
  inform the native build and lifetime boundary.
- [Host measurement protocol and results](performance.md) compare the
  analysis engine across revisions. These measurements concern time to
  answer a query, separate from the GPU times predicted by the query.
