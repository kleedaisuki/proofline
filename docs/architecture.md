# Proofline architecture

The split is by **authority**. A study supplies the facts and the question.
An application decides what to try and what evidence counts. The kernel
executes the requested operations. A new device, tensor cost formula,
threshold, tile grid or objective can be a data-only change. A new numerical
primitive belongs in the kernel.

```text
  proofline.toml / JSON       Python modules, HF, ONNX       traces / measurements
            │                            │                          │
            └──────────┬─────────────────┴───────────────┬──────────┘
                       ▼                                 ▼
             config: scoped snapshot              commands: CLI / MCP
                       └──────────────┬──────────────────┘
                                      ▼
           Python: resolve policy, lower work, choose searches, render evidence
                                      │
                      pybind11: typed plans, arrays, results
         ─────────────────────────────┼─────────────────────────────────
                                      ▼
           C++23: arithmetic tapes, resource DAGs, tensor cost plans,
               placement, search, frontiers and statistical reductions
```

## Following a request

1. [Configuration](configuration.md) loads the active files once. Data stays
   immutable inside a request. Typed catalog entries, formula compilation and
   policy caches have distinct owners. Inheritance and overlays change the
   snapshot; they do not mutate a global dictionary of machines.
2. The CLI and MCP adapters share [application logic](../proofline/commands/application.py).
   Python imports user model code only for model execution. An analytical
   program, metadata-only model or hardware study runs without importing torch.
3. The [program linker](../proofline/engine/lowering.py) resolves formulas,
   stage dependencies, metric slots and objective directions. A PyTorch trace
   follows a separate [tensor graph frontend](graph.md), retaining tensor
   identity, layout and gradient information. The two IRs solve different
   questions: arbitrary resource contracts versus tensor-specific bounds.
4. A [typed bridge](../cpp/python) submits each substantial batch or compiled
   plan to the [kernel](../cpp/include/proofline). Expensive native loops run
   without the Python GIL. The kernel receives rates, coefficients and
   prepared arrays; it does not open configuration files, inspect Python
   modules, read environment variables, or import tensor frameworks.
5. Python chooses a recommendation, computes optional symbolic checks and
   emits JSON, HTML, Markdown or launch code. A partial trace is diagnostic
   evidence, not a valid input to a pricing comparison. The
   [comparison application](../proofline/presentation/comparison.py) distinguishes
   regression, infeasibility and insufficient evidence.

In particular, changing the tile list in `examples/lab.toml` changes the
candidate set submitted by the [GEMM frontend](../proofline/scheduling/gemm_domain.py),
not the [tile accounting mechanism](../cpp/src/schedule.cpp). Declaring
another transfer resource in [offload.toml](../examples/offload.toml)
changes the compiled [program](program.md), not the interpreter.

## Where to make a change

| Question | Python policy and data | Kernel mechanism or downstream consumer |
|---|---|---|
| What does a named machine or precision mean? | [Hardware](hardware.md), [devices](../proofline/config/data/devices.json), [formats](../proofline/config/data/formats.json) | [Rates and costs](../cpp/include/proofline/hardware.hpp), [occupancy](../cpp/include/proofline/occupancy.hpp), [microarchitecture](../cpp/include/proofline/microarch.hpp) |
| What work does a tensor op imply? | [Tracing assumptions and custom ops](trace-policy.md), [analytical graph recipes](../proofline/config/data/graph_ops.json) | [DAG](../cpp/include/proofline/graph.hpp), [stage estimates](../cpp/include/proofline/stages.hpp), [packed storage](../cpp/include/proofline/storage.hpp) |
| How is an arbitrary cost formula interpreted? | [Numeric language](expressions.md), [program reference](program.md) | [Expression tape](../cpp/include/proofline/expression.hpp), [program](../cpp/include/proofline/program.hpp), [Pareto reduction](../cpp/include/proofline/pareto.hpp) |
| How does a deployment scale? | [Model and request policy](serving.md), [cluster policy](fleet.md) | [Inference](../cpp/include/proofline/inference.hpp), [routing](../cpp/include/proofline/routing.hpp), [links](../cpp/include/proofline/distributed.hpp), [pipeline](../cpp/include/proofline/fleet.hpp), [training](../cpp/include/proofline/training.hpp) |
| Which tiles and layouts compete? | [GEMM](scheduling.md), [non-GEMM](non-gemm.md), [layouts](layout.md) | [Schedule](../cpp/include/proofline/schedule.hpp), [non-GEMM](../cpp/include/proofline/nongemm.hpp), [layout](../cpp/include/proofline/layout.hpp) |
| Which equivalent expressions should be considered? | [Discovery](discovery.md), [monoids](monoids.md), [precision](precision.md) | [Contractions](../cpp/include/proofline/discovery.hpp), [indexed traffic](../cpp/include/proofline/monoids.hpp), [precision allocation](../cpp/include/proofline/precision.hpp) |
| How do we transform and launch a graph? | [Compiler](compiler.md), [fusion](fusion.md), [optimizer](optimizer.md), [forge](forge.md) | [Matrix chains](../cpp/include/proofline/compiler.hpp), [partitions](../cpp/include/proofline/fusion.hpp), [residency](../cpp/include/proofline/pipeline.hpp), [launch costs](../cpp/include/proofline/launch.hpp) |
| What did the machine actually do? | [Evidence](evidence.md), [experiments](experiments.md) | [Intervals](../cpp/include/proofline/evidence.hpp), [control flow](../cpp/include/proofline/ptx.hpp), [statistics](../cpp/include/proofline/statistics.hpp), [calibration](../cpp/include/proofline/calibration.hpp) |
| Which result can a caller use? | [Commands](commands.md), [MCP](mcp.md), [reporting](presentation.md) | [Complete and partial traces](../proofline/graph/trace.py), [workflow compatibility fixtures](../tests/journeys/test_compatibility.py) |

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
target_link_libraries(my_application PRIVATE proofline::kernel)
```

The [consumer](../tests/packaging/native_consumer) and
[native programs](../cpp/tests/program.cpp) illustrate both usage patterns.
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
  Proofline's programs express resource demand and feasibility rather than
  executable tensor code.
- The general solver bounds abstract resource use. Tile occupancy and reuse
  belong in a richer schedule model, a distinction also explored in
  [TileSight](https://arxiv.org/abs/2607.22432). Use the detailed solvers for
  those questions. Use measured traces to judge their fit to real hardware.
- [pybind11 GIL ownership](https://pybind11.readthedocs.io/en/stable/advanced/misc.html#global-interpreter-lock-gil),
  [scikit-build-core](https://scikit-build-core.readthedocs.io/en/latest/configuration/index.html)
  and [CMake target requirements](https://cmake.org/cmake/help/latest/command/target_compile_features.html)
  inform the native build and lifetime boundary.
- [Host measurement protocol and results](performance.md) compare the
  analysis engine with revision `29fd769`. These measurements concern time to
  answer a query, separate from the GPU times predicted by the query.
