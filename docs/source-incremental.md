# Reprice the same source project in memory

Use one `SourceSession` when comparing deployments, tuning sizes or refreshing
an editor view. It owns the most recent project revision, separately from
the reports returned to the caller. The ordinary `compile_files` path remains
one-shot. For exchange across processes, use [saved semantic IR](source-ir.md).

```python
from pathlib import Path
from typing import Any
from proofline.source import SourceSession, compile_files

session: SourceSession = SourceSession()
request: dict[str, Any] = {
    "stage": "optimize", "entry": "Projection", "inputs": {"x": [8, 16]},
    "backend": "torch", "semantics": "algebraic", "session": session,
}
project: Path = Path("examples/source_ir")
fast: dict[str, Any] = compile_files(project, **request)
small: dict[str, Any] = compile_files(
    project, objective="memory", emit_source="build/compact",
    emit_patch="build/compact.patch", **request,
)
print(session.stats)
# {'parsed_files': 0, 'reused_files': 4, 'reused_image': True, 'reused_linkage': True}
session.clear()
```

In this example, both alternatives refer to the same definitions and call
edges. Only the second query publishes a patch. An edit to the report
dictionary does not edit the native source snapshot or later results.

## What survives a change?

| Input changed | Reused | Rebuilt |
|---|---|---|
| Objective, hardware, measured costs, backend or output destination | Syntax, declaration index, semantic image, matching link facts | Target-dependent optimization, report and requested artifacts |
| Entry, input shapes, member bindings or link constants | Syntax, index and semantic image | Link facts for the new workload and its projections |
| Source edit, addition or deletion | Unchanged native trees and exact original bytes; moved trees receive new file IDs | Changed syntax, project index, semantic definitions, link facts and projections |
| Import root or library export mode | Matching trees | Project names and derived results |
| Declaration-only ↔ full-body view | File selection rules | Syntax at the requested level of detail |

The [native adapter](../cpp/python/application/source.cpp) refreshes the
file selection, reads each file once and compares its original bytes.
Even an equal-length rewrite with the same modification time is visible.
Only changed files reach CPython's parser. The adapter stages all new trees
before moving retained trees, so a syntax error leaves the previous trees
available. The [revision](../cpp/src/application/source.cpp) rebuilds the
project-wide index when source changes: a base-class alias in one file can
change the model status and method resolution order of another file whose
text is unchanged. This is file-level incremental **syntax** plus reuse of
an unchanged **project**, rather than per-definition semantic invalidation.

The session stores one current revision. An overlapping query leases a
different workspace until its result has been emitted. Separate sessions
are useful for independent projects. Releasing the session or calling
`clear()` releases retained work; each caller owns its returned documents.
The [source journeys](../tests/source/test_source_incremental.py) compare
against fresh queries, including changing file order, failed edits, nested
queries, non-UTF-8 input and repeated patch publication.

This boundary follows the distinction between cached syntax and project
queries in [clangd](https://clangd.llvm.org/design/code), and the idea of
placing reuse at explicit compiler interfaces in
[hybrid incremental compilation](https://arxiv.org/abs/2002.06183).

## Measurements, 2026-12-23 UTC

WSL2, Core i9-12900H, CPU 10, CPython 3.13.15, GCC 13 Release with
`-O1 -DNDEBUG`, native extension SHA-256 prefix `a959666e244b`.
Background compilation ran concurrently. Each number is the median
process CPU time in milliseconds of a complete call, including source
I/O and Python report construction. Ratios are medians of paired
fresh/session times. Every pair returned equal dictionaries.

| Workload | Pairs | Fresh | Session | Paired speedup |
|---|---:|---:|---:|---:|
| Stories260K, compile | 20 | 5.977 | 2.093 | 2.83× |
| Stories260K T128, change objective | 20 | 12.406 | 7.264 | 1.75× |
| Same request with a small sibling file edited each time | 20 | 11.968 | 8.990 | 1.33× |
| PyTorch 2.11 `torch/nn/modules`, extract 26 files | 6 | 56.839 | 1.398 | 42.30× |

For replication, use `build/community/assets/nlp/model.py` from the
[community fixture](../benchmarks/community/README.md). For optimization,
use the arguments in `deployed/auto/report.json` at
`cases["stories-t128"]["request"]` with that report's hardware profile,
`backend="auto"`, `semantics="numerical"` and `frozen=True`. Alternate
memory, latency, latency, memory across each group of four pairs. For the
edit case, place the model in a directory with `adapter.py` and alternate
its content between `# version 0` and `# version 1`. For extraction, point
the input at `Path(sysconfig.get_path("purelib")) / "torch/nn/modules"`.
Warm both paths once, alternate the order within each pair, collect Python
garbage before each timer, measure with `time.process_time_ns()`, and compare
the returned documents outside the timer. These are compiler measurements,
separate from the execution time of any generated model.
