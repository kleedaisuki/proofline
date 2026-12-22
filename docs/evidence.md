# Hardware evidence and trace accounting

The evidence layer separates **observations** (event times, instruction operands,
counter values) from **choices** (which events count as device copies, how to
classify bottlenecks, how much analysis work to spend). The same trace can be
replayed under another policy without changing the trace or recompiling a kernel.

## Profile a trace

```bash
python -m pip install 'proofline[traces]'
proofline gap --from-trace rank-0.json.gz --json
proofline --config laboratory.toml gap --from-trace rank-0.json.gz --json
```

The optional `traces` extra projects the required fields with `msgspec`. Plain
JSON, gzip-compressed JSON and the standard-library reader work in the base
installation. Short traces use the standard reader directly. Mixed metadata or
an exporter with unstructured arguments can fall back before the first event is
emitted. The two readers share a single classifier and native accounting pass.

Here is a policy for an exporter using an extra device stream label, DMA copy
events and a different iteration marker. Arrays replace rather than extend
earlier arrays; preserve the original categories when both dialects occur.

```toml
[catalogs.profiling.timeline]
gpu_categories = ["kernel", "gpu_memcpy", "gpu_memset", "cuda_kernel", "stream_gpu"]
copy_categories = ["gpu_memcpy", "dma"]
copy_name_pattern = '\b(?:dtod|d2d|peer|device\s*(?:->|to)\s*device)\b'
step_categories = ["cpu_op", "user_annotation", "batch"]
step_prefix = "Iteration"
top_kernels = 12

[catalogs.profiling.rollout]
batch_candidates = [1, 4, 8, 24, 48, 96]
latency_tolerance = 1.15

[catalogs.profiling.live]
warmup = 4
iterations = 50
graph_repeat = 3
```

The [profile catalog](../proofline/config/data/profiling.json) also controls
the minimum uncompressed byte count for projection, the stream-id hint, and the
live GPU idle criteria. Explicit Python arguments take precedence over defaults.
Rollout curves always include the reference batch of one. If its trace fails,
the report retains per-batch diagnostics and leaves the relative speedup and
free planning budget unset.

### Reading the numbers

- The [front end](../proofline/evidence/timeline.py) translates complete Chrome
  events into half-open intervals in microseconds, opaque group IDs and a bit
  selecting the activity of interest. Step annotations remain distinct for
  averaging, including adjacent iterations.
- The [native interval engine](../cpp/src/evidence.cpp) normalizes overlapping
  windows and separately coalesces selected and other work. It indexes windows
  by elapsed duration to count a kernel spanning many disconnected windows
  once, without expanding it once per window. The diagnostic group totals
  include concurrency. GPU busy time counts each covered instant once.
- A copy contributes to busy time already. Exclusive copy time is selected
  coverage minus its intersection with other activity. Counts and byte totals
  describe the whole window, not a single step. A missing size or a partially
  observed copy yields `null` for the bytes; whole payloads use Python integers.
  The original sample index is the join key across the native boundary.
- Without step markers, idle time refers to gaps inside the observed GPU span.
  Supplying a model and example input to `attribute_from_profiler_trace` enables
  the model-based buckets. Only complete stage and canonical traces can act
  as baselines. When the canonical prediction exceeds the measurement, the
  contribution is capped at observed time and the excess is reported separately.

This design combines the distinction between idle and overlapping activity in
[PyTorch HTA](https://pytorch.org/blog/trace-analysis-for-masses/) with the
ordered interval intersection approach in [Perfetto's span join](https://perfetto.dev/docs/analysis/perfetto-sql-getting-started).

## Inspect a kernel

The PTX reader builds instructions and explicit control-flow edges. The
[native CFG engine](../cpp/src/ptx.cpp) computes immediate dominators and
postdominators, irreducible components, loops, guard scopes and event ranks.
Internal queries use intervals in a tree traversal. `parse_ptx_kernels` expands
the transitive sets only when publishing the legacy report. See
[Cooper, Harvey and Kennedy](https://www.doc.ic.ac.uk/~livshits/classes/CO444H/reading/dom14.pdf)
and [LLVM's SCC iterator](https://llvm.org/doxygen/SCCIterator_8h_source.html).

The [dependency kernel](../cpp/src/dependencies.cpp) receives the reads,
potential writes and arithmetic roles of a straight-line block. It distinguishes
a load producer count from the number of near use edges. Conditional writes
preserve alternative definitions. A reduction-chain query tracks only possible
accumulator names. These are static features, not observations of GPU execution.

Adjust the [target mappings and interpretation rules](../proofline/config/data/ptx_audit.json)
and [worklist and symbolic budgets](../proofline/config/data/ptx_budgets.json)
independently. A budget-exhausted audit marks its findings incomplete.

```toml
[catalogs.ptx_audit.default]
near_distance = 3
fp_chain = 6

[catalogs.ptx_budgets.analysis]
z3_timeout_ms = 5000

[catalogs.reconciliation.thresholds]
saturation_pct = 80
occupancy_tolerance_pp = 8.0

[catalogs.reconciliation.scan]
max_files = 25000
```

The [reconciliation catalog](../proofline/config/data/reconciliation.json)
also defines metric aliases, stall patterns, binding tokens and scan budgets.
The [artifact readers](../proofline/evidence/artifacts/) keep exact counter
values through classification. Artifact identity and unit conversions remain
separate from tunable thresholds. For example, a displayed 40.0% L2 hit rate
can represent a measured 39.99999%, which is below a threshold of 40%.
TorchInductor inspection and source provenance share a single pass through
the [definition collector](../proofline/evidence/inductor/extraction.py).
The scan policy separately bounds preceding and merged annotations with
`max_preceding_notes` and `max_kernel_notes`.

## Define a numeric format

Floating-point round-off analysis and algorithm discovery share
[format definitions](../proofline/config/data/fp_formats.json) and
[aliases](../proofline/config/data/fp_aliases.json). A format specifies its
significand width **including the leading bit**, minimum normal exponent, and
largest finite magnitude. The decoder derives unit roundoff and subnormal
spacing once for each configuration. `stability_u_multiplier` scales the
heuristic epsilon for discovery independently of the rounding bound.

```toml
[catalogs.fp_formats.lab8]
sig_bits = 4
min_normal_exp = -6
max_val = 240.0

[catalogs.fp_aliases.l8]
format = "lab8"

[catalogs.fp_analysis.default]
dtype = "l8"
accum_dtype = "fp32"
reduction_len = 64
allclose_atol = 0.02
allclose_rtol = 0.01

[defaults.verify_ptx]
input_bound = 2.0
max_dim = 65536

[defaults.lint_triton]
grid = "16,8"
block = "BLOCK_K=64"
```

Use the alias in `infer_fp_error_bound` with an explicit operation graph.
Passing `spec_tol={}` selects the configured allclose thresholds; omitting
`spec_tol` computes bounds without testing a tolerance. Template and
verification defaults are read when called, and explicit arguments override
them. Grid and block settings are shared between linting and Triton audits.
The numeric vocabulary describes representability; hardware instruction
availability is a separate architecture capability.

## Reproducible CPU measurements

Observed 2026-12-22 on a shared Linux x86-64 host, CPython 3.13.5, GCC 14,
pybind11 3.1.0, CPU PyTorch 2.16.0. Reference: `29fd769`. Times below describe
the **analysis itself**. The baseline comparisons used matching report outputs
and warm imports, including Python/native conversion overhead.

| Workload | Reference median | New median |
|---|---:|---:|
| H100 trace file → complete attribution, optional msgspec 0.23.0, 6 paired rounds | 4,723 ms | 1,181 ms |
| Same trace, standard library only, 4 paired rounds | 4,852 ms | 4,654 ms |
| PTX verification, 128 ordered barrier arrivals, 5 samples | 389.53 ms | 31.12 ms |
| Straight-line register analysis, 512 SSA additions, 7 samples of 10 | 23.66 ms | 5.70 ms |
| Inspect 3,000 Triton cache metadata records, 6 paired rounds | 2,006 ms | 1,096 ms |
| Read 500 NCU CSV launches, 6 paired rounds | 91.6 ms | 72.5 ms |

Use the [HTA H100 trace](https://github.com/facebookresearch/HolisticTraceAnalysis/blob/6bdc67c9cabf4ed73b380d50d7c1b04d5991b71a/tests/data/h100/h100_trace.json.gz)
decompressed to 116,234,554 bytes (393,683 events). Alternate AB/BA calls to
`attribute_from_profiler_trace(path)`, collecting garbage before each timed
call. Both report six steps and 76,185 µs busy per step. Matching reports
were also observed on that revision's ROCm MI250 mini training, single-rank
inference, Vision Transformer rank zero, and multistream event-sync traces.

For the PTX case, use an SM90 entry, 128 threads, a shared 64-bit barrier
initialized by thread zero, a CTA sync, and 128 individually labeled
`mbarrier.arrive.shared.b64` instructions (8,128 ordering edges); call
`verify_ptx_kernel(..., use_z3=False)`. The register case uses a scalar
`add.f32 %r{i+1}, %r{i}, %k` chain. The cache fixture places all metadata
files in one directory with distinct names, four warps, two stages, 8 KiB
shared memory, 64 registers and zero spills. The CSV workload uses distinct
names, duration 25 µs, occupancy 50%, SM 73%, DRAM 28% and L2 hit rate 92%.
Both file and CSV workloads alternate AB/BA. The [executable checks](../tests/evidence/)
cover interval laws, policy isolation, CFG reachability, predication and
replay with revised classification thresholds.
