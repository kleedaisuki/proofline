# Hardware evidence and trace accounting

The evidence layer separates **observations** (event times, instruction operands,
counter values) from **choices** (which events count as device copies, how to
classify bottlenecks, how much analysis work to spend). The same trace can be
replayed under another policy without changing the trace or recompiling a kernel.

## Numerical evidence: one envelope per operation

The [roundoff SDK](../cpp/include/proofline/evidence/roundoff.hpp) evaluates
GEMM, convolution, reduction, rotary embeddings, elementwise FMA, layer
normalization, online softmax, attention and log-sum-exp merge as complete
native requests. Each transfer returns either an interval and coefficients
`|error| ≤ absolute + relative × |ideal result|`, or a domain failure.
An upper bound that exceeds the tolerance is inconclusive; refutation
requires evidence of an actual violation. An intermediate may overflow
without proving every allowed input overflows.

```cpp
#include <proofline/evidence/roundoff.hpp>

int main() {
    using namespace proofline::evidence::roundoff;
    const Format fp32 = Format::binary32();
    const Study study = estimate({Pattern::Gemm, fp32, fp32, 128, 1.0});
    const Assessment result = assess(study.output, AllClose{0.002, 0.});
    return result.verdict == Verdict::Proved ? 0 : 1;
}
```

In Python, `infer_fp_error_bound("gemm", dtype="fp32", accum_dtype="fp32",
reduction_len=128, input_bound=1, spec_tol={"atol": 0.002, "rtol": 0})`
uses the same model with binary format parameters from the current snapshot.
The [explicit operation DAG](../proofline/evidence/_fp_bounds.py) retains
arbitrary Python integer and rational literals when evaluating exact
representability, directed rounding and flush-to-zero. Both front ends share
native interval endpoints, unordered writer accumulation and tolerance checks.
The [split-attention contract](fusion.md#precision-across-the-flash-decoding-edge)
uses typed score, output and log-normalizer bounds, independent of trace labels.

Two details matter at binary64 precision:

- The accumulation model uses an upward enclosure of `(1 + u)^n − 1`.
  Computing the base in binary64 would round `1 + 2⁻⁵³` to one. The
  [coefficient evaluator](../cpp/src/evidence/roundoff/arithmetic.cpp) instead
  composes excesses as `a + b + a × b` by repeated squaring, retaining at
  least 161 significant bits and rounding any discarded bits upward.
- Addition, products, fused multiply-add endpoints and tolerance margins
  use the full exponent span of binary64 products before cancellation.
  The sign of an exact margin controls the decision even when its nearest
  display value is signed zero. Compare [exact summation with
  superaccumulators](https://arxiv.org/abs/1505.05571),
  [CUDA arithmetic semantics](https://docs.nvidia.com/cuda/floating-point/index.html)
  and [analysis of shifted softmax](https://arxiv.org/abs/1909.03469).
  These numerical models concern the declared arithmetic, separately from
  measured errors of any actual backend.

### Host measurements, 2026-12-22

On Linux x86-64, CPython 3.13.5, GCC 14 (`-O1`), compare the complete
`infer_fp_error_bound` reports with the Python evaluator at `6b2409a`.
Use output BF16, accumulator FP32, length 128, magnitude 1, allclose
absolute and relative tolerances 0.01. Iterate the nine patterns above
with both settings of `approx_exp`, repeating that grid 14 times per
batch. After a warmup and equality check, alternate the order of the
two evaluators across 15 pairs of 252 requests. Median process CPU time
per report was 282 µs [242, 318] vs. 94 µs [69, 100] (quartiles;
paired ratio 3.17×). The host was shared with other builds. This is a
numerical report benchmark, independent of GPU execution time.
The [native checks](../cpp/tests/evidence/roundoff.cpp) and
[Python regressions](../tests/evidence/test_roundoff.py) cover exact
margin signs, subnormal endpoints, format overrides and coefficient bounds.

## Profile a trace

```bash
python -m pip install 'msgspec>=0.19'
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

### Native evidence application

The [attribution contract](../cpp/include/proofline/evidence/attribution.hpp)
defines three independent uses of evidence. A C++ caller can supply a typed
trace directly; the Kineto and Gzip adapters classify events and keep names
and arbitrary-precision payloads in the host. Event labels are indices into
the caller’s name table, and the selected activity is device copies. All
trace and live durations are microseconds.

```cpp
using namespace proofline::evidence;
const std::vector<Event> samples{{{1, 7}, 0, false}, {{3, 5}, 1, true}};
const TraceAttribution result = attribute_trace({
    samples, {{0, 4}, {4, 10}}, std::nullopt, 12, ModelFloors{2.5, 2.0}
});
// Two iterations: 3 us busy, 2 us idle per step, copy fully overlapped.
// Model contribution: 2 us floor, 0.5 us redundancy, 0.5 us residual.
```

- `attribute_trace` counts valid markers before merging coverage, normalizes
  per step, computes overlap, and ranks labels at the published precision.
  The earliest visible label wins ties. Shares use **all** label durations,
  including those omitted by the top-k limit. Without model evidence the
  report retains measurements and leaves model-dependent buckets unset.
- `attribute_live` compares the replay measurement with the floors when
  available, otherwise using eager time and leaving dispatch overhead unset.
- `estimate_fusion_gap` prices extra launches and intermediate traffic
  from Inductor source. This static estimate has a separate result type from
  measured timing. Its machine inputs are seconds per launch and bytes per second.

These contracts distinguish covered activity from idle time as in
[PyTorch Holistic Trace Analysis](https://docs.pytorch.org/tutorials/beginner/hta_intro_tutorial.html).
See [the native replay](../cpp/tests/evidence/attribution.cpp) and
[exporter compatibility scenarios](../tests/evidence/test_timeline.py).

### Reading the numbers

- The [front end](../proofline/evidence/timeline.py) translates complete Chrome
  events into half-open intervals in microseconds, opaque group IDs and a bit
  selecting the activity of interest. Step annotations remain distinct for
  averaging, including adjacent iterations.
- The [native interval engine](../cpp/src/evidence/evidence.cpp) normalizes overlapping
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
[native CFG engine](../cpp/src/evidence/ptx.cpp) computes immediate dominators and
postdominators, irreducible components, loops, guard scopes and event ranks.
Internal queries use intervals in a tree traversal. `parse_ptx_kernels` expands
the transitive sets only when publishing the legacy report. See
[Cooper, Harvey and Kennedy](https://www.doc.ic.ac.uk/~livshits/classes/CO444H/reading/dom14.pdf)
and [LLVM's SCC iterator](https://llvm.org/doxygen/SCCIterator_8h_source.html).

Every kernel has one [`ptx::SiteProgram`](../cpp/include/proofline/evidence/ptx_program.hpp).
Instruction IDs follow source order after inlining; the last block is EXIT.
The reader resolves text, symbols and labels. It projects only the facts each
pass consumes, rather than asking Python to visit blocks on every iteration.
The register, memory and synchronization passes share a FIFO fixed-point
worklist: refine a fact on the edge, merge it into the target and enqueue only
changed inputs. The queue order matters when the configured budget is reached.
See [Clang's data-flow introduction](https://clang.llvm.org/docs/DataFlowAnalysisIntro.html).

| Native decision | What survives into the report |
|---|---|
| [Register transfers](../cpp/include/proofline/evidence/ptx_registers.hpp) | Immutable definitions for referenced operands, value provenance, affine lane addresses, constants at block exits and floating-point classes. A `selp` with identical sources defines its own destination while preserving the original definition IDs. |
| [Loop induction](../cpp/include/proofline/evidence/ptx_induction.hpp) | Follow the continuation edge to its predicate definition and uniquely updated operand. The signed 32-bit range solver applies to that counter, not to an unrelated address stride or load mask. |
| [Issuer analysis](../cpp/include/proofline/evidence/ptx_issuers.hpp) | Thread-count bounds, participating axes and single-issuer witnesses from predicate polarity and launch shape. |
| [Synchronization](../cpp/include/proofline/evidence/ptx_sync.hpp) | Barrier lifetime and publication, proxy visibility, pending asynchronous groups and register waits. |
| [Transactions](../cpp/include/proofline/evidence/ptx_transactions.hpp) | Exact expected/delivered byte counts, phase ordering, event ranks and ordering conflicts. |
| [Shared memory](../cpp/include/proofline/evidence/ptx_memory.hpp) | Reaching loads and stores, overlapping byte ranges, lane privacy and conflicting sites across paths. |

Raw PTX can describe a larger domain than its Python launcher. For a signed
tile loop with an unknown bound, the wrap witness searches representable
signed 32-bit limits. `--max-dim` controls the address and shape studies;
it does not assert a cap on every runtime integer parameter. A 64-bit
countdown or equality latch belongs to a different recurrence. The
[SM90 regression](../tests/evidence/test_ptx_induction.py) reproduces the
combination of a 64-bit latch and 32-bit offsets in generated Triton GEMMs.

Wait-loop classification propagates both possible polarities from
`mbarrier.test_wait` and `mbarrier.try_wait` through predicate moves and
negations. A conflict stays ambiguous. A unique polarity can identify a
not-ready back edge or a ready exit with an in-loop fallthrough. These are
static observations, interpreted by the caller's policy and rendered alongside
the original source lines. The [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/)
defines the instruction semantics. For the distinction between an analysis
warning and a demonstrated race, compare [Faial's true-positive result for a
specified class of GPU programs](https://doi.org/10.1145/3689797).

**Shared-memory swizzles.** A constant byte stride cannot express the
address permutation emitted by the Triton 3.9 SM90 matrix-product epilogue.
Following [Triton's linear layout representation](https://github.com/triton-lang/triton/blob/main/include/triton/Tools/LinearLayout.h)
and the [linear layouts paper](https://arxiv.org/abs/2505.23819), the
[layout transfer](../cpp/src/evidence/registers/layout.cpp) propagates
ten XOR basis columns and a bias through shifts, masks, XOR and disjoint-field
OR. Every incoming CFG path must agree on the map, including a zero-trip path
that computes the same layout in different temporary registers. A shared
symbol is added after the permutation. Only at a swizzled shared access with
an exact 1D launch does the [memory pass](../cpp/src/evidence/ptx_memory.cpp)
expand and sort byte intervals by start and thread. It checks overlap within
each vector store and sweeps across pairs of sites, allowing same-thread
program order. Unresolved offsets and differing paths retain may-alias results.

For `.reqntid 128` the [reduced regression](../tests/evidence/test_ptx_memory.py)
has `p(t) = ((t << 4) & 1792) | ((t << 3) & 120)`. Each thread stores
eight bytes at `p`, `p + 128`, `(p ^ 64) + 2048` and `(p ^ 64) + 2176`.
The 512 vectors partition 4096 bytes exactly. Changing the second displacement
to 64 exchanges lanes and creates a cross-thread conflict; doubling the
vector width creates a conflict within a single instruction.

The FP16 and BF16 paths also use signed bit-field extraction, negation of
one-bit masks, and a single-bit zero test followed by selection of two
constants. These operations replicate or complement one bit. Disjoint fields
allow the address reassociation `(base + A) + B = base + (A XOR B)` because
no carry can cross between the two offsets. Ordinary integer addition and
multi-bit zero tests retain conservative results.

An actual collision looks different. In the 16×16, four-warp half-precision
epilogue emitted for SM80, two 4-byte stores each discard bit 6 of `%tid.x`.
Threads 0 and 64 therefore address the same bytes within each instruction.
The first store hits `global_smem[0,4)`, the second `global_smem[4,8)`.
These are **two** internal overlaps, not a third overlap between stores.
`PTX-SMEM-RACE` records this address witness in `counterexample` with
`solver = "lane_layout"`, `symbol`, `threads_x`, the `tid_x` pair and a
half-open interval `[byte_begin, byte_end_exclusive)`. It describes the
address relation if both threads execute. Value equality and execution of
both guards require separate evidence.

On 2026-12-22, a Triton 3.9 offline sweep used three exported matmul sites,
FP32/FP16/BF16, SM80/SM90 and two pointer-alignment signatures. The 16×16
one- and two-warp choices and the 32×32 four-warp choice each had 36/36
artifacts free of these shared-memory warnings. Of the 36 four-warp 16×16
artifacts, 18 showed both address witnesses: the two half types on SM80
for both signatures, and on SM90 for the unaligned signature. This measures
compiled address layouts, not execution on a GPU.

The [dependency kernel](../cpp/src/evidence/dependencies.cpp) receives the reads,
potential writes and arithmetic roles of a straight-line block. It distinguishes
a load producer count from the number of near use edges. Conditional writes
preserve alternative definitions. A reduction-chain query tracks only possible
accumulator names. These are static features, not observations of GPU execution.

For floating-point results, follow the [output slice](../proofline/evidence/ptx/output_error.py)
back through copies, arithmetic and selects. In Triton 3.9 SM90 output
(2026-12-22), a matrix product initializes its accumulator to zero, optionally
iterates a sequence of FMAs, then stores or transforms the result. The emitted
PTX takes the reduction length at runtime. The zero-trip path and the loop
back edge give different reaching definitions. `PTX-FP-JOIN-UNPROVED`
identifies that uncertainty even if a unique epilogue instruction feeds the
store. [An independent exact output](../tests/evidence/test_ptx_roundoff.py)
cannot certify the merged result.

`PTX-FTZ-SUBNORMAL` records a possible flush, separately from this missing
loop bound. For example, the small-argument path of the generated GELU
approximates erf with a polynomial in the square of the scaled input. In
FP32, `x = 2⁻⁶⁵` can give `(x/√2)² = 2⁻¹³¹`, a nonzero subnormal used by
[`fma.rn.ftz.f32`](https://docs.nvidia.com/cuda/parallel-thread-execution/#floating-point-instructions-fma).
Whether this changes a final rounded value depends on the other terms.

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

### Site-program migration before the Triton round trip (2026-12-22)

Compared the Python passes at `6b2409a` with the native passes in the same
CPython 3.13.5 process on shared Linux x86-64 (GCC 14, `-O1`). These are
median **CPU times for the complete text-to-report call**, including parsing,
materialization and report formatting. Run one warm pair, then alternate AB/BA
with `verify_ptx_kernel(text, use_z3=False)` and `time.process_time()`; include
all files in a batch and compare the entire report of each pair. The reports
agreed on all workloads below at that migration point. These numbers measure verifier cost, not GPU
kernel execution.

| Input | Pairs | Python passes | Native passes |
|---|---:|---:|---:|
| 21 generated Triton kernels, PTX 8.8, SM80, 4,269 instructions | 7 | 844.52 ms | 609.59 ms |
| 4,096 consecutive `add.s32 %r{i+1}, %r{i}, 1` | 3 | 891.36 ms | 368.14 ms |
| 128 ordered barrier arrivals | 7 | 27.11 ms | 11.66 ms |
| 1,024 stores to distinct shared words | 3 | 749.88 ms | 128.48 ms |

The generated set contained three variants each of linear, max, matrix
multiplication, pointwise, RMS, select and tanh. Synthetic inputs used PTX
8.0, SM90, `.reqntid 64` and a final `ret`. The arrival setup used the barrier
pattern above with expected count 128. The store case moved `%tid.x` to
`%r0`, then issued `st.shared.u32 [smem+{4*i}], %r0` for `i=0..1023`.

A later run that day included the PTX section parser, loop, floating-point
and half-precision shared-layout changes. On the same 21 SM80 files, the
reference and updated verifier took 1243.80 and 826.79 ms per batch
respectively (seven paired rounds). These times include **different findings**:
the reference reported 54 orphan-body diagnostics and 166 shared-memory
warnings, versus zero of either kind in this run. The synthetic cases
retained equal reports. These SM80 cache inputs are distinct from the SM90
source-export round trip.
