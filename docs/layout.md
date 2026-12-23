# Physical layout interpretation

The [native layout kernel](../cpp/include/proofline/layout.hpp) receives a physical tile,
a bank geometry and a bit permutation. It knows neither architecture names nor the
relative preference of padding versus XOR. The kernel implementation context
owns [repair_banks](../cpp/include/proofline/kernels/bank_repair.hpp). This
application returns the baseline and both independent repair choices. It
steps through naturally aligned strides in increasing storage order over
one bank period and compares CuTe permutations by worst conflict degree.
A column repair prices both row and column accesses. Exact ties retain the
earlier policy entry. Each permutation must preserve vector contiguity,
be an involution and fit the original allocation. A misaligned baseline
receives only a padding proposal.

The [Python adapter](../proofline/scheduling/banks.py) supplies the ordered
[layout catalog](../proofline/config/data/layout.json), maps the selected
index back to its label and renders hints with the original dimensions.
When a physical allocation or a candidate padded stride exceeds 64-bit
addressing, the adapter preserves a full period of warp origins and the
tail residue using a common period for the competing bit permutations.
[Symbolic extent scenarios](../tests/scheduling/test_bank_repair.py)
exercise the resulting byte counts around and beyond the word boundary.
GEMM scheduling uses a separate aligned-block preference: its preferred
layout is a launch policy, not the general diagnostic minimum.

## From physical views to a graph decision

The [layout study](../cpp/include/proofline/transformation/layout_study.hpp)
separates three questions. R describes a view and projects its legal vector
width and warp footprint. T decides which observed copies a change might
remove. The [Python adapter](../proofline/scheduling/layout_analyzer.py)
interns shape and stride tuples, submits the graph in one call, then
renders the decisions using the original tensor dimensions and node IDs.
An embedded C++ caller can use `layouts::Views::describe` to intern views
within a study, `layouts::inspect` on each primary input and
`layouts::analyze` on the resulting nodes. See the
[standalone study](../cpp/tests/transformation/layout_study.cpp).

For channels-last propagation the planner traverses **two graphs** from
the same convolutions. Rank-four, non-GEMM descendants identify potentially
affected normalizations. The stricter graph follows only shape-preserving
source edges. A `copy_(dst, src)` can be connected through its destination
without moving the convolution result. Traces provide sorted dependency
IDs for scheduling and ordered `input_parents` for operand roles. Source
attribution consults the latter when available, and requires the edge to
exist in the former. Older records with just a parent list retain their
positional convention. Each traversal visits a node at most once.

Attention credits a matching rank-four materialization only with explicit
Q/K/V provenance and a direct edge. Unknown roles appear separately;
an explicit occurrence wins regardless of consumer order. The study keeps
copy risks, charged traffic and conditional savings distinct. This matches
the distinction between [PyTorch channels-last propagation](https://docs.pytorch.org/tutorials/intermediate/memory_format_tutorial.html)
and a global [layout assignment problem](https://arxiv.org/abs/2608.21555):
local copy elimination can introduce another conversion downstream.

For symbolic values beyond a signed word the adapter preserves exact
identities and layout class. It reduces large magnitudes only for access
calculations, keeping sign, a full warp of elements and residues modulo
the common vector, 16-byte and sector periods. Thus distinct shapes with
identical alignment stay distinct in the graph. The
[integration examples](../tests/scheduling/test_layout_study.py) exercise
both source orders and a symbolic width larger than 2⁸⁴.

## Change policy without recompiling

For example, an embedded backend may forbid XOR address manipulation while
supporting ordinary row padding. Place this override in `proofline.toml`:

```toml
[catalogs.layout.shared_memory]
swizzles = []
high_conflict_way = 16
```

With this policy, `analyze_smem_bank_conflicts(32, 32, 4)` still reports the
32-way column conflict and a verified one-element pad, but has no XOR suggestion.
To offer one candidate instead, use `swizzles = [["transpose", 5, 2, 5]]`.
Each tuple is a display label followed by the CuTe bit count, base bit and
positive-direction source shift. The shift must be at least the bit count.
The default catalog orders hardware-style swizzles before generic XOR variants.

- `max_vector_bytes` bounds per-lane shared-memory access width.
- `alignment_bytes` controls the GEMM alignment target.
- `phase_lane_bytes` determines how many lanes can issue in the same phase:
  for a 32-lane warp and a 4-byte budget per lane, an 8-byte load uses two
  phases of 16 lanes. Phase widths never fall below one lane.
- `high_conflict_way` is the high-severity cutoff. `min_operand_bytes` and
  `sector_amplification` govern layout warnings on graph operands.

The [global access adapter](../proofline/scheduling/access.py) retains the
distinction between missing metadata, zero-size tensors, scalar loads, and
vector tails. For the standard access model, integral nonzero strides produce
disjoint lane intervals and a zero stride produces one broadcast interval.
The native kernel counts the union of touched sectors by grouping lane offsets
with the same residue; adjacent disjoint lane intervals can share at most one
sector. For shared memory, accesses to the same bank **and** word broadcast.
Translating a warp by a common multiple of the bank cycle and swizzle period
preserves the bank signature, so scanning one period covers all full warps.
A repeated partial warp is a prefix and cannot increase the maximum. These are
ordinary load/store calculations, not lane mappings for matrix instructions.
See the [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
and [CuTe bit mapping](https://github.com/NVIDIA/cutlass/blob/main/include/cute/swizzle.hpp).

## CPU cost of planning

### Graph studies vs. `6b2409a`

2026-12-22, CPython 3.13.5, Linux x86-64 KVM, GCC 14.2 incremental
candidate (`-O1 -DNDEBUG`), release reference. The same captured FP32
graphs and H100 profile were loaded into two separate processes pinned
to CPU 5. After one warmup, each pair alternated process order for 40
complete calls per side with the cyclic GC disabled. Times are medians
of 13 process-CPU samples in microseconds per call; speed ratios are
medians of paired ratios. Other build jobs were active on the host.

| Pretraced model | Reference | Native study + adapter | Paired speed ratio |
|---|---:|---:|---:|
| 25 nodes: 8 × Conv2d(64,64,3,padding=1), GroupNorm(8,64), SiLU, then permute to NHWC and contiguous; input (2,64,56,56) | 1496 | 692 | 2.25× |
| 24 nodes: 8 × transpose(1,2), contiguous, self-SDPA, transpose back, residual add; input (4,128,16,64) | 1565 | 634 | 2.08× |

Across 906 complete graph comparisons (seed 631452; missing fields,
reordered nodes, duplicate consumers, large symbolic offsets, H100,
MI300X and Apple M4) and 222 threshold and stride boundary examples,
the serialized reports or error details matched after JSON key sorting.
The ordered-copy regression above exercises a separate correction to source
attribution when dependency and operand order disagree.

### Single queries vs. `29fd769`

2026-12-22, Linux x86-64 QEMU guest, CPython 3.13.5, one pinned logical CPU.
Median of seven `timeit.repeat` samples after one warm-up, comparing commit
`29fd769` to the CMake release extension in the same checkout environment.
These numbers measure host model evaluation, not predicted device latency.

| Workload | Original | Native + Python |
|---|---:|---:|
| Five shared-memory repairs, cache cleared for each batch | 337.08 ms | 4.65 ms |
| One coalescing report, 128 FP32 elements, unit stride, four per lane | 32.23 µs | 9.28 µs |
| One vector report, BF16 shape (128, 256), strides (256, 1) | 8.44 µs | 6.44 µs |

For the last two rows each sample contained 5,000 calls. The first row used
one call per tile with `(rows, cols, elem_bytes, vec_bytes)` equal to
`(32,32,4,4)`, `(64,128,2,16)`, `(64,4,4,4)`, `(32,64,4,8)`,
`(128,128,2,2)`; all used column accesses and the default GPU.
The [executable checks](../tests/scheduling/test_layout_native.py) cover
broadcasts, negative strides, giant symbolic extents, policy scoping and
allocation closure.
