# Physical layout interpretation

The [native layout kernel](../cpp/include/proofline/layout.hpp) receives a physical tile,
a bank geometry and a bit permutation. It knows neither architecture names nor the
relative preference of padding versus XOR. [Python](../proofline/scheduling/banks.py)
requests the original measurement, searches padding in increasing storage order,
and tests the ordered swizzle candidates in the [layout catalog](../proofline/config/data/layout.json).
For a column repair, the worse of row and column accesses determines the score.
Equal scores retain the earlier candidate. Each candidate must preserve vector
contiguity, be an involution and fit the original allocation.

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
