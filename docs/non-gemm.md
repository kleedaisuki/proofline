# Non-GEMM scheduling

The [editable catalog](../proofline/config/data/nongemm.json) defines the discrete search spaces and the cost assumptions. [Policy decoding](../proofline/scheduling/nongemm_policy.py) validates a family once in the current snapshot. The solver caches finished plans per snapshot, then returns detached reports. This matters when an application changes the architecture, row costs or bank model for an otherwise identical request.

## Add a row operation and restrict its launch domain

Save as `study.toml`:

```toml
[catalogs.nongemm.small_grid]
extends = "reduction"
threads = [128]
splits = [1]

[catalogs.nongemm.customnorm]
extends = "rmsnorm"
alu_per_element = 13
```

```bash
proofline --config study.toml schedule reduction --op customnorm --rows 4 --hidden 16384 --policy small_grid --gpu h100 --json
```

The report shows a 128-thread launch and 0.00085 GFLOP of ALU work (4 × 16,384 × 13). The same parameters are available as `op_kind="customnorm", policy="small_grid"` on `solve_fused_reduction_schedule` inside `with use_config("study.toml"):`. Omitting `--policy` selects the family row; overlay `[catalogs.nongemm.reduction]` to change it for all calls in scope.

The `row` family describes one of four dataflow contracts: normalized vectors, paired residual vectors, two-pass exponentials or online scalar loss. Choose an existing contract via inheritance, then set the ALU price, number of shared parameter vectors, and full-size vectors saved versus an unfused implementation. This models costs, not the numerical implementation of a new operation. The `attention` and `moe` rows independently define tile axes, stage and warp domains, register reserves, and cache assumptions. Array order breaks exact ties. The admission mechanism still enforces hardware limits.

## Native boundary

- [Attention](../proofline/scheduling/attention.py) enumerates legal layouts. [Task pricing](../proofline/scheduling/attention_cost.py) compares standard and paired causal order under the same wave model. The [kernel](../cpp/src/nongemm.cpp) inverts causal key thresholds to count shards in time proportional to the number of K tiles rather than enumerating the Q×K mask. [Periodic integer algebra](../proofline/scheduling/causal_tiles.py) handles very long sequences or products wider than 64 bits. Overlap uses the backend capability and the policy's exposed fraction. The rationale for treating scalar and tensor pipe overlap separately is illustrated by [FlashAttention-3](https://arxiv.org/abs/2407.08608).
- [Grouped expert plans](../proofline/scheduling/moe.py) compute exact integer wave-slot work for each distinct expert count. The native kernel consumes a compact projection table and the original visit order for resource attribution. Only the work table is deduplicated; stage sums retain every expert. Load balancing is distinct from the descriptor cost of a physical [grouped GEMM](https://triton-lang.org/main/getting-started/tutorials/08-grouped-gemm.html).
- [Reductions](../proofline/scheduling/reduction.py) express a local stage and an optional merge. The kernel computes independent per-resource floors for long, tail and empty shards. It inverts the same [occupancy mechanism](../cpp/src/occupancy.cpp) used for admission to report persistent capacity. Scalar vector width is always legal, so its minimal shared-path register count suffices to find the largest feasible row.

## Measurement (2026-12-22)

CPU cost of planning, not GPU execution. Linux x86-64 QEMU virtual CPU, CPython 3.13.5, GCC 14 Release. Compared checkout `29fd769` to this migration on the same host. For each workload, warm once, then call the public Python API 25 times with distinct `target_name` strings (`test0` … `test24`) to miss the final plan cache. Median `time.process_time_ns()` delta, in milliseconds. Use `device="h100"`, BF16 and other defaults.

| Workload | 29fd769 | Native mechanisms + Python policies |
|---|---:|---:|
| Grouped MoE: 256 experts, 4,096 tokens, top-8, hidden 7,168, FFN 2,048 | 256.101 | 5.895 |
| Attention: batch 1, Q heads 32, KV heads 4, Q length 1, KV length 32,768, head dim 128 | 88.110 | 4.547 |
| Softmax: 4 rows, hidden 16,384 | 5.409 | 3.042 |

A separate differential run compared all fields of 192 reports as sorted-key JSON on H100, RTX 5090 measured, A100 and V100. For each device use `top_k=512` and the following matrix; reports matched byte-for-byte.

- Attention: batch 1, 32 Q / 4 KV heads, dimension 128, page size 24, both causal modes; (Q,K) = (1,4500), (4,127), (16,7), (23,34), (576,4096), (4096,256), (4097,4097), (2^105,2^105).
- Reduction: the five stock row operations on (rows,width) = (1,8192), (24,31690), (512,128), (100,65536).
- MoE: 1/8/64 experts × 3/211/4000/2^62 tokens, top-1, hidden 2176, FFN 2048.

The [invariant tests](../tests/scheduling/test_nongemm.py) check threshold inversion against explicit task construction, wide products, policy selection and cache isolation.
