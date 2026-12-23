# Inspect a Triton launch before benchmarking

Use the kernel symbol, not the model or the Python function that launches
it. Proofline imports the target to inspect its source; the module and its
dependencies must load on this host. The analysis itself runs on CPU.

For a JIT kernel `copy_kernel(x, y, n, BLOCK_SIZE: tl.constexpr)` in
`ops.py`, copying 1,000 elements at 256 elements per program takes four programs:

```bash
proofline lint-triton ops.py:copy_kernel --grid 4 --block BLOCK_SIZE=256 --gpu h100 --dtype fp32 --json
```

Reconstruct the actual launch. `--grid` counts programs per axis, e.g.
`16,8`; `--block` supplies tile metadata such as
`BLOCK_M=128,BLOCK_N=64,BLOCK_K=32`. Recompute the grid when varying a tile.

- Check `ast_counts` against the intended kernel. Inspect `warnings` by
  `code` and `severity` even on exit 0. For `TRITON-MASK`, check the last
  block: in this example 24 indices exceed the input. Masking the store
  alone still leaves the load exposed.
- `wave_efficiency` is a fill fraction across SM waves, distinct from
  resident warp occupancy. Compare `est_smem_kb` with `smem_limit_kb`;
  `binding` and `T_floor_us` describe a modeled limit in microseconds.

Read `symbolic_status` alongside `symbolic_findings`. For instruction-level
evidence use `proofline skill verify-ptx` with the compiled variant.
