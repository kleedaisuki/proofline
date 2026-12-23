# Choose a cheaper algorithm before tuning tiles

Use `discover` when the order or form of the computation can change. For
a contraction, supply an explicit output and a size for every index:

```bash
proofline discover einsum 'ab,bc,cd->ad' --dims a=2048,b=32,c=2048,d=32 --gpu h100 --dtype bf16 --json
```

Compare `left_to_right_baseline`, `flop_optimal_tree` and
`hardware_optimal_tree`. Read each tree's `steps`, `total_flops`,
`peak_intermediate_bytes` and `total_wall_us`. Contracting `bc,cd->bd`
first creates a 32x32 intermediate instead of 2048x2048. Here the work
drops 64x; `speedup_vs_lr_x` compares **modeled time**, which also
accounts for traffic and launch costs. Even a large FLOP saving can tie
on latency. Check the search scope: above the configured exact operand
limit the planner uses greedy selection.

Use `hbl_multilevel_bound` for communication limits. Read
`proofline skill schedule` to tile the chosen contraction steps. The
final product above has M=2048, N=32, K=32.

For algebraic expressions use `expr` or `egraph`; choose `--train-mode`
when weights change. For recurrences or streaming reductions inspect
`semiring` or `monoid`. Reassociation changes floating-point rounding:
check parity at the requested precision before adopting an alternative.
