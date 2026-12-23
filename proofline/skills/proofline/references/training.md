# Reduce saved activations under a training budget

For static files, see `proofline skill source` and use
`source optimize --training --objective memory` or `--memory-budget 150KiB`.
That command budgets extra device storage; bare sizes are bytes.

For a live factory with a validation harness, choose `compile --mode training`.
Target the file defining the stack. For example, given a `Net` class in
`model.py` whose `forward` repeatedly applies four unary blocks:

```sh
proofline compile model.py:Net --input 64,32 --gpu h100 --dtype fp32 \
  --mode training --objective training-throughput --memory-budget 150KB \
  --output train_impl --json
python train_impl/validation.py --device cpu
```

Use the actual retained-activation allowance. `150KB` means 150,000
bytes; `KiB` uses 1,024; a bare number means decimal MB. The planner
minimizes estimated recomputation subject to that budget. For minimum
retained bytes choose `--objective memory`.

Find the `activation_checkpoint` decision. Inspect `feasible`,
`block_indices`, `saved_bytes_before`, `saved_bytes_after` and
`extra_forward_seconds`. When the request is infeasible, report
`minimum_candidate_bytes` and the retained original path. Stateful
blocks and observable effects can limit eligible replacements.

Replay with matching and changed shapes, training and evaluation. Use
`proofline skill replay` for input gradients, weights and optimizer
state. Confirm `backward_executed` for the training run. Saved activation
bytes exclude parameters, optimizer memory and allocator overhead.
Measure total device peak separately. For a graph-level budget analysis
without editing files see `proofline skill blueprint`.
