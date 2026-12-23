# Verify exported behavior before timing it

Run from the original project root or pass `--original FILE` explicitly.
From a subdirectory, replay also recognizes an ancestor's matching source
revision inside the checkout. In this example
`out/` is the package from `proofline skill compile`. Use the same weights,
inputs, mode and precision for both models.

```sh
python out/validation.py --device cpu --output parity.json
python out/benchmark.py --device cpu --warmup 5 --rounds 20 --output timing.json
```

For a model branching on the input sum, test both signs at fixed shape:

```sh
python -c 'import torch; torch.save(torch.ones(256,16), "pos.pt"); torch.save(-torch.ones(256,16), "neg.pt")'
python out/validation.py --inputs pos.pt --device cpu --output pos.json
python out/validation.py --inputs neg.pt --device cpu --output neg.json
```

- Supply `--checkpoint weights.pt` for a real state dictionary.
  `--inputs` accepts a tensor, positional sequence, keyword dictionary,
  or `{"args": ..., "kwargs": ...}` saved with `torch.save`. For a
  patch, apply it in a separate clean checkout and pass `--original DIR
  --candidate PATCHED_DIR`. Patch-only scripts sit next to the diff.
- Match `plan_id`, inspect `validated` and `max_abs_error`. For training
  check `backward_executed`, gradients, state, RNG and next output.
  On mismatch isolate the first different field before timing.
- Use `--device cuda` on the target. Read `dispatch` to confirm the
  intended variant executed. Separate `first_call_us` from warm
  `measured.paired_speedup` and report `scope`. Add `--compiled-baseline`
  for comparison with `torch.compile`.
