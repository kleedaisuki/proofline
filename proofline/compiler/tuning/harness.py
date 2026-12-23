"""Harness for op_autoopt."""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from typing import Any

from proofline.compiler.forge.policy import harness_parameters
from proofline.config import effective_settings


def emit_operator_bench_harness(
    spec: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
    *,
    dtype: str | None = None,
    warmup: int | None = None,
    iters: int | None = None,
    l2_flush_mb: int | None = None,
    rtol: float | None = None,
    atol: float | None = None,
) -> str:
    """Emit a self-contained runnable Python benchmark + FP32 parity harness script.

    Runs warmup, L2 flush, interleaved paired timing (CUDA events when available,
    perf_counter on CPU), 95% bootstrap CI, and strict FP32 parity verification,
    printing a JSON trial log compatible with `OperatorOptSession.record_trial`.
    """
    options: dict[str, Any] = effective_settings("autoopt")
    dtype = options["dtype"] if dtype is None else dtype
    wu, it, l2_mb, rtol, atol = harness_parameters(
        warmup, iters, l2_flush_mb, rtol, atol
    )
    cand_ids = [
        str(c.get("candidate_id", f"cand_{i}")) for i, c in enumerate(candidates)
    ]

    code = (
        '"""Proofline AutoOpt Paired Benchmark & FP32 Parity Harness (L2-flushed, interleaved, 95% CI).\n'
        "Feed each JSON trial entry directly into `proofline autoopt record --state <session.json>`.\n"
        '"""\n'
        "import json\n"
        "import math\n"
        "import random\n"
        "import statistics\n"
        "import time\n"
        "import torch\n\n"
        f"OPERATOR_SPEC = {dict(spec)!r}\n"
        f"CANDIDATE_IDS = {cand_ids!r}\n"
        f"TARGET_DTYPE = {str(dtype)!r}\n\n"
        "def _bootstrap_ci95(samples, seed=0, n_boot=400):\n"
        "    if len(samples) < 2:\n"
        "        m = float(samples[0]) if samples else 0.0\n"
        "        return [m, m]\n"
        "    rng = random.Random(seed)\n"
        "    n = len(samples)\n"
        "    meds = sorted(statistics.median(samples[rng.randrange(n)] for _ in range(n)) for _ in range(n_boot))\n"
        "    return [round(meds[int(0.025 * n_boot)], 4), round(meds[int(0.975 * n_boot)], 4)]\n\n"
        "def benchmark_candidate(ref_fn, cand_fn, inputs, *, warmup="
        f"{wu}, iters={it}, l2_flush_mb={l2_mb}, rtol={rtol}, atol={atol}, trial_key=None):\n"
        '    """Run FP32 parity check + L2-flushed interleaved timing for one candidate."""\n'
        "    use_cuda = torch.cuda.is_available() and any(torch.is_tensor(x) and x.is_cuda for x in inputs)\n"
        "    cuda_dev = next((x.device for x in inputs if torch.is_tensor(x) and x.is_cuda), None)\n"
        "    with torch.no_grad():\n"
        "        y_ref = ref_fn(*inputs)\n"
        "        y_cand = cand_fn(*inputs)\n"
        "    if torch.is_tensor(y_ref) and torch.is_tensor(y_cand) and tuple(y_ref.shape) == tuple(y_cand.shape):\n"
        "        diff = (y_ref.float() - y_cand.float()).abs()\n"
        "        max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0\n"
        "        max_rel = float((diff / y_ref.float().abs().clamp(min=1e-8)).max().item()) if diff.numel() > 0 else 0.0\n"
        "        parity_ok = bool(torch.isfinite(y_cand).all().item() and torch.allclose(y_ref.float(), y_cand.float(), rtol=rtol, atol=atol))\n"
        "    else:\n"
        "        max_abs, max_rel, parity_ok = float('inf'), float('inf'), False\n"
        "    flush_buf = torch.empty(int(l2_flush_mb * 1024 * 1024 // 4), dtype=torch.int32, device=cuda_dev) if (use_cuda and cuda_dev is not None and l2_flush_mb > 0) else None\n"
        "    for _ in range(warmup):\n"
        "        ref_fn(*inputs)\n"
        "        cand_fn(*inputs)\n"
        "    if use_cuda:\n"
        "        torch.cuda.synchronize()\n"
        "    ref_us, cand_us = [], []\n"
        "    for i in range(iters):\n"
        "        order = ('ref', 'cand') if (i % 2 == 0) else ('cand', 'ref')\n"
        "        for tag in order:\n"
        "            if flush_buf is not None:\n"
        "                flush_buf.zero_()\n"
        "            if use_cuda:\n"
        "                ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)\n"
        "                ev0.record()\n"
        "                (ref_fn if tag == 'ref' else cand_fn)(*inputs)\n"
        "                ev1.record()\n"
        "                torch.cuda.synchronize()\n"
        "                dt_us = float(ev0.elapsed_time(ev1)) * 1000.0\n"
        "            else:\n"
        "                t0 = time.perf_counter()\n"
        "                (ref_fn if tag == 'ref' else cand_fn)(*inputs)\n"
        "                dt_us = (time.perf_counter() - t0) * 1e6\n"
        "            (ref_us if tag == 'ref' else cand_us).append(dt_us)\n"
        "    med_ref = float(statistics.median(ref_us))\n"
        "    med_cand = float(statistics.median(cand_us))\n"
        "    return {\n"
        "        **({'trial_key': trial_key} if trial_key is not None else {}),\n"
        "        'ref_median_us': round(med_ref, 4),\n"
        "        'measured_us': round(med_cand, 4),\n"
        "        'measured_ci95_us': _bootstrap_ci95(cand_us),\n"
        "        'speedup_vs_ref_x': round(med_ref / max(med_cand, 1e-9), 4),\n"
        "        'parity_passed': parity_ok,\n"
        "        'max_abs_diff': None if not math.isfinite(max_abs) else float(f'{max_abs:.4e}'),\n"
        "        'max_rel_diff': None if not math.isfinite(max_rel) else float(f'{max_rel:.4e}'),\n"
        "    }\n\n"
        "if __name__ == '__main__':\n"
        "    print(json.dumps({'spec': OPERATOR_SPEC, 'candidates': CANDIDATE_IDS, 'status': 'harness_ready'}, indent=2))\n"
    )
    ast.parse(code)
    return code
