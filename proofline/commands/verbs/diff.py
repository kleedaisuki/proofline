"""Compare like-for-like checks; a partial trace cannot pass a regression gate."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from dataclasses import replace

from proofline.commands.application import (
    CheckRequest,
    Comparison,
    _suppress_faketensor_logs,
    diff,
)
from proofline.commands.options import CommandParser


def _cmd_diff(argv: list[str]) -> None:
    from proofline.presentation.reporting import (
        format_diff_markdown,
        render_html_report,
    )

    p = CommandParser(
        section="diff",
        prog="proofline diff",
        description="Compare two models or GPUs and optionally fail CI on latency regressions.",
    )
    p.add_target("target_a", help="Baseline target or @recipe")
    p.add_target("target_b", help="Candidate target or @recipe")
    p.add_argument("--input", setting="input")
    p.add_argument("--gpu", setting="gpu")
    p.add_argument("--gpu-b", setting="gpu_b", help="Optional second GPU to compare hardware A vs B")
    p.add_argument("--dtype", setting="dtype")
    p.add_argument("--prompt-len", type=int, setting="prompt_len")
    p.add_argument("--gen-len", type=int, setting="gen_len", help="Output tokens; 0 compares prefill only")
    p.add_argument("--batch-size", type=int, setting="batch_size")
    p.add_argument("--quant", setting="quant")
    p.add_argument("--fail-on-regression", type=float, setting="fail_on_regression", metavar="PCT")
    p.add_argument("--markdown", action="store_true")
    p.add_argument("--online", action="store_true")
    p.add_argument("--html", default=None)
    p.add_argument("--json", action="store_true")
    a: argparse.Namespace = p.parse_args(argv)

    baseline: CheckRequest = CheckRequest(
        target=a.target_a,
        gpu=a.gpu,
        input_spec=a.input,
        dtype=a.dtype,
        prompt_len=a.prompt_len,
        gen_len=a.gen_len,
        batch_size=a.batch_size,
        quant=a.quant,
        online=a.online,
    )
    candidate: CheckRequest = replace(baseline, target=a.target_b, gpu=a.gpu_b or a.gpu)
    with (
        contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext(),
        _suppress_faketensor_logs(),
    ):
        result: Comparison = diff(
            baseline, candidate, max_regression_pct=a.fail_on_regression, include_gpu=bool(a.gpu_b)
        )
        d = result.report
        la, lb = d["label_a"], d["label_b"]
        if a.html:
            render_html_report(
                {**result.candidate.payload(stages=True), **d},
                out_path=a.html,
                title=f"Proofline Diff — {la} vs {lb}",
                peak_tflops=result.candidate.peak_tflops(candidate),
                bw_gbs=result.candidate.gpu.BW / 1e9,
            )

    if a.json:
        print(json.dumps(d, indent=2, ensure_ascii=False, allow_nan=False))
    elif a.markdown:
        print(format_diff_markdown(d), end="")
    else:
        print(f"[Diff] {la} vs {lb} | gate={'PASS' if d['gate_passed'] else 'FAIL'}")
        if not d["gate_passed"]:
            print(f"  Status: {d['gate_status']}")
        print("%-24s %12s %12s %10s" % ("Metric", "Baseline", "Candidate", "Delta"))
        print("-" * 62)
        for r in d["metrics"]:
            dp_txt = f"{r['delta_pct']:+9.2f}%" if r.get("delta_pct") is not None else "   n/a(0b)"
            print(
                "%-24s %12.3g %12.3g %10s"
                % (f"{r['metric']} ({r['unit']})", r["baseline"], r["candidate"], dp_txt)
            )
        for note in d["runtime_caveats"]:
            print(f"  Note: {note}")

    if not d["gate_passed"]:
        raise SystemExit(1)
