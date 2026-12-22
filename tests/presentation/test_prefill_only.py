"""Decode placeholders do not describe an input-only request."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from proofline import (
    LLMConfig,
    diff_reports,
    emit_launch_configs,
    format_diff_markdown,
    render_html_report,
)

_STATUS: str = "not_applicable_prefill_only"


@pytest.mark.parametrize("table", ("economics", "sweep"))
def test_fit_charts_show_applicable_input_economics(table: str) -> None:
    plan: dict[str, Any] = {
        "gen_len": 0,
        "output_metrics_status": _STATUS,
        "device": "H200",
        "quant_label": "BF16",
        "meets_slo": True,
        "recommended_mode": "prefill_only",
        "best_prefill_ms": 8,
        "best_input_tok_per_s": 321,
        "best_usd_per_1m_input_tokens": 0.125,
        "best_output_tok_per_s": 0.0,
        "best_usd_per_1m_output_tokens": 0.0,
    }
    page: str = render_html_report({**plan, table: [plan]})
    assert "Prefill only" in page and "TTFT (ms)" in page
    assert "Input (tok/s)" in page and "$/1M input tok" in page
    assert "best_input_tok_per_s" in page and "best_usd_per_1m_input_tokens" in page
    assert "321" in page and "0.125" in page
    assert "TPOT" not in page and "out tok" not in page and "Decode" not in page
    assert "best_output_tok_per_s" not in page
    assert "best_usd_per_1m_output_tokens" not in page
    assert "TTFT_ms" not in plan
    failed: dict[str, Any] = {**plan, "meets_slo": False, "best_prefill_ms": 0.0}
    assert "$/1M input tok" not in render_html_report(failed)


def test_prefill_only_comparison_uses_ttft_not_synthetic_tpot() -> None:
    baseline: dict[str, Any] = {
        "gen_len": 0,
        "TTFT_ms": 10.0,
        "TPOT_mean_ms": 0,
        "decode_tokens_per_sec": 0,
        "TPOT_mean_ms_raw": 0.0,
        "prefill_bound_by": "compute",
        "decode_bound_by": "memory",
        "input_tokens_per_sec": 750,
    }
    candidate: dict[str, Any] = {**baseline, "TTFT_ms": 12.0}
    diff: dict[str, Any] = diff_reports(baseline, candidate, max_regression_pct=5.0)
    assert diff["primary_metric"] == "TTFT_ms" and diff["primary_regression_pct"] == 20
    assert not diff["gate_passed"] and diff["binding_a"] == "compute"
    assert "Decode" not in format_diff_markdown(diff)
    assert not diff_reports(
        baseline, candidate, primary_metric="TPOT_mean_ms", max_regression_pct=5
    )["gate_passed"]
    assert "750" in render_html_report(candidate)
    assert "TPOT" not in render_html_report(candidate)
    # GGUF and SLO transport formats expose the same prefill latency in different units.
    gguf: dict[str, Any] = {"output_metrics_status": _STATUS, "TTFT_floor_s": 0.01}
    slo: dict[str, Any] = {"output_metrics_status": _STATUS, "best_prefill_ms": 10.0}
    assert diff_reports(gguf, slo, max_regression_pct=0.0)["gate_passed"]
    complete: dict[str, Any] = {**baseline, "gen_len": 1}
    assert diff_reports(complete, complete)["primary_metric"] == "TPOT_mean_ms"


def test_prefill_only_offload_note_preserves_capacity_only() -> None:
    plan: dict[str, Any] = {"fits_vram": False, "output_metrics_status": _STATUS}
    offload: dict[str, Any] = {
        "fits_tiered_vram_plus_host": True,
        "host_offloaded_expert_layers": 1,
        "pinned_backbone_and_kv_GiB": 2.5,
        "routed_expert_pool_GiB": 8.0,
        "ceiling_cpu_expert_hybrid_tok_per_s": 0.0,
    }
    cfg: LLMConfig = LLMConfig(n_routed_experts=4, top_k=2)
    launch: dict[str, Any] = emit_launch_configs(
        cfg, "h100", slo_report=plan, offload_report=offload, gen_len=0
    )
    note: str = launch["notes"][0]
    assert "2.5 GiB" in note and "8.0 GiB" in note and "tok/s" not in note


def test_real_prefill_serving_html_and_diff(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from proofline.cli import main

    page: Path = tmp_path / "prefill.html"
    common: list[str] = ["--gpu", "h100", "--gen-len", "0", "--html", str(page), "--json"]
    main(["fit", "llama3-8b", "--compare-gpus", "h100,h200", *common])
    plan: dict[str, Any] = json.loads(capsys.readouterr().out)
    html: str = page.read_text(encoding="utf-8")
    assert plan["best_input_tok_per_s"] > 0 and plan["best_output_tok_per_s"] == 0
    assert "best_input_tok_per_s" in html and "best_usd_per_1m_input_tokens" in html
    assert "TPOT" not in html and "$/1M out tok" not in html

    main(["diff", "llama3-8b", "llama3-8b", "--fail-on-regression", "0", *common])
    result: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert result["gate_passed"] and result["primary_metric"] == "TTFT_ms"
    assert "Decode TPOT" not in page.read_text(encoding="utf-8")
