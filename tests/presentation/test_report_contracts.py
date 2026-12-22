"""Partial traces and assumed-but-complete traces have distinct user experiences."""

from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
from proofline.reporting import diff_reports, format_diff_markdown, render_html_report

from proofline.config import ConfigError, use_config


@pytest.mark.parametrize("side", ("baseline", "candidate"))
@pytest.mark.parametrize("limit", (None, 5))
def test_prefix_is_diagnostic_not_a_latency(side: str, limit: float | None, tmp_path: Path) -> None:
    good: dict[str, Any] = {"T_stage_fwd_us": 25.4, "W_GFLOP": 2.15}
    partial: dict[str, Any] = {
        "ok": False,
        "error": "aten::unique_dim <missing meta>",
        "T_stage_fwd_us": 1.39,
        "W_GFLOP": 0.000524,
    }
    a, b = (partial, good) if side == "baseline" else (good, partial)
    diff: dict[str, Any] = diff_reports(a, b, max_regression_pct=limit, primary_metric="W_GFLOP")
    assert diff["gate_status"] == "UNEVALUABLE_INCOMPLETE_TRACE"
    assert not diff["gate_passed"] and diff["trace_errors"] == {side: partial["error"]}
    assert diff["metrics"] == [] and diff["primary_regression_pct_raw"] is None
    markdown: str = format_diff_markdown(json.loads(json.dumps(diff)))
    assert f"Incomplete {side} trace" in markdown and "aten::unique_dim" in markdown
    assert "94.52" not in markdown and "PASS" not in markdown
    path: Path = tmp_path / "report.html"
    for payload in (partial, diff, {**b, **diff}):
        html: str = render_html_report(payload, out_path=path)
        assert path.read_text(encoding="utf-8") == html
        assert "&lt;missing meta&gt;" in html and "Incomplete" in html
        assert "renderRoofline" not in html and "T_stage_fwd" not in html


def test_dynamic_assumptions_are_visible_but_comparable() -> None:
    complete: dict[str, Any] = {
        "ok": True,
        "trace_status": "complete",
        "dynamic_ops_used": {"item_scalar": 1},
        "runtime_caveats": ["Assumed item_scalar=1"],
        "T_stage_fwd_us": 1.25,
    }
    diff: dict[str, Any] = diff_reports(complete, complete, max_regression_pct=0.0)
    assert diff["gate_passed"] and diff["primary_regression_pct"] == 0.0
    assert format_diff_markdown(diff).count("Assumed item_scalar=1") == 1
    assert "Assumed item_scalar=1" in render_html_report(complete)
    incomplete: dict[str, Any] = diff_reports(
        {**complete, "trace_status": "partial"}, {**complete, "trace_error": "missing operator"}
    )
    assert set(incomplete["trace_errors"]) == {"baseline", "candidate"}


def test_gate_policy_uses_exact_custom_metric_and_restores_defaults() -> None:
    before: dict[str, Any] = {"tokens": 2**53 + 1, "T_stage_fwd_us": 2}
    after: dict[str, Any] = {"tokens": 2**53, "T_stage_fwd_us": 1}
    policy: dict[str, Any] = {
        "T_stage_fwd_us": {"priority": 0},
        "tokens": {"extends": "decode_tokens_per_sec", "label": "Throughput", "priority": 1},
    }
    with use_config({"catalogs": {"metrics": policy}}):
        comparison: dict[str, Any] = diff_reports(before, after, max_regression_pct=0)
        assert comparison["primary_metric"] == "tokens"
        assert not comparison["gate_passed"]
        assert comparison["primary_regression_exact_cmp"] == ">"
        assert "Throughput" in format_diff_markdown(comparison)
        dropped: dict[str, Any] = diff_reports(before, {"T_stage_fwd_us": 1}, max_regression_pct=0)
        assert dropped["gate_status"] == "UNEVALUABLE_MISSING_PRIMARY_METRIC"
    assert diff_reports(before, after, max_regression_pct=0)["gate_passed"]
    with (
        use_config({"catalogs": {"metrics": {"tokens": {"extends": "W_GFLOP", "priority": -1}}}}),
        pytest.raises(ConfigError, match="metrics.tokens.*priority"),
    ):
        diff_reports(before, after)


def test_offline_cluster_chart_embeds_valid_data() -> None:
    from proofline import render_cluster_html_report

    payload: dict[str, Any] = {
        "kind": "cluster_latency_numbers",
        "entries": [{"label": "GPU </script> 'L2'", "latency_ns": 10.0, "latency_human": "10 ns"}],
    }
    page: str = render_cluster_html_report(payload)
    data: dict[str, Any] = json.loads(page.split("const DATA = ", 1)[1].split(";\n", 1)[0])
    assert data["is_log"] is True
    assert data["items"][0]["label"] == payload["entries"][0]["label"]
    assert page.count("</script>") == 1


@pytest.mark.parametrize(
    ("baseline", "candidate", "limit"),
    [
        (100, math.nextafter(105.0, math.inf), 5),
        (2**64 - 1, 2**64, 0),
        (2**512 + 1, 2.0**512, 0),
        pytest.param(2**15000, 2**15000 + 1, 0, id="oversized-counter"),
        (math.ulp(0.0), 2 * math.ulp(0.0), 100),
        (1.0, math.ulp(0.0), -100),
        (1.0, 0.0, -100),
    ],
)
def test_gate_replays_exact_metric_boundaries(
    baseline: float, candidate: float, limit: float
) -> None:
    report: dict[str, Any] = diff_reports(
        {"T_stage_fwd_us": baseline},
        {"T_stage_fwd_us": candidate},
        max_regression_pct=limit,
    )
    change: Fraction = 100 * (Fraction(candidate) - Fraction(baseline)) / Fraction(baseline)
    assert report["gate_passed"] == (change <= limit)
    assert report["primary_regression_pct_raw"] == float(change)
    assert report["primary_regression_exact_cmp"] == (
        "<" if change < limit else "=" if change == limit else ">"
    )


def test_label_collision_keeps_requested_metric_and_unbounded_priority() -> None:
    aliases: dict[str, Any] = {
        "slow": {"extends": "W_GFLOP", "priority": 2**90},
        "fast": {"extends": "W_GFLOP", "priority": 2**90 - 1},
    }
    with use_config({"catalogs": {"metrics": aliases}}):
        comparison: dict[str, Any] = diff_reports(
            {"slow": 100, "fast": 10},
            {"slow": 90, "fast": 100},
            max_regression_pct=5,
        )
        assert comparison["primary_metric"] == "fast"
        assert not comparison["gate_passed"]
        assert [row["key"] for row in comparison["metrics"]] == ["fast"]
