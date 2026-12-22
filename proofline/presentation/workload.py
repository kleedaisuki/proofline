"""Applicable measurements in serving reports, independent of their wire placeholders."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def prefill_only(report: Mapping[str, Any]) -> bool:
    if report.get("gen_len") == 0 or report.get("recommended_mode") == "prefill_only":
        return True
    status: Any = report.get("output_metrics_status")
    if status is None:
        return False
    from proofline.serving.generation import PREFILL_ONLY

    return status == PREFILL_ONLY


_OUTPUT_FIELDS: frozenset[str] = frozenset(
    {
        "TPOT_mean_ms",
        "TPOT_first_ms",
        "TPOT_last_ms",
        "TPOT_ms",
        "TPOT_no_draft_floor_ms",
        "T_decode_total_ms",
        "decode_bound_by",
        "decode_tokens_per_sec",
        "no_draft_ceiling_tok_per_s",
        "output_tok_per_s",
        "best_output_tok_per_s",
        "usd_per_1m_output_tokens",
        "best_usd_per_1m_output_tokens",
        "ceiling_cpu_expert_hybrid_tok_per_s",
    }
)


def applicable_metrics(report: dict[str, Any]) -> dict[str, Any]:
    """Project input-only requests before charting or evaluating a regression gate.

    Legacy serving responses retain numeric zeros for unavailable decode metrics.
    Removing both the display and raw keys keeps them out of custom gates too.
    """
    if not prefill_only(report):
        return report
    view: dict[str, Any] = {
        key: value
        for key, value in report.items()
        if not isinstance(key, str) or key.removesuffix("_raw") not in _OUTPUT_FIELDS
    }
    if "TTFT_ms" not in view and "TTFT_ms_raw" not in view:
        if "best_prefill_ms" in view and view.get("meets_slo") is not False:
            view["TTFT_ms"] = view.get("best_prefill_ms_raw", view["best_prefill_ms"])
        elif "TTFT_floor_s" in view:
            seconds: Any = view.get("TTFT_floor_s_raw", view["TTFT_floor_s"])
            if type(seconds) in (float, int):
                view["TTFT_ms"] = seconds * 1000
    return view
