"""Pairwise metric comparison and exact regression thresholds."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from proofline.config import Catalog
from proofline.graph.trace import report_error
from proofline.presentation._numbers import (
    _encode_json_safe_int,
    _exact_finite_fraction,
    _exact_nonneg_fraction,
    _finite_nonneg_float,
    _format_exact_frac_str,
    _format_safe_int,
    _fraction_to_decimal,
    _safe_cell_str,
    _sanitize_html_json,
)
from proofline.presentation.workload import applicable_metrics, prefill_only


@dataclass(frozen=True)
class _Metric:
    key: str
    label: str
    unit: str
    higher_is_better: bool
    priority: int

    def source(self, report: Mapping[str, Any]) -> str:
        # A corrupt raw input must not be masked by a rounded display value.
        raw: str = f"{self.key}_raw"
        return raw if raw in report else self.key


def _decode_metric(key: str, row: Mapping[str, Any]) -> _Metric:
    metric: _Metric = _Metric(key=key, **row)
    if not isinstance(metric.label, str) or not metric.label.strip():
        raise ValueError("metric label must be a nonempty string")
    if not isinstance(metric.unit, str) or not isinstance(metric.higher_is_better, bool):
        raise ValueError("expected string unit and boolean higher_is_better")
    if type(metric.priority) is not int or metric.priority < 0:
        raise ValueError("metric priority must be a nonnegative integer")
    return metric


_METRICS: Catalog[_Metric] = Catalog("metrics", _decode_metric)


def _display(value: int | float, encoded: Any, oversized: bool) -> Any:
    finite: float | None = _finite_nonneg_float(value)
    if finite is None:
        return _format_safe_int(value) if oversized and isinstance(value, int) else encoded
    return finite if abs(finite) < 1e-3 else round(finite, 4)


def _delta_parts(delta: Fraction) -> tuple[Any, Any, bool]:
    try:
        approximate: float = float(delta)
    except OverflowError:
        if delta.denominator == 1:
            raw, oversized = _encode_json_safe_int(delta.numerator)
            return (_format_safe_int(delta.numerator) if oversized else raw), raw, oversized
        return (
            f"{_fraction_to_decimal(delta, prec=24):.6e}",
            {"encoding": "exact_fraction", "value": _format_exact_frac_str(delta)},
            False,
        )
    raw, oversized = _encode_json_safe_int(
        delta.numerator if delta.denominator == 1 else approximate
    )
    return (approximate if abs(approximate) < 1e-3 else round(approximate, 4)), raw, oversized


@dataclass(frozen=True)
class _Comparison:
    metric: _Metric
    row: dict[str, Any]
    regression: Fraction | None


def _compare(metric: _Metric, a: Mapping[str, Any], b: Mapping[str, Any]) -> _Comparison | None:
    src_a: str = metric.source(a)
    src_b: str = metric.source(b)
    va: Any = a[src_a]
    vb: Any = b[src_b]
    base: Fraction | None = _exact_nonneg_fraction(va)
    candidate: Fraction | None = _exact_nonneg_fraction(vb)
    if base is None or candidate is None:
        return None

    delta: Fraction = candidate - base
    status: str = "ok"
    percentage: Fraction | None = None
    if base == 0 and candidate != 0:
        status = "zero_baseline"
    else:
        percentage = delta * 100 / base if base else Fraction(0)
        try:
            float(percentage)
        except OverflowError:
            percentage = None
            status = "nonfinite_derived_percentage"

    regression: Fraction | None = (
        -percentage if metric.higher_is_better and percentage is not None else percentage
    )
    base_raw, base_over = _encode_json_safe_int(va)
    cand_raw, cand_over = _encode_json_safe_int(vb)
    delta_disp, delta_raw, delta_over = _delta_parts(delta)
    oversized: list[str] = [
        name
        for name, flag in (
            ("baseline_raw", base_over),
            ("candidate_raw", cand_over),
            ("delta_raw", delta_over),
        )
        if flag
    ]
    row: dict[str, Any] = {
        "key": metric.key,
        "metric": metric.label,
        "unit": metric.unit,
        "source_key_baseline": src_a,
        "source_key_candidate": src_b,
        "baseline": _display(va, base_raw, base_over),
        "baseline_raw": base_raw,
        "candidate": _display(vb, cand_raw, cand_over),
        "candidate_raw": cand_raw,
        "delta": delta_disp,
        "delta_raw": delta_raw,
        "delta_pct": round(float(percentage), 2) if percentage is not None else None,
        "delta_pct_raw": float(percentage) if percentage is not None else None,
        "delta_pct_exact_fraction": _format_exact_frac_str(percentage)
        if percentage is not None
        else None,
        "regression_pct": round(float(regression), 2) if regression is not None else None,
        "regression_pct_raw": float(regression) if regression is not None else None,
        "higher_is_better": metric.higher_is_better,
        "derived_status": status,
    }
    if oversized:
        row.update(oversized_int_encoding="hex_int", oversized_int_fields=oversized)
    return _Comparison(metric, row, regression)


def _gate(
    limit: Fraction | None,
    primary: _Comparison | None,
    missing: bool,
    invalid: bool,
    incomplete: bool,
) -> tuple[bool, str]:
    if incomplete:
        return False, "UNEVALUABLE_INCOMPLETE_TRACE"
    if missing:
        reason: str = "MISSING_PRIMARY_METRIC"
    elif invalid:
        reason = "INVALID_PRIMARY_METRIC"
    elif primary is None:
        reason = "NO_COMPARABLE_METRICS"
    elif primary.regression is None:
        if primary.row["derived_status"] == "nonfinite_derived_percentage":
            reason = "NONFINITE_DERIVED_METRIC"
        else:
            reason = "ZERO_BASELINE_UNDEFINED" if limit is None else "ZERO_BASELINE"
    elif limit is None:
        return True, "NO_GATE"
    elif primary.regression <= limit:
        return True, "PASS"
    else:
        return False, "FAIL_REGRESSION_EXCEEDED"
    return (True, "NO_GATE_" + reason) if limit is None else (False, "UNEVALUABLE_" + reason)


def _caveats(*reports: Mapping[str, Any]) -> list[str]:
    notes: dict[str, None] = {}
    for report in reports:
        raw: Any = report.get("runtime_caveats")
        if isinstance(raw, list):
            for note in raw:
                if note is not None:
                    text: str = (
                        note
                        if isinstance(note, str)
                        else json.dumps(
                            _sanitize_html_json(note), sort_keys=True, ensure_ascii=False
                        )
                    )
                    notes[text] = None
    return list(notes)


def _binding(report: Mapping[str, Any]) -> str:
    if prefill_only(report):
        return _safe_cell_str(report.get("prefill_bound_by") or report.get("binding") or "")
    return _safe_cell_str(
        report.get("binding") or report.get("dominant_wall") or report.get("decode_bound_by") or ""
    )


def diff_reports(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    label_a: str | None = None,
    label_b: str | None = None,
    max_regression_pct: float | None = None,
    primary_metric: str | None = None,
) -> dict[str, Any]:
    """Compare complete reports. A failed trace is diagnostic evidence, never a latency."""
    limit: Fraction | None = _exact_finite_fraction(max_regression_pct)
    if max_regression_pct is not None:
        if limit is None:
            raise ValueError(
                f"max_regression_pct must be a finite number or None, got {max_regression_pct!r}"
            )
        try:
            float(limit)
        except OverflowError as exc:
            raise ValueError("max_regression_pct overflowed float") from exc

    errors: dict[str, str] = {}
    for side, report in (("baseline", baseline), ("candidate", candidate)):
        error: str | None = report_error(report)
        if error is not None:
            errors[side] = error

    baseline = applicable_metrics(baseline)
    candidate = applicable_metrics(candidate)
    comparisons: dict[str, _Comparison] = {}
    rejected: list[str] = []
    eligible: list[_Metric] = []
    # Exclude both sides before examining any prefix metrics. Neither an explicit
    # primary metric nor the absence of a budget should bypass this invariant.
    if not errors:
        for metric in _METRICS.values():
            if metric.source(baseline) not in baseline:
                continue
            present: bool = metric.source(candidate) in candidate
            # A gate anchors its choice to the baseline before rejecting invalid
            # values, so a candidate cannot pass by dropping an expensive metric.
            if present or limit is not None:
                eligible.append(metric)
            if present:
                result: _Comparison | None = _compare(metric, baseline, candidate)
                if result is None:
                    rejected.append(metric.key)
                else:
                    comparisons[metric.key] = result

    selected: str | None = primary_metric if isinstance(primary_metric, str) else None
    if primary_metric is None and eligible:
        selected = min(eligible, key=lambda spec: spec.priority or math.inf).key
    primary: _Comparison | None = comparisons.get(selected) if selected else None
    invalid: bool = selected in rejected
    missing: bool = (
        primary is None and not invalid and (primary_metric is not None or selected is not None)
    )
    passed, status = _gate(limit, primary, missing, invalid, bool(errors))

    # Multiple wire keys may share one label; the gate's key owns that label.
    seen: set[str] = {primary.metric.label} if primary else set()
    rows: list[dict[str, Any]] = []
    for item in comparisons.values():
        if item is primary or item.metric.label not in seen:
            rows.append(item.row)
            seen.add(item.metric.label)

    regression: Fraction | None = primary.regression if primary else None
    cmp: str | None = None
    if regression is not None and limit is not None:
        cmp = "<" if regression < limit else ("=" if regression == limit else ">")
    notes: list[str] = [f"Incomplete {side} trace: {message}" for side, message in errors.items()]
    notes.extend(_caveats(baseline, candidate))
    return {
        "label_a": _safe_cell_str(label_a or baseline.get("model") or "baseline"),
        "label_b": _safe_cell_str(label_b or candidate.get("model") or "candidate"),
        "device_a": _safe_cell_str(baseline.get("device", "")),
        "device_b": _safe_cell_str(candidate.get("device", "")),
        "binding_a": "" if errors else _binding(baseline),
        "binding_b": "" if errors else _binding(candidate),
        "primary_metric": selected if (primary or invalid or missing) and not errors else None,
        "primary_regression_pct": round(float(regression), 2) if regression is not None else None,
        "primary_regression_pct_raw": float(regression) if regression is not None else None,
        "primary_regression_exact_fraction": _format_exact_frac_str(regression)
        if regression is not None
        else None,
        "max_regression_exact_fraction": _format_exact_frac_str(limit)
        if limit is not None
        else None,
        "primary_regression_exact_cmp": cmp,
        "max_regression_pct": float(limit) if limit is not None else None,
        "gate_passed": passed,
        "gate_status": status,
        "rejected_invalid_metrics": rejected,
        "runtime_caveats": notes,
        "metrics": rows,
        **({"trace_errors": errors} if errors else {}),
    }
