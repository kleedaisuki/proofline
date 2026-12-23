"""Translate Python reports to native comparisons and render exact decisions."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from proofline._native import comparison as kernel
from proofline.config import Catalog, current_config
from proofline.graph.trace import report_error
from proofline.presentation._numbers import (
    _encode_json_safe_int,
    _exact_finite_fraction,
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
        raise TypeError("expected string unit and boolean higher_is_better")
    if type(metric.priority) is not int or metric.priority < 0:
        raise ValueError("metric priority must be a nonnegative integer")
    return metric


_METRICS: Catalog[_Metric] = Catalog("metrics", _decode_metric)


def _display(value: float, encoded: Any, oversized: bool) -> Any:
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
            return (
                (_format_safe_int(delta.numerator) if oversized else raw),
                raw,
                oversized,
            )
        return (
            f"{_fraction_to_decimal(delta, prec=24):.6e}",
            {"encoding": "exact_fraction", "value": _format_exact_frac_str(delta)},
            False,
        )
    raw, oversized = _encode_json_safe_int(
        delta.numerator if delta.denominator == 1 else approximate
    )
    return (
        (approximate if abs(approximate) < 1e-3 else round(approximate, 4)),
        raw,
        oversized,
    )


def _policy() -> tuple[tuple[_Metric, ...], kernel.Policy]:
    metrics: tuple[_Metric, ...] = tuple(_METRICS.values())
    # Compact arbitrary integer priorities into machine-sized ordinals. Only
    # definitions, never reports or configuration objects, survive a request.
    ranks: dict[int, int] = {
        priority: index
        for index, priority in enumerate(sorted({m.priority for m in metrics if m.priority}), 1)
    }
    return metrics, kernel.Policy(
        [(m.key, m.label, ranks.get(m.priority, 0), m.higher_is_better) for m in metrics]
    )


def _render_change(
    change: kernel.Change,
    metric: _Metric,
    a: Mapping[str, Any],
    b: Mapping[str, Any],
) -> dict[str, Any]:
    src_a: str = metric.source(a)
    src_b: str = metric.source(b)
    va: int | float = a[src_a]
    vb: int | float = b[src_b]
    delta: Fraction = change.delta
    percentage: Fraction | None = change.percent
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
        "derived_status": change.status,
    }
    if oversized:
        row.update(oversized_int_encoding="hex_int", oversized_int_fields=oversized)
    return row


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
                            _sanitize_html_json(note),
                            sort_keys=True,
                            ensure_ascii=False,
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
    metrics: tuple[_Metric, ...]
    policy: kernel.Policy
    if errors:
        metrics, policy = (), kernel.Policy([])
    else:
        metrics, policy = current_config().memoize(_policy)
    # A malformed explicit key is still an explicit selection. The empty
    # sentinel preserves the historical missing-key result for such reports.
    malformed: bool = primary_metric is not None and not isinstance(primary_metric, str)
    outcome: kernel.Result = policy.compare(
        baseline,
        candidate,
        max_regression_pct,
        "" if malformed else primary_metric,
        errors.get("baseline"),
        errors.get("candidate"),
    )
    rows: list[dict[str, Any]] = [
        _render_change(
            change,
            metrics[change.index],
            baseline,
            candidate,
        )
        for change in outcome.changes
    ]
    regression: Fraction | None = outcome.regression_pct
    cmp: str | None = (
        {-1: "<", 0: "=", 1: ">"}.get(outcome.ordering) if outcome.ordering is not None else None
    )
    notes: list[str] = [f"Incomplete {side} trace: {message}" for side, message in errors.items()]
    notes.extend(_caveats(baseline, candidate))
    return {
        "label_a": _safe_cell_str(label_a or baseline.get("model") or "baseline"),
        "label_b": _safe_cell_str(label_b or candidate.get("model") or "candidate"),
        "device_a": _safe_cell_str(baseline.get("device", "")),
        "device_b": _safe_cell_str(candidate.get("device", "")),
        "binding_a": "" if errors else _binding(baseline),
        "binding_b": "" if errors else _binding(candidate),
        "primary_metric": None if malformed else outcome.primary,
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
        "gate_passed": outcome.passed,
        "gate_status": outcome.status,
        "rejected_invalid_metrics": [metrics[index].key for index in outcome.rejected],
        "runtime_caveats": notes,
        "metrics": rows,
        **({"trace_errors": errors} if errors else {}),
    }
