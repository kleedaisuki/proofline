"""Translate the persisted winner to and from the native decision boundary."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from proofline._native import autoloop as loop
from proofline._utils import opt_finite_nonneg as _opt_finite_nonneg
from proofline.experiments.optimization.runtime import (
    _normalize_bound_label,
    _sanitize_json,
    as_mapping,
)


def read_incumbent(state: Mapping[str, Any]) -> tuple[loop.Incumbent, object]:
    """Prefer raw session measurements; retain the display interval for the report."""
    best_rec: Mapping[str, Any] = state["best_candidate"]
    cur_best_sp: float = float(
        best_rec.get("speedup_vs_baseline_x_raw", best_rec.get("speedup_vs_baseline_x"))
        or 1.0
    )
    best_ci: object = best_rec.get("speedup_ci95_x_raw", best_rec.get("speedup_ci95_x"))
    best_ci_hi: float = (
        float(best_ci[1])
        if isinstance(best_ci, list)
        and len(best_ci) == 2
        and isinstance(best_ci[1], (int, float))
        else cur_best_sp
    )
    incumbent: loop.Incumbent = loop.Incumbent(
        _opt_finite_nonneg(
            state["baseline"].get(
                "measured_median_us_raw", state["baseline"].get("measured_median_us")
            )
        ),
        bool(best_rec.get("is_baseline", best_rec.get("evidence_tier") == "BASELINE")),
        cur_best_sp,
        best_ci_hi,
        _opt_finite_nonneg(
            best_rec.get("measured_median_us_raw", best_rec.get("measured_median_us"))
        ),
    )
    return incumbent, best_ci


def project_winner(
    cand_analysis: Mapping[str, Any] | None,
    cand_opt_plan: Mapping[str, Any] | None,
    cand_est_us: float | None,
    cand_bound: str,
    *,
    eval_mode: bool,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Persist just the evidence reused by diagnosis after a restart."""
    saved_an: dict[str, Any] | None = None
    opt_bsum: Mapping[str, object] = as_mapping(
        as_mapping(cand_opt_plan).get("bounds_summary_us")
    )
    forward_floor: float | None = _opt_finite_nonneg(opt_bsum.get("T_abs_floor_fwd_us"))
    if eval_mode and not forward_floor:
        forward_floor = _opt_finite_nonneg(
            opt_bsum.get("T_abs_floor_us")
        ) or _opt_finite_nonneg(opt_bsum.get("abs_floor_us"))
    absolute_floor: float | None = _opt_finite_nonneg(opt_bsum.get("T_abs_floor_us"))
    if isinstance(cand_analysis, Mapping):
        saved_an = {
            "T_stage_fwd_us": _opt_finite_nonneg(cand_analysis.get("T_stage_fwd_us")),
            "T_stage_train_us": _opt_finite_nonneg(
                cand_analysis.get("T_stage_train_us")
            ),
            "T_eager_us": _opt_finite_nonneg(cand_analysis.get("T_eager_us")),
            "T_eager_train_us": (
                _opt_finite_nonneg(cand_analysis.get("T_eager_train_us"))
                or _opt_finite_nonneg(opt_bsum.get("T_eager_train_us"))
            ),
            "T_abs_floor_fwd_us": _opt_finite_nonneg(
                cand_analysis.get("T_abs_floor_fwd_us")
            )
            or forward_floor,
            "T_abs_floor_us": _opt_finite_nonneg(cand_analysis.get("T_abs_floor_us"))
            or absolute_floor,
            "bound": _normalize_bound_label(
                cand_analysis.get("binding") or cand_analysis.get("bound")
            ),
        }
    elif cand_est_us is not None and cand_est_us > 0.0:
        saved_an = {
            ("T_stage_fwd_us" if eval_mode else "T_stage_train_us"): cand_est_us,
            "T_abs_floor_fwd_us": forward_floor,
            "T_abs_floor_us": absolute_floor,
            "bound": cand_bound,
        }
    saved_opt: dict[str, Any] | None = None
    if isinstance(cand_opt_plan, Mapping):
        saved_opt = _sanitize_json(
            {
                "bounds_summary_us": dict(opt_bsum),
                "layout_analysis": cand_opt_plan.get("layout_analysis") or {},
                "counterfactual_plans": cand_opt_plan.get("counterfactual_plans") or [],
                "kernel_schedules": [
                    {
                        "target": ks.get("target"),
                        "best_schedule": ks.get("best_schedule"),
                    }
                    for ks in (cand_opt_plan.get("kernel_schedules") or [])
                    if isinstance(ks, Mapping)
                ],
            }
        )
    return saved_an, saved_opt
