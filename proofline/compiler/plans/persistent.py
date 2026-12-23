"""Translate legacy persistent-kernel reports to native scope and evidence records."""

from __future__ import annotations

from typing import Any

from proofline._native import persistence
from proofline._utils import opt_finite_nonneg
from proofline.compiler.plans.constraints import (
    _raw_first,
    _round_preserve_pos,
    read_speedup_claims,
)


def _claim(report: dict[str, Any], key: str) -> persistence.PersistentClaim:
    claim: type[persistence.PersistentClaim] = persistence.PersistentClaim
    if key not in report:
        return claim.ABSENT
    raw: Any = report[key]
    if not isinstance(raw, bool):
        return claim.INVALID
    return claim.YES if raw else claim.NO


def read_persistent(report: Any) -> persistence.PersistentFacts:
    facts: persistence.PersistentFacts = persistence.PersistentFacts()
    if not isinstance(report, dict) or report.get("applicable") is not True:
        return facts
    facts.applicable = True
    stages: Any = report.get("n_stages")
    facts.multiple_stages = (
        isinstance(stages, int) and not isinstance(stages, bool) and stages >= 2
    )
    facts.work = _claim(report, "has_nonzero_work")
    facts.raw_feasible = _claim(report, "megakernel_feasible")
    facts.certified_feasible = _claim(report, "certified_megakernel_feasible")
    facts.certified_bounds = _claim(report, "certified_bounds_consistent")
    facts.certified_sequential = _claim(report, "certified_seq_bounds_consistent")

    def read(key: str) -> float | None:
        return opt_finite_nonneg(_raw_first(report, key + "_raw", key))

    facts.latency_us = read("t_megakernel_est_us")
    facts.sequential_us = read("t_seq_graph_us")
    facts.hbm_mb = read("hbm_megakernel_mb")
    facts.floor_us = read("t_abs_floor_us")
    if facts.floor_us is None:
        facts.invalid_floor = (
            "t_abs_floor_us_raw" in report or report.get("t_abs_floor_us") is not None
        )
        facts.null_display_floor = (
            not facts.invalid_floor and "t_abs_floor_us" in report
        )

    key: str = "certified_speedup_vs_seq_graph_x"
    facts.certified_ratio_declared = key in report or key + "_raw" in report
    facts.speedups = read_speedup_claims((report,), key, "est_speedup_vs_seq_graph_x")
    return facts


def evaluate_megakernel_certification(mk_raw: Any) -> dict[str, Any]:
    decision: persistence.PersistentDecision = persistence.certify_persistent(
        read_persistent(mk_raw)
    )
    return {
        "applicable": decision.applicable,
        "certified": decision.certified,
        "feasible": decision.structural,
        "bounds_consistent": decision.bounds,
        "seq_bounds_consistent": decision.sequential_bounds,
        "speedup_vs_seq_graph_x": decision.speedup,
        "t_seq_graph_us": decision.sequential_us,
        "t_megakernel_est_us": decision.latency_us,
        "t_abs_floor_us": decision.floor_us,
    }


def _display(value: float | None, digits: int = 3) -> float | None:
    return _round_preserve_pos(value, digits) if value is not None else None


def publish_persistent(
    report: dict[str, Any], decision: persistence.PersistentDecision
) -> dict[str, Any] | None:
    """Project one decision to the legacy report and its optional P4 annotations."""
    if not decision.applicable:
        return None

    from proofline.compiler.plans.presentation import _fmt_opt_num

    report["raw_est_speedup_vs_seq_graph_x"] = report.get("est_speedup_vs_seq_graph_x")
    report["upstream_t_abs_floor_us_raw"] = opt_finite_nonneg(
        _raw_first(report, "t_abs_floor_us_raw", "t_abs_floor_us")
    )
    report["has_nonzero_work"] = decision.has_work
    for key, value in (
        ("t_abs_floor_us", decision.floor_us),
        ("t_megakernel_est_us", decision.latency_us),
        ("t_seq_graph_us", decision.sequential_us),
    ):
        if value is not None:
            report[key + "_raw"] = value
            report[key] = _display(value)
    report["certified_megakernel_feasible"] = decision.certified
    report["certified_bounds_consistent"] = decision.bounds
    report["certified_seq_bounds_consistent"] = decision.sequential_bounds
    report["certified_speedup_vs_seq_graph_x"] = _display(decision.speedup)
    report["certified_speedup_vs_seq_graph_x_raw"] = decision.speedup
    report["est_speedup_vs_seq_graph_x"] = _display(decision.speedup, 2)
    if decision.speedup is None:
        report["est_speedup_vs_seq_eager_x"] = None
    if not decision.include:
        return None

    regime: str = str(report.get("regime") or "unknown")
    recoverable: float | None = opt_finite_nonneg(report.get("net_recoverable_us"))
    saved: float | None = opt_finite_nonneg(report.get("l2_handoff_saved_mb"))
    recovery: str = (
        f"~{_fmt_opt_num(recoverable, '.2f')} us" if recoverable is not None else "n/a"
    )
    handoff: str = f"~{_fmt_opt_num(saved, '.3f')} MB" if saved is not None else "n/a"
    return {
        "title": (
            f"Persistent Megakernel (cross-stage CTA queue + Store||Load overlap; regime={regime})"
            if decision.certified
            else f"Persistent Megakernel (INFEASIBLE: regime={regime})"
        ),
        "megakernel_regime": regime,
        "seq_graph_baseline_us": _display(decision.sequential_us),
        "seq_graph_baseline_us_raw": decision.sequential_us,
        "speedup_vs_seq_graph_x": _display(decision.speedup),
        "speedup_vs_seq_graph_x_raw": decision.speedup,
        "cost_model_note": (
            "Boundary-explicit persistent megakernel model (compare against seq_graph_baseline_us "
            "for apples-to-apples inter-kernel gain; P2 is an idealized zero-drain stage floor)"
        ),
        "changes": [
            (
                f"Collapse {report['n_stages']} stages ({report.get('n_dep_boundaries', 0)} dependent barriers) "
                "into 1 persistent kernel launch"
            ),
            f"Recover {recovery} inter-kernel boundary tax (L2 handoff saves {handoff} HBM)",
        ],
    }
