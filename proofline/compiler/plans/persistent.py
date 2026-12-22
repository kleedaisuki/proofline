"""Certify the persistent candidate against the sequential baseline."""

from __future__ import annotations

import math
from typing import Any

from proofline._utils import opt_finite_nonneg as _opt_finite_nonneg
from proofline.compiler.plans.certification import evaluate_megakernel_certification
from proofline.compiler.plans.constraints import (
    _is_bounds_consistent,
    _matches_serialized_ratio,
    _megakernel_raw_feas_ok,
    _raw_first,
    _round_preserve_pos,
)
from proofline.compiler.plans.presentation import _fmt_opt_num
from proofline.compiler.plans.schedules import _DEPTH_RANK, Schedules


def append_persistent_candidate(
    raw_plans: list[dict[str, Any]],
    megakernel_rep: dict[str, Any],
    schedules: Schedules,
    *,
    phase_scope: str,
    include_backward: bool,
    eff_eval_mode: bool,
    effective_budget_active: bool,
    t_abs_floor_us: float,
    d_rank: int,
) -> None:
    # Single unified certification gate for P4 routed through `evaluate_megakernel_certification`
    if isinstance(megakernel_rep, dict) and megakernel_rep.get("applicable") is True:
        mk_n_stages = megakernel_rep.get("n_stages")
        mk_stages_valid = bool(isinstance(mk_n_stages, int) and not isinstance(mk_n_stages, bool) and mk_n_stages >= 2)
        up_has_full_cert = (
            isinstance(megakernel_rep.get("certified_megakernel_feasible"), bool)
            and isinstance(megakernel_rep.get("certified_bounds_consistent"), bool)
            and isinstance(megakernel_rep.get("certified_seq_bounds_consistent"), bool)
        )
        p4_raw_feas = _megakernel_raw_feas_ok(megakernel_rep, has_full_cert=up_has_full_cert)
        p4_us_opt = _opt_finite_nonneg(_raw_first(megakernel_rep, "t_megakernel_est_us_raw", "t_megakernel_est_us"))
        p4_seq_opt = _opt_finite_nonneg(_raw_first(megakernel_rep, "t_seq_graph_us_raw", "t_seq_graph_us"))
        p4_hbm_opt = _opt_finite_nonneg(_raw_first(megakernel_rep, "hbm_megakernel_mb_raw", "hbm_megakernel_mb"))

        # Preserve & verify ALL upstream certification AND legacy speedup fields BEFORE writing back!
        up_cert_keys = (
            "certified_megakernel_feasible",
            "certified_bounds_consistent",
            "certified_seq_bounds_consistent",
            "certified_speedup_vs_seq_graph_x",
            "certified_speedup_vs_seq_graph_x_raw",
        )
        up_has_any_cert = any(k in megakernel_rep for k in up_cert_keys)
        up_feas_ok = True
        up_bnds_ok = True
        up_seq_ok = True
        up_sp_ok = True
        up_sp_withheld = False
        _recomp_p4: float | None = None
        if p4_seq_opt is not None and p4_us_opt is not None and p4_seq_opt > 0.0 and p4_us_opt > 0.0:
            _r4 = p4_seq_opt / p4_us_opt
            if math.isfinite(_r4) and _r4 > 0.0:
                _recomp_p4 = _r4
        megakernel_rep["raw_est_speedup_vs_seq_graph_x"] = megakernel_rep.get("est_speedup_vs_seq_graph_x")
        # Independently audit legacy `est_speedup_vs_seq_graph_x` even when certified fields are absent
        if (
            "est_speedup_vs_seq_graph_x" in megakernel_rep
            and megakernel_rep.get("est_speedup_vs_seq_graph_x") is not None
        ):
            _leg_p4_v = _opt_finite_nonneg(megakernel_rep.get("est_speedup_vs_seq_graph_x"))
            if (
                _leg_p4_v is None
                or _recomp_p4 is None
                or not _matches_serialized_ratio(_leg_p4_v, _recomp_p4, is_raw=False, digits=2)
            ):
                up_sp_ok = False
        # Unconditionally verify ANY explicitly declared upstream physical floor (even without certified_* keys)
        up_mk_floor_raw_present = ("t_abs_floor_us_raw" in megakernel_rep) or (
            "t_abs_floor_us" in megakernel_rep and megakernel_rep.get("t_abs_floor_us") is not None
        )
        up_mk_floor_v = _opt_finite_nonneg(_raw_first(megakernel_rep, "t_abs_floor_us_raw", "t_abs_floor_us"))
        megakernel_rep["upstream_t_abs_floor_us_raw"] = up_mk_floor_v
        if up_mk_floor_raw_present:
            if up_mk_floor_v is None:
                up_bnds_ok = False
                up_seq_ok = False
            else:
                if p4_us_opt is None or not _is_bounds_consistent(
                    p4_us_opt, up_mk_floor_v, has_work=schedules.raw_dag_has_work
                ):
                    up_bnds_ok = False
                if p4_seq_opt is None or not _is_bounds_consistent(
                    p4_seq_opt, up_mk_floor_v, has_work=schedules.raw_dag_has_work
                ):
                    up_seq_ok = False
        if up_has_any_cert:
            # Evaluate upstream record with canonical floor injected only if absent so upstream contradictions are detected honestly
            up_probe = dict(megakernel_rep)
            if "t_abs_floor_us_raw" not in up_probe and "t_abs_floor_us" not in up_probe:
                up_probe["t_abs_floor_us_raw"] = t_abs_floor_us
            if "has_nonzero_work" not in up_probe:
                up_probe["has_nonzero_work"] = bool(schedules.raw_dag_has_work)
            up_ev = evaluate_megakernel_certification(up_probe)
            if (
                "certified_megakernel_feasible" in megakernel_rep
                and megakernel_rep.get("certified_megakernel_feasible") is not True
            ):
                up_feas_ok = False
            if (
                "certified_bounds_consistent" in megakernel_rep
                and megakernel_rep.get("certified_bounds_consistent") is not True
            ):
                up_bnds_ok = False
            if (
                "certified_seq_bounds_consistent" in megakernel_rep
                and megakernel_rep.get("certified_seq_bounds_consistent") is not True
            ):
                up_seq_ok = False
            if not up_ev["certified"]:
                up_feas_ok = False
            if not up_ev["bounds_consistent"]:
                up_bnds_ok = False
            if not up_ev["seq_bounds_consistent"]:
                up_seq_ok = False
            if "certified_speedup_vs_seq_graph_x_raw" in megakernel_rep:
                _uv_r = megakernel_rep.get("certified_speedup_vs_seq_graph_x_raw")
                if _uv_r is None:
                    up_sp_withheld = True
                else:
                    _fv_r = _opt_finite_nonneg(_uv_r)
                    if (
                        _fv_r is None
                        or _recomp_p4 is None
                        or not _matches_serialized_ratio(_fv_r, _recomp_p4, is_raw=True, digits=3)
                    ):
                        up_sp_ok = False
            if "certified_speedup_vs_seq_graph_x" in megakernel_rep:
                _uv_d = megakernel_rep.get("certified_speedup_vs_seq_graph_x")
                if _uv_d is None:
                    up_sp_withheld = True
                else:
                    _fv_d = _opt_finite_nonneg(_uv_d)
                    if (
                        _fv_d is None
                        or _recomp_p4 is None
                        or not _matches_serialized_ratio(_fv_d, _recomp_p4, is_raw=False, digits=3)
                    ):
                        up_sp_ok = False

        p4_bounds_ok = bool(
            schedules.dag_work_valid
            and up_bnds_ok
            and mk_stages_valid
            and p4_us_opt is not None
            and p4_hbm_opt is not None
            and _is_bounds_consistent(p4_us_opt, t_abs_floor_us, has_work=schedules.raw_dag_has_work)
        )
        p4_seq_bounds_ok = bool(
            schedules.dag_work_valid
            and up_seq_ok
            and p4_seq_opt is not None
            and _is_bounds_consistent(p4_seq_opt, t_abs_floor_us, has_work=schedules.raw_dag_has_work)
        )
        p4_cert_feas = bool(
            schedules.dag_work_valid
            and eff_eval_mode
            and not include_backward
            and not effective_budget_active
            and p4_raw_feas
            and p4_bounds_ok
            and up_feas_ok
            and up_sp_ok
        )
        p4_cert_sp_seq_raw: float | None = None
        p4_cert_sp_seq: float | None = None
        if p4_cert_feas and p4_seq_bounds_ok and (not up_sp_withheld) and _recomp_p4 is not None:
            p4_cert_sp_seq_raw = _recomp_p4
            p4_cert_sp_seq = _round_preserve_pos(_recomp_p4, 3)

        # Persist exact canonical floor, work flag, and raw validated times back onto record, then re-verify with shared evaluator!
        megakernel_rep["has_nonzero_work"] = bool(schedules.raw_dag_has_work)
        megakernel_rep["t_abs_floor_us_raw"] = t_abs_floor_us
        megakernel_rep["t_abs_floor_us"] = _round_preserve_pos(t_abs_floor_us, 3)
        if p4_us_opt is not None:
            megakernel_rep["t_megakernel_est_us_raw"] = p4_us_opt
            megakernel_rep["t_megakernel_est_us"] = _round_preserve_pos(p4_us_opt, 3)
        if p4_seq_opt is not None:
            megakernel_rep["t_seq_graph_us_raw"] = p4_seq_opt
            megakernel_rep["t_seq_graph_us"] = _round_preserve_pos(p4_seq_opt, 3)
        megakernel_rep["certified_megakernel_feasible"] = p4_cert_feas
        megakernel_rep["certified_bounds_consistent"] = p4_bounds_ok
        megakernel_rep["certified_seq_bounds_consistent"] = p4_seq_bounds_ok
        megakernel_rep["certified_speedup_vs_seq_graph_x"] = p4_cert_sp_seq
        megakernel_rep["certified_speedup_vs_seq_graph_x_raw"] = p4_cert_sp_seq_raw
        # Synchronize legacy 2-digit `est_speedup_vs_seq_graph_x` at its own precision contract BEFORE final shared verification
        if not (p4_bounds_ok and p4_seq_bounds_ok and p4_cert_feas) or p4_cert_sp_seq_raw is None:
            megakernel_rep["est_speedup_vs_seq_graph_x"] = None
            megakernel_rep["est_speedup_vs_seq_eager_x"] = None
        else:
            megakernel_rep["est_speedup_vs_seq_graph_x"] = _round_preserve_pos(p4_cert_sp_seq_raw, 2)
        mk_final_ev = evaluate_megakernel_certification(megakernel_rep)
        p4_cert_feas = bool(p4_cert_feas and mk_final_ev["certified"])
        p4_bounds_ok = bool(p4_bounds_ok and mk_final_ev["bounds_consistent"])
        p4_seq_bounds_ok = bool(p4_seq_bounds_ok and mk_final_ev["seq_bounds_consistent"])
        p4_cert_sp_seq_raw = mk_final_ev["speedup_vs_seq_graph_x"] if p4_cert_feas else None
        p4_cert_sp_seq = _round_preserve_pos(p4_cert_sp_seq_raw, 3) if p4_cert_sp_seq_raw is not None else None
        megakernel_rep["certified_megakernel_feasible"] = p4_cert_feas
        megakernel_rep["certified_bounds_consistent"] = p4_bounds_ok
        megakernel_rep["certified_seq_bounds_consistent"] = p4_seq_bounds_ok
        megakernel_rep["certified_speedup_vs_seq_graph_x"] = p4_cert_sp_seq
        megakernel_rep["certified_speedup_vs_seq_graph_x_raw"] = p4_cert_sp_seq_raw
        if not (p4_bounds_ok and p4_seq_bounds_ok and p4_cert_feas) or p4_cert_sp_seq_raw is None:
            megakernel_rep["est_speedup_vs_seq_graph_x"] = None
            megakernel_rep["est_speedup_vs_seq_eager_x"] = None
        else:
            megakernel_rep["est_speedup_vs_seq_graph_x"] = _round_preserve_pos(p4_cert_sp_seq_raw, 2)

        if (
            eff_eval_mode
            and not include_backward
            and d_rank >= _DEPTH_RANK["kernel"]
            and mk_stages_valid
            and p4_us_opt is not None
            and p4_hbm_opt is not None
        ):
            mk_regime = str(megakernel_rep.get("regime") or "unknown")
            net_rec_v = _opt_finite_nonneg(megakernel_rep.get("net_recoverable_us"))
            l2_sav_v = _opt_finite_nonneg(megakernel_rep.get("l2_handoff_saved_mb"))
            rec_txt = f"~{_fmt_opt_num(net_rec_v, '.2f')} us" if net_rec_v is not None else "n/a"
            l2_txt = f"~{_fmt_opt_num(l2_sav_v, '.3f')} MB" if l2_sav_v is not None else "n/a"
            p4_struct_ok = bool(p4_raw_feas and up_feas_ok and up_sp_ok)
            p4_floor_ok_local = _is_bounds_consistent(p4_us_opt, t_abs_floor_us, has_work=schedules.raw_dag_has_work)
            raw_plans.append(
                {
                    "plan_id": "P4_persistent_megakernel",
                    "title": (
                        f"Persistent Megakernel (cross-stage CTA queue + Store||Load overlap; regime={mk_regime})"
                        if p4_cert_feas
                        else f"Persistent Megakernel (INFEASIBLE: regime={mk_regime})"
                    ),
                    "phase_scope": phase_scope,
                    "effort_rank": 4,
                    "effort": "very_high_megakernel",
                    "structurally_feasible": p4_struct_ok,
                    "feasible": p4_cert_feas,
                    "megakernel_regime": mk_regime,
                    "seq_graph_baseline_us": _round_preserve_pos(p4_seq_opt, 3) if p4_seq_opt is not None else None,
                    "seq_graph_baseline_us_raw": p4_seq_opt,
                    "speedup_vs_seq_graph_x": p4_cert_sp_seq,
                    "speedup_vs_seq_graph_x_raw": p4_cert_sp_seq_raw,
                    "cost_model_note": "Boundary-explicit persistent megakernel model (compare against seq_graph_baseline_us for apples-to-apples inter-kernel gain; P2 is an idealized zero-drain stage floor)",
                    "activation_budget_status": "unknown" if effective_budget_active else "not_applicable",
                    "_upstream_bounds_veto": bool((not up_bnds_ok) and p4_floor_ok_local),
                    "_raw_us": p4_us_opt,
                    "_raw_hbm": p4_hbm_opt,
                    "changes": [
                        f"Collapse {megakernel_rep['n_stages']} stages ({megakernel_rep.get('n_dep_boundaries', 0)} dependent barriers) into 1 persistent kernel launch",
                        f"Recover {rec_txt} inter-kernel boundary tax (L2 handoff saves {l2_txt} HBM)",
                    ],
                }
            )
