"""Per-launch occupancy, register, memory and bottleneck decisions."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from .consensus import (
    _combine_multi_launch_check,
)
from .counter_validation import (
    _get_exact_ncu_frac,
    _get_raw_ncu_metric,
)
from .policy import (
    Thresholds,
)
from .symbols import (
    _symbols_strictly_match,
)
from .values import (
    _fmt_int_safe,
    _safe_sectors_per_req,
    _valid_nonneg_domain,
    _valid_pct_domain,
    _valid_regs_domain,
)
from .wall import (
    _classify_predicted_binding,
    _derive_ncu_dominant_stall,
    _derive_ncu_wall_from_counters,
)


@dataclass(frozen=True)
class LaunchGroup:
    """One verified launch selection, shared by every measured check."""

    launches: list[dict[str, Any]]
    symbol: str | None
    match_status: str
    matches_plan: bool


def check_resources(
    *,
    group: LaunchGroup,
    plan_target: str | None,
    pred_occ_pct: float | None,
    pred_regs: int | None,
    thresholds: Thresholds,
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []

    def _eval_occ_one(nk: dict[str, Any]) -> tuple[dict[str, Any], Any]:
        theo_occ = _valid_pct_domain(_get_raw_ncu_metric(nk, "theoretical_occupancy_pct"), allow_above_100=False)
        ach_occ = _valid_pct_domain(_get_raw_ncu_metric(nk, "achieved_occupancy_pct"), allow_above_100=False)
        if group.matches_plan and pred_occ_pct is not None and theo_occ is not None:
            theo_occ_ex = _get_exact_ncu_frac(nk, "theoretical_occupancy_pct", theo_occ)
            pred_occ_ex = (
                Fraction(pred_occ_pct)
                if (isinstance(pred_occ_pct, int) and not isinstance(pred_occ_pct, bool))
                else Fraction(str(float(pred_occ_pct)))
            )
            gap_exact = (theo_occ_ex - pred_occ_ex) if theo_occ_ex is not None else None
            gap_pp = theo_occ - pred_occ_pct
            tol_occ_ex = thresholds.occupancy_tolerance_pp
            within_occ = (abs(gap_exact) <= tol_occ_ex) if gap_exact is not None else (abs(gap_pp) <= tol_occ_ex)
            below_occ = (gap_exact < -tol_occ_ex) if gap_exact is not None else (gap_pp < -tol_occ_ex)
            if within_occ:
                st_occ = "CONFIRMED"
                act_occ = f"Measured theoretical occupancy matches resource model within +/-{float(thresholds.occupancy_tolerance_pp):g} pp."
            elif below_occ:
                st_occ = "REFUTED"
                act_occ = (
                    f"NCU theoretical occupancy ({theo_occ:.1f}%) is {abs(gap_pp):.1f} pp below predicted ({pred_occ_pct:.1f}%); "
                    "check real compiled registers/SMEM allocation."
                )
            else:
                st_occ = "WARN"
                act_occ = f"NCU theoretical occupancy ({theo_occ:.1f}%) exceeds prediction ({pred_occ_pct:.1f}%); static resource estimate was conservative."
            return (
                {
                    "check": "theoretical_occupancy",
                    "status": st_occ,
                    "evidence_tier": "MEASURED",
                    "matched_kernel": group.symbol,
                    "launch_seq": nk.get("launch_seq"),
                    "predicted": f"{pred_occ_pct:.1f}%",
                    "observed": f"theoretical={theo_occ:.1f}%, achieved={ach_occ:.1f}%"
                    if ach_occ is not None
                    else f"theoretical={theo_occ:.1f}%",
                    "signed_error_pp": round(gap_pp, 2),
                    "action": act_occ,
                },
                st_occ,
            )
        if theo_occ is not None or ach_occ is not None:
            obs_parts_o = []
            if theo_occ is not None:
                obs_parts_o.append(f"theoretical={theo_occ:.1f}%")
            if ach_occ is not None:
                obs_parts_o.append(f"achieved={ach_occ:.1f}%")
            if theo_occ is None:
                obs_parts_o.append("(theoretical occupancy counter missing)")
            elif not group.matches_plan and pred_occ_pct is not None:
                obs_parts_o.append(
                    f"(plan target {plan_target!r} not identity-bound to NCU kernel {group.symbol!r})"
                )
            st_o = "OBSERVATION_ONLY" if (theo_occ is not None or not group.matches_plan) else "UNVERIFIED"
            return (
                {
                    "check": "theoretical_occupancy",
                    "status": st_o,
                    "evidence_tier": "MEASURED",
                    "matched_kernel": group.symbol,
                    "launch_seq": nk.get("launch_seq"),
                    "predicted": f"{pred_occ_pct:.1f}%"
                    if (group.matches_plan and pred_occ_pct is not None)
                    else None,
                    "observed": ", ".join(obs_parts_o),
                    "action": "Bind a matching plan schedule and collect `sm__maximum_warps_per_active_cycle_pct` to judge occupancy.",
                },
                (st_o, theo_occ is not None),
            )
        return (
            {
                "check": "theoretical_occupancy",
                "status": "UNVERIFIED",
                "evidence_tier": "UNAVAILABLE",
                "matched_kernel": group.symbol,
                "launch_seq": nk.get("launch_seq"),
                "predicted": f"{pred_occ_pct:.1f}%" if (group.matches_plan and pred_occ_pct is not None) else None,
                "observed": None,
                "action": "Collect NCU occupancy counters.",
            },
            "UNVERIFIED",
        )

    def _eval_regs_one(nk: dict[str, Any]) -> tuple[dict[str, Any], Any]:
        meas_regs_i = _valid_regs_domain(_get_raw_ncu_metric(nk, "registers_per_thread"))
        if group.matches_plan and pred_regs is not None and meas_regs_i is not None:
            reg_diff = meas_regs_i - pred_regs
            st_r = (
                "CONFIRMED"
                if abs(reg_diff) <= thresholds.register_tolerance
                else ("REFUTED" if reg_diff > thresholds.register_tolerance else "WARN")
            )
            return (
                {
                    "check": "registers_per_thread",
                    "status": st_r,
                    "evidence_tier": "MEASURED",
                    "matched_kernel": group.symbol,
                    "launch_seq": nk.get("launch_seq"),
                    "predicted": f"~{pred_regs} regs/thread",
                    "observed": f"{meas_regs_i} regs/thread (delta={reg_diff:+d})",
                    "action": (
                        f"Compiled register usage exceeds estimate by >{float(thresholds.register_tolerance):g} regs/thread; inspect register-occupancy cliffs."
                        if reg_diff > thresholds.register_tolerance
                        else "Observed register usage aligns with or beats estimate."
                    ),
                },
                st_r,
            )
        st_r = "OBSERVATION_ONLY" if meas_regs_i is not None else "UNVERIFIED"
        return (
            {
                "check": "registers_per_thread",
                "status": st_r,
                "evidence_tier": "MEASURED" if meas_regs_i is not None else "UNAVAILABLE",
                "matched_kernel": group.symbol,
                "launch_seq": nk.get("launch_seq"),
                "predicted": f"~{pred_regs} regs/thread"
                if (group.matches_plan and pred_regs is not None)
                else None,
                "observed": f"{meas_regs_i} regs/thread" if meas_regs_i is not None else None,
                "action": "Provide an identity-bound schedule and `launch__registers_per_thread` to verify register estimate.",
            },
            st_r,
        )

    if group.launches:
        checks.append(
            _combine_multi_launch_check(
                [_eval_occ_one(nk) for nk in group.launches],
                check_name="theoretical_occupancy",
                ncu_kname=group.symbol,
                predicted=f"{pred_occ_pct:.1f}%" if (group.matches_plan and pred_occ_pct is not None) else None,
            )
        )
        checks.append(
            _combine_multi_launch_check(
                [_eval_regs_one(nk) for nk in group.launches],
                check_name="registers_per_thread",
                ncu_kname=group.symbol,
                predicted=f"~{pred_regs} regs/thread" if (group.matches_plan and pred_regs is not None) else None,
            )
        )
    else:
        checks.append(
            {
                "check": "theoretical_occupancy",
                "status": "UNVERIFIED",
                "evidence_tier": "UNAVAILABLE",
                "predicted": f"{pred_occ_pct:.1f}%" if (group.matches_plan and pred_occ_pct is not None) else None,
                "observed": f"unmatched ({group.match_status})",
                "action": "Provide matched single-launch NCU CSV or specify `target_kernel_name` / `launch_id` / `launch_seq` / `report_segment`.",
            }
        )
        checks.append(
            {
                "check": "registers_per_thread",
                "status": "UNVERIFIED",
                "evidence_tier": "UNAVAILABLE",
                "predicted": f"~{pred_regs} regs/thread"
                if (group.matches_plan and pred_regs is not None)
                else None,
                "observed": f"unmatched ({group.match_status})",
                "action": "Provide matched NCU CSV with `launch__registers_per_thread`.",
            }
        )
    return checks


def check_coalescing(
    *,
    group: LaunchGroup,
    pred_gmem_coalesced: bool | None,
    thresholds: Thresholds,
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    can_judge_ncu_coal = bool(group.matches_plan and pred_gmem_coalesced is not None)
    coal_pred_label = (
        f">={float(thresholds.coalescing_pct):g}% global load sector byte efficiency"
        if (can_judge_ncu_coal and pred_gmem_coalesced is True)
        else (
            f"<{float(thresholds.coalescing_pct):g}% global load sector byte efficiency (uncoalesced)"
            if (can_judge_ncu_coal and pred_gmem_coalesced is False)
            else None
        )
    )

    def _eval_coal_one(nk: dict[str, Any]) -> tuple[dict[str, Any], Any]:
        eff_pct = _valid_pct_domain(_get_raw_ncu_metric(nk, "gmem_load_efficiency_pct"), allow_above_100=False)
        ld_reqs = _valid_nonneg_domain(_get_raw_ncu_metric(nk, "gmem_load_requests"))
        ld_secs = _valid_nonneg_domain(_get_raw_ncu_metric(nk, "gmem_load_sectors"))
        sec_req = _valid_nonneg_domain(_get_raw_ncu_metric(nk, "gmem_load_sectors_per_req"))
        if ld_secs is not None and ld_reqs is not None and ld_reqs > 0.0:
            recomp_spr, _ = _safe_sectors_per_req(ld_secs, ld_reqs)
            sec_req = recomp_spr
        from_scaled = _get_raw_ncu_metric(nk, "gmem_load_sectors_per_req_from_scaled_units") is True
        cslots = set(nk.get("conflicting_slots") or [])
        islots = set(nk.get("invalid_slots") or [])
        coal_tainted = sorted(
            (cslots | islots)
            & {"gmem_load_requests", "gmem_load_sectors", "gmem_load_efficiency_pct", "gmem_load_sectors_per_req"}
        )
        if coal_tainted:
            return (
                {
                    "check": "ncu_gmem_coalescing",
                    "status": "UNVERIFIED",
                    "evidence_tier": "MEASURED",
                    "matched_kernel": group.symbol,
                    "launch_seq": nk.get("launch_seq"),
                    "predicted": coal_pred_label,
                    "observed": f"conflicting/invalid NCU global-load counters ({', '.join(coal_tainted)}); coalescing verdict blocked",
                    "action": "Resolve duplicate/corrupt NCU global-load counter entries or units before concluding coalescing status.",
                },
                ("conflict", tuple(coal_tainted)),
            )
        if (
            (ld_reqs is not None and ld_reqs == 0.0)
            or (ld_secs is not None and ld_secs == 0.0)
            or (sec_req is not None and sec_req == 0.0)
        ):
            return (
                {
                    "check": "ncu_gmem_coalescing",
                    "status": "OBSERVATION_ONLY",
                    "evidence_tier": "MEASURED",
                    "matched_kernel": group.symbol,
                    "launch_seq": nk.get("launch_seq"),
                    "predicted": coal_pred_label,
                    "observed": (
                        f"0 global load traffic observed (requests/sectors or sectors/req == 0; gmem_load_efficiency={eff_pct:.2f}% is vacuous on 0 traffic)"
                        if eff_pct is not None
                        else "0 global load requests/sectors/ratio observed"
                    ),
                    "action": "Zero dynamic global load requests/sectors (or 0 sectors/req) observed; coalescing access pattern cannot be confirmed or refuted without positive global load traffic.",
                },
                ("zero_reqs", "OBSERVATION_ONLY"),
            )
        if eff_pct is not None:
            traffic_pos_proven = bool(
                (ld_reqs is not None and ld_reqs > 0.0 and ld_secs is not None and ld_secs > 0.0)
                or (sec_req is not None and sec_req > 0.0)
            )
            eff_fr = _get_exact_ncu_frac(nk, "gmem_load_efficiency_pct", eff_pct)
            bad_eff = (
                (eff_fr < thresholds.coalescing_pct)
                if eff_fr is not None
                else (eff_pct < thresholds.coalescing_pct)
            )
            if can_judge_ncu_coal and traffic_pos_proven:
                if pred_gmem_coalesced is True:
                    st_c = "REFUTED" if bad_eff else "CONFIRMED"
                else:
                    st_c = "CONFIRMED" if bad_eff else "REFUTED"
            elif can_judge_ncu_coal:
                # Without positive traffic proof (`requests`/`sectors` > 0), NEVER emit deterministic CONFIRMED or REFUTED!
                pred_mismatch = (pred_gmem_coalesced is True and bad_eff) or (
                    pred_gmem_coalesced is False and not bad_eff
                )
                st_c = "WARN" if pred_mismatch else "OBSERVATION_ONLY"
            else:
                st_c = "WARN" if bad_eff else "OBSERVATION_ONLY"
            vol_note = (
                f" ({sec_req:.2f} sectors/req)"
                if sec_req is not None
                else (
                    " (positive load traffic verified)"
                    if traffic_pos_proven
                    else " (traffic volume counters absent; zero-traffic vacuity not independently excluded)"
                )
            )
            return (
                {
                    "check": "ncu_gmem_coalescing",
                    "status": st_c,
                    "evidence_tier": "MEASURED",
                    "matched_kernel": group.symbol,
                    "launch_seq": nk.get("launch_seq"),
                    "predicted": coal_pred_label,
                    "traffic_volume_verified": traffic_pos_proven,
                    "observed": f"NCU global load efficiency={eff_pct:.2f}%{vol_note}",
                    "action": (
                        f"Global load sector utilization is below {float(thresholds.coalescing_pct):g}% (collect positive request/sector counters if absent to confirm dynamic traffic)."
                        if bad_eff
                        else (
                            f"Measured sector byte utilization indicates coalesced global loads (>={float(thresholds.coalescing_pct):g}%)."
                            if traffic_pos_proven
                            else f"Measured sector byte utilization is >={float(thresholds.coalescing_pct):g}%, but traffic volume counters are absent; collect positive GMEM load requests/sectors before confirming or refuting coalescing."
                        )
                    ),
                },
                ("eff", st_c, traffic_pos_proven),
            )
        if sec_req is not None:
            high_sec = sec_req > thresholds.sectors_per_request
            scaled_note = "; computed from SI-scaled display counters" if from_scaled else ""
            st_c = "WARN" if high_sec else "OBSERVATION_ONLY"
            return (
                {
                    "check": "ncu_gmem_coalescing",
                    "status": st_c,
                    "evidence_tier": "MEASURED",
                    "matched_kernel": group.symbol,
                    "launch_seq": nk.get("launch_seq"),
                    "predicted": coal_pred_label,
                    "observed": f"NCU {sec_req:.2f} sectors/req (coalesced aligned 32b=4, 64b=8, 128b=16, 256b=32{scaled_note})",
                    "action": (
                        f"Observed >{float(thresholds.sectors_per_request):g} sectors/request (may indicate strided loads, unaligned 256-bit crossing, or SI-scaled rounding); verify with `smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct`."
                        if high_sec
                        else "Collect `smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct` for width-invariant coalescing verification."
                    ),
                },
                ("sec_req", st_c, from_scaled),
            )
        return (
            {
                "check": "ncu_gmem_coalescing",
                "status": "UNVERIFIED",
                "evidence_tier": "UNAVAILABLE",
                "matched_kernel": group.symbol,
                "launch_seq": nk.get("launch_seq"),
                "predicted": coal_pred_label,
                "observed": None,
                "action": "Collect `smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct` in NCU.",
            },
            ("none", "UNVERIFIED"),
        )

    if group.launches:
        checks.append(
            _combine_multi_launch_check(
                [_eval_coal_one(nk) for nk in group.launches],
                check_name="ncu_gmem_coalescing",
                ncu_kname=group.symbol,
                predicted=coal_pred_label,
            )
        )
    else:
        checks.append(
            {
                "check": "ncu_gmem_coalescing",
                "status": "UNVERIFIED",
                "evidence_tier": "UNAVAILABLE",
                "predicted": coal_pred_label,
                "observed": f"unmatched ({group.match_status})",
                "action": "Provide matched NCU CSV with global load efficiency counters.",
            }
        )
    return checks


def check_shared_memory(
    *,
    group: LaunchGroup,
    pred_smem_cf_kernel: bool | None,
    pred_smem_swizzle_only: bool | None,
    sass_k: dict[str, Any] | None,
    sass_kname: str | None,
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    can_judge_smem_kernel = bool(group.matches_plan and pred_smem_cf_kernel is not None)
    has_swizzle_diag_only = bool(
        group.matches_plan and pred_smem_cf_kernel is None and pred_smem_swizzle_only is not None
    )
    smem_pred_label = (
        "0 kernel-wide bank conflicts"
        if (can_judge_smem_kernel and pred_smem_cf_kernel is True)
        else (
            "kernel-wide conflicts possible"
            if (can_judge_smem_kernel and pred_smem_cf_kernel is False)
            else (
                (
                    "tile-swizzle conflict-free (diagnostic scope only)"
                    if pred_smem_swizzle_only is True
                    else "tile-swizzle conflicts possible (diagnostic scope only)"
                )
                if has_swizzle_diag_only
                else None
            )
        )
    )
    sass_static_smem_ops = 0
    if (
        sass_k is not None
        and group.symbol is not None
        and sass_kname is not None
        and _symbols_strictly_match(group.symbol, sass_kname)
    ):
        sc_cnt = sass_k["counts"]
        sass_static_smem_ops = (
            int(sc_cnt.get("lds_shared", 0)) + int(sc_cnt.get("sts_shared", 0)) + int(sc_cnt.get("ldsm_stsm", 0))
        )

    def _eval_smem_one(nk: dict[str, Any]) -> tuple[dict[str, Any], Any]:
        bc_ld = _valid_nonneg_domain(_get_raw_ncu_metric(nk, "smem_bank_conflicts_ld"))
        bc_st = _valid_nonneg_domain(_get_raw_ncu_metric(nk, "smem_bank_conflicts_st"))
        bc_tot = _valid_nonneg_domain(_get_raw_ncu_metric(nk, "smem_bank_conflicts_total"))
        explicit_bc_cov = nk.get("bank_conflicts_coverage")
        both_valid = bc_ld is not None and bc_st is not None and explicit_bc_cov != "none"
        derived_bc_cov = (
            "none"
            if explicit_bc_cov == "none"
            else (
                "complete"
                if both_valid
                else (
                    "partial_ld_only"
                    if bc_ld is not None
                    else (
                        "partial_st_only"
                        if bc_st is not None
                        else ("total_only" if bc_tot is not None else "none")
                    )
                )
            )
        )
        any_pos = (
            (bc_ld is not None and bc_ld > 0.0)
            or (bc_st is not None and bc_st > 0.0)
            or (bc_tot is not None and bc_tot > 0.0)
        )

        cslots = set(nk.get("conflicting_slots") or [])
        islots = set(nk.get("invalid_slots") or [])
        smem_tainted = sorted(
            (cslots | islots)
            & {
                "smem_bank_conflicts_ld",
                "smem_bank_conflicts_st",
                "smem_bank_conflicts_total",
                "smem_ld_requests",
                "smem_st_requests",
                "smem_requests_total",
                "smem_ld_wavefronts",
                "smem_st_wavefronts",
                "smem_wavefronts_total",
            }
        )

        # Positive DYNAMIC SMEM execution proof requires >= 1 whole request/wavefront (consulting exact_rationals if present)
        ncu_smem_traffic_vals: list[float] = []
        for sk in (
            "smem_requests_total",
            "smem_ld_requests",
            "smem_st_requests",
            "smem_wavefronts_total",
            "smem_ld_wavefronts",
            "smem_st_wavefronts",
        ):
            v_sk = _valid_nonneg_domain(_get_raw_ncu_metric(nk, sk))
            er_sk = _get_exact_ncu_frac(nk, sk, v_sk)
            if er_sk is not None and v_sk is not None and er_sk >= 1 and v_sk >= 1.0:
                ncu_smem_traffic_vals.append(float(er_sk))
            elif er_sk is None and v_sk is not None and v_sk >= 1.0:
                ncu_smem_traffic_vals.append(v_sk)
        smem_dynamic_activity_proven = (not smem_tainted) and bool(ncu_smem_traffic_vals)
        static_note = (
            f"; static_sass_smem_ops={_fmt_int_safe(sass_static_smem_ops)} (non-dynamic)"
            if sass_static_smem_ops > 0
            else ""
        )

        if smem_tainted:
            tot_note = f", total={bc_tot}" if bc_tot is not None else ""
            obs_extra = f" (observed ld={bc_ld}, st={bc_st}{tot_note})" if any_pos else ""
            return (
                {
                    "check": "smem_bank_conflicts",
                    "status": "UNVERIFIED",
                    "prediction_scope": "kernel_wide"
                    if can_judge_smem_kernel
                    else ("tile_swizzle_diagnostic" if has_swizzle_diag_only else "none"),
                    "evidence_tier": "MEASURED",
                    "matched_kernel": group.symbol,
                    "launch_seq": nk.get("launch_seq"),
                    "predicted": smem_pred_label,
                    "observed": f"conflicting/invalid NCU SMEM counters ({', '.join(smem_tainted)}){obs_extra}; deterministic verdict blocked",
                    "action": "Resolve conflicting or invalid NCU SMEM conflict/request/wavefront counters before confirming or refuting bank-conflict predictions.",
                },
                ("conflict", tuple(smem_tainted)),
            )
        if any_pos:
            if can_judge_smem_kernel and pred_smem_cf_kernel is True:
                st_bc = "REFUTED"
            elif can_judge_smem_kernel and pred_smem_cf_kernel is False:
                st_bc = "CONFIRMED"
            else:
                st_bc = "WARN"
            tot_note_pos = f", total={bc_tot}" if bc_tot is not None else ""
            return (
                {
                    "check": "smem_bank_conflicts",
                    "status": st_bc,
                    "prediction_scope": "kernel_wide"
                    if can_judge_smem_kernel
                    else ("tile_swizzle_diagnostic" if has_swizzle_diag_only else "none"),
                    "evidence_tier": "MEASURED",
                    "matched_kernel": group.symbol,
                    "launch_seq": nk.get("launch_seq"),
                    "predicted": smem_pred_label,
                    "observed": f"bank_conflicts ld={bc_ld}, st={bc_st}{tot_note_pos} (coverage={derived_bc_cov}{static_note})",
                    "action": (
                        "Non-zero kernel-wide SMEM bank conflicts observed; inspect whether conflicts originate in swizzled tile accesses or unrelated SMEM buffers."
                        if has_swizzle_diag_only
                        else "Non-zero SMEM bank conflicts observed; verify CuTe XOR swizzle or row padding lowered into LDS/STS."
                    ),
                },
                ("pos", st_bc, derived_bc_cov),
            )
        if both_valid and bc_ld == 0.0 and bc_st == 0.0:
            if can_judge_smem_kernel and pred_smem_cf_kernel is True and smem_dynamic_activity_proven:
                st_bc0 = "CONFIRMED"
                act_bc0 = "Complete load+store conflict counters with positive dynamic NCU SMEM traffic confirm 0 kernel-wide SMEM bank conflicts."
            else:
                st_bc0 = "OBSERVATION_ONLY"
                if has_swizzle_diag_only:
                    act_bc0 = "0 kernel-wide bank conflicts observed; tile-swizzle prediction is diagnostic-only unless kernel-wide conflict-free scope is declared and swizzled SMEM execution is established."
                elif not smem_dynamic_activity_proven:
                    act_bc0 = (
                        "0 load and 0 store bank conflicts observed, but positive dynamic SMEM traffic was NOT proven "
                        "(collect positive `l1tex__t_requests_pipe_lsu_mem_shared_op_{ld,st}.sum` or `wavefronts` in NCU; static SASS LDS/STS is insufficient)."
                    )
                else:
                    act_bc0 = "0 kernel-wide SMEM bank conflicts observed with positive dynamic SMEM traffic."
            return (
                {
                    "check": "smem_bank_conflicts",
                    "status": st_bc0,
                    "prediction_scope": "kernel_wide"
                    if can_judge_smem_kernel
                    else ("tile_swizzle_diagnostic" if has_swizzle_diag_only else "none"),
                    "evidence_tier": "MEASURED",
                    "matched_kernel": group.symbol,
                    "launch_seq": nk.get("launch_seq"),
                    "predicted": smem_pred_label,
                    "observed": f"bank_conflicts ld=0, st=0 (complete coverage; dynamic_smem_activity_proven={smem_dynamic_activity_proven}{static_note})",
                    "action": act_bc0,
                },
                ("zero", st_bc0, smem_dynamic_activity_proven),
            )
        return (
            {
                "check": "smem_bank_conflicts",
                "status": "UNVERIFIED",
                "prediction_scope": "kernel_wide"
                if can_judge_smem_kernel
                else ("tile_swizzle_diagnostic" if has_swizzle_diag_only else "none"),
                "evidence_tier": "MEASURED" if derived_bc_cov != "none" else "UNAVAILABLE",
                "matched_kernel": group.symbol,
                "launch_seq": nk.get("launch_seq"),
                "predicted": smem_pred_label,
                "observed": f"incomplete coverage ({derived_bc_cov}; ld={bc_ld}, st={bc_st})",
                "action": "Collect BOTH valid shared load and shared store bank-conflict counters before claiming zero conflicts.",
            },
            ("incomplete", derived_bc_cov),
        )

    if group.launches:
        checks.append(
            _combine_multi_launch_check(
                [_eval_smem_one(nk) for nk in group.launches],
                check_name="smem_bank_conflicts",
                ncu_kname=group.symbol,
                predicted=smem_pred_label,
            )
        )
    else:
        checks.append(
            {
                "check": "smem_bank_conflicts",
                "status": "UNVERIFIED",
                "evidence_tier": "UNAVAILABLE",
                "predicted": smem_pred_label,
                "observed": f"unmatched ({group.match_status})",
                "action": "Provide matched NCU CSV with shared load/store bank-conflict counters.",
            }
        )
    return checks


def check_binding(
    *,
    group: LaunchGroup,
    pred_binding: str | None,
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    pred_cat = _classify_predicted_binding(pred_binding) if group.matches_plan else "none"

    def _eval_wall_one(nk: dict[str, Any]) -> tuple[dict[str, Any], Any]:
        c_pct = _valid_pct_domain(_get_raw_ncu_metric(nk, "compute_throughput_pct"), allow_above_100=True)
        d_pct = _valid_pct_domain(_get_raw_ncu_metric(nk, "dram_throughput_pct"), allow_above_100=True)
        ms_pct = _valid_pct_domain(
            _get_raw_ncu_metric(nk, "memory_subsystem_throughput_pct"), allow_above_100=True
        )
        # Recompute m_wall AND dom_st EXCLUSIVELY from validated numeric counters using exact threshold comparison when available
        m_wall = _derive_ncu_wall_from_counters(
            c_pct,
            d_pct,
            ms_pct,
            c_exact=_get_exact_ncu_frac(nk, "compute_throughput_pct", c_pct),
            d_exact=_get_exact_ncu_frac(nk, "dram_throughput_pct", d_pct),
            ms_exact=_get_exact_ncu_frac(nk, "memory_subsystem_throughput_pct", ms_pct),
        )
        dom_st = _derive_ncu_dominant_stall(nk)
        supplied_unverified_wall = (
            nk.get("inferred_wall_heuristic")
            if (m_wall is None and isinstance(nk.get("inferred_wall_heuristic"), str))
            else None
        )
        supplied_unverified_stall = (
            nk.get("dominant_stall")
            if (dom_st is None and isinstance(nk.get("dominant_stall"), str) and nk["dominant_stall"].strip())
            else None
        )

        if m_wall is None and dom_st is None:
            ignored_labels = [
                lbl
                for lbl in (
                    f"wall={supplied_unverified_wall!r}" if supplied_unverified_wall is not None else None,
                    f"dominant_stall={supplied_unverified_stall!r}"
                    if supplied_unverified_stall is not None
                    else None,
                )
                if lbl is not None
            ]
            obs_u = (
                f"no validated throughput/stall counters (ignored unverified label(s): {', '.join(ignored_labels)})"
                if ignored_labels
                else None
            )
            return (
                {
                    "check": "bottleneck_wall_and_stalls",
                    "status": "UNVERIFIED",
                    "evidence_tier": "UNAVAILABLE",
                    "matched_kernel": group.symbol,
                    "launch_seq": nk.get("launch_seq"),
                    "predicted": pred_binding if group.matches_plan else None,
                    "predicted_category": pred_cat,
                    "observed": obs_u,
                    "action": "Collect numeric NCU SM & DRAM throughput plus warp stall counters.",
                },
                ("unverified", None, None),
            )

        if group.matches_plan and pred_cat != "none" and m_wall is not None:
            if pred_cat in ("unknown", "launch", "serial"):
                # Kernel throughput counters alone NEVER measure host launch overhead or inter-kernel serial dependencies!
                st_wall = "UNVERIFIED"
            elif pred_cat in ("cache_l1_l2", "smem"):
                st_wall = (
                    "WARN"
                    if m_wall in ("memory_subsystem_non_dram_or_cache", "memory_subsystem_unspecified_level")
                    else "UNVERIFIED"
                )
            elif pred_cat == "compute":
                if m_wall == "compute":
                    st_wall = "CONFIRMED"
                elif m_wall in ("balanced_compute_dram", "underutilized_or_stall"):
                    st_wall = "WARN"
                else:
                    st_wall = "REFUTED"
            elif pred_cat == "dram":
                if m_wall == "dram_bandwidth":
                    st_wall = "CONFIRMED"
                elif m_wall in (
                    "balanced_compute_dram",
                    "memory_subsystem_unspecified_level",
                    "underutilized_or_stall",
                ):
                    st_wall = "WARN"
                else:
                    st_wall = "REFUTED"
            elif pred_cat == "memory_unspecified":
                if m_wall in (
                    "dram_bandwidth",
                    "memory_subsystem_non_dram_or_cache",
                    "memory_subsystem_unspecified_level",
                ):
                    st_wall = "CONFIRMED"
                elif m_wall in ("balanced_compute_dram", "underutilized_or_stall"):
                    st_wall = "WARN"
                elif m_wall == "compute":
                    st_wall = "REFUTED"
                else:
                    st_wall = "UNVERIFIED"
            else:
                st_wall = "UNVERIFIED"
        else:
            st_wall = "OBSERVATION_ONLY"

        stall_advice = {
            "long_scoreboard": "Dominant `long_scoreboard` stall indicates L1TEX/L2/DRAM dependency latency; inspect async prefetch (`num_stages`), occupancy, or cache reuse.",
            "short_scoreboard": "Dominant `short_scoreboard` stall indicates SMEM/SFU/MIO dependency; unroll inner loop, check bank conflicts, or overlap SFU.",
            "math_pipe_throttle": "Dominant `math_pipe_throttle` indicates execution pipe contention; consider lower precision (if parity-safe) or algorithmic FLOP reduction.",
            "mio_throttle": "Dominant `mio_throttle` indicates SMEM/TMA/SFU queue pressure; widen LDS/STS or reduce redundant MUFU ops.",
            "barrier": "Dominant `barrier` stall indicates CTA sync imbalance; balance warp work or use async producer/consumer.",
        }.get(
            str(dom_st),
            "Compare NCU compute/DRAM/memory-subsystem throughput and stall profile against analytical Roofline.",
        )
        if pred_cat in ("launch", "serial"):
            stall_advice = "Kernel throughput counters cannot confirm or refute host-side launch or serial dependency overhead; measure end-to-end host/device timeline."

        obs_parts = [f"heuristic_wall={m_wall}"]
        if c_pct is not None:
            obs_parts.append(f"SM={c_pct:.1f}%")
        if d_pct is not None:
            obs_parts.append(f"DRAM={d_pct:.1f}%")
        if ms_pct is not None:
            obs_parts.append(f"MemSubsys={ms_pct:.1f}%")
        if dom_st is not None:
            obs_parts.append(f"dominant_stall={dom_st}")
        return (
            {
                "check": "bottleneck_wall_and_stalls",
                "status": st_wall,
                "evidence_tier": "MEASURED",
                "matched_kernel": group.symbol,
                "launch_seq": nk.get("launch_seq"),
                "predicted": pred_binding if group.matches_plan else None,
                "predicted_category": pred_cat,
                "observed": ", ".join(obs_parts),
                "action": stall_advice,
            },
            (st_wall, m_wall, dom_st),
        )

    if group.launches:
        checks.append(
            _combine_multi_launch_check(
                [_eval_wall_one(nk) for nk in group.launches],
                check_name="bottleneck_wall_and_stalls",
                ncu_kname=group.symbol,
                predicted=pred_binding if group.matches_plan else None,
            )
        )
    else:
        checks.append(
            {
                "check": "bottleneck_wall_and_stalls",
                "status": "UNVERIFIED",
                "evidence_tier": "UNAVAILABLE",
                "predicted": pred_binding if group.matches_plan else None,
                "predicted_category": pred_cat,
                "observed": f"unmatched ({group.match_status})",
                "action": "Collect NCU SM & DRAM throughput plus warp stall counters.",
            }
        )
    return checks


def check_cache_reuse(
    *,
    group: LaunchGroup,
    thresholds: Thresholds,
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []

    def _eval_l2_one(nk: dict[str, Any]) -> tuple[dict[str, Any], Any]:
        l2_pct = _valid_pct_domain(_get_raw_ncu_metric(nk, "l2_hit_rate_pct"), allow_above_100=False)
        if l2_pct is not None:
            l2_ex = _get_exact_ncu_frac(nk, "l2_hit_rate_pct", l2_pct)
            low_l2 = bool(
                (l2_ex < thresholds.l2_hit_pct) if l2_ex is not None else (l2_pct < thresholds.l2_hit_pct)
            )
            st_l2 = "WARN" if low_l2 else "OBSERVATION_ONLY"
            return (
                {
                    "check": "l2_cache_reuse",
                    "status": st_l2,
                    "evidence_tier": "MEASURED",
                    "matched_kernel": group.symbol,
                    "launch_seq": nk.get("launch_seq"),
                    "predicted": None,
                    "observed": f"L2 sector hit rate = {l2_pct:.1f}%",
                    "action": (
                        f"Low measured L2 hit rate (<{float(thresholds.l2_hit_pct):g}%); evaluate `GROUP_SIZE_M` CTA swizzling or reduce workspace eviction."
                        if low_l2
                        else "Measured L2 hit rate recorded."
                    ),
                },
                st_l2,
            )
        return (
            {
                "check": "l2_cache_reuse",
                "status": "UNVERIFIED",
                "evidence_tier": "UNAVAILABLE",
                "matched_kernel": group.symbol,
                "launch_seq": nk.get("launch_seq"),
                "predicted": None,
                "observed": None,
                "action": "Collect `lts__t_sector_hit_rate.pct` in NCU.",
            },
            "UNVERIFIED",
        )

    if group.launches:
        checks.append(
            _combine_multi_launch_check(
                [_eval_l2_one(nk) for nk in group.launches],
                check_name="l2_cache_reuse",
                ncu_kname=group.symbol,
                predicted=None,
            )
        )
    else:
        checks.append(
            {
                "check": "l2_cache_reuse",
                "status": "UNVERIFIED",
                "evidence_tier": "UNAVAILABLE",
                "predicted": None,
                "observed": f"unmatched ({group.match_status})",
                "action": "Collect `lts__t_sector_hit_rate.pct` in NCU.",
            }
        )
    return checks
