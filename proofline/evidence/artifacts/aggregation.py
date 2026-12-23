"""Duration-weighted summaries and explicit missing-launch coverage for NCU counters."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any


def aggregate_counters(
    raw_kernels: list[dict[str, Any]],
    *,
    n_discovered: int,
    identity_ambiguous: bool,
    has_long_missing_id: bool,
    warnings: list[str],
) -> dict[str, Any]:
    all_discovered_parsed: bool = len(raw_kernels) == n_discovered
    durs = [r["duration_us"] for r in raw_kernels]
    parsed_durs_present = bool(raw_kernels and all(d is not None and d > 0.0 for d in durs))
    all_durs_present = bool(all_discovered_parsed and parsed_durs_present)
    weights = [float(d) for d in durs] if parsed_durs_present else [1.0] * len(raw_kernels)
    agg_mode = (
        "duration_weighted_mean"
        if all_durs_present
        else ("duration_weighted_mean_parsed_subset" if parsed_durs_present else "unweighted_mean")
    )
    weight_prefix = "duration_weighted_mean" if parsed_durs_present else "unweighted_mean"
    _raw_tot_dur = sum(float(d) for d in durs) if (all_durs_present and not has_long_missing_id) else None
    if _raw_tot_dur is not None and not math.isfinite(_raw_tot_dur):
        total_dur_us: float | None = None
        dur_cov_complete = False
        warnings.append("NCU aggregate total_duration_us overflowed float64; marked incomplete.")
    else:
        total_dur_us = _raw_tot_dur
        dur_cov_complete = bool(all_durs_present and not identity_ambiguous)
    _raw_obs_dur = sum(float(d) for d in durs if d is not None) if any(d is not None for d in durs) else None
    observed_dur_sum_us = _raw_obs_dur if (_raw_obs_dur is not None and math.isfinite(_raw_obs_dur)) else None

    # For widely separated exponents, scaling both operands first can underflow the product.
    def _scaled_weighted_mean(pairs: list[tuple[float, float]]) -> float | None:
        if not pairs:
            return None
        loc_max_w = max(w for _, w in pairs)
        loc_min_w = min(w for _, w in pairs)
        loc_max_v = max(abs(fv) for fv, _ in pairs)
        if loc_max_w <= 0.0 or not math.isfinite(loc_max_w):
            return None
        if loc_max_v == 0.0:
            return 0.0
        need_exact = (loc_min_w > 0.0 and (loc_max_w / loc_min_w) > 1e150) or loc_max_w > 1e150 or loc_min_w < 1e-150 or loc_max_v > 1e150
        if need_exact:
            try:
                num_fr = Fraction(0)
                den_fr = Fraction(0)
                for fv, w in pairs:
                    wf = Fraction.from_float(w)
                    num_fr += Fraction.from_float(fv) * wf
                    den_fr += wf
                if den_fr <= 0:
                    return None
                res_ex = float(num_fr / den_fr)
                return res_ex if math.isfinite(res_ex) else None
            except (OverflowError, ValueError):
                return None
        try:
            den = math.fsum(w / loc_max_w for _, w in pairs)
            if den <= 0.0 or not math.isfinite(den):
                return None
            num_s = math.fsum((fv / loc_max_v) * (w / loc_max_w) for fv, w in pairs)
            if not math.isfinite(num_s):
                return None
            res = (num_s / den) * loc_max_v
            return res if math.isfinite(res) else None
        except OverflowError:
            return None

    def _agg_mean_with_cov(field: str) -> tuple[float | None, dict[str, int]]:
        pairs: list[tuple[float, float]] = []
        for r, w in zip(raw_kernels, weights):
            v = r.get(field)
            if v is not None and math.isfinite(w) and w > 0.0:
                fv = float(v)
                if math.isfinite(fv):
                    pairs.append((fv, w))
        covered = len(pairs)
        cov_info = {"covered_launches": covered, "total_discovered_launches": n_discovered}
        res = _scaled_weighted_mean(pairs)
        return (round(res, 3) if res is not None else None), cov_info

    # Scale-normalized pooled sectors/request with exact underflow guard matching per-kernel `_safe_sectors_per_req`
    sr_pairs: list[tuple[float, float]] = []
    for r in raw_kernels:
        if r.get("gmem_load_sectors") is not None and r.get("gmem_load_requests") is not None:
            sv = float(r["gmem_load_sectors"])
            rv = float(r["gmem_load_requests"])
            if math.isfinite(sv) and math.isfinite(rv) and rv > 0.0:
                sr_pairs.append((sv, rv))
    if sr_pairs:
        try:
            sec_fr = sum((Fraction.from_float(s) for s, _ in sr_pairs), Fraction(0))
            req_fr = sum((Fraction.from_float(r) for _, r in sr_pairs), Fraction(0))
            if req_fr > 0:
                ratio_fr = sec_fr / req_fr
                raw_pooled_ex = float(ratio_fr)
                if math.isfinite(raw_pooled_ex) and (raw_pooled_ex > 0.0 or sec_fr == 0):
                    raw_pooled: float | None = raw_pooled_ex
                else:
                    raw_pooled = None
            else:
                raw_pooled = None
        except (OverflowError, ValueError):
            raw_pooled = None
        pooled_sec_per_req = round(raw_pooled, 3) if raw_pooled is not None else None
    else:
        pooled_sec_per_req = None

    # Complete bank conflicts total ONLY if EVERY discovered kernel parsed, identity is unambiguous, and all have ld+st coverage
    all_bc_complete = bool(
        all_discovered_parsed
        and (not identity_ambiguous)
        and all(r.get("bank_conflicts_coverage") == "complete" for r in raw_kernels)
    )
    if all_bc_complete:
        _raw_bc = sum(float(r["smem_bank_conflicts_total"]) for r in raw_kernels)
        total_bc: float | None = round(_raw_bc, 1) if math.isfinite(_raw_bc) else None
        bc_agg_cov = "complete" if total_bc is not None else "overflow"
    else:
        obs_bc = [
            float(r["smem_bank_conflicts_ld"] or 0.0) + float(r["smem_bank_conflicts_st"] or 0.0)
            for r in raw_kernels
            if r.get("smem_bank_conflicts_ld") is not None or r.get("smem_bank_conflicts_st") is not None
        ]
        total_bc = None
        bc_agg_cov = "partial" if obs_bc else "none"
    any_bc_positive = any(
        (r.get("smem_bank_conflicts_ld") or 0.0) > 0.0 or (r.get("smem_bank_conflicts_st") or 0.0) > 0.0
        for r in raw_kernels
    )

    # Aggregate warp stalls using normalized weights (immune to 1e308 duration overflow!) + per-key coverage
    def _agg_stall_dict(dict_field: str) -> tuple[dict[str, float], dict[str, float], dict[str, dict[str, int]], bool]:
        slot_prefix = "stall_pct:" if dict_field == "warp_stalls_pct" else "stall_cpi:"
        bad_keys = {
            sl.split(":", 1)[1].strip()
            for r in raw_kernels
            for sl in ((r.get("invalid_slots") or []) + (r.get("conflicting_slots") or []))
            if isinstance(sl, str) and sl.startswith(slot_prefix) and sl.split(":", 1)[1].strip()
        }
        keys = sorted({sk for r in raw_kernels for sk in (r.get(dict_field) or {}).keys()} | bad_keys)
        if not keys:
            return {}, {}, {}, False
        raw_out: dict[str, float] = {}
        rounded_out: dict[str, float] = {}
        cov_out: dict[str, dict[str, int]] = {}
        complete_cov = all_discovered_parsed
        if bad_keys - {"selected"}:
            complete_cov = False
        for sk in keys:
            pairs_s: list[tuple[float, float]] = []
            for r, w in zip(raw_kernels, weights):
                v = (r.get(dict_field) or {}).get(sk)
                if v is not None and math.isfinite(w) and w > 0.0:
                    fv = float(v)
                    if math.isfinite(fv):
                        pairs_s.append((fv, w))
            covered = len(pairs_s)
            cov_out[sk] = {"covered_launches": covered, "total_discovered_launches": n_discovered}
            # `selected` is excluded from dominant stall competition and must not poison completeness
            if sk != "selected" and covered != len(raw_kernels):
                complete_cov = False
            if pairs_s:
                val_raw = _scaled_weighted_mean(pairs_s)
                if val_raw is not None:
                    raw_out[sk] = val_raw
                    rounded_out[sk] = round(val_raw, 3)
        return raw_out, rounded_out, cov_out, complete_cov

    raw_agg_stalls_pct, agg_stalls_pct, agg_stalls_pct_cov, pct_stall_complete = _agg_stall_dict("warp_stalls_pct")
    raw_agg_stalls_cpi, agg_stalls_cpi, agg_stalls_cpi_cov, cpi_stall_complete = _agg_stall_dict("warp_stalls_cycles_per_issue")
    pos_pct_raw = {k: v for k, v in raw_agg_stalls_pct.items() if k != "selected" and v > 0.0}
    pos_cpi_raw = {k: v for k, v in raw_agg_stalls_cpi.items() if k != "selected" and v > 0.0}
    dom_stall: str | None = None
    dom_tied: list[str] = []
    dom_scale: str | None = None
    dom_cov = "none"
    if pos_pct_raw and pct_stall_complete:
        mx = max(pos_pct_raw.values())
        dom_tied = sorted(k for k, v in pos_pct_raw.items() if abs(v - mx) <= 1e-12)
        dom_stall = dom_tied[0]
        dom_scale = f"{weight_prefix}_pct_of_active_warps"
        dom_cov = "complete"
    elif pos_cpi_raw and cpi_stall_complete:
        mx = max(pos_cpi_raw.values())
        dom_tied = sorted(k for k, v in pos_cpi_raw.items() if abs(v - mx) <= 1e-12)
        dom_stall = dom_tied[0]
        dom_scale = f"{weight_prefix}_cycles_per_issued_inst"
        dom_cov = "complete"
    elif pos_pct_raw or pos_cpi_raw:
        dom_cov = "incomplete_disjoint_kernel_coverage"

    all_have_sm_dram = bool(
        all_discovered_parsed
        and all(r.get("compute_throughput_pct") is not None and r.get("dram_throughput_pct") is not None for r in raw_kernels)
    )
    agg_ach_occ, cov_ach_occ = _agg_mean_with_cov("achieved_occupancy_pct")
    agg_theo_occ, cov_theo_occ = _agg_mean_with_cov("theoretical_occupancy_pct")
    agg_comp, cov_comp = _agg_mean_with_cov("compute_throughput_pct")
    agg_dram, cov_dram = _agg_mean_with_cov("dram_throughput_pct")
    agg_mem_sub, cov_mem_sub = _agg_mean_with_cov("memory_subsystem_throughput_pct")
    agg_l1, cov_l1 = _agg_mean_with_cov("l1_hit_rate_pct")
    agg_l2, cov_l2 = _agg_mean_with_cov("l2_hit_rate_pct")
    agg_sec_req, cov_sec_req = _agg_mean_with_cov("gmem_load_sectors_per_req")
    agg_gmem_eff, cov_gmem_eff = _agg_mean_with_cov("gmem_load_efficiency_pct")
    agg_wall: str | None = None
    if all_have_sm_dram and agg_comp is not None and agg_dram is not None:
        if len(raw_kernels) == 1:
            agg_wall = raw_kernels[0]["inferred_wall_heuristic"]
        else:
            unique_walls = {r["inferred_wall_heuristic"] for r in raw_kernels}
            agg_wall = next(iter(unique_walls)) if len(unique_walls) == 1 else "mixed_multi_kernel"

    max_regs = max((r["registers_per_thread"] for r in raw_kernels if r["registers_per_thread"] is not None), default=None)
    max_smem = max((r["shared_mem_per_block_kib"] for r in raw_kernels if r["shared_mem_per_block_kib"] is not None), default=None)

    def _round_dur_preserve_pos(val: float | None, ndigits: int = 3) -> float | None:
        if val is None or not math.isfinite(val):
            return None
        rv = round(float(val), ndigits)
        if val > 0.0 and rv == 0.0:
            return float(f"{float(val):.4g}")
        return rv

    aggregate = {
        "aggregation_mode": agg_mode,
        "all_discovered_kernels_parsed": all_discovered_parsed,
        "duration_coverage_complete": dur_cov_complete,
        "total_duration_us": _round_dur_preserve_pos(total_dur_us, 3),
        "observed_duration_sum_us": _round_dur_preserve_pos(observed_dur_sum_us, 3),
        "total_duration_us_raw": total_dur_us,
        "observed_duration_sum_us_raw": observed_dur_sum_us,
        "mean_achieved_occupancy_pct": agg_ach_occ,
        "mean_theoretical_occupancy_pct": agg_theo_occ,
        "max_registers_per_thread": max_regs,
        "max_shared_mem_per_block_kib": round(float(max_smem), 3) if max_smem is not None else None,
        "mean_compute_throughput_pct": agg_comp,
        "mean_dram_throughput_pct": agg_dram,
        "mean_memory_subsystem_throughput_pct": agg_mem_sub,
        "mean_l1_hit_rate_pct": agg_l1,
        "mean_l2_hit_rate_pct": agg_l2,
        "pooled_gmem_load_sectors_per_req": pooled_sec_per_req,
        "mean_gmem_load_sectors_per_req": agg_sec_req,
        "mean_gmem_load_efficiency_pct": agg_gmem_eff,
        "scalar_metric_coverage": {
            "achieved_occupancy_pct": cov_ach_occ,
            "theoretical_occupancy_pct": cov_theo_occ,
            "compute_throughput_pct": cov_comp,
            "dram_throughput_pct": cov_dram,
            "memory_subsystem_throughput_pct": cov_mem_sub,
            "l1_hit_rate_pct": cov_l1,
            "l2_hit_rate_pct": cov_l2,
            "gmem_load_sectors_per_req": cov_sec_req,
            "gmem_load_efficiency_pct": cov_gmem_eff,
        },
        "total_smem_bank_conflicts": total_bc,
        "bank_conflicts_coverage": bc_agg_cov,
        "any_smem_bank_conflict_observed": any_bc_positive,
        "warp_stalls_pct": agg_stalls_pct,
        "warp_stalls_pct_coverage": agg_stalls_pct_cov,
        "warp_stalls_cycles_per_issue": agg_stalls_cpi,
        "warp_stalls_cycles_per_issue_coverage": agg_stalls_cpi_cov,
        "dominant_stall": dom_stall,
        "dominant_stall_tied": dom_tied if len(dom_tied) > 1 else [],
        "dominant_stall_scale": dom_scale,
        "dominant_stall_coverage": dom_cov,
        "inferred_wall_heuristic": agg_wall,
    }
    return aggregate
