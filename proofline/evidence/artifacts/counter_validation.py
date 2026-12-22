"""Validate pre-parsed launch records, including unrounded values."""

from __future__ import annotations

import math
import re
from fractions import Fraction
from typing import Any

from .values import (
    _finite_float_or_none,
    _fmt_int_safe,
    _fmt_val_safe,
    _frac_to_finite_float,
    _safe_sectors_per_req,
    _strict_nonneg_int,
    _valid_regs_domain,
)

_NCU_DISPLAY_ROUND_TOL: dict[str, float] = {
    "duration_us": 0.0015,
    "registers_per_thread": 0.0,
    "theoretical_occupancy_pct": 0.015,
    "achieved_occupancy_pct": 0.015,
    "gmem_load_sectors": 0.15,
    "gmem_load_requests": 0.15,
    "gmem_load_efficiency_pct": 0.015,
    "gmem_load_sectors_per_req": 0.0015,
    "smem_bank_conflicts_ld": 0.15,
    "smem_bank_conflicts_st": 0.15,
    "smem_bank_conflicts_total": 0.15,
    "smem_ld_requests": 0.15,
    "smem_st_requests": 0.15,
    "smem_requests_total": 0.15,
    "smem_ld_wavefronts": 0.15,
    "smem_st_wavefronts": 0.15,
    "smem_wavefronts_total": 0.15,
    "compute_throughput_pct": 0.015,
    "dram_throughput_pct": 0.015,
    "memory_subsystem_throughput_pct": 0.015,
    "l1_hit_rate_pct": 0.015,
    "l2_hit_rate_pct": 0.015,
}

_NCU_DISPLAY_ROUND_DIGITS: dict[str, int] = {
    "duration_us": 3,
    "registers_per_thread": 0,
    "theoretical_occupancy_pct": 2,
    "achieved_occupancy_pct": 2,
    "gmem_load_sectors": 1,
    "gmem_load_requests": 1,
    "gmem_load_efficiency_pct": 2,
    "gmem_load_sectors_per_req": 3,
    "smem_bank_conflicts_ld": 1,
    "smem_bank_conflicts_st": 1,
    "smem_bank_conflicts_total": 1,
    "smem_ld_requests": 1,
    "smem_st_requests": 1,
    "smem_requests_total": 1,
    "smem_ld_wavefronts": 1,
    "smem_st_wavefronts": 1,
    "smem_wavefronts_total": 1,
    "compute_throughput_pct": 2,
    "dram_throughput_pct": 2,
    "memory_subsystem_throughput_pct": 2,
    "l1_hit_rate_pct": 2,
    "l2_hit_rate_pct": 2,
    "shared_mem_per_block_kib": 3,
    "shared_mem_allocated_kib": 3,
    "shared_mem_static_kib": 3,
    "shared_mem_dynamic_kib": 3,
}

_NCU_PCT_0_100_KEYS = frozenset(
    {
        "theoretical_occupancy_pct",
        "achieved_occupancy_pct",
        "gmem_load_efficiency_pct",
        "l1_hit_rate_pct",
        "l2_hit_rate_pct",
    }
)
_NCU_PCT_0_300_KEYS = frozenset(
    {
        "compute_throughput_pct",
        "dram_throughput_pct",
        "memory_subsystem_throughput_pct",
    }
)
_NCU_AUX_COUNTER_KEYS = (
    "shared_mem_per_block_kib",
    "shared_mem_allocated_kib",
    "shared_mem_static_kib",
    "shared_mem_dynamic_kib",
)
_NCU_AUX_ROUND_TOL: dict[str, float] = {k: 0.0015 for k in _NCU_AUX_COUNTER_KEYS}
_VALID_NCU_SMEM_COV = frozenset({"complete", "partial_ld_only", "partial_st_only", "none"})


_NCU_INTERNAL_SLOT_TO_PUBLIC: dict[str, tuple[str, ...]] = {
    "smem_static": ("shared_mem_static_kib",),
    "smem_dynamic": ("shared_mem_dynamic_kib",),
    "smem_requested": ("shared_mem_per_block_kib",),
    "smem_allocated": ("shared_mem_allocated_kib",),
    "duration": ("duration_us",),
}


LaunchId = tuple[str, str | int] | None


def _canonical_launch_id_key(raw_kid: object) -> LaunchId:
    """Canonical hashable launch ID key unifying ASCII int and decimal str safely beyond int_max_str_digits."""
    if raw_kid is None or isinstance(raw_kid, bool):
        return None
    if isinstance(raw_kid, int):
        return ("int", raw_kid)
    if isinstance(raw_kid, str):
        s = raw_kid.strip()
        if not s:
            return None
        if re.fullmatch(r"-?(?:0|[1-9][0-9]*)", s):
            if s == "-0":
                return ("int", 0)
            try:
                return ("int", int(s))
            except ValueError:
                return ("big_int_str", s)
        return ("str", s)
    return ("other", _fmt_val_safe(raw_kid))


def _check_sum_identity(
    eff: dict[str, float | None],
    idx: int,
    tot_key: str,
    ld_key: str,
    st_key: str,
    *,
    is_raw: bool = False,
    coverage: str | None = None,
) -> str | None:
    tot = eff.get(tot_key)
    ld = eff.get(ld_key)
    st = eff.get(st_key)
    if tot is None:
        return None
    base_tol = 1e-6 if is_raw else 0.2
    # Strictly forbid zero-vs-positive fabrication regardless of rounding tolerance
    if ld is not None and st is not None:
        if ld == 0.0 and st == 0.0 and tot > 0.0:
            return f"ncu kernels[{idx}] fabricated positive {tot_key}={tot} with 0 {ld_key} and 0 {st_key}"
        if tot == 0.0 and (ld > 0.0 or st > 0.0):
            return f"ncu kernels[{idx}] contradictory {tot_key}=0 with positive {ld_key}/{st_key}"
        s_ls = ld + st
        if not math.isfinite(s_ls):
            return f"ncu kernels[{idx}] {ld_key}+{st_key} overflowed float64 against finite {tot_key}={tot}"
        # Raw unrounded sums must agree to float64 ULP precision (never 1e-6 relative slack on exact integer counts! Kills R13 P1-03!).
        ulp_tol = 4.0 * math.ulp(max(1.0, abs(tot), abs(s_ls)))
        sum_tol = ulp_tol if is_raw else max(0.2, ulp_tol)
        if abs(tot - s_ls) > sum_tol:
            return f"ncu kernels[{idx}] contradictory {tot_key}={tot} vs {ld_key}+{st_key}={s_ls}"
    elif ld is not None:
        if ld > 0.0 and tot == 0.0:
            return f"ncu kernels[{idx}] contradictory {tot_key}=0 with positive {ld_key}={ld}"
        if coverage == "partial_ld_only":
            if ld == 0.0 and tot > 0.0:
                return f"ncu kernels[{idx}] fabricated positive {tot_key}={tot} with {ld_key}=0 under partial_ld_only coverage"
            # Parser copies single-direction partial totals directly (`tot == ld`), so enforce exact/display equality (no large relative slack! Kills R10 P1-07!)
            partial_tol = 0.0 if is_raw else 0.15
            if abs(tot - ld) > partial_tol:
                return f"ncu kernels[{idx}] partial_ld_only {tot_key}={tot} contradicts {ld_key}={ld}"
        # Uniform unlabeled (`coverage is None`) semantics: `total` is a superset `tot >= ld` regardless of whether `ld == 0` or `ld > 0`
        if tot + base_tol < ld:
            return f"ncu kernels[{idx}] {tot_key}={tot} < {ld_key}={ld}"
    elif st is not None:
        if st > 0.0 and tot == 0.0:
            return f"ncu kernels[{idx}] contradictory {tot_key}=0 with positive {st_key}={st}"
        if coverage == "partial_st_only":
            if st == 0.0 and tot > 0.0:
                return f"ncu kernels[{idx}] fabricated positive {tot_key}={tot} with {st_key}=0 under partial_st_only coverage"
            partial_tol = 0.0 if is_raw else 0.15
            if abs(tot - st) > partial_tol:
                return f"ncu kernels[{idx}] partial_st_only {tot_key}={tot} contradicts {st_key}={st}"
        if tot + base_tol < st:
            return f"ncu kernels[{idx}] {tot_key}={tot} < {st_key}={st}"
    return None


def _ncu_kernel_has_any_counter(k: dict[str, Any]) -> bool:
    raw_metrics: object = k.get("raw_metrics")
    rm: dict[str, object] = raw_metrics if isinstance(raw_metrics, dict) else {}
    for fkey in _NCU_DISPLAY_ROUND_TOL:
        if k.get(fkey) is not None or rm.get(fkey) is not None:
            return True
    for akey in _NCU_AUX_COUNTER_KEYS:
        if k.get(akey) is not None or rm.get(akey) is not None:
            return True
    for skey in ("warp_stalls_pct", "warp_stalls_cycles_per_issue"):
        for src in (k, rm):
            sv = src.get(skey)
            if isinstance(sv, dict) and any(v is not None for v in sv.values()):
                return True
    return False


def _validate_preparsed_ncu(rep: Any) -> tuple[bool, str | None]:
    if not isinstance(rep, dict):
        return False, "ncu artifact is not a dict"
    if rep.get("status") != "ok" or rep.get("evidence") != "MEASURED":
        return False, f"ncu status/evidence not MEASURED ok ({_fmt_val_safe(rep.get('status'))}, {_fmt_val_safe(rep.get('evidence'))})"
    ks = rep.get("kernels")
    if not isinstance(ks, list) or len(ks) == 0:
        return False, "ncu kernels field is missing, empty, or not a list"
    if "identity_ambiguous" in rep and rep["identity_ambiguous"] is not None and not isinstance(rep["identity_ambiguous"], bool):
        return False, "ncu identity_ambiguous must be bool"
    amb_k_list = rep.get("identity_ambiguous_kernels")
    if amb_k_list is not None:
        if not isinstance(amb_k_list, list) or any(not isinstance(x, str) or not x.strip() for x in amb_k_list):
            return False, "ncu identity_ambiguous_kernels must be list[str]"
    amb_k_set = {x.strip() for x in (amb_k_list or [])}
    amb_seg_raw = rep.get("identity_ambiguous_segments")
    amb_seg_set: set[tuple[int, str]] | None = None
    if amb_seg_raw is not None:
        if not isinstance(amb_seg_raw, list):
            return False, "ncu identity_ambiguous_segments must be a list"
        amb_seg_set = set()
        for item in amb_seg_raw:
            if not isinstance(item, dict):
                return False, "ncu identity_ambiguous_segments entries must be dicts"
            seg_i = _strict_nonneg_int(item.get("report_segment"))
            kn_i = item.get("kernel_name")
            if seg_i is None or not isinstance(kn_i, str) or not kn_i.strip():
                return False, "ncu identity_ambiguous_segments entry has invalid report_segment/kernel_name"
            amb_seg_set.add((seg_i, kn_i.strip()))
    # Cross-validate artifact-level ambiguity lists so empty segment list NEVER masks kernel-level ambiguity
    if amb_seg_set is not None and amb_k_list is not None:
        if {kn_s for _, kn_s in amb_seg_set} != amb_k_set:
            return False, "ncu identity_ambiguous_segments contradicts identity_ambiguous_kernels"
    if rep.get("identity_ambiguous") is False and (amb_k_set or (amb_seg_set and len(amb_seg_set) > 0)):
        return False, "ncu identity_ambiguous=False contradicted by non-empty identity_ambiguous_kernels/segments"
    for w_key in ("warnings", "parse_errors"):
        wv = rep.get(w_key)
        if wv is not None:
            if not isinstance(wv, list):
                return False, f"ncu {w_key} must be a list"
            if w_key == "parse_errors":
                if any((not isinstance(e, str)) or (not e.strip()) for e in wv):
                    return False, "ncu parse_errors entries must be non-empty strings"
                if len(wv) > 0:
                    return False, "ncu status='ok' contradicted by non-empty parse_errors"
    any_parsed_counter = False
    seen_launch_seqs: set[int] = set()
    seen_seg_ids: dict[tuple[int, Any], list[dict[str, Any]]] = {}
    for idx, k in enumerate(ks):
        if not isinstance(k, dict):
            return False, f"ncu kernels[{idx}] is not a dict"
        kn = k.get("kernel_name")
        if not isinstance(kn, str) or not kn.strip():
            return False, f"ncu kernels[{idx}].kernel_name invalid"
        for ikey in ("report_segment", "launch_seq"):
            if ikey in k and k[ikey] is not None:
                if _strict_nonneg_int(k[ikey]) is None:
                    return False, f"ncu kernels[{idx}].{ikey} must be a non-negative int, got {_fmt_val_safe(k[ikey])}"
        # Reject duplicate launch_seq across launches using safe big-int formatting
        if k.get("launch_seq") is not None:
            lseq_v = int(k["launch_seq"])
            if lseq_v in seen_launch_seqs:
                return False, f"ncu kernels[{idx}] duplicate launch_seq={_fmt_int_safe(lseq_v)}"
            seen_launch_seqs.add(lseq_v)
        for bkey in ("parsed", "identity_ambiguous", "gmem_load_sectors_per_req_from_scaled_units"):
            bv = k.get(bkey)
            if bv is not None and not isinstance(bv, bool):
                return False, f"ncu kernels[{idx}].{bkey} must be bool"
        seg_v = int(k.get("report_segment") or 0)
        # Scope artifact-level ambiguity by `(report_segment, kernel_name)` ONLY when non-empty
        if amb_seg_set:
            if (seg_v, kn.strip()) in amb_seg_set and k.get("identity_ambiguous") is False:
                return False, f"ncu kernels[{idx}] ({kn!r}, segment={_fmt_int_safe(seg_v)}) claims identity_ambiguous=False contradicting identity_ambiguous_segments"
        elif amb_k_set and kn.strip() in amb_k_set and k.get("identity_ambiguous") is False:
            return False, f"ncu kernels[{idx}] ({kn!r}) claims identity_ambiguous=False contradicting identity_ambiguous_kernels"
        if rep.get("format") == "details_long" and _canonical_launch_id_key(k.get("id")) is None and k.get("identity_ambiguous") is not True:
            return False, f"ncu details_long kernels[{idx}] missing launch id must set identity_ambiguous=True"
        # Track duplicate `(report_segment, id)` safely without calling `str(10**5000)`
        raw_kid = k.get("id")
        kid_key = _canonical_launch_id_key(raw_kid)
        if kid_key is not None:
            seen_seg_ids.setdefault((seg_v, kid_key), []).append(k)
        cslots = k.get("conflicting_slots")
        if cslots is not None:
            if not isinstance(cslots, list) or any(not isinstance(s, str) for s in cslots):
                return False, f"ncu kernels[{idx}].conflicting_slots must be list[str]"
        islots = k.get("invalid_slots")
        if islots is not None:
            if not isinstance(islots, list) or any(not isinstance(s, str) for s in islots):
                return False, f"ncu kernels[{idx}].invalid_slots must be list[str]"
        rm = k.get("raw_metrics")
        if rm is not None and not isinstance(rm, dict):
            return False, f"ncu kernels[{idx}].raw_metrics must be dict"
        if isinstance(rm, dict) and "exact_rationals" in rm and rm["exact_rationals"] is not None:
            er_m = rm["exact_rationals"]
            if not isinstance(er_m, dict):
                return False, f"ncu kernels[{idx}].raw_metrics.exact_rationals must be dict"
            for er_k, er_v in er_m.items():
                if not isinstance(er_k, str) or not isinstance(er_v, str) or "/" not in er_v or len(er_v) > 2048:
                    return False, f"ncu kernels[{idx}].raw_metrics.exact_rationals[{er_k!r}] malformed"
                try:
                    er_fr = Fraction(er_v)
                except Exception:
                    return False, f"ncu kernels[{idx}].raw_metrics.exact_rationals[{er_k!r}] invalid rational"
                er_flt = _frac_to_finite_float(er_fr)
                if er_flt is None:
                    return False, f"ncu kernels[{idx}].raw_metrics.exact_rationals[{er_k!r}] overflows float64"
                if er_fr < 0:
                    return False, f"ncu kernels[{idx}].raw_metrics.exact_rationals[{er_k!r}] negative: {er_v}"
                if er_k == "registers_per_thread" and (er_fr.denominator != 1 or _valid_regs_domain(int(er_fr)) is None):
                    return False, f"ncu kernels[{idx}].raw_metrics.exact_rationals[{er_k!r}] out of physical domain [1..255]"
                if er_k in _NCU_PCT_0_100_KEYS and er_fr > 100:
                    return False, f"ncu kernels[{idx}].raw_metrics.exact_rationals[{er_k!r}] exceeds 100%"
                if er_k in _NCU_PCT_0_300_KEYS and er_fr > 300:
                    return False, f"ncu kernels[{idx}].raw_metrics.exact_rationals[{er_k!r}] exceeds 300%"
                if er_k in rm:
                    rm_cmp = rm[er_k]
                    if rm_cmp is None:
                        return False, f"ncu kernels[{idx}].raw_metrics.exact_rationals[{er_k!r}] contradicts raw_metrics.{er_k}=None"
                    rm_flt = _finite_float_or_none(rm_cmp)
                    if isinstance(rm_cmp, (int, float)) and not isinstance(rm_cmp, bool) and rm_flt is not None:
                        if er_flt != rm_flt:
                            return False, f"ncu kernels[{idx}].raw_metrics.exact_rationals[{er_k!r}] contradicts {rm_cmp}"
                if er_k in k:
                    k_cmp = k[er_k]
                    if k_cmp is None:
                        return False, f"ncu kernels[{idx}].raw_metrics.exact_rationals[{er_k!r}] contradicts top-level {er_k}=None"
                    k_flt = _finite_float_or_none(k_cmp)
                    if isinstance(k_cmp, (int, float)) and not isinstance(k_cmp, bool) and k_flt is not None:
                        disp_tol = _NCU_DISPLAY_ROUND_TOL.get(er_k, _NCU_AUX_ROUND_TOL.get(er_k, 0.0015))
                        eff_tol = min(disp_tol, 0.5 * (10.0 ** (-_NCU_DISPLAY_ROUND_DIGITS[er_k]))) if er_k in _NCU_DISPLAY_ROUND_DIGITS else disp_tol
                        if er_fr == 0 and k_flt > 0.0:
                            return False, f"ncu kernels[{idx}].raw_metrics.exact_rationals[{er_k!r}]=0 contradicts top-level {k_cmp}"
                        if abs(er_flt - k_flt) > (eff_tol + 4.0 * math.ulp(max(1.0, abs(er_flt), abs(k_flt)))):
                            return False, f"ncu kernels[{idx}].raw_metrics.exact_rationals[{er_k!r}] contradicts top-level {k_cmp}"
        # Validate types, finiteness, non-negativity, AND physical domains on main AND auxiliary counters
        all_scalar_keys = tuple(_NCU_DISPLAY_ROUND_TOL.keys()) + _NCU_AUX_COUNTER_KEYS
        for src in (k, rm) if isinstance(rm, dict) else (k,):
            for fkey in all_scalar_keys:
                if fkey in src and src[fkey] is not None:
                    v = src[fkey]
                    if isinstance(v, bool) or not isinstance(v, (int, float)):
                        return False, f"ncu kernels[{idx}].{fkey} has non-numeric value {_fmt_val_safe(v)}"
                    fv = _finite_float_or_none(v)
                    if fv is None or fv < 0.0:
                        return False, f"ncu kernels[{idx}].{fkey} has negative/non-finite value {_fmt_val_safe(v)}"
                    if fkey == "registers_per_thread" and _valid_regs_domain(v) is None:
                        return False, f"ncu kernels[{idx}].registers_per_thread out of physical domain [1..255]: {_fmt_val_safe(v)}"
                    if fkey in _NCU_PCT_0_100_KEYS and fv > 100.0:
                        return False, f"ncu kernels[{idx}].{fkey} exceeds 100%: {_fmt_val_safe(v)}"
                    if fkey in _NCU_PCT_0_300_KEYS and fv > 300.0:
                        return False, f"ncu kernels[{idx}].{fkey} exceeds 300%: {_fmt_val_safe(v)}"
        # Validate stall dictionaries on BOTH top-level AND raw_metrics + cross-check consistency
        for skey, max_sval in (("warp_stalls_pct", 100.0), ("warp_stalls_cycles_per_issue", None)):
            for src_lbl, src in (("top-level", k), ("raw_metrics", rm)) if isinstance(rm, dict) else (("top-level", k),):
                if skey in src and src[skey] is not None:
                    sv = src[skey]
                    if not isinstance(sv, dict):
                        return False, f"ncu kernels[{idx}] {src_lbl} {skey} must be a dict"
                    seen_st_keys: set[str] = set()
                    for st_name, st_val in sv.items():
                        if not isinstance(st_name, str) or not st_name.strip():
                            return False, f"ncu kernels[{idx}] {src_lbl} {skey} has invalid stall key {_fmt_val_safe(st_name)}"
                        st_clean = st_name.strip()
                        if st_clean in seen_st_keys:
                            return False, f"ncu kernels[{idx}] {src_lbl} {skey} has duplicate stripped stall key {st_clean!r}"
                        seen_st_keys.add(st_clean)
                        if st_val is None:
                            continue
                        if isinstance(st_val, bool) or not isinstance(st_val, (int, float)):
                            return False, f"ncu kernels[{idx}] {src_lbl} {skey}[{st_name!r}] has non-numeric value {_fmt_val_safe(st_val)}"
                        sfv = _finite_float_or_none(st_val)
                        if sfv is None or sfv < 0.0 or (max_sval is not None and sfv > max_sval):
                            return False, f"ncu kernels[{idx}] {src_lbl} {skey}[{st_name!r}] out of domain: {_fmt_val_safe(st_val)}"
            if isinstance(rm, dict) and skey in k and skey in rm:
                k_sv = k[skey]
                r_sv = rm[skey]
                if (k_sv is None) != (r_sv is None):
                    return False, f"ncu kernels[{idx}] top-level {skey} contradicts raw_metrics.{skey}"
                if isinstance(k_sv, dict) and isinstance(r_sv, dict):
                    k_clean = {sk.strip(): float(sv) for sk, sv in k_sv.items() if sv is not None}
                    r_clean = {sk.strip(): float(sv) for sk, sv in r_sv.items() if sv is not None}
                    if set(k_clean.keys()) != set(r_clean.keys()):
                        return False, f"ncu kernels[{idx}] top-level {skey} keys contradict raw_metrics.{skey}"
                    for sk_c in k_clean:
                        # Directional zero/positive consistency + 3-decimal display rounding tolerance 0.0015
                        kv_st = k_clean[sk_c]
                        rv_st = r_clean[sk_c]
                        if rv_st == 0.0 and kv_st > 0.0:
                            return False, f"ncu kernels[{idx}] top-level {skey}[{sk_c!r}]={kv_st} contradicts raw_metrics=0.0"
                        if rv_st > 0.0 and kv_st == 0.0 and round(rv_st, 3) > 0.0:
                            return False, f"ncu kernels[{idx}] top-level {skey}[{sk_c!r}]=0.0 contradicts positive raw_metrics={rv_st}"
                        if abs(kv_st - rv_st) > max(0.0015, 1e-9 * max(1.0, abs(rv_st))):
                            return False, f"ncu kernels[{idx}] top-level {skey}[{sk_c!r}]={kv_st} contradicts raw_metrics={rv_st}"
        # Validate top-level vs raw_metrics consistency (including None vs non-None shadowing — kills P0-08 & R9 P2-05!)
        if isinstance(rm, dict):
            rm_scaled = rm.get("gmem_load_sectors_per_req_from_scaled_units")
            if rm_scaled is not None and not isinstance(rm_scaled, bool):
                return False, f"ncu kernels[{idx}].raw_metrics.gmem_load_sectors_per_req_from_scaled_units must be bool"
            if (
                "gmem_load_sectors_per_req_from_scaled_units" in k
                and "gmem_load_sectors_per_req_from_scaled_units" in rm
                and k["gmem_load_sectors_per_req_from_scaled_units"] is not None
                and rm_scaled is not None
                and k["gmem_load_sectors_per_req_from_scaled_units"] != rm_scaled
            ):
                return False, f"ncu kernels[{idx}] top-level gmem_load_sectors_per_req_from_scaled_units contradicts raw_metrics"
            for fkey in all_scalar_keys:
                rtol_v = _NCU_DISPLAY_ROUND_TOL.get(fkey, _NCU_AUX_ROUND_TOL.get(fkey, 0.0015))
                if fkey in k and fkey in rm:
                    if (k[fkey] is None) != (rm[fkey] is None):
                        return False, (
                            f"ncu kernels[{idx}] top-level {fkey}={_fmt_val_safe(k[fkey])} "
                            f"contradicts raw_metrics={_fmt_val_safe(rm[fkey])}"
                        )
                    if k[fkey] is not None and rm[fkey] is not None:
                        kv_f = float(k[fkey])
                        rv_f = float(rm[fkey])
                        # Directional zero/positive consistency: raw=0 NEVER rounds to positive display, and positive raw can display 0 ONLY if round(raw, digits) == 0
                        if rv_f == 0.0 and kv_f > 0.0:
                            return False, f"ncu kernels[{idx}] top-level {fkey}={kv_f} contradicts raw_metrics=0.0"
                        rdig = _NCU_DISPLAY_ROUND_DIGITS.get(fkey, 3)
                        if rv_f > 0.0 and kv_f == 0.0 and round(rv_f, rdig) > 0.0:
                            return False, f"ncu kernels[{idx}] top-level {fkey}=0.0 contradicts positive raw_metrics={rv_f}"
                        if abs(kv_f - rv_f) > max(rtol_v, 1e-9 * max(1.0, abs(rv_f))):
                            return False, f"ncu kernels[{idx}] top-level {fkey}={kv_f} contradicts raw_metrics={rv_f}"
        # Construct ONE unified effective metric view and enforce ALL coverage enums, sum identities & physical invariants
        eff: dict[str, float | None] = {}
        er_map_v = rm.get("exact_rationals") if (isinstance(rm, dict) and isinstance(rm.get("exact_rationals"), dict)) else {}
        for fkey in _NCU_DISPLAY_ROUND_TOL:
            rv = rm.get(fkey) if isinstance(rm, dict) else None
            tv = k.get(fkey)
            if rv is not None:
                val_eff: float | None = float(rv)
            elif isinstance(er_map_v.get(fkey), str):
                val_eff = float(Fraction(er_map_v[fkey]))
            else:
                val_eff = float(tv) if tv is not None else None
            eff[fkey] = val_eff
        for cov_k, tot_k, ld_k, st_k in (
            ("bank_conflicts_coverage", "smem_bank_conflicts_total", "smem_bank_conflicts_ld", "smem_bank_conflicts_st"),
            ("smem_requests_coverage", "smem_requests_total", "smem_ld_requests", "smem_st_requests"),
            ("smem_wavefronts_coverage", "smem_wavefronts_total", "smem_ld_wavefronts", "smem_st_wavefronts"),
        ):
            cov_v = k.get(cov_k)
            if cov_v is not None:
                if not isinstance(cov_v, str) or cov_v not in _VALID_NCU_SMEM_COV:
                    return False, f"ncu kernels[{idx}].{cov_k} has invalid coverage label {_fmt_val_safe(cov_v)}"
                load_value: float | None = eff.get(ld_k)
                store_value: float | None = eff.get(st_k)
                ld_p: bool = load_value is not None
                st_p: bool = store_value is not None
                if cov_v == "partial_ld_only" and (not ld_p or st_p):
                    return False, f"ncu kernels[{idx}].{cov_k}='partial_ld_only' requires {ld_k} present and {st_k} absent"
                if cov_v == "partial_st_only" and (not st_p or ld_p):
                    return False, f"ncu kernels[{idx}].{cov_k}='partial_st_only' requires {st_k} present and {ld_k} absent"
                if cov_v == "complete" and not (ld_p and st_p):
                    return False, f"ncu kernels[{idx}].{cov_k}='complete' requires both {ld_k} and {st_k} present"
                if cov_v == "none":
                    if eff.get(tot_k) is not None:
                        return False, f"ncu kernels[{idx}].{cov_k}='none' contradicted by present {tot_k}"
                    both_overflow: bool = (
                        load_value is not None and store_value is not None
                        and not math.isfinite(load_value + store_value)
                    )
                    if (ld_p or st_p) and not both_overflow:
                        return False, f"ncu kernels[{idx}].{cov_k}='none' contradicted by present directional counter ({ld_k}/{st_k})"
            present_trip_keys = [kk for kk in (tot_k, ld_k, st_k) if eff.get(kk) is not None]
            all_raw_trip = bool(
                isinstance(rm, dict) and present_trip_keys and all(rm.get(kk) is not None for kk in present_trip_keys)
            )
            sum_err = _check_sum_identity(eff, idx, tot_k, ld_k, st_k, is_raw=all_raw_trip, coverage=cov_v)
            if sum_err:
                return False, sum_err
        # Reject physically contradictory SMEM zero-requests vs positive-wavefronts per-direction, on totals, AND total-vs-direction
        for req_k, wf_k in (
            ("smem_ld_requests", "smem_ld_wavefronts"),
            ("smem_st_requests", "smem_st_wavefronts"),
        ):
            rv_sm = eff.get(req_k)
            wv_sm = eff.get(wf_k)
            if rv_sm is not None and wv_sm is not None:
                if (rv_sm == 0.0 and wv_sm > 0.0) or (rv_sm > 0.0 and wv_sm == 0.0):
                    return False, f"ncu kernels[{idx}] contradictory {req_k}={rv_sm} vs {wf_k}={wv_sm}"
        rv_tot_sm = eff.get("smem_requests_total")
        wv_tot_sm = eff.get("smem_wavefronts_total")
        req_cov = k.get("smem_requests_coverage")
        wf_cov = k.get("smem_wavefronts_coverage")
        # Compare totals directly ONLY when both totals declare the SAME coverage scope (complete + partial_ld_only is legal when only stores exist; kills R11 P1-03!)
        if rv_tot_sm is not None and wv_tot_sm is not None and req_cov == wf_cov:
            if (rv_tot_sm == 0.0 and wv_tot_sm > 0.0) or (rv_tot_sm > 0.0 and wv_tot_sm == 0.0):
                return False, f"ncu kernels[{idx}] contradictory smem_requests_total={rv_tot_sm} ({req_cov}) vs smem_wavefronts_total={wv_tot_sm} ({wf_cov})"
        # Derive per-direction zero-traffic facts FIRST across BOTH requests AND wavefronts (unlabeled total uses superset semantics: 0 implies BOTH ld=0 and st=0; kills R12 P0-03!)
        req_implies_zero_ld = bool(
            eff.get("smem_ld_requests") == 0.0
            or (rv_tot_sm == 0.0 and req_cov in ("complete", "partial_ld_only", None))
        )
        req_implies_zero_st = bool(
            eff.get("smem_st_requests") == 0.0
            or (rv_tot_sm == 0.0 and req_cov in ("complete", "partial_st_only", None))
        )
        wf_implies_zero_ld = bool(
            eff.get("smem_ld_wavefronts") == 0.0
            or (wv_tot_sm == 0.0 and wf_cov in ("complete", "partial_ld_only", None))
        )
        wf_implies_zero_st = bool(
            eff.get("smem_st_wavefronts") == 0.0
            or (wv_tot_sm == 0.0 and wf_cov in ("complete", "partial_st_only", None))
        )
        zero_ld = req_implies_zero_ld or wf_implies_zero_ld
        zero_st = req_implies_zero_st or wf_implies_zero_st
        zero_all = zero_ld and zero_st
        if zero_ld and (
            (eff.get("smem_ld_requests") or 0.0) > 0.0
            or (eff.get("smem_ld_wavefronts") or 0.0) > 0.0
            or (eff.get("smem_bank_conflicts_ld") or 0.0) > 0.0
        ):
            return False, f"ncu kernels[{idx}] positive SMEM load traffic/conflicts contradicts zero SMEM load evidence"
        if zero_st and (
            (eff.get("smem_st_requests") or 0.0) > 0.0
            or (eff.get("smem_st_wavefronts") or 0.0) > 0.0
            or (eff.get("smem_bank_conflicts_st") or 0.0) > 0.0
        ):
            return False, f"ncu kernels[{idx}] positive SMEM store traffic/conflicts contradicts zero SMEM store evidence"
        bc_tot_v = eff.get("smem_bank_conflicts_total")
        bc_cov_v = k.get("bank_conflicts_coverage")
        no_ld_bc = bool(zero_ld or (eff.get("smem_bank_conflicts_ld") == 0.0))
        no_st_bc = bool(zero_st or (eff.get("smem_bank_conflicts_st") == 0.0))
        for tot_nm, tot_v_sm, tot_cov_sm in (
            ("smem_requests_total", rv_tot_sm, req_cov),
            ("smem_wavefronts_total", wv_tot_sm, wf_cov),
            ("smem_bank_conflicts_total", bc_tot_v, bc_cov_v),
        ):
            if tot_v_sm is not None and tot_v_sm > 0.0:
                dir_zero_all = (no_ld_bc and no_st_bc) if tot_nm == "smem_bank_conflicts_total" else zero_all
                dir_zero_ld = no_ld_bc if tot_nm == "smem_bank_conflicts_total" else zero_ld
                dir_zero_st = no_st_bc if tot_nm == "smem_bank_conflicts_total" else zero_st
                if (
                    dir_zero_all
                    or (tot_cov_sm == "partial_ld_only" and dir_zero_ld)
                    or (tot_cov_sm == "partial_st_only" and dir_zero_st)
                ):
                    return False, f"ncu kernels[{idx}] positive {tot_nm}={tot_v_sm} ({tot_cov_sm}) contradicts zero SMEM traffic evidence"
        # Validate `gmem_load_sectors`, `gmem_load_requests`, and `gmem_load_sectors_per_req`
        g_sec = eff.get("gmem_load_sectors")
        g_req = eff.get("gmem_load_requests")
        g_spr = eff.get("gmem_load_sectors_per_req")
        if g_sec is not None and g_req is not None and g_req == 0.0 and g_sec > 0.0:
            return False, f"ncu kernels[{idx}] contradictory gmem_load_requests=0 with positive gmem_load_sectors={g_sec}"
        if g_sec is not None and g_sec > 0.0 and g_spr is not None and g_spr == 0.0:
            return False, f"ncu kernels[{idx}] contradictory gmem_load_sectors_per_req=0 with positive gmem_load_sectors={g_sec}"
        if g_sec is not None and g_req is not None and g_spr is not None:
            if g_req == 0.0:
                if g_spr > 0.0:
                    return False, f"ncu kernels[{idx}] gmem_load_sectors_per_req={g_spr} contradicts gmem_load_requests=0"
            else:
                exp_spr, spr_err_v = _safe_sectors_per_req(g_sec, g_req)
                if spr_err_v is not None or exp_spr is None:
                    return False, f"ncu kernels[{idx}] gmem_load_sectors/gmem_load_requests {spr_err_v or 'invalid'} against gmem_load_sectors_per_req={g_spr}"
                all_raw_spr = bool(
                    isinstance(rm, dict)
                    and rm.get("gmem_load_sectors") is not None
                    and rm.get("gmem_load_requests") is not None
                    and rm.get("gmem_load_sectors_per_req") is not None
                )
                if _get_raw_ncu_metric(k, "gmem_load_sectors_per_req_from_scaled_units") is True:
                    spr_tol = max(0.05, 0.05 * max(1.0, exp_spr, g_spr))
                elif all_raw_spr:
                    spr_tol = max(1e-9, 8.0 * math.ulp(max(1.0, exp_spr, g_spr)))
                else:
                    spr_tol = max(0.002, 1e-5 * max(1.0, exp_spr, g_spr))
                if abs(g_spr - exp_spr) > spr_tol:
                    return False, (
                        f"ncu kernels[{idx}] gmem_load_sectors_per_req={g_spr} contradicts "
                        f"gmem_load_sectors/gmem_load_requests={exp_spr:.4f}"
                    )
        # Unconditional shared_mem_coverage & static+dynamic==total & SMEM monotonicity identity check (NOT gated on coverage! Kills R13 P1-02 & R15 P1-05/P1-06!)
        eff_st_sm0 = _get_raw_ncu_metric(k, "shared_mem_static_kib")
        eff_dy_sm0 = _get_raw_ncu_metric(k, "shared_mem_dynamic_kib")
        eff_tot_sm0 = _get_raw_ncu_metric(k, "shared_mem_per_block_kib")
        eff_al_sm0 = _get_raw_ncu_metric(k, "shared_mem_allocated_kib")
        _sm_vals0 = [float(v) for v in (eff_st_sm0, eff_dy_sm0, eff_tot_sm0, eff_al_sm0) if v is not None]
        if any(not math.isfinite(sv) or sv < 0.0 for sv in _sm_vals0):
            return False, f"ncu kernels[{idx}] non-finite or negative shared_mem value"
        _sm_max0 = max([abs(sv) for sv in _sm_vals0] + [1.0])
        _sm_all_raw0 = bool(
            isinstance(rm, dict)
            and all(
                (v is None or rm.get(f_k) is not None)
                for f_k, v in (
                    ("shared_mem_static_kib", eff_st_sm0),
                    ("shared_mem_dynamic_kib", eff_dy_sm0),
                    ("shared_mem_per_block_kib", eff_tot_sm0),
                    ("shared_mem_allocated_kib", eff_al_sm0),
                )
            )
        )
        _sm_tol0 = (max(1e-6, 8.0 * math.ulp(_sm_max0)) if _sm_all_raw0 else max(0.15, 1e-4 * _sm_max0))
        _sm_mono_tol0 = max(0.15, 1e-4 * _sm_max0)
        _sm_req_mm_tol0 = (
            max(0.125, 1e-4 * _sm_max0)
            if (k.get("shared_mem_coverage") in (None, "complete_requested_direct"))
            else _sm_tol0
        )
        if eff_tot_sm0 is not None and eff_st_sm0 is not None and eff_dy_sm0 is not None:
            sum_req_sd0 = float(eff_st_sm0) + float(eff_dy_sm0)
            if not math.isfinite(sum_req_sd0) or abs(float(eff_tot_sm0) - sum_req_sd0) > _sm_req_mm_tol0:
                return False, (
                    f"ncu kernels[{idx}] shared_mem_per_block_kib={eff_tot_sm0} contradicts "
                    f"static+dynamic={sum_req_sd0}"
                )
        if eff_tot_sm0 is not None and eff_al_sm0 is not None and float(eff_tot_sm0) > float(eff_al_sm0) + _sm_mono_tol0:
            return False, f"ncu kernels[{idx}] shared_mem_per_block_kib={eff_tot_sm0} exceeds allocated={eff_al_sm0}"
        for _pk_nm, _pk_v in (("shared_mem_static_kib", eff_st_sm0), ("shared_mem_dynamic_kib", eff_dy_sm0)):
            if _pk_v is not None and eff_tot_sm0 is not None and float(_pk_v) > float(eff_tot_sm0) + _sm_mono_tol0:
                return False, f"ncu kernels[{idx}] {_pk_nm}={_pk_v} exceeds requested={eff_tot_sm0}"
            if _pk_v is not None and eff_al_sm0 is not None and float(_pk_v) > float(eff_al_sm0) + _sm_mono_tol0:
                return False, f"ncu kernels[{idx}] {_pk_nm}={_pk_v} exceeds allocated={eff_al_sm0}"

        smem_cov_decl = k.get("shared_mem_coverage")
        _valid_smem_cov_labels = {
            "complete_requested_direct",
            "complete_from_static_plus_dynamic",
            "partial_static_and_allocated",
            "partial_static_only",
            "partial_dynamic_and_allocated",
            "partial_dynamic_only",
            "allocated_only",
            "none",
        }
        if smem_cov_decl is not None:
            if not isinstance(smem_cov_decl, str) or smem_cov_decl not in _valid_smem_cov_labels:
                return False, f"ncu kernels[{idx}].shared_mem_coverage has invalid label {_fmt_val_safe(smem_cov_decl)}"
            if smem_cov_decl == "complete_from_static_plus_dynamic":
                if eff_st_sm0 is None or eff_dy_sm0 is None or eff_tot_sm0 is None:
                    return False, (
                        f"ncu kernels[{idx}].shared_mem_coverage='complete_from_static_plus_dynamic' "
                        "requires shared_mem_static_kib, shared_mem_dynamic_kib, and shared_mem_per_block_kib"
                    )
                sum_sd0 = float(eff_st_sm0) + float(eff_dy_sm0)
                all_raw_sd0 = bool(
                    isinstance(rm, dict)
                    and rm.get("shared_mem_static_kib") is not None
                    and rm.get("shared_mem_dynamic_kib") is not None
                    and rm.get("shared_mem_per_block_kib") is not None
                )
                sd_tol0 = (
                    4.0 * math.ulp(max(1.0, abs(float(eff_tot_sm0)), abs(sum_sd0)))
                    if all_raw_sd0
                    else max(0.002, 1e-6 * max(1.0, abs(sum_sd0)))
                )
                if not math.isfinite(sum_sd0) or abs(float(eff_tot_sm0) - sum_sd0) > sd_tol0:
                    return False, (
                        f"ncu kernels[{idx}] shared_mem_per_block_kib={eff_tot_sm0} contradicts "
                        f"static+dynamic={sum_sd0} under complete_from_static_plus_dynamic"
                    )
            elif smem_cov_decl == "complete_requested_direct":
                if eff_tot_sm0 is None:
                    return False, f"ncu kernels[{idx}].shared_mem_coverage='complete_requested_direct' requires shared_mem_per_block_kib"
                if eff_st_sm0 is not None and eff_dy_sm0 is not None:
                    sum_req_sd = float(eff_st_sm0) + float(eff_dy_sm0)
                    req_mm_tol = (
                        max(0.125, 1e-4 * max(1.0, abs(float(eff_tot_sm0)), abs(sum_req_sd)))
                        if math.isfinite(sum_req_sd)
                        else 0.125
                    )
                    if not math.isfinite(sum_req_sd) or abs(float(eff_tot_sm0) - sum_req_sd) > req_mm_tol:
                        return False, (
                            f"ncu kernels[{idx}] shared_mem_per_block_kib={eff_tot_sm0} contradicts "
                            f"static+dynamic={sum_req_sd} under complete_requested_direct"
                        )
            elif smem_cov_decl == "partial_static_and_allocated":
                if eff_st_sm0 is None or eff_al_sm0 is None or eff_dy_sm0 is not None or eff_tot_sm0 is not None:
                    return False, f"ncu kernels[{idx}].shared_mem_coverage={smem_cov_decl!r} contradicted by SMEM counter presence"
            elif smem_cov_decl == "partial_static_only":
                if eff_st_sm0 is None or eff_al_sm0 is not None or eff_dy_sm0 is not None or eff_tot_sm0 is not None:
                    return False, f"ncu kernels[{idx}].shared_mem_coverage={smem_cov_decl!r} contradicted by SMEM counter presence"
            elif smem_cov_decl == "partial_dynamic_and_allocated":
                if eff_dy_sm0 is None or eff_al_sm0 is None or eff_st_sm0 is not None or eff_tot_sm0 is not None:
                    return False, f"ncu kernels[{idx}].shared_mem_coverage={smem_cov_decl!r} contradicted by SMEM counter presence"
            elif smem_cov_decl == "partial_dynamic_only":
                if eff_dy_sm0 is None or eff_al_sm0 is not None or eff_st_sm0 is not None or eff_tot_sm0 is not None:
                    return False, f"ncu kernels[{idx}].shared_mem_coverage={smem_cov_decl!r} contradicted by SMEM counter presence"
            elif smem_cov_decl == "allocated_only":
                if eff_al_sm0 is None or eff_tot_sm0 is not None or eff_st_sm0 is not None or eff_dy_sm0 is not None:
                    return False, f"ncu kernels[{idx}].shared_mem_coverage='allocated_only' contradicted by SMEM counter presence"
            elif smem_cov_decl == "none":
                # Keep overflow exception when BOTH static and dynamic exist and sum to non-finite float64
                both_sd_ovf = (
                    eff_st_sm0 is not None
                    and eff_dy_sm0 is not None
                    and not math.isfinite(float(eff_st_sm0) + float(eff_dy_sm0))
                )
                if eff_tot_sm0 is not None or eff_al_sm0 is not None:
                    return False, f"ncu kernels[{idx}].shared_mem_coverage='none' contradicted by present total/allocated SMEM counter"
                if (eff_st_sm0 is not None or eff_dy_sm0 is not None) and not both_sd_ovf:
                    return False, f"ncu kernels[{idx}].shared_mem_coverage='none' contradicted by present static/dynamic SMEM counter"
        # Reject conflicting or invalid slots (including internal SMEM slot aliases & `stall_pct:*`/`stall_cpi:*`! Kills R10 P1-08 & R11 P1-06!)
        for list_nm, slot_list in (("conflicting_slots", cslots), ("invalid_slots", islots)):
            if isinstance(slot_list, list):
                for cs in slot_list:
                    if cs in _NCU_DISPLAY_ROUND_TOL or cs in _NCU_AUX_COUNTER_KEYS:
                        if k.get(cs) is not None or (isinstance(rm, dict) and rm.get(cs) is not None):
                            return False, f"ncu kernels[{idx}] slot {cs!r} listed in {list_nm} yet holds a value"
                    elif cs in _NCU_INTERNAL_SLOT_TO_PUBLIC:
                        for pub_k in _NCU_INTERNAL_SLOT_TO_PUBLIC[cs]:
                            has_pub_val = k.get(pub_k) is not None or (isinstance(rm, dict) and rm.get(pub_k) is not None)
                            if not has_pub_val:
                                continue
                            # `shared_mem_per_block_kib` may legitimately be derived from `static + dynamic` ONLY when
                            # `shared_mem_coverage == "complete_from_static_plus_dynamic"` AND `static + dynamic == effective total`
                            if cs == "smem_requested" and pub_k == "shared_mem_per_block_kib":
                                eff_st_sm = _get_raw_ncu_metric(k, "shared_mem_static_kib")
                                eff_dy_sm = _get_raw_ncu_metric(k, "shared_mem_dynamic_kib")
                                eff_tot_sm = _get_raw_ncu_metric(k, "shared_mem_per_block_kib")
                                if (
                                    k.get("shared_mem_coverage") == "complete_from_static_plus_dynamic"
                                    and eff_st_sm is not None
                                    and eff_dy_sm is not None
                                    and eff_tot_sm is not None
                                ):
                                    sum_sd = float(eff_st_sm) + float(eff_dy_sm)
                                    is_raw_sd = isinstance(rm, dict) and any(
                                        rm.get(sk_m) is not None
                                        for sk_m in ("shared_mem_static_kib", "shared_mem_dynamic_kib", "shared_mem_per_block_kib")
                                    )
                                    sd_tol = (1e-9 * max(1.0, abs(sum_sd))) if is_raw_sd else max(0.002, 1e-6 * max(1.0, abs(sum_sd)))
                                    if math.isfinite(sum_sd) and abs(float(eff_tot_sm) - sum_sd) <= sd_tol:
                                        continue
                            return False, f"ncu kernels[{idx}] internal slot {cs!r} listed in {list_nm} yet public field {pub_k!r} holds a value"
                    elif cs.startswith("stall_pct:") or cs.startswith("stall_cpi:"):
                        st_field = "warp_stalls_pct" if cs.startswith("stall_pct:") else "warp_stalls_cycles_per_issue"
                        st_sub = cs.split(":", 1)[1].strip()
                        for src_d in (k, rm) if isinstance(rm, dict) else (k,):
                            st_map = src_d.get(st_field)
                            if isinstance(st_map, dict):
                                for mk, mv in st_map.items():
                                    if isinstance(mk, str) and mk.strip() == st_sub and mv is not None:
                                        return False, f"ncu kernels[{idx}] stall slot {cs!r} listed in {list_nm} yet holds value {_fmt_val_safe(mv)}"
        if _ncu_kernel_has_any_counter(k):
            any_parsed_counter = True
    for (seg_v, kid_key), dup_ks in seen_seg_ids.items():
        if len(dup_ks) > 1 and not all(dk_i.get("identity_ambiguous") is True for dk_i in dup_ks):
            disp_id = kid_key[1] if isinstance(kid_key, tuple) and len(kid_key) == 2 else kid_key
            return False, f"ncu duplicate launch id={_fmt_val_safe(disp_id)} in segment {_fmt_int_safe(seg_v)} without identity_ambiguous=True"
    # Artifact-level identity_ambiguous=True with empty scoped lists cannot be contradicted by all kernels claiming False
    if rep.get("identity_ambiguous") is True and not amb_k_set and not (amb_seg_set or set()):
        if all(isinstance(k, dict) and k.get("identity_ambiguous") is False for k in ks):
            return False, "ncu artifact-level identity_ambiguous=True contradicted by all kernels claiming identity_ambiguous=False"
    if not any_parsed_counter:
        return False, "ncu artifact contains 0 parsed hardware counters across all kernels"
    for ckey in ("n_kernels", "n_kernels_parsed", "n_kernels_discovered"):
        if ckey in rep and rep[ckey] is not None:
            cv_nk = _strict_nonneg_int(rep[ckey])
            if cv_nk is None:
                return False, f"ncu {ckey} must be a non-negative int, got {_fmt_val_safe(rep[ckey])}"
            if ckey == "n_kernels" and cv_nk != len(ks):
                return False, f"ncu n_kernels={cv_nk} contradicts len(kernels)={len(ks)}"
            if ckey == "n_kernels_parsed" and cv_nk > len(ks):
                return False, f"ncu n_kernels_parsed={cv_nk} > len(kernels)={len(ks)}"
            if ckey == "n_kernels_discovered" and cv_nk < len(ks):
                return False, f"ncu n_kernels_discovered={cv_nk} < len(kernels)={len(ks)}"
    if "aggregate" in rep and rep["aggregate"] is not None:
        agg = rep["aggregate"]
        if not isinstance(agg, dict):
            return False, "ncu aggregate must be a dict"
        for bkey in ("all_discovered_kernels_parsed", "duration_coverage_complete"):
            if bkey in agg and agg[bkey] is not None and not isinstance(agg[bkey], bool):
                return False, f"ncu aggregate.{bkey} must be bool"
        if agg.get("all_discovered_kernels_parsed") is True:
            nk_disc = _strict_nonneg_int(rep.get("n_kernels_discovered"))
            if nk_disc is not None and nk_disc != len(ks):
                return False, f"ncu aggregate.all_discovered_kernels_parsed=True contradicted by n_kernels_discovered={nk_disc} != len(kernels)={len(ks)}"
        if agg.get("all_discovered_kernels_parsed") is False and agg.get("duration_coverage_complete") is True:
            return False, "ncu aggregate.duration_coverage_complete=True contradicted by all_discovered_kernels_parsed=False"
        for nkey in (
            "total_duration_us",
            "total_duration_us_raw",
            "observed_duration_sum_us",
            "observed_duration_sum_us_raw",
            "mean_achieved_occupancy_pct",
            "mean_theoretical_occupancy_pct",
            "max_registers_per_thread",
            "max_shared_mem_per_block_kib",
        ):
            if nkey in agg and agg[nkey] is not None:
                av = agg[nkey]
                if isinstance(av, bool) or not isinstance(av, (int, float)):
                    return False, f"ncu aggregate.{nkey} has non-numeric value {_fmt_val_safe(av)}"
                afv = _finite_float_or_none(av)
                if afv is None or afv < 0.0:
                    return False, f"ncu aggregate.{nkey} has negative/non-finite value {_fmt_val_safe(av)}"
                if nkey in ("mean_achieved_occupancy_pct", "mean_theoretical_occupancy_pct") and afv > 100.0:
                    return False, f"ncu aggregate.{nkey} exceeds 100%: {_fmt_val_safe(av)}"
                if nkey == "max_registers_per_thread" and _valid_regs_domain(av) is None:
                    return False, f"ncu aggregate.max_registers_per_thread out of domain [1..255]: {_fmt_val_safe(av)}"
        k_regs_v = [_get_raw_ncu_metric(k, "registers_per_thread") for k in ks]
        k_regs_pres = [int(round(r)) for r in k_regs_v if r is not None]
        if agg.get("max_registers_per_thread") is not None:
            if not k_regs_pres:
                return False, f"ncu aggregate.max_registers_per_thread={agg['max_registers_per_thread']} has no supporting kernel registers_per_thread"
            if all(r is not None for r in k_regs_v) and int(round(float(agg["max_registers_per_thread"]))) != max(k_regs_pres):
                return False, f"ncu aggregate.max_registers_per_thread={agg['max_registers_per_thread']} contradicts kernel max {max(k_regs_pres)}"
        if agg.get("max_shared_mem_per_block_kib") is not None:
            k_sm_pres = [float(v) for v in (_get_raw_ncu_metric(k, "shared_mem_per_block_kib") for k in ks) if v is not None]
            if not k_sm_pres:
                return False, f"ncu aggregate.max_shared_mem_per_block_kib={agg['max_shared_mem_per_block_kib']} has no supporting kernel shared_mem_per_block_kib"
            if abs(float(agg["max_shared_mem_per_block_kib"]) - max(k_sm_pres)) > max(0.002, 1e-4 * max(1.0, max(k_sm_pres))):
                return False, f"ncu aggregate.max_shared_mem_per_block_kib={agg['max_shared_mem_per_block_kib']} contradicts kernel max {max(k_sm_pres):.4f}"
        for occ_agg_k, occ_k_key in (
            ("mean_achieved_occupancy_pct", "achieved_occupancy_pct"),
            ("mean_theoretical_occupancy_pct", "theoretical_occupancy_pct"),
        ):
            if agg.get(occ_agg_k) is not None:
                k_occs = [float(v) for v in (_get_raw_ncu_metric(k, occ_k_key) for k in ks) if v is not None]
                if not k_occs:
                    return False, f"ncu aggregate.{occ_agg_k}={agg[occ_agg_k]} has no supporting kernel {occ_k_key}"
                ov_a = float(agg[occ_agg_k])
                if ov_a < min(k_occs) - 0.1 or ov_a > max(k_occs) + 0.1:
                    return False, f"ncu aggregate.{occ_agg_k}={ov_a} outside kernel {occ_k_key} range [{min(k_occs):.3f}, {max(k_occs):.3f}]"
        k_durs = [_get_raw_ncu_metric(k, "duration_us") for k in ks]
        all_k_durs_present = all(d is not None for d in k_durs)
        if agg.get("duration_coverage_complete") is True:
            if not all_k_durs_present:
                return False, "ncu aggregate.duration_coverage_complete=True contradicted by missing kernel duration_us"
            if rep.get("identity_ambiguous") is True:
                return False, "ncu aggregate.duration_coverage_complete=True contradicted by identity_ambiguous=True"
        if all_k_durs_present:
            exp_dur_sum = sum(float(d) for d in k_durs if d is not None)
            if math.isfinite(exp_dur_sum):
                for dkey in ("total_duration_us", "total_duration_us_raw"):
                    if agg.get(dkey) is not None:
                        dv_agg = float(agg[dkey])
                        tol_agg = max(0.002, 1e-4 * max(1.0, exp_dur_sum)) if dkey == "total_duration_us" else max(1e-9, 1e-6 * max(1.0, exp_dur_sum))
                        if abs(dv_agg - exp_dur_sum) > tol_agg:
                            return False, f"ncu aggregate.{dkey}={dv_agg} contradicts kernel duration sum {exp_dur_sum:.4f}"
    return True, None


def _get_raw_ncu_metric(ncu_k: dict[str, Any], key: str) -> Any:
    raw = ncu_k.get("raw_metrics")
    if isinstance(raw, dict) and key in raw and raw[key] is not None:
        return raw[key]
    return ncu_k.get(key)


def _get_exact_ncu_frac(ncu_k: dict[str, Any], key: str, fval: float | None) -> Fraction | None:
    if fval is None:
        return None
    raw = ncu_k.get("raw_metrics")
    if isinstance(raw, dict):
        er = raw.get("exact_rationals")
        if isinstance(er, dict) and isinstance(er.get(key), str):
            try:
                er_fr = Fraction(er[key])
                valid_er = True
                if key in raw:
                    rv_e = raw[key]
                    if rv_e is None or not isinstance(rv_e, (int, float)) or isinstance(rv_e, bool) or not math.isfinite(float(rv_e)):
                        valid_er = False
                    elif float(er_fr) != float(rv_e):
                        valid_er = False
                    elif abs(float(er_fr) - float(fval)) > 4.0 * math.ulp(max(1.0, abs(float(er_fr)), abs(float(fval)))):
                        valid_er = False
                else:
                    disp_tol = _NCU_DISPLAY_ROUND_TOL.get(key, _NCU_AUX_ROUND_TOL.get(key, 0.0015))
                    if (er_fr == 0 and float(fval) > 0.0) or abs(float(er_fr) - float(fval)) > max(disp_tol, 4.0 * math.ulp(max(1.0, abs(float(er_fr)), abs(float(fval))))):
                        valid_er = False
                if valid_er:
                    return er_fr
            except Exception:
                pass
    try:
        return Fraction(str(float(fval)))
    except Exception:
        return None
