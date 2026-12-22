"""Normalize Nsight Compute counters without losing precision."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

from .policy import (
    Vocabulary,
)
from .values import (
    _fmt_frac_safe,
    _fmt_int_safe,
    _frac_to_finite_float,
    _safe_sectors_per_req,
)
from .wall import (
    _derive_ncu_wall_from_counters,
)

_DURATION_NS_UNITS = frozenset({"ns", "nsecond", "nseconds", "nanosecond", "nanoseconds"})
_DURATION_US_UNITS = frozenset({"us", "usecond", "useconds", "microsecond", "microseconds", "µs", "μs"})
_DURATION_MS_UNITS = frozenset({"ms", "msecond", "mseconds", "millisecond", "milliseconds"})
_DURATION_S_UNITS = frozenset({"s", "sec", "second", "seconds"})


def _convert_time_to_us(val: Fraction, unit: str | None, had_pct_suffix: bool) -> tuple[Fraction | None, str | None]:
    """Case-sensitive exact-rational SI duration converter (distinguishes `ms` vs `Ms`)."""
    if had_pct_suffix:
        return None, f"invalid '%' suffix on duration value {_fmt_frac_safe(val)}"
    if val < 0:
        return None, f"invalid negative duration {_fmt_frac_safe(val)}"
    u = (unit or "").strip()
    if u in _DURATION_NS_UNITS:
        out = val / 1000
    elif u in _DURATION_US_UNITS:
        out = val
    elif u in _DURATION_MS_UNITS:
        out = val * 1000
    elif u in _DURATION_S_UNITS:
        out = val * 1_000_000
    else:
        return None, f"unrecognized or non-canonical case-sensitive duration unit {unit!r}"
    if _frac_to_finite_float(out) is None:
        return None, f"duration overflow/underflow after unit conversion ({_fmt_frac_safe(val)} {unit})"
    return out, None


def _convert_bytes_to_kib(val: Fraction, unit: str | None, had_pct_suffix: bool) -> tuple[Fraction | None, str | None]:
    """Case-sensitive exact-rational byte-per-block converter; rejects bits (`Mb`/`mb`/`Kib`/`b`) and wrong denominators."""
    if had_pct_suffix:
        return None, f"invalid '%' suffix on shared memory value {_fmt_frac_safe(val)}"
    if val < 0:
        return None, f"invalid negative memory size {_fmt_frac_safe(val)}"
    raw_u = (unit or "").strip()
    if not raw_u:
        return None, "missing shared memory unit"
    if "/" in raw_u:
        num_u, den_u = [x.strip() for x in raw_u.split("/", 1)]
        if den_u not in ("block", "Block", "cta", "CTA"):
            return None, f"incompatible shared memory denominator {unit!r} (expected per-block/CTA)"
    else:
        num_u = raw_u

    if num_u in ("B", "byte", "bytes", "Byte", "Bytes"):
        out = val / 1024
    elif num_u in ("KiB", "kibibyte", "kibibytes"):
        out = val
    elif num_u in ("kB", "KB", "Kbyte", "Kbytes", "kbyte", "kbytes", "kilobyte", "kilobytes"):
        out = (val * 1000) / 1024
    elif num_u in ("MiB", "mebibyte", "mebibytes"):
        out = val * 1024
    elif num_u in ("MB", "Mbyte", "Mbytes", "megabyte", "megabytes"):
        out = (val * 1_000_000) / 1024
    else:
        return None, f"unrecognized or bit-valued memory unit {unit!r}"
    if _frac_to_finite_float(out) is None:
        return None, f"memory size overflow/underflow after unit conversion ({_fmt_frac_safe(val)} {unit})"
    return out, None


_SCALED_COUNT_UNITS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "gmem_load_sectors": (
        frozenset({"", "sector", "sectors", "Sector", "Sectors", "1", "count"}),
        frozenset({"sector", "sectors"}),
    ),
    "gmem_load_requests": (
        frozenset({"", "request", "requests", "Request", "Requests", "1", "count"}),
        frozenset({"request", "requests"}),
    ),
    "smem_bank_conflicts_ld": (
        frozenset({"", "conflict", "conflicts", "Conflict", "Conflicts", "bank conflict", "bank conflicts", "1", "count"}),
        frozenset({"conflict", "conflicts"}),
    ),
    "smem_bank_conflicts_st": (
        frozenset({"", "conflict", "conflicts", "Conflict", "Conflicts", "bank conflict", "bank conflicts", "1", "count"}),
        frozenset({"conflict", "conflicts"}),
    ),
    "smem_ld_requests": (
        frozenset({"", "request", "requests", "Request", "Requests", "1", "count"}),
        frozenset({"request", "requests"}),
    ),
    "smem_st_requests": (
        frozenset({"", "request", "requests", "Request", "Requests", "1", "count"}),
        frozenset({"request", "requests"}),
    ),
    "smem_ld_wavefronts": (
        frozenset({"", "wavefront", "wavefronts", "Wavefront", "Wavefronts", "1", "count"}),
        frozenset({"wavefront", "wavefronts"}),
    ),
    "smem_st_wavefronts": (
        frozenset({"", "wavefront", "wavefronts", "Wavefront", "Wavefronts", "1", "count"}),
        frozenset({"wavefront", "wavefronts"}),
    ),
}
_SI_COUNT_MULT = {"k": 1_000, "K": 1_000, "M": 1_000_000, "G": 1_000_000_000}


def _convert_scaled_count(
    val: Fraction,
    unit: str | None,
    had_pct_suffix: bool,
    slot: str,
) -> tuple[Fraction | None, bool, str | None]:
    """Return `(exact_fraction, was_si_scaled, warning)` with strict case-sensitive per-slot base unit allowlists."""
    if had_pct_suffix:
        return None, False, f"invalid '%' suffix on counter {slot}"
    if val < 0:
        return None, False, f"invalid negative counter {_fmt_frac_safe(val)} for {slot}"
    u = (unit or "").strip()
    exact_bases, prefix_bases = _SCALED_COUNT_UNITS[slot]
    if u in exact_bases:
        if _frac_to_finite_float(val) is None:
            return None, False, f"counter overflow/underflow ({_fmt_frac_safe(val)} {unit}) for {slot}"
        return val, False, None
    if len(u) >= 2 and u[0] in _SI_COUNT_MULT and u[1:] in prefix_bases:
        out = val * _SI_COUNT_MULT[u[0]]
        if _frac_to_finite_float(out) is None:
            return None, True, f"counter overflow/underflow after SI conversion ({_fmt_frac_safe(val)} {unit})"
        return out, True, None
    return None, False, f"unrecognized or mismatched case-sensitive counter unit {unit!r} for {slot}"


_PCT_EXPLICIT_UNITS = frozenset({"%", "pct", "percent", "percentage", "Percent", "Percentage"})
_RATIO_EXPLICIT_UNITS = frozenset({"ratio", "Ratio", "1", "warp/warp", "fraction", "Fraction"})


def _convert_pct_metric(
    val: Fraction,
    unit: str | None,
    had_pct_suffix: bool,
    *,
    metric_name: str,
    allow_above_100: bool = False,
) -> tuple[Fraction | None, str | None]:
    """Convert explicit percentage or ratio unit to exact `[0, 100]` Fraction without scale guessing."""
    if val < 0:
        return None, f"invalid negative percentage {_fmt_frac_safe(val)} for {metric_name}"
    raw_u = (unit or "").strip()
    m_low = metric_name.strip().lower()
    if raw_u != "":
        if raw_u in _PCT_EXPLICIT_UNITS:
            pct = val
        elif raw_u in _RATIO_EXPLICIT_UNITS:
            if had_pct_suffix:
                return None, f"contradictory '%' suffix on ratio-unit metric {metric_name!r} (unit={unit!r})"
            pct = val * 100
        else:
            return None, f"incompatible unit {unit!r} for percentage metric {metric_name!r}"
    else:
        if had_pct_suffix:
            pct = val
        elif ".pct" in m_low or "pct_of_" in m_low or "_pct" in m_low or "(%)" in m_low:
            pct = val
        elif ".ratio" in m_low:
            pct = val * 100
        else:
            return None, f"missing percentage/ratio unit for display metric {metric_name!r} (refusing scale guess)"

    pct_f = _frac_to_finite_float(pct)
    if pct_f is None:
        return None, f"non-finite percentage after conversion for {metric_name!r}"
    if pct > 100:
        if allow_above_100 and pct <= 300:
            return pct, f"{metric_name} reported {pct_f:.2f}% (>100%, possible boost clock/nominal peak discrepancy)"
        return None, f"out-of-range percentage {pct_f:.2f}% (>100%) for {metric_name!r}"
    return pct, None


_REGS_VALID_UNITS = frozenset(
    {
        "",
        "register/thread",
        "registers/thread",
        "Register/Thread",
        "Registers/Thread",
        "reg/thread",
        "regs/thread",
        "register",
        "registers",
        "Register",
        "Registers",
        "1",
    }
)
_STALL_CPI_VALID_UNITS = frozenset(
    {"", "inst", "Inst", "cycle/inst", "cycles/inst", "cycle", "cycles", "cycle/issued_inst", "warp", "Warp"}
)


def _classify_ncu_metric_name(metric_name: str) -> str | None:
    return Vocabulary.active().classify(metric_name)


def _store_slot(
    rec: dict[str, Any],
    key: str,
    val: Fraction,
    warnings: list[str],
    metric_name: str,
    bucket: dict[str, float | None] | None = None,
    conflict_key: str | None = None,
) -> None:
    """Store a metric value using exact rational equality (`Fraction == Fraction`), 100% transitive & permutation-invariant (even alongside invalid rows; kills R12 P2-01!)."""
    ck = conflict_key or key
    conflicts: set[str] = rec.setdefault("_conflicting_slots", set())
    invalid_slots: set[str] = rec.setdefault("_invalid_slots", set())
    exact_map: dict[str, Fraction] = rec.setdefault("_exact_slots", {})
    conflict_vals: dict[str, set[Fraction]] = rec.setdefault("_conflict_values", {})
    conflict_metrics: dict[str, set[str]] = rec.setdefault("_conflict_metrics", {})
    all_valid_vals: set[Fraction] = rec.setdefault("_all_valid_slot_values", {}).setdefault(ck, set())
    all_valid_mets: set[str] = rec.setdefault("_all_valid_slot_metrics", {}).setdefault(ck, set())
    target = bucket if bucket is not None else rec
    fval = _frac_to_finite_float(val)
    if fval is None:
        _mark_ncu_slot_invalid(rec, ck)
        warnings.append(f"non-finite or underflowing numeric value for {ck} from {metric_name}")
        return
    all_valid_vals.add(val)
    all_valid_mets.add(metric_name)
    if len(all_valid_vals) > 1:
        conflicts.add(ck)
        if ck not in conflict_vals:
            conflict_vals[ck] = all_valid_vals
            conflict_metrics[ck] = all_valid_mets
        target[key] = None
        exact_map.pop(ck, None)
        return
    if ck in invalid_slots:
        target[key] = None
        exact_map.pop(ck, None)
        return
    if ck in exact_map:
        return
    exact_map[ck] = val
    target[key] = fval


def _mark_ncu_slot_invalid(rec: dict[str, Any], slot_key: str) -> None:
    """Mark an NCU slot invalid AND clear any previously stored value so parser output always passes validator."""
    inv_key = "duration_us" if slot_key == "duration" else slot_key
    rec.setdefault("_invalid_slots", set()).add(inv_key)
    exact_map: dict[str, Fraction] = rec.get("_exact_slots") or {}
    exact_map.pop(inv_key, None)
    if inv_key in ("smem_requested", "smem_allocated", "smem_static", "smem_dynamic"):
        rec[f"_{inv_key}_kib"] = None
    elif inv_key.startswith("stall_pct:"):
        sk = inv_key.split(":", 1)[1]
        if isinstance(rec.get("warp_stalls_pct"), dict):
            rec["warp_stalls_pct"].pop(sk, None)
    elif inv_key.startswith("stall_cpi:"):
        sk = inv_key.split(":", 1)[1]
        if isinstance(rec.get("warp_stalls_cycles_per_issue"), dict):
            rec["warp_stalls_cycles_per_issue"].pop(sk, None)
    else:
        rec[inv_key] = None


def _apply_ncu_slot(
    rec: dict[str, Any],
    slot: str,
    val: Fraction,
    unit: str | None,
    had_pct_suffix: bool,
    metric_name: str,
    warnings: list[str],
) -> None:
    if slot == "duration":
        us_val, warn = _convert_time_to_us(val, unit, had_pct_suffix)
        if us_val is not None:
            _store_slot(rec, "duration_us", us_val, warnings, metric_name)
        else:
            _mark_ncu_slot_invalid(rec, "duration_us")
            if warn:
                warnings.append(warn)
        return
    if slot in ("smem_requested", "smem_allocated", "smem_static", "smem_dynamic"):
        kib_val, warn = _convert_bytes_to_kib(val, unit, had_pct_suffix)
        if kib_val is not None:
            _store_slot(rec, f"_{slot}_kib", kib_val, warnings, metric_name, conflict_key=slot)
        else:
            _mark_ncu_slot_invalid(rec, slot)
            if warn:
                warnings.append(warn)
        return
    if slot == "registers_per_thread":
        if had_pct_suffix:
            _mark_ncu_slot_invalid(rec, "registers_per_thread")
            warnings.append(f"invalid '%' suffix on registers_per_thread {val!r}")
            return
        u_raw = (unit or "").strip()
        if u_raw not in _REGS_VALID_UNITS:
            _mark_ncu_slot_invalid(rec, "registers_per_thread")
            warnings.append(f"invalid unit {unit!r} for registers_per_thread")
            return
        if val.denominator != 1 or val < 1 or val > 255:
            _mark_ncu_slot_invalid(rec, "registers_per_thread")
            warnings.append(f"invalid out-of-range/non-integer registers_per_thread value {float(val)!r}")
            return
        _store_slot(rec, "registers_per_thread", val, warnings, metric_name)
        return
    if slot in _SCALED_COUNT_UNITS:
        cnt, scaled, warn = _convert_scaled_count(val, unit, had_pct_suffix, slot)
        if cnt is not None:
            _store_slot(rec, slot, cnt, warnings, metric_name)
            if scaled:
                rec.setdefault("_scaled_slots", set()).add(slot)
        else:
            _mark_ncu_slot_invalid(rec, slot)
            if warn:
                warnings.append(warn)
        return
    if slot in ("achieved_occupancy_pct", "theoretical_occupancy_pct", "l1_hit_rate_pct", "l2_hit_rate_pct", "gmem_load_efficiency_pct"):
        pct, warn = _convert_pct_metric(val, unit, had_pct_suffix, metric_name=metric_name, allow_above_100=False)
        if pct is not None:
            _store_slot(rec, slot, pct, warnings, metric_name)
        else:
            _mark_ncu_slot_invalid(rec, slot)
        if warn:
            warnings.append(warn)
        return
    if slot in ("compute_throughput_pct", "dram_throughput_pct", "memory_subsystem_throughput_pct"):
        pct, warn = _convert_pct_metric(val, unit, had_pct_suffix, metric_name=metric_name, allow_above_100=True)
        if pct is not None:
            _store_slot(rec, slot, pct, warnings, metric_name)
        else:
            _mark_ncu_slot_invalid(rec, slot)
        if warn:
            warnings.append(warn)
        return
    if slot.startswith("stall_pct:"):
        sk = slot.split(":", 1)[1]
        pct, warn = _convert_pct_metric(val, unit, had_pct_suffix, metric_name=metric_name, allow_above_100=False)
        if pct is not None:
            _store_slot(rec, sk, pct, warnings, metric_name, bucket=rec.setdefault("warp_stalls_pct", {}), conflict_key=slot)
        else:
            _mark_ncu_slot_invalid(rec, slot)
        if warn:
            warnings.append(warn)
        return
    if slot.startswith("stall_cpi:"):
        sk = slot.split(":", 1)[1]
        if had_pct_suffix:
            _mark_ncu_slot_invalid(rec, slot)
            warnings.append(f"invalid '%' suffix on stall_cpi metric {metric_name!r}")
            return
        u_raw = (unit or "").strip()
        if u_raw not in _STALL_CPI_VALID_UNITS:
            _mark_ncu_slot_invalid(rec, slot)
            warnings.append(f"incompatible unit {unit!r} for stall_cpi metric {metric_name!r}")
            return
        if val < 0:
            _mark_ncu_slot_invalid(rec, slot)
            warnings.append(f"invalid negative stall_cpi {float(val)!r} for {metric_name}")
            return
        _store_slot(rec, sk, val, warnings, metric_name, bucket=rec.setdefault("warp_stalls_cycles_per_issue", {}), conflict_key=slot)
        return


def _finalize_ncu_kernel(rec: dict[str, Any], warnings: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return `(public_dict, raw_unrounded_dict)` for one NCU kernel launch."""
    # Emit duplicate-slot conflict warnings in canonical sorted order (100% permutation-invariant!)
    c_vals_map: dict[str, set[Fraction]] = rec.get("_conflict_values") or {}
    c_mets_map: dict[str, set[str]] = rec.get("_conflict_metrics") or {}
    for ck in sorted(rec.get("_conflicting_slots") or ()):
        vals_sorted = sorted(c_vals_map.get(ck) or ())
        short_strs = [_fmt_frac_safe(v, high_precision=False) for v in vals_sorted]
        if len(set(short_strs)) < len(vals_sorted):
            hp_strs = [_fmt_frac_safe(v, high_precision=True) for v in vals_sorted]
            if len(set(hp_strs)) < len(vals_sorted):
                vals_str = ", ".join(f"{_fmt_int_safe(v.numerator)}/{_fmt_int_safe(v.denominator)}" for v in vals_sorted)
            else:
                vals_str = ", ".join(hp_strs)
        else:
            vals_str = ", ".join(short_strs)
        mets_sorted = sorted(c_mets_map.get(ck) or ())
        mets_str = ", ".join(mets_sorted) if mets_sorted else ck
        warnings.append(
            f"conflicting duplicate metric for {ck} (values=[{vals_str}] from {mets_str}); slot invalidated"
        )
    st_kib = rec.get("_smem_static_kib")
    dy_kib = rec.get("_smem_dynamic_kib")
    req_kib = rec.get("_smem_requested_kib")
    alloc_kib = rec.get("_smem_allocated_kib")
    smem_lower_kib: float | None = None

    def _safe_sum_pair(a: Any, b: Any, label: str) -> tuple[float | None, bool]:
        s = float(a) + float(b)
        if math.isfinite(s):
            return s, False
        warnings.append(f"NCU derived sum {label} overflowed float64 on {rec.get('kernel_name')}; total omitted.")
        return None, True

    if req_kib is not None and st_kib is not None and dy_kib is not None:
        st_dy_sum, st_dy_ovf = _safe_sum_pair(st_kib, dy_kib, "shared_mem_static+dynamic_kib")
        smem_mm_tol = (
            max(0.125, 1e-4 * max(1.0, abs(float(req_kib)), abs(st_dy_sum)))
            if (st_dy_sum is not None and math.isfinite(st_dy_sum))
            else 0.125
        )
        if st_dy_ovf or (st_dy_sum is not None and abs(float(req_kib) - st_dy_sum) > smem_mm_tol):
            sum_disp = "overflow" if st_dy_ovf else f"{st_dy_sum:.3f} KiB"
            warnings.append(
                f"NCU shared memory mismatch on {rec.get('kernel_name')}: requested={req_kib:.3f} KiB vs static+dynamic={sum_disp}; requested SMEM total invalidated."
            )
            rec.setdefault("_conflicting_slots", set()).add("smem_requested")
            req_kib = None

    # Physical SMEM monotonicity: allocated >= requested, static, dynamic; requested >= static, dynamic
    _sm_max_cmp = max(
        [abs(float(v)) for v in (req_kib, alloc_kib, st_kib, dy_kib) if v is not None] + [1.0]
    )
    _sm_mono_tol = max(0.15, 1e-4 * _sm_max_cmp)
    if req_kib is not None and alloc_kib is not None and float(req_kib) > float(alloc_kib) + _sm_mono_tol:
        warnings.append(
            f"NCU SMEM contradiction on {rec.get('kernel_name')}: requested={req_kib:.3f} KiB > allocated={alloc_kib:.3f} KiB; slots invalidated."
        )
        cs_sm = rec.setdefault("_conflicting_slots", set())
        cs_sm.update(("smem_requested", "smem_allocated"))
        req_kib = None
        alloc_kib = None
    for _part_slot, _part_v_name, _part_val in (("smem_static", "static", st_kib), ("smem_dynamic", "dynamic", dy_kib)):
        if _part_val is not None and req_kib is not None and float(_part_val) > float(req_kib) + _sm_mono_tol:
            warnings.append(
                f"NCU SMEM contradiction on {rec.get('kernel_name')}: {_part_v_name}={_part_val:.3f} KiB > requested={req_kib:.3f} KiB; slots invalidated."
            )
            cs_sm = rec.setdefault("_conflicting_slots", set())
            cs_sm.update((_part_slot, "smem_requested"))
            req_kib = None
            if _part_slot == "smem_static":
                st_kib = None
            else:
                dy_kib = None
        if _part_val is not None and alloc_kib is not None and float(_part_val) > float(alloc_kib) + _sm_mono_tol:
            warnings.append(
                f"NCU SMEM contradiction on {rec.get('kernel_name')}: {_part_v_name}={_part_val:.3f} KiB > allocated={alloc_kib:.3f} KiB; slots invalidated."
            )
            cs_sm = rec.setdefault("_conflicting_slots", set())
            cs_sm.update((_part_slot, "smem_allocated"))
            alloc_kib = None
            if _part_slot == "smem_static":
                st_kib = None
            else:
                dy_kib = None

    if req_kib is not None:
        tot_kib: float | None = float(req_kib)
        smem_cov = "complete_requested_direct"
    elif st_kib is not None and dy_kib is not None:
        tot_kib, smem_ovf = _safe_sum_pair(st_kib, dy_kib, "shared_mem_per_block_kib")
        if (not smem_ovf) and tot_kib is not None and alloc_kib is not None:
            _der_max = max(1.0, abs(float(tot_kib)), abs(float(alloc_kib)))
            _der_tol = max(0.15, 1e-4 * _der_max)
            if float(tot_kib) > float(alloc_kib) + _der_tol:
                warnings.append(
                    f"NCU SMEM contradiction on {rec.get('kernel_name')}: derived static+dynamic={tot_kib:.3f} KiB > allocated={alloc_kib:.3f} KiB; slots invalidated."
                )
                cs_sm = rec.setdefault("_conflicting_slots", set())
                cs_sm.update(("smem_static", "smem_dynamic", "smem_allocated"))
                st_kib = None
                dy_kib = None
                alloc_kib = None
                tot_kib = None
                smem_ovf = True
        smem_cov = "none" if smem_ovf else "complete_from_static_plus_dynamic"
    else:
        tot_kib = None
        if st_kib is not None:
            smem_lower_kib = float(st_kib)
            smem_cov = "partial_static_and_allocated" if alloc_kib is not None else "partial_static_only"
        elif dy_kib is not None:
            smem_lower_kib = float(dy_kib)
            smem_cov = "partial_dynamic_and_allocated" if alloc_kib is not None else "partial_dynamic_only"
        elif alloc_kib is not None:
            smem_cov = "allocated_only"
        else:
            smem_cov = "none"

    sec = rec.get("gmem_load_sectors")
    req = rec.get("gmem_load_requests")
    if sec is not None and req is not None and req == 0.0 and sec > 0.0:
        warnings.append(
            f"NCU contradictory gmem_load_requests=0 with positive gmem_load_sectors={sec} on {rec.get('kernel_name')}; slots invalidated"
        )
        inv_slots_g = rec.setdefault("_invalid_slots", set())
        inv_slots_g.add("gmem_load_sectors")
        inv_slots_g.add("gmem_load_requests")
        sec = None
        req = None
    sectors_per_req, spr_err = _safe_sectors_per_req(sec, req)
    if spr_err is not None:
        warnings.append(f"NCU gmem_load_sectors/gmem_load_requests {spr_err} on {rec.get('kernel_name')}")
    scaled_slots = rec.get("_scaled_slots") or set()
    sec_req_from_scaled = bool("gmem_load_sectors" in scaled_slots or "gmem_load_requests" in scaled_slots)

    bc_ld = rec.get("smem_bank_conflicts_ld")
    bc_st = rec.get("smem_bank_conflicts_st")
    smem_ld_req = rec.get("smem_ld_requests")
    smem_st_req = rec.get("smem_st_requests")
    smem_ld_wf = rec.get("smem_ld_wavefronts")
    smem_st_wf = rec.get("smem_st_wavefronts")
    if (
        (
            smem_ld_req is not None
            and smem_ld_wf is not None
            and ((smem_ld_req == 0.0 and smem_ld_wf > 0.0) or (smem_ld_req > 0.0 and smem_ld_wf == 0.0))
        )
        or (
            bc_ld is not None
            and bc_ld > 0.0
            and ((smem_ld_req is not None and smem_ld_req == 0.0) or (smem_ld_wf is not None and smem_ld_wf == 0.0))
        )
    ):
        warnings.append(
            f"NCU contradictory SMEM load traffic/bank-conflict counters on {rec.get('kernel_name')}; load SMEM slots invalidated"
        )
        inv_slots_ld = rec.setdefault("_invalid_slots", set())
        for sk_nm, sk_val in (("smem_ld_requests", smem_ld_req), ("smem_ld_wavefronts", smem_ld_wf), ("smem_bank_conflicts_ld", bc_ld)):
            if sk_val is not None:
                inv_slots_ld.add(sk_nm)
        smem_ld_req = None
        smem_ld_wf = None
        bc_ld = None
    if (
        (
            smem_st_req is not None
            and smem_st_wf is not None
            and ((smem_st_req == 0.0 and smem_st_wf > 0.0) or (smem_st_req > 0.0 and smem_st_wf == 0.0))
        )
        or (
            bc_st is not None
            and bc_st > 0.0
            and ((smem_st_req is not None and smem_st_req == 0.0) or (smem_st_wf is not None and smem_st_wf == 0.0))
        )
    ):
        warnings.append(
            f"NCU contradictory SMEM store traffic/bank-conflict counters on {rec.get('kernel_name')}; store SMEM slots invalidated"
        )
        inv_slots_st = rec.setdefault("_invalid_slots", set())
        for sk_nm, sk_val in (("smem_st_requests", smem_st_req), ("smem_st_wavefronts", smem_st_wf), ("smem_bank_conflicts_st", bc_st)):
            if sk_val is not None:
                inv_slots_st.add(sk_nm)
        smem_st_req = None
        smem_st_wf = None
        bc_st = None

    if bc_ld is not None and bc_st is not None:
        bc_tot, bc_ovf = _safe_sum_pair(bc_ld, bc_st, "smem_bank_conflicts_total")
        bc_cov = "none" if bc_ovf else "complete"
    elif bc_ld is not None:
        bc_tot = None
        bc_cov = "partial_ld_only"
    elif bc_st is not None:
        bc_tot = None
        bc_cov = "partial_st_only"
    else:
        bc_tot = None
        bc_cov = "none"

    if smem_ld_req is not None and smem_st_req is not None:
        smem_req_tot, req_ovf = _safe_sum_pair(smem_ld_req, smem_st_req, "smem_requests_total")
        smem_req_cov = "none" if req_ovf else "complete"
    elif smem_ld_req is not None:
        smem_req_tot = float(smem_ld_req)
        smem_req_cov = "partial_ld_only"
    elif smem_st_req is not None:
        smem_req_tot = float(smem_st_req)
        smem_req_cov = "partial_st_only"
    else:
        smem_req_tot = None
        smem_req_cov = "none"

    if smem_ld_wf is not None and smem_st_wf is not None:
        smem_wf_tot, wf_ovf = _safe_sum_pair(smem_ld_wf, smem_st_wf, "smem_wavefronts_total")
        smem_wf_cov = "none" if wf_ovf else "complete"
    elif smem_ld_wf is not None:
        smem_wf_tot = float(smem_ld_wf)
        smem_wf_cov = "partial_ld_only"
    elif smem_st_wf is not None:
        smem_wf_tot = float(smem_st_wf)
        smem_wf_cov = "partial_st_only"
    else:
        smem_wf_tot = None
        smem_wf_cov = "none"

    stalls_pct = {k: float(v) for k, v in (rec.get("warp_stalls_pct") or {}).items() if v is not None}
    stalls_cpi = {k: float(v) for k, v in (rec.get("warp_stalls_cycles_per_issue") or {}).items() if v is not None}
    actual_pct = {k: v for k, v in stalls_pct.items() if k != "selected" and v > 0.0}
    actual_cpi = {k: v for k, v in stalls_cpi.items() if k != "selected" and v > 0.0}
    dom_stall: str | None = None
    dom_tied: list[str] = []
    dom_scale: str | None = None
    if actual_pct:
        mx = max(actual_pct.values())
        dom_tied = sorted(k for k, v in actual_pct.items() if abs(v - mx) <= 1e-12)
        dom_stall = dom_tied[0]
        dom_scale = "pct_of_active_warps"
    elif actual_cpi:
        mx = max(actual_cpi.values())
        dom_tied = sorted(k for k, v in actual_cpi.items() if abs(v - mx) <= 1e-12)
        dom_stall = dom_tied[0]
        dom_scale = "cycles_per_issued_inst"

    exact_slots_map: dict[str, Fraction] = rec.get("_exact_slots") or {}
    comp = rec.get("compute_throughput_pct")
    dram = rec.get("dram_throughput_pct")
    mem_sub = rec.get("memory_subsystem_throughput_pct")
    inferred_wall = _derive_ncu_wall_from_counters(
        comp,
        dram,
        mem_sub,
        c_exact=exact_slots_map.get("compute_throughput_pct"),
        d_exact=exact_slots_map.get("dram_throughput_pct"),
        ms_exact=exact_slots_map.get("memory_subsystem_throughput_pct"),
    )

    raw = {
        "duration_us": rec.get("duration_us"),
        "achieved_occupancy_pct": rec.get("achieved_occupancy_pct"),
        "theoretical_occupancy_pct": rec.get("theoretical_occupancy_pct"),
        "registers_per_thread": int(round(rec["registers_per_thread"])) if rec.get("registers_per_thread") is not None else None,
        "shared_mem_per_block_kib": tot_kib,
        "shared_mem_allocated_kib": float(alloc_kib) if alloc_kib is not None else None,
        "compute_throughput_pct": comp,
        "dram_throughput_pct": dram,
        "memory_subsystem_throughput_pct": mem_sub,
        "l1_hit_rate_pct": rec.get("l1_hit_rate_pct"),
        "l2_hit_rate_pct": rec.get("l2_hit_rate_pct"),
        "gmem_load_sectors": sec,
        "gmem_load_requests": req,
        "gmem_load_sectors_per_req": sectors_per_req,
        "gmem_load_sectors_per_req_from_scaled_units": sec_req_from_scaled,
        "gmem_load_efficiency_pct": rec.get("gmem_load_efficiency_pct"),
        "smem_bank_conflicts_ld": bc_ld,
        "smem_bank_conflicts_st": bc_st,
        "smem_bank_conflicts_total": bc_tot,
        "bank_conflicts_coverage": bc_cov,
        "smem_requests_total": smem_req_tot,
        "smem_wavefronts_total": smem_wf_tot,
        "warp_stalls_pct": stalls_pct,
        "warp_stalls_cycles_per_issue": stalls_cpi,
        "inferred_wall_heuristic": inferred_wall,
        "conflicting_slots": sorted(rec.get("_conflicting_slots") or ()),
        "invalid_slots": sorted(rec.get("_invalid_slots") or ()),
    }

    def _r(v: Any, nd: int = 3) -> float | None:
        return round(float(v), nd) if v is not None else None

    # Count ONLY parsed source counters (never double-count derived `tot_kib = st_kib + dy_kib`!)
    valid_metric_count = sum(
        1
        for k_v in (
            raw["duration_us"],
            raw["achieved_occupancy_pct"],
            raw["theoretical_occupancy_pct"],
            raw["registers_per_thread"],
            req_kib,
            alloc_kib,
            st_kib,
            dy_kib,
            comp,
            dram,
            mem_sub,
            raw["l1_hit_rate_pct"],
            raw["l2_hit_rate_pct"],
            sec,
            req,
            raw["gmem_load_efficiency_pct"],
            bc_ld,
            bc_st,
            smem_ld_req,
            smem_st_req,
            smem_ld_wf,
            smem_st_wf,
        )
        if k_v is not None
    ) + len(stalls_pct) + len(stalls_cpi)

    pub = {
        "id": rec.get("id"),
        "report_segment": rec.get("report_segment", 0),
        "launch_seq": rec.get("launch_seq"),
        "kernel_name": str(rec.get("kernel_name") or ""),
        "parsed": bool(valid_metric_count > 0),
        "identity_ambiguous": bool(rec.get("_identity_ambiguous", False)),
        "host_name": rec.get("host_name"),
        "process_id": rec.get("process_id"),
        "device_id": rec.get("device_id"),
        "context_id": rec.get("context_id"),
        "stream_id": rec.get("stream_id"),
        "block_size": rec.get("block_size"),
        "grid_size": rec.get("grid_size"),
        "duration_us": _r(raw["duration_us"], 3),
        "achieved_occupancy_pct": _r(raw["achieved_occupancy_pct"], 2),
        "theoretical_occupancy_pct": _r(raw["theoretical_occupancy_pct"], 2),
        "registers_per_thread": raw["registers_per_thread"],
        "shared_mem_per_block_kib": _r(tot_kib, 3),
        "shared_mem_allocated_kib": _r(alloc_kib, 3),
        "shared_mem_static_kib": _r(st_kib, 3),
        "shared_mem_dynamic_kib": _r(dy_kib, 3),
        "shared_mem_lower_bound_kib": _r(smem_lower_kib, 3),
        "shared_mem_coverage": smem_cov,
        "compute_throughput_pct": _r(comp, 2),
        "dram_throughput_pct": _r(dram, 2),
        "memory_subsystem_throughput_pct": _r(mem_sub, 2),
        "l1_hit_rate_pct": _r(raw["l1_hit_rate_pct"], 2),
        "l2_hit_rate_pct": _r(raw["l2_hit_rate_pct"], 2),
        "gmem_load_sectors": _r(sec, 1),
        "gmem_load_requests": _r(req, 1),
        "gmem_load_sectors_per_req": _r(sectors_per_req, 3),
        "gmem_load_sectors_per_req_from_scaled_units": sec_req_from_scaled,
        "gmem_load_efficiency_pct": _r(raw["gmem_load_efficiency_pct"], 2),
        "smem_bank_conflicts_ld": _r(bc_ld, 1),
        "smem_bank_conflicts_st": _r(bc_st, 1),
        "smem_bank_conflicts_total": _r(bc_tot, 1),
        "bank_conflicts_coverage": bc_cov,
        "smem_ld_requests": _r(smem_ld_req, 1),
        "smem_st_requests": _r(smem_st_req, 1),
        "smem_requests_total": _r(smem_req_tot, 1),
        "smem_requests_coverage": smem_req_cov,
        "smem_ld_wavefronts": _r(smem_ld_wf, 1),
        "smem_st_wavefronts": _r(smem_st_wf, 1),
        "smem_wavefronts_total": _r(smem_wf_tot, 1),
        "smem_wavefronts_coverage": smem_wf_cov,
        "warp_stalls_pct": {k: round(v, 3) for k, v in stalls_pct.items()},
        "warp_stalls_cycles_per_issue": {k: round(v, 3) for k, v in stalls_cpi.items()},
        "dominant_stall": dom_stall,
        "dominant_stall_tied": dom_tied if len(dom_tied) > 1 else [],
        "dominant_stall_scale": dom_scale,
        "inferred_wall_heuristic": inferred_wall,
        "conflicting_slots": raw["conflicting_slots"],
        "invalid_slots": raw["invalid_slots"],
        "n_parsed_metrics": valid_metric_count,
        "raw_metrics": {
            "duration_us": raw["duration_us"],
            "registers_per_thread": raw["registers_per_thread"],
            "theoretical_occupancy_pct": raw["theoretical_occupancy_pct"],
            "achieved_occupancy_pct": raw["achieved_occupancy_pct"],
            "shared_mem_per_block_kib": tot_kib,
            "shared_mem_allocated_kib": float(alloc_kib) if alloc_kib is not None else None,
            "shared_mem_static_kib": float(st_kib) if st_kib is not None else None,
            "shared_mem_dynamic_kib": float(dy_kib) if dy_kib is not None else None,
            "gmem_load_sectors": raw["gmem_load_sectors"],
            "gmem_load_requests": raw["gmem_load_requests"],
            "gmem_load_efficiency_pct": raw["gmem_load_efficiency_pct"],
            "gmem_load_sectors_per_req": raw["gmem_load_sectors_per_req"],
            "gmem_load_sectors_per_req_from_scaled_units": raw["gmem_load_sectors_per_req_from_scaled_units"],
            "smem_bank_conflicts_ld": raw["smem_bank_conflicts_ld"],
            "smem_bank_conflicts_st": raw["smem_bank_conflicts_st"],
            "smem_bank_conflicts_total": raw["smem_bank_conflicts_total"],
            "smem_ld_requests": smem_ld_req,
            "smem_st_requests": smem_st_req,
            "smem_requests_total": raw["smem_requests_total"],
            "smem_ld_wavefronts": smem_ld_wf,
            "smem_st_wavefronts": smem_st_wf,
            "smem_wavefronts_total": raw["smem_wavefronts_total"],
            "compute_throughput_pct": raw["compute_throughput_pct"],
            "dram_throughput_pct": raw["dram_throughput_pct"],
            "memory_subsystem_throughput_pct": raw["memory_subsystem_throughput_pct"],
            "l1_hit_rate_pct": raw["l1_hit_rate_pct"],
            "l2_hit_rate_pct": raw["l2_hit_rate_pct"],
            "warp_stalls_pct": stalls_pct,
            "warp_stalls_cycles_per_issue": stalls_cpi,
            "exact_rationals": {
                ek: f"{exact_slots_map[ek].numerator}/{exact_slots_map[ek].denominator}"
                for ek in (
                    "gmem_load_efficiency_pct",
                    "compute_throughput_pct",
                    "dram_throughput_pct",
                    "memory_subsystem_throughput_pct",
                    "theoretical_occupancy_pct",
                    "achieved_occupancy_pct",
                    "l1_hit_rate_pct",
                    "l2_hit_rate_pct",
                )
                if ek in exact_slots_map
                and exact_slots_map[ek].numerator.bit_length() <= 2048
                and exact_slots_map[ek].denominator.bit_length() <= 2048
            },
        },
    }
    return pub, raw
