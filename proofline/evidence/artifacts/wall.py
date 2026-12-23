"""Infer wall and stall evidence from measured counters."""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Any

from .policy import (
    Thresholds,
    active_thresholds,
    binding_categories,
)
from .values import (
    _finite_float_or_none,
)


def _derive_ncu_wall_from_counters(
    c_pct: float | None,
    d_pct: float | None,
    ms_pct: float | None,
    *,
    c_exact: Fraction | None = None,
    d_exact: Fraction | None = None,
    ms_exact: Fraction | None = None,
) -> str | None:
    """Derive heuristic Roofline wall EXCLUSIVELY from validated numeric counters using exact threshold ordering when available."""
    thresholds: Thresholds = active_thresholds()
    ce = c_exact if c_exact is not None else (Fraction.from_float(float(c_pct)) if c_pct is not None else None)
    de = d_exact if d_exact is not None else (Fraction.from_float(float(d_pct)) if d_pct is not None else None)
    mse = (
        ms_exact if ms_exact is not None else (Fraction.from_float(float(ms_pct)) if ms_pct is not None else None)
    )
    if ce is not None and de is not None:
        if de >= thresholds.saturation_pct and de >= ce + thresholds.dominance_margin_pp:
            return "dram_bandwidth"
        if ce >= thresholds.saturation_pct and ce >= de + thresholds.dominance_margin_pp:
            return "compute"
        if max(ce, de) >= thresholds.saturation_pct:
            return "balanced_compute_dram"
        if mse is not None and mse >= thresholds.saturation_pct and mse >= ce + thresholds.dominance_margin_pp:
            return "memory_subsystem_non_dram_or_cache"
        return "underutilized_or_stall"
    if (
        ce is not None
        and mse is not None
        and mse >= thresholds.saturation_pct
        and mse >= ce + thresholds.dominance_margin_pp
    ):
        return "memory_subsystem_unspecified_level"
    return None


def _classify_predicted_binding(pred_binding: str | None) -> str:
    """Strict bottleneck taxonomy separating compute, dram, memory_unspecified, cache_l1_l2, smem, launch, serial, unknown."""
    if not pred_binding or not isinstance(pred_binding, str):
        return "none"
    toks = set(re.split(r"[^a-z0-9]+", pred_binding.strip().lower())) - {""}
    if not toks:
        return "none"
    # Specific resource names take precedence over generic "memory" in compound labels.
    for category, terms in binding_categories().items():
        if not toks.isdisjoint(terms):
            return category
    return "unknown"


def _derive_ncu_dominant_stall(nk: dict[str, Any]) -> str | None:
    """Derive dominant warp stall EXCLUSIVELY from validated untainted numeric stall counters (excluding `selected`; kills R10 P1-08!)."""
    raw_m: object = nk.get("raw_metrics")
    tainted_slots = set(nk.get("conflicting_slots") or []) | set(nk.get("invalid_slots") or [])
    for skey, max_v, slot_prefix in (
        ("warp_stalls_pct", 100.0, "stall_pct:"),
        ("warp_stalls_cycles_per_issue", None, "stall_cpi:"),
    ):
        raw_stalls: object = raw_m.get(skey) if isinstance(raw_m, dict) else None
        sv: object = raw_stalls if isinstance(raw_stalls, dict) and raw_stalls else nk.get(skey)
        if not isinstance(sv, dict):
            continue
        valid_items: list[tuple[str, float]] = []
        for k_nm, raw_v in sv.items():
            if not isinstance(k_nm, str) or not k_nm.strip():
                continue
            k_clean = k_nm.strip()
            if k_clean.lower() == "selected":
                continue
            if f"{slot_prefix}{k_clean}" in tainted_slots:
                continue
            fv = _finite_float_or_none(raw_v)
            if fv is not None and fv > 0.0 and (max_v is None or fv <= max_v):
                valid_items.append((k_clean, fv))
        if valid_items:
            # Match parse_ncu_csv 1e-12 tie tolerance for deterministic alphabetical tie-breaking
            mx_st = max(v for _, v in valid_items)
            tied_st = sorted(k for k, v in valid_items if abs(v - mx_st) <= 1e-12)
            return tied_st[0]
    return None
