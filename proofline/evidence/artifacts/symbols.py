"""Case-sensitive kernel identification and prediction lookup."""

from __future__ import annotations

import re
from typing import Any

_METADATA_ID_SUFFIX_RE = re.compile(r"\s*\(\s*id\s*=\s*\d+\s*\)\s*$")


def _symbol_stem(name: str) -> str:
    """Case-sensitive symbol normalization: strips ONLY validated trailing `(id=<digits>)` metadata, preserving C++ overloads!"""
    s = name.strip()
    return _METADATA_ID_SUFFIX_RE.sub("", s).strip()


def _symbols_strictly_match(a: str, b: str) -> bool:
    """Strict case-sensitive, order-independent identity match (preserves `Gemm` vs `gemm` and `foo(float*)` vs `foo(double*)`)."""
    sa = a.strip()
    sb = b.strip()
    if not sa or not sb:
        return False
    if sa == sb:
        return True
    return _symbol_stem(sa) == _symbol_stem(sb)


def _match_by_target(items: list[Any], name_fn: Any, target_name: str) -> tuple[list[Any], str]:
    """Case-sensitive, order-invariant symbol selector including all metadata `(id=...)` stem equivalents together."""
    t_exact = target_name.strip()
    t_stem = _symbol_stem(target_name)
    matched = [it for it in items if _symbol_stem(str(name_fn(it) or "")) == t_stem]
    if not matched:
        return [], "none"
    all_exact = all(str(name_fn(it) or "").strip() == t_exact for it in matched)
    return matched, ("exact" if all_exact else "stem")


def _resolve_plan_schedule(
    plan: dict[str, Any] | None,
    target_kernel_name: str | None,
) -> tuple[dict[str, Any] | None, str]:
    """Select the single matching schedule prediction from `plan` without fabricating missing target identities."""
    if not isinstance(plan, dict):
        return None, "no_plan"
    candidates: list[dict[str, Any]] = []
    raw_ks = plan.get("kernel_schedules")
    if isinstance(raw_ks, list):
        for ks in raw_ks:
            if isinstance(ks, dict) and isinstance(ks.get("best_schedule"), dict):
                raw_t = ks.get("target")
                tgt = raw_t.strip() if isinstance(raw_t, str) and raw_t.strip() else None
                candidates.append({"family": "gemm", "target": tgt, "best": ks["best_schedule"]})
    ng = plan.get("non_gemm_schedules")
    if isinstance(ng, dict):
        for fam in ("attention", "reduction", "moe"):
            raw_fam = ng.get(fam)
            if isinstance(raw_fam, list):
                for item in raw_fam:
                    if isinstance(item, dict) and isinstance(item.get("best_schedule"), dict):
                        raw_t = item.get("target")
                        tgt = raw_t.strip() if isinstance(raw_t, str) and raw_t.strip() else None
                        candidates.append({"family": fam, "target": tgt, "best": item["best_schedule"]})

    if not candidates:
        return None, "no_feasible_schedule_in_plan"
    if target_kernel_name is not None:
        named_cands = [c for c in candidates if c["target"] is not None]
        matched, mode = _match_by_target(named_cands, lambda c: c["target"], target_kernel_name)
        if len(matched) == 1:
            return matched[0], f"matched_by_target_{mode}"
        if len(matched) > 1:
            return None, f"ambiguous_plan_match({len(matched)} schedules match {target_kernel_name!r})"
        return None, f"target_kernel_name {target_kernel_name!r} did not match any named schedule in plan"
    if len(candidates) == 1:
        if candidates[0]["target"] is None:
            return candidates[0], "single_schedule_plan_missing_target_identity"
        return candidates[0], "single_schedule_plan"
    return None, f"ambiguous_multi_schedule_plan({len(candidates)} schedules; pass target_kernel_name to bind identity)"
