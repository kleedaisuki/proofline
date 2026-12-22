"""Register occupancy and shared-memory bank chart series."""

from __future__ import annotations

import math
from typing import Any

from proofline.hardware.devices import GPU_PRESETS, dtype_bytes
from proofline.presentation._html import _as_dict, _as_list
from proofline.presentation._numbers import _finite_nonneg_float, _fmt_num, _safe_int


def _build_occupancy_cliff_series(plan: dict[str, Any]) -> dict[str, Any]:
    """Build exact integer-granularity register-occupancy step series without silent RTX 5090 substitution."""
    from proofline.hardware.arch_specs import compute_sm_occupancy, get_arch_capability

    snap = plan.get("arch_capability_snapshot")
    # Match measured register overlay ONLY if NCU kernel was explicitly matched to this representative target!
    measured_regs: int | None = None
    matched_ncu_kernel: str | None = None
    ext = _as_dict(plan.get("external_evidence"))
    rec = _as_dict(ext.get("hardware_reconciliation"))
    if rec:
        ib = _as_dict(rec.get("identity_binding"))
        if ib.get("plan_to_ncu_bound") is True and ib.get("matched_ncu_kernel"):
            matched_ncu_kernel = str(ib["matched_ncu_kernel"])
            matched_seq = ib.get("matched_ncu_launch_seq")
            ncu_ks = _as_list(_as_dict(_as_dict(rec.get("artifacts")).get("ncu")).get("kernels"))
            matched_nks = [
                nk
                for nk in ncu_ks
                if isinstance(nk, dict)
                and nk.get("kernel_name") == matched_ncu_kernel
                and (matched_seq is None or nk.get("launch_seq") == matched_seq)
            ]
            if len(matched_nks) == 1:
                measured_regs = _safe_int(matched_nks[0].get("registers_per_thread"))
            elif len(matched_nks) > 1:
                cand_regs = [_safe_int(nk.get("registers_per_thread")) for nk in matched_nks]
                if all(r is not None for r in cand_regs) and len(set(cand_regs)) == 1:
                    measured_regs = cand_regs[0]

    if isinstance(snap, dict) and isinstance(snap.get("occupancy_curve_points"), list):
        max_hw_regs = _safe_int(snap.get("max_regs_per_thread_hw"), 255) or 255
        if max_hw_regs < 1 or max_hw_regs > 1024:
            max_hw_regs = 255
        snap_smem = _finite_nonneg_float(snap.get("representative_smem_kb"))
        pts = []
        if snap_smem is not None:
            for p in snap["occupancy_curve_points"]:
                if not isinstance(p, dict):
                    continue
                r_pt = _safe_int(p.get("regs"))
                o_pt = _finite_nonneg_float(p.get("occ_pct"))
                if r_pt is not None and 1 <= r_pt <= max_hw_regs and o_pt is not None and 0.0 <= o_pt <= 100.0:
                    pts.append(p)
        if not snap.get("occupancy_model_supported") or snap_smem is None or not pts:
            return {
                "supported": False,
                "unavailable_reason": "No feasible kernel schedule or occupancy model unavailable for this target/depth.",
                "arch": snap.get("arch") or plan.get("arch") or "unknown",
                "points": [],
                "cliffs": [],
            }
        rep_target = str(snap.get("representative_target") or "")
        # Only overlay measured_regs if plan had a bound target matching the representative curve
        overlay_regs = measured_regs if (matched_ncu_kernel and _as_dict(rec.get("identity_binding")).get("matched_plan_target") == rep_target) else None
        return {
            "supported": True,
            "arch": str(snap.get("arch") or ""),
            "min_regs": int(_safe_int(pts[0]["regs"], 8) or 8),
            "max_regs": int(_safe_int(pts[-1]["regs"], 255) or 255),
            "threads": _safe_int(snap.get("representative_threads"), 128),
            "smem_kb": snap.get("representative_smem_kb"),
            "label": f"{rep_target} ({snap.get('representative_threads')} thr/CTA, {_fmt_num(snap.get('representative_smem_kb'), '.1f')} KiB SMEM)",
            "est_regs": _safe_int(snap.get("representative_est_regs")),
            "next_cliff": _safe_int(snap.get("representative_next_cliff")),
            "measured_regs": overlay_regs,
            "measured_kernel": matched_ncu_kernel if overlay_regs is not None else None,
            "points": pts,
        }

    # Fallback ONLY when an exact preset matches `plan["device"]` AND a real feasible schedule exists (NEVER RTX 5090 default!)
    dev = None
    dev_name = str(plan.get("device") or "")
    for g in GPU_PRESETS.values():
        if g.name == dev_name:
            dev = g
            break
    if dev is None:
        return {
            "supported": False,
            "unavailable_reason": f"Device {dev_name!r} has no embedded capability snapshot and does not match a built-in preset.",
            "arch": str(plan.get("arch") or "unknown"),
            "points": [],
        }

    cap = get_arch_capability(dev)
    best_sched: dict[str, Any] | None = None
    sched_name = ""
    for ks in _as_list(plan.get("kernel_schedules")):
        if isinstance(ks, dict) and isinstance(ks.get("best_schedule"), dict):
            best_sched = ks["best_schedule"]
            sched_name = str(ks.get("target") or "GEMM")
            break
    if best_sched is None and isinstance(plan.get("non_gemm_schedules"), dict):
        for fam in ("attention", "reduction"):
            for item in _as_list(plan["non_gemm_schedules"].get(fam)):
                if isinstance(item, dict) and isinstance(item.get("best_schedule"), dict):
                    best_sched = item["best_schedule"]
                    sched_name = str(item.get("target") or fam)
                    break
            if best_sched is not None:
                break
    if best_sched is None or not cap.occupancy_model_supported:
        return {
            "supported": False,
            "unavailable_reason": "No feasible kernel schedule available to plot register-occupancy curve.",
            "arch": cap.arch,
            "points": [],
        }

    nw = _safe_int(best_sched.get("num_warps"), 4) or 4
    threads = _safe_int(best_sched.get("block_threads")) or max(cap.warp_size, nw * cap.warp_size)
    smem_f = _finite_nonneg_float(best_sched.get("staged_smem_kb"))
    if smem_f is None:
        return {
            "supported": False,
            "unavailable_reason": "Missing or invalid staged_smem_kb in kernel schedule.",
            "arch": cap.arch,
            "points": [],
        }
    smem_b_f = smem_f * 1024.0
    if not math.isfinite(smem_b_f) or smem_b_f > 1e12:
        return {
            "supported": False,
            "unavailable_reason": "Invalid or overflowing staged_smem_kb in kernel schedule.",
            "arch": cap.arch,
            "points": [],
        }
    smem_bytes = int(round(smem_b_f))
    pts = []
    for r in range(8, cap.max_regs_per_thread_hw + 1):
        occ = compute_sm_occupancy(
            regs_per_thread=r,
            threads_per_cta=threads,
            smem_bytes_per_cta=smem_bytes,
            device=dev,
        )
        pts.append(
            {
                "regs": r,
                "occ_pct": round(float(occ["occupancy_pct"]), 2),
                "ctas": int(occ["resident_ctas_per_sm"]),
                "limiter": str(occ["limiting_resource"]),
            }
        )
    return {
        "supported": True,
        "arch": cap.arch,
        "min_regs": 8,
        "max_regs": cap.max_regs_per_thread_hw,
        "threads": threads,
        "smem_kb": round(smem_bytes / 1024.0, 2),
        "label": f"{sched_name} ({threads} thr/CTA, {smem_f:.1f} KiB SMEM)",
        "est_regs": _safe_int(best_sched.get("est_regs_per_thread")),
        "next_cliff": _safe_int(best_sched.get("next_reg_cliff_down")),
        "measured_regs": None,
        "measured_kernel": None,
        "points": pts,
    }


def _build_bank_conflict_grid(plan: dict[str, Any]) -> dict[str, Any]:
    """Build SMEM bank-index comparison grid using canonical `_apply_cute_swizzle` without row overruns."""
    import re as _re

    from proofline.scheduling.layout_analyzer import _apply_cute_swizzle

    tile_cols: int | None = None
    elem_bytes = 2
    swizzle_tuple: tuple[int, int, int] | None = None
    swiz_label = "none"
    tile_label = ""

    for ks in _as_list(plan.get("kernel_schedules")):
        if isinstance(ks, dict) and isinstance(ks.get("best_schedule"), dict):
            b0 = ks["best_schedule"]
            tile_cols = _safe_int(b0.get("BLOCK_K"))
            pr = ks.get("problem") or {}
            if isinstance(pr, dict) and pr.get("dtype"):
                try:
                    elem_bytes = max(1, int(round(float(dtype_bytes(pr["dtype"])))))
                except Exception:
                    elem_bytes = 2
            sba = b0.get("smem_bank_audit") or {}
            if isinstance(sba, dict):
                if sba.get("elem_bytes") is not None:
                    elem_bytes = _safe_int(sba.get("elem_bytes"), elem_bytes) or elem_bytes
                cs = sba.get("cute_swizzle")
                if isinstance(cs, dict) and all(k in cs for k in ("B", "M", "S")):
                    sb, sm, ss = _safe_int(cs["B"], 0), _safe_int(cs["M"], 0), _safe_int(cs["S"], 0)
                    if sb is not None and sm is not None and ss is not None and sb >= 0 and sm >= 0 and ss >= sb:
                        swizzle_tuple = (sb, sm, ss)
                        swiz_label = f"Swizzle<{sb},{sm},{ss}>"
                if swizzle_tuple is None:
                    mode_str = str(b0.get("smem_swizzle") or sba.get("recommended_mode") or "")
                    m_sw = _re.search(r"Swizzle<\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*>", mode_str)
                    if m_sw:
                        sb, sm, ss = int(m_sw.group(1)), int(m_sw.group(2)), int(m_sw.group(3))
                        if ss >= sb:
                            swizzle_tuple = (sb, sm, ss)
                            swiz_label = f"Swizzle<{sb},{sm},{ss}>"
            tile_label = f"{ks.get('target', 'GEMM')} (cols={tile_cols}, {elem_bytes}B/elem)"
            break

    if tile_cols is None or tile_cols <= 0:
        return {
            "supported": False,
            "unavailable_reason": "No feasible SMEM-tiled GEMM schedule in plan to render 32-bank access grid.",
        }

    n_rows = 8
    row_stride_bytes = max(4, tile_cols * elem_bytes)
    # Clamp displayed word columns strictly to logical row width so cells NEVER overrun into the next row!
    n_word_cols = min(32, max(1, row_stride_bytes // 4))
    naive_banks: list[list[int]] = []
    swiz_banks: list[list[int]] = []
    naive_col0_hits = [0] * 32
    swiz_col0_hits = [0] * 32

    for r in range(32):
        addr = r * row_stride_bytes
        naive_col0_hits[(addr // 4) % 32] += 1
        addr_sw = _apply_cute_swizzle(addr, swizzle_tuple)
        swiz_col0_hits[(addr_sw // 4) % 32] += 1

    for r in range(n_rows):
        row_n: list[int] = []
        row_s: list[int] = []
        for c in range(n_word_cols):
            addr = r * row_stride_bytes + c * 4
            row_n.append((addr // 4) % 32)
            row_s.append((_apply_cute_swizzle(addr, swizzle_tuple) // 4) % 32)
        naive_banks.append(row_n)
        swiz_banks.append(row_s)

    return {
        "supported": True,
        "label": tile_label,
        "swizzle_label": swiz_label,
        "n_word_cols": n_word_cols,
        "naive_max_way": max(naive_col0_hits),
        "swizzled_max_way": max(swiz_col0_hits),
        "naive_col0_hits": naive_col0_hits,
        "swiz_col0_hits": swiz_col0_hits,
        "naive_grid": naive_banks,
        "swiz_grid": swiz_banks,
    }
