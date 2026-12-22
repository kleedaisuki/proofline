"""Build a representative occupancy curve from a solved schedule."""

from __future__ import annotations

from typing import Any

from proofline._utils import opt_finite_nonneg as _opt_finite_nonneg
from proofline.hardware.arch_specs import ArchCapability, compute_sm_occupancy
from proofline.hardware.devices import GPU


def occupancy_snapshot(
    cap: ArchCapability,
    device: GPU,
    kernel_schedules: list[dict[str, Any]],
    non_gemm_schedules: dict[str, Any] | None,
) -> dict[str, Any]:
    # Precompute exact occupancy curve snapshot on the ACTUAL `device` object (no RTX 5090 fallback in reporting!)
    rep_sched_target: str | None = None
    rep_threads: int | None = None
    rep_smem_b: int | None = None
    rep_est_regs: int | None = None
    rep_next_cliff: int | None = None
    for ks_item in kernel_schedules:
        b_item = ks_item.get("best_schedule")
        if isinstance(b_item, dict):
            smem_kb_v = _opt_finite_nonneg(b_item.get("staged_smem_kb"))
            if smem_kb_v is None:
                continue
            nw = int(b_item.get("num_warps") or 4)
            rep_threads = max(cap.warp_size, nw * cap.warp_size)
            rep_smem_b = int(round(smem_kb_v * 1024.0))
            rep_est_regs = b_item.get("est_regs_per_thread")
            rep_next_cliff = b_item.get("next_reg_cliff_down")
            rep_sched_target = str(ks_item.get("target") or "gemm")
            break
    if rep_threads is None and isinstance(non_gemm_schedules, dict):
        for fam_k in ("attention", "reduction"):
            for item in non_gemm_schedules.get(fam_k) or []:
                b_item = item.get("best_schedule")
                if isinstance(b_item, dict):
                    smem_kb_v = _opt_finite_nonneg(b_item.get("staged_smem_kb"))
                    if smem_kb_v is None:
                        continue
                    nw = int(b_item.get("num_warps") or 4)
                    rep_threads = int(b_item.get("block_threads") or max(cap.warp_size, nw * cap.warp_size))
                    rep_smem_b = int(round(smem_kb_v * 1024.0))
                    rep_est_regs = b_item.get("est_regs_per_thread")
                    rep_next_cliff = b_item.get("next_reg_cliff_down")
                    rep_sched_target = str(item.get("target") or fam_k)
                    break
            if rep_threads is not None:
                break

    occ_curve_points: list[dict[str, Any]] = []
    if cap.occupancy_model_supported and rep_threads is not None and rep_smem_b is not None:
        for r_val in range(8, cap.max_regs_per_thread_hw + 1):
            o_res = compute_sm_occupancy(
                regs_per_thread=r_val,
                threads_per_cta=rep_threads,
                smem_bytes_per_cta=rep_smem_b,
                device=device,
            )
            occ_curve_points.append(
                {
                    "regs": r_val,
                    "occ_pct": round(float(o_res["occupancy_pct"]), 2),
                    "ctas": int(o_res["resident_ctas_per_sm"]),
                    "limiter": str(o_res["limiting_resource"]),
                }
            )

    return {
        "device": device.name,
        "arch": cap.arch,
        "occupancy_model_supported": bool(cap.occupancy_model_supported),
        "warp_size": cap.warp_size,
        "max_warps_per_sm": cap.max_warps_per_sm,
        "max_ctas_per_sm": cap.max_ctas_per_sm,
        "max_regs_per_thread_hw": cap.max_regs_per_thread_hw,
        "max_smem_per_cta_kb": cap.max_smem_per_cta_kb,
        "representative_target": rep_sched_target,
        "representative_threads": rep_threads,
        "representative_smem_kb": round(rep_smem_b / 1024.0, 2)
        if (rep_threads is not None and rep_smem_b is not None)
        else None,
        "representative_est_regs": rep_est_regs,
        "representative_next_cliff": rep_next_cliff,
        "occupancy_curve_points": occ_curve_points,
    }
