"""Estimate activation recovery and gradient overlap for a matched pair of training blueprints."""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from proofline.graph.autodiff_bounds import dag_from_torch_module
from proofline.hardware.devices import GPU


def advise_backward(
    model: nn.Module,
    example_input: Any,
    device: GPU,
    dtype: Any,
    eval_mode: bool,
    memory_budget_mb: float | None,
    canon_stats: dict[str, Any],
    bw: float,
    raw_items: list[tuple[str, str, float, bool, str, dict[str, Any]]],
) -> tuple[dict[str, Any], float]:
    from proofline.compiler.fusion_blueprint import plan_fusion_blueprint

    dt_str = str(dtype).replace("torch.", "")
    dag_bwd = dag_from_torch_module(
        model,
        example_input,
        dtype=dtype,
        gpu=device,
        input_requires_grad=True,
        eval_mode=bool(eval_mode),
        enable_grad=True,
    )
    bwd_err = dag_bwd.notes.get("trace_error")
    if bwd_err:
        raise ValueError(f"Backward trace failed for {model.__class__.__name__}: {bwd_err}")

    bp_store = plan_fusion_blueprint(
        model,
        example_input,
        gpu=device,
        dtype=dt_str,
        eval_mode=bool(eval_mode),
        include_backward=True,
        recompute_policy="store_all",
        memory_budget_mb=memory_budget_mb,
    )
    if bp_store.get("status") == "trace_error":
        raise ValueError(
            f"Backward blueprint (store_all) trace failed for {model.__class__.__name__}: {bp_store.get('trace_error')}"
        )
    bp_remat = plan_fusion_blueprint(
        model,
        example_input,
        gpu=device,
        dtype=dt_str,
        eval_mode=bool(eval_mode),
        include_backward=True,
        recompute_policy="recompute_cheap",
        memory_budget_mb=memory_budget_mb,
    )
    if bp_remat.get("status") == "trace_error":
        raise ValueError(
            f"Backward blueprint (recompute_cheap) trace failed for {model.__class__.__name__}: "
            f"{bp_remat.get('trace_error')}"
        )

    bwd_infeasible = bool(bp_store.get("status") == "infeasible" or bp_remat.get("status") == "infeasible")
    ts_store = bp_store.get("training_step_summary") or {}
    ts_remat = bp_remat.get("training_step_summary") or {}
    f_alu = float(device.peak_flops("fp32"))

    live_bwd_op_ids: set[int] = {
        int(oid)
        for bk in (bp_remat.get("backward_kernels") or ())
        for oid in (bk.get("op_ids") or ())
        if bk.get("bwd_role") != "remat"
    }
    w_bwd_dx_tot = float(sum(n.W_bwd_dx for n in dag_bwd.nodes if n.id in live_bwd_op_ids))
    w_bwd_dw_tot = float(sum(n.W_bwd_dw for n in dag_bwd.nodes if n.id in live_bwd_op_ids))
    w_bwd_tot = w_bwd_dx_tot + w_bwd_dw_tot
    dw_share = (w_bwd_dw_tot / w_bwd_tot) if w_bwd_tot > 0.0 else 0.0

    store_mb = float(ts_store.get("saved_activations_planned_mb", 0.0))
    remat_mb = float(ts_remat.get("saved_activations_planned_mb", 0.0))
    mem_saved_mb = max(0.0, store_mb - remat_mb)
    extra_remat_gf = float(ts_remat.get("recompute_extra_gflop", 0.0))
    remat_comp_us = (extra_remat_gf * 1e9 / max(f_alu, 1e-12)) * 1e6
    # Compare actual complete step times of the two feasible plans (never overcredit cut forward writes!)
    t_step_store = float(ts_store.get("t_step_fused_us", 0.0))
    t_step_remat = float(ts_remat.get("t_step_fused_us", 0.0))
    net_remat_saved_us = t_step_store - t_step_remat
    hbm_saved_us = max(0.0, net_remat_saved_us + remat_comp_us)

    t_bwd_ser = float(ts_remat.get("t_bwd_fused_serial_us", 0.0))
    t_bwd_ov = float(ts_remat.get("t_bwd_fused_overlapped_us", 0.0))
    dw_overlap_saved_us = max(0.0, t_bwd_ser - t_bwd_ov)
    n_dw_k = int(ts_remat.get("n_bwd_dw_kernels", 0))

    joint_headroom_us: float
    if bwd_infeasible:
        # The forward waterfall remains usable, but infeasible plans earn no joint savings.
        joint_headroom_us = 0.0
        infeas_kids = [str(bk["kernel_id"]) for bk in (bp_remat.get("backward_kernels") or []) if bk.get("infeasible")]
        raw_items.append(
            (
                "backward_kernel_infeasible",
                f"Infeasible backward tile ({', '.join(infeas_kids) if infeas_kids else 'SMEM/reg limit exceeded'})",
                0.0,
                True,
                "Backward kernel(s) exceed per-SM SMEM or hardware register residency limits on this device; "
                "time-saving backward prescriptions are suppressed until head dim / tile size / precision is reduced.",
                {"infeasible_kernels": infeas_kids},
            )
        )
    else:
        joint_headroom_us = max(
            0.0,
            float(ts_remat.get("t_step_unfused_us", 0.0)) - float(ts_remat.get("t_step_fused_us", 0.0)),
        )

        # 9. Backward Activation Checkpointing (`store_all` vs `recompute_cheap`)
        if mem_saved_mb > 1e-6:
            raw_items.append(
                (
                    "backward_activation_rematerialization",
                    f"Activation checkpointing ({store_mb:.2f} -> {remat_mb:.2f} MB, -{mem_saved_mb:.2f} MB)",
                    round(max(0.0, net_remat_saved_us), 3),
                    True,
                    f"Switch backward activation policy from `store_all` ({store_mb:.2f} MB) to `recompute_cheap` "
                    f"({remat_mb:.2f} MB) to save {mem_saved_mb:.2f} MB activation VRAM at a cost of "
                    f"{extra_remat_gf:.4f} GFLOP ({remat_comp_us:.1f} us) recomputation "
                    f"(step time delta {net_remat_saved_us:+.1f} us/step).",
                    {
                        "store_all_MB": round(store_mb, 4),
                        "recompute_cheap_MB": round(remat_mb, 4),
                        "activation_memory_saved_MB": round(mem_saved_mb, 4),
                        "extra_recompute_GFLOP": round(extra_remat_gf, 4),
                        "hbm_saved_us": round(hbm_saved_us, 3),
                        "recompute_cost_us": round(remat_comp_us, 3),
                        "net_time_delta_us": round(net_remat_saved_us, 3),
                    },
                )
            )

        # 10. Backward `dW` Parallel Stream Overlap (emit ONLY when actual overlap saving > 1e-3 us!)
        if w_bwd_dw_tot > 0.0 and n_dw_k > 0 and dw_overlap_saved_us > 1e-3:
            raw_items.append(
                (
                    "backward_dw_parallel_overlap",
                    f"{n_dw_k} parallel dW kernel(s) ({dw_share * 100:.1f}% of backward FLOPs)",
                    round(dw_overlap_saved_us, 3),
                    True,
                    f"Schedule {n_dw_k} parameter-gradient (`dW`) kernels ({dw_share * 100:.1f}% of backward compute) "
                    f"on an async side stream overlapped with the serial `dX` critical chain "
                    f"(serial={t_bwd_ser:.1f} us -> overlapped={t_bwd_ov:.1f} us).",
                    {
                        "dw_work_share": round(dw_share, 4),
                        "W_bwd_dx_GFLOP": round(w_bwd_dx_tot / 1e9, 4),
                        "W_bwd_dw_GFLOP": round(w_bwd_dw_tot / 1e9, 4),
                        "n_bwd_dw_kernels": n_dw_k,
                        "t_bwd_serial_us": round(t_bwd_ser, 2),
                        "t_bwd_overlapped_us": round(t_bwd_ov, 2),
                    },
                )
            )

        # 11. FlashAttention Backward Compact `LSE` Saving (ONLY when manual unfused attention was collapsed!)
        lse_entries = [sa for sa in (bp_remat.get("saved_activations") or []) if sa.get("decision") == "lse_compact"]
        lse_hbm_saved_b = float(sum(float(sa.get("hbm_saved_vs_store_all_bytes", 0.0)) for sa in lse_entries))
        n_manual_sdpa = int(canon_stats.get("manual_sdpa_collapsed", 0))
        if lse_entries and lse_hbm_saved_b > 0.0 and n_manual_sdpa > 0:
            lse_tot_b = float(sum(float(sa.get("bytes", 0.0)) for sa in lse_entries))
            lse_saved_us = (lse_hbm_saved_b / bw) * 1e6
            raw_items.append(
                (
                    "backward_flash_attention_lse",
                    f"{len(lse_entries)} FlashAttention LSE buffer(s) ({lse_tot_b / 1e6:.3f} MB fp32)",
                    round(lse_saved_us, 3),
                    True,
                    f"Save compact FP32 `LSE [B, H_q, N_q]` ({lse_tot_b / 1e6:.3f} MB) instead of O(N^2) attention "
                    f"probabilities (eliminates {lse_hbm_saved_b / 1e6:.2f} MB HBM save+reload) and pair `Preprocess D` "
                    "with deterministic `dQ` buffer FlashAttention backward.",
                    {
                        "n_flash_attn_bwd": len(lse_entries),
                        "lse_saved_MB": round(lse_tot_b / 1e6, 4),
                        "avoided_score_hbm_MB": round(lse_hbm_saved_b / 1e6, 4),
                    },
                )
            )

        # 12. DWConv / Spatial `dW` 2-Stage Deterministic Reduction
        spatial_dw_kernels = [
            bk for bk in (bp_remat.get("backward_kernels") or []) if bk.get("backend") == "triton_spatial_dw_reduce"
        ]
        if spatial_dw_kernels:
            sp_saved_us = float(
                sum(
                    max(0.0, float(bk.get("T_unfused_us", 0.0)) - float(bk.get("T_fused_us", 0.0)))
                    for bk in spatial_dw_kernels
                )
            )
            raw_items.append(
                (
                    "backward_spatial_dw_two_stage_reduce",
                    f"{len(spatial_dw_kernels)} spatial 2-stage dW reduction kernel(s)",
                    round(sp_saved_us, 3),
                    True,
                    f"Isolate spatial weight gradients ({len(spatial_dw_kernels)} DWConv/spatial kernel(s)) into "
                    "separate 2-stage deterministic tree-reduction kernels (`triton_spatial_dw_reduce`) instead of "
                    "full-spatial `(B, H, W)` global `atomicAdd` inside the 2D SRAM halo `dX` kernel.",
                    {
                        "n_spatial_dw_kernels": len(spatial_dw_kernels),
                        "kernel_ids": [bk["kernel_id"] for bk in spatial_dw_kernels],
                    },
                )
            )

    backward_summary = {
        "status": "infeasible" if bwd_infeasible else "ok",
        "infeasible": bwd_infeasible,
        "eval_mode": bool(eval_mode),
        "memory_budget_mb": float(memory_budget_mb) if memory_budget_mb is not None else None,
        "saved_activations_store_all_mb": round(store_mb, 4),
        "saved_activations_recompute_cheap_mb": round(remat_mb, 4),
        "activation_memory_saved_mb": round(mem_saved_mb, 4),
        "recompute_extra_gflop": round(extra_remat_gf, 4),
        "dw_work_share": round(dw_share, 4),
        "t_bwd_fused_serial_us": round(t_bwd_ser, 2),
        "t_bwd_fused_overlapped_us": round(t_bwd_ov, 2),
        "t_step_unfused_us": round(float(ts_remat.get("t_step_unfused_us", 0.0)), 2),
        "t_step_fused_us": round(t_step_remat, 2),
        "n_bwd_kernels": int(ts_remat.get("n_bwd_kernels", 0)),
        "n_bwd_dx_kernels": int(ts_remat.get("n_bwd_dx_kernels", 0)),
        "n_bwd_dw_kernels": n_dw_k,
        "joint_headroom_us": round(joint_headroom_us, 3),
    }

    return backward_summary, joint_headroom_us
