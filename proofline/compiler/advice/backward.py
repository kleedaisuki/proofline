"""Estimate activation recovery and gradient overlap for a matched pair of training blueprints."""

from __future__ import annotations

from typing import Any

from torch import nn

from proofline.graph.autodiff_bounds import ComputeDAG, dag_from_torch_module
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
    from proofline._native import gradient_advice as kernel
    from proofline.compiler.fusion_blueprint import plan_fusion_blueprint

    dt_str: str = str(dtype).replace("torch.", "")
    dag_bwd: ComputeDAG = dag_from_torch_module(
        model,
        example_input,
        dtype=dtype,
        gpu=device,
        input_requires_grad=True,
        eval_mode=bool(eval_mode),
        enable_grad=True,
    )
    bwd_err: str | None = dag_bwd.notes.get("trace_error")
    if bwd_err:
        raise ValueError(f"Backward trace failed for {model.__class__.__name__}: {bwd_err}")

    bp_store: dict[str, Any] = plan_fusion_blueprint(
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
    bp_remat: dict[str, Any] = plan_fusion_blueprint(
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

    ts_store: dict[str, Any] = bp_store.get("training_step_summary") or {}
    ts_remat: dict[str, Any] = bp_remat.get("training_step_summary") or {}
    store: kernel.Step = kernel.Step(
        infeasible=bp_store.get("status") == "infeasible",
        activation_mb=float(ts_store.get("saved_activations_planned_mb", 0.0)),
        fused_us=float(ts_store.get("t_step_fused_us", 0.0)),
    )
    remat: kernel.Step = kernel.Step(
        infeasible=bp_remat.get("status") == "infeasible",
        activation_mb=float(ts_remat.get("saved_activations_planned_mb", 0.0)),
        fused_us=float(ts_remat.get("t_step_fused_us", 0.0)),
    )
    kernels: list[dict[str, Any]] = bp_remat.get("backward_kernels") or []
    extra_remat_gf: float = float(ts_remat.get("recompute_extra_gflop", 0.0))
    t_bwd_ser: float = float(ts_remat.get("t_bwd_fused_serial_us", 0.0))
    t_bwd_ov: float = float(ts_remat.get("t_bwd_fused_overlapped_us", 0.0))
    n_dw_k: int = int(ts_remat.get("n_bwd_dw_kernels", 0))
    unfused_us: float = float(ts_remat.get("t_step_unfused_us", 0.0))
    advice: kernel.Advice = kernel.advise(
        store=store,
        recompute=remat,
        unfused_us=unfused_us,
        backward_serial_us=t_bwd_ser,
        backward_overlap_us=t_bwd_ov,
        recompute_gflop=extra_remat_gf,
        fp32_flops_per_second=float(device.peak_flops("fp32")),
        bandwidth_bytes_per_second=bw,
        weight_kernels=n_dw_k,
        collapsed_attention=int(canon_stats.get("manual_sdpa_collapsed", 0)),
        nodes=dag_bwd.nodes,
        kernels=kernels,
        activations=bp_remat.get("saved_activations") or (),
    )
    if advice.infeasible:
        infeas_kids: list[str] = [str(kernels[i]["kernel_id"]) for i in advice.infeasible_kernels]
        raw_items.append(
            (
                "backward_kernel_infeasible",
                f"Infeasible backward tile ({', '.join(infeas_kids) if infeas_kids else 'SMEM/reg limit exceeded'})",
                0.0,
                True,
                (
                    "Backward kernel(s) exceed per-SM SMEM or hardware register residency limits on this device; "
                    "time-saving backward prescriptions are suppressed until head dim / tile size / precision is reduced."
                ),
                {"infeasible_kernels": infeas_kids},
            )
        )
    if advice.checkpoint_saving_us is not None:
        raw_items.append(
            (
                "backward_activation_rematerialization",
                f"Activation checkpointing ({store.activation_mb:.2f} -> {remat.activation_mb:.2f} MB, -{advice.saved_mb:.2f} MB)",
                round(advice.checkpoint_saving_us, 3),
                True,
                (
                    f"Switch backward activation policy from `store_all` ({store.activation_mb:.2f} MB) to `recompute_cheap` "
                    f"({remat.activation_mb:.2f} MB) to save {advice.saved_mb:.2f} MB activation VRAM at a cost of "
                    f"{extra_remat_gf:.4f} GFLOP ({advice.recompute_us:.1f} us) recomputation "
                    f"(step time delta {advice.step_delta_us:+.1f} us/step)."
                ),
                {
                    "store_all_MB": round(store.activation_mb, 4),
                    "recompute_cheap_MB": round(remat.activation_mb, 4),
                    "activation_memory_saved_MB": round(advice.saved_mb, 4),
                    "extra_recompute_GFLOP": round(extra_remat_gf, 4),
                    "hbm_saved_us": round(advice.hbm_us, 3),
                    "recompute_cost_us": round(advice.recompute_us, 3),
                    "net_time_delta_us": round(advice.step_delta_us, 3),
                },
            )
        )

    if advice.overlap_saving_us is not None:
        raw_items.append(
            (
                "backward_dw_parallel_overlap",
                f"{n_dw_k} parallel dW kernel(s) ({advice.dw_share * 100:.1f}% of backward FLOPs)",
                round(advice.overlap_saving_us, 3),
                True,
                (
                    f"Schedule {n_dw_k} parameter-gradient (`dW`) kernels ({advice.dw_share * 100:.1f}% of backward compute) "
                    f"on an async side stream overlapped with the serial `dX` critical chain "
                    f"(serial={t_bwd_ser:.1f} us -> overlapped={t_bwd_ov:.1f} us)."
                ),
                {
                    "dw_work_share": round(advice.dw_share, 4),
                    "W_bwd_dx_GFLOP": round(advice.dx_gflop, 4),
                    "W_bwd_dw_GFLOP": round(advice.dw_gflop, 4),
                    "n_bwd_dw_kernels": n_dw_k,
                    "t_bwd_serial_us": round(t_bwd_ser, 2),
                    "t_bwd_overlapped_us": round(t_bwd_ov, 2),
                },
            )
        )

    if advice.attention_saving_us is not None:
        raw_items.append(
            (
                "backward_flash_attention_lse",
                f"{advice.compact_count} FlashAttention LSE buffer(s) ({advice.compact_mb:.3f} MB fp32)",
                round(advice.attention_saving_us, 3),
                True,
                (
                    f"Save compact FP32 `LSE [B, H_q, N_q]` ({advice.compact_mb:.3f} MB) instead of O(N^2) attention "
                    f"probabilities (eliminates {advice.avoided_mb:.2f} MB HBM save+reload) and pair `Preprocess D` "
                    "with deterministic `dQ` buffer FlashAttention backward."
                ),
                {
                    "n_flash_attn_bwd": advice.compact_count,
                    "lse_saved_MB": round(advice.compact_mb, 4),
                    "avoided_score_hbm_MB": round(advice.avoided_mb, 4),
                },
            )
        )

    if advice.spatial_saving_us is not None:
        raw_items.append(
            (
                "backward_spatial_dw_two_stage_reduce",
                f"{len(advice.spatial_kernels)} spatial 2-stage dW reduction kernel(s)",
                round(advice.spatial_saving_us, 3),
                True,
                (
                    f"Isolate spatial weight gradients ({len(advice.spatial_kernels)} DWConv/spatial kernel(s)) into "
                    "separate 2-stage deterministic tree-reduction kernels (`triton_spatial_dw_reduce`) instead of "
                    "full-spatial `(B, H, W)` global `atomicAdd` inside the 2D SRAM halo `dX` kernel."
                ),
                {
                    "n_spatial_dw_kernels": len(advice.spatial_kernels),
                    "kernel_ids": [kernels[i]["kernel_id"] for i in advice.spatial_kernels],
                },
            )
        )

    backward_summary: dict[str, Any] = {
        "status": "infeasible" if advice.infeasible else "ok",
        "infeasible": advice.infeasible,
        "eval_mode": bool(eval_mode),
        "memory_budget_mb": float(memory_budget_mb) if memory_budget_mb is not None else None,
        "saved_activations_store_all_mb": round(store.activation_mb, 4),
        "saved_activations_recompute_cheap_mb": round(remat.activation_mb, 4),
        "activation_memory_saved_mb": round(advice.saved_mb, 4),
        "recompute_extra_gflop": round(extra_remat_gf, 4),
        "dw_work_share": round(advice.dw_share, 4),
        "t_bwd_fused_serial_us": round(t_bwd_ser, 2),
        "t_bwd_fused_overlapped_us": round(t_bwd_ov, 2),
        "t_step_unfused_us": round(unfused_us, 2),
        "t_step_fused_us": round(remat.fused_us, 2),
        "n_bwd_kernels": int(ts_remat.get("n_bwd_kernels", 0)),
        "n_bwd_dx_kernels": int(ts_remat.get("n_bwd_dx_kernels", 0)),
        "n_bwd_dw_kernels": n_dw_k,
        "joint_headroom_us": round(advice.joint_headroom_us, 3),
    }

    return backward_summary, advice.joint_headroom_us
