"""Fusion planning: attention forward."""

from __future__ import annotations

from typing import Any

from proofline._native import attention_forward as native
from proofline.compiler.fusion.attention_contract import (
    AttentionTrace,
    FlashTarget,
    attention_trace,
    flash_target,
)
from proofline.compiler.fusion.contracts import (
    KernelContract,
    _fmt_mb,
    _fmt_shape,
)
from proofline.compiler.fusion.policy import AttentionPolicy, fits_l2
from proofline.graph.ir import OpNode
from proofline.hardware.arch_specs import ArchCapability
from proofline.hardware.devices import GPU


def _solve_flash_attention_contracts(
    attn: dict[str, Any],
    device: GPU,
    b_elem: float,
    dtype: str,
    op_nodes: list[OpNode],
    *,
    eval_mode: bool = True,
    max_regs_per_thread: int,
) -> tuple[list[KernelContract], dict[str, Any] | None]:
    """Solve FlashAttention-2/3 SRAM `(B_r, B_c)`, FlashDecoding `split_kv` (+ explicit LSE Reduce kernel),
    GQA head-group CTA packing, SMEM feasibility, and register occupancy."""
    target: FlashTarget = flash_target(device, dtype)
    trace: AttentionTrace = attention_trace(attn, b_elem, backward=False)
    cap: ArchCapability = target.capability
    selection: AttentionPolicy = target.policy
    dims, storage, mods, window_size = trace.inputs
    batch_prod, _, h_q, h_k, h_v, n_q, n_kv, d_qk, d_v, _, _ = dims
    q_shape_str, k_shape_str, v_shape_str, o_shape_str = trace.labels
    h_kv, layout, causal_alignment, dropout_p = (
        trace.h_kv,
        trace.layout,
        trace.alignment,
        trace.dropout,
    )
    is_causal, has_bias, has_attn_mask = mods.causal, mods.bias, mods.mask
    attn_mask_bytes: float = storage.mask
    scale_val: Any = attn.get("scale")
    softcap_val: Any = attn.get("softcap")
    score_ops: list[Any] = list(attn.get("score_ops") or ())
    plan: native.ForwardPlan = native.plan(
        target.native,
        trace.inputs,
        absorbed_gqa=bool(attn.get("absorbed_gqa")),
        aliased_qk=bool(attn.get("aliased_qk")),
        inference=eval_mode,
        max_registers=max_regs_per_thread,
        observed=[(node.Q_fwd, node.attrs.get("out_bytes")) for node in op_nodes],
    )
    gqa_group: int = plan.group
    if layout == "qkvpacked":
        attn_inputs = [f"QKV {q_shape_str}"]
    else:
        attn_inputs = [f"Q {q_shape_str}"]
        if d_qk == d_v and k_shape_str == v_shape_str:
            attn_inputs.append(f"K,V {k_shape_str}")
        else:
            attn_inputs.append(f"K {k_shape_str}")
            attn_inputs.append(f"V {v_shape_str}")
    if (has_attn_mask or has_bias) and attn_mask_bytes > 0.0:
        attn_inputs.append(f"attn_mask ({_fmt_mb(attn_mask_bytes)})")

    if plan.empty:
        o_empty_b: float = plan.output
        if o_empty_b > 0.0:
            empty_note = (
                "Empty K/V attention tensor (zero-length inner dimension): zero FLOPs; "
                f"non-empty output O ({_fmt_mb(o_empty_b)}) is still written to HBM."
            )
        else:
            empty_note = "Empty attention tensor (zero-length output dimension): zero compute and zero HBM traffic."
        empty_tile_cfg: dict[str, Any] = {
            "B_r": 0,
            "B_c": 0,
            "d_qk": d_qk,
            "d_v": d_v,
            "n_q": n_q,
            "n_kv": n_kv,
            "split_kv": 1,
            "gqa_group": gqa_group,
            "num_warps": 0,
            "num_stages": 2,
            "ctas": 0,
            "wave_efficiency": 0.0,
        }
        if layout != "bhsd":
            empty_tile_cfg["layout"] = layout
        kc_empty = KernelContract(
            kernel_id="K_attn",
            title="FlashAttention (Empty Tensor No-Op)"
            if o_empty_b <= 0.0
            else "FlashAttention (Empty K/V Output Init)",
            backend="flash_attention",
            op_ids=list(attn["op_ids"]),
            op_names=[nd.name for nd in op_nodes] or ["sdpa"],
            inputs=attn_inputs,
            outputs=[f"O {o_shape_str}"],
            on_the_fly_recompute=[],
            tile_config=empty_tile_cfg,
            est_smem_kb=0.0,
            smem_limit_kb=float(device.smem_per_sm_kb),
            est_regs_per_thread=0,
            est_occupancy_pct=0.0,
            register_spill_risk="low",
            infeasible=False,
            hbm_bytes_unfused=plan.unfused,
            hbm_bytes_fused=plan.main,
            W_GFLOP=0.0,
            T_unfused_us=round(plan.unfused_us, 3),
            T_fused_us=round(plan.main_us, 3),
            notes=[empty_note],
        )
        return [kc_empty], None

    tile: native.Allocation = plan.tile
    num_stages: int = 2
    register_limit: int = cap.max_regs_per_thread_hw
    best_br: int = tile.rows
    best_bc: int = tile.columns
    threads_per_cta: int = tile.threads
    best_smem_b: float = tile.shared
    est_regs: int = int(tile.registers)
    resident_ctas: int = int(tile.resident)
    split_kv: int = plan.split
    is_flash_decoding: bool = split_kv > 1
    scratch_bytes: float = plan.partial_output + plan.lse
    n_sm: int = max(1, int(device.sm_count))

    fused_modifiers: list[str] = []
    if is_causal:
        fused_modifiers.append("causal_mask")
    if has_bias:
        fused_modifiers.append("attn_bias")
    if has_attn_mask:
        fused_modifiers.append("attn_mask")
    if attn.get("has_softcap"):
        fused_modifiers.append("tanh_softcap")
        if softcap_val is not None:
            fused_modifiers.append(f"softcap={float(softcap_val):g}")
    if dropout_p > 0.0:
        fused_modifiers.append(f"dropout(p={dropout_p:g})")
    if scale_val is not None:
        fused_modifiers.append(f"scale={float(scale_val):g}")
    on_the_fly = ["online_softmax(m_i,l_i)", *fused_modifiers]

    notes: list[str] = []
    if not tile.feasible:
        notes.append(
            f"INFEASIBLE: minimum tile (Br={best_br}, Bc={best_bc}, threads={threads_per_cta}) requires "
            f"{best_smem_b / 1024.0:.1f} KB SMEM (limit {device.smem_per_sm_kb:.1f} KB/SM) and "
            f"{est_regs} regs/thread (HW limit {register_limit}, resident_ctas={resident_ctas}, 0.0% occupancy)."
        )
    elif plan.unfused > plan.main + plan.reduction:
        notes.append(
            f"Online-softmax SRAM tiling (Br={best_br}, Bc={best_bc}, {num_stages}-stage double-buffered K/V; FP32 O & m_i/l_i in regs) "
            f"reduces HBM traffic by {_fmt_mb(plan.unfused - (plan.main + plan.reduction))}."
        )
    else:
        notes.append(
            f"Online-softmax SRAM tiling (Br={best_br}, Bc={best_bc}, {num_stages}-stage double-buffered K/V; FP32 O & m_i/l_i in regs)."
        )
    if is_flash_decoding:
        notes.append(
            f"FlashDecoding Split-KV={split_kv} expands grid from {plan.base_ctas} to {plan.ctas} CTAs across {n_sm} SMs "
            f"(wave fill={plan.wave * 100:.1f}%), writing {_fmt_mb(scratch_bytes)} partial O+LSE for the explicit LSE Reduce kernel."
        )
    if gqa_group >= 2:
        notes.append(
            f"GQA head-group packing (G={gqa_group}: {h_q}Q/{h_kv}KV): pack {gqa_group} Q-heads per CTA "
            f"({plan.base_ctas} base CTAs) to load each K/V tile once from HBM."
        )
    if est_regs > int(max_regs_per_thread):
        notes.append(
            f"Register budget exceeded: est {est_regs} regs/thread > max_regs_per_thread={max_regs_per_thread} (spill risk=high)."
        )
    if cap.has_async_copy:
        from proofline.hardware.arch_specs import recommend_async_pipeline_note

        notes.append(
            recommend_async_pipeline_note(device, num_stages, op_family="attention")
        )

    title_mode = (
        "FlashDecoding (Split-KV Online-Softmax)"
        if is_flash_decoding
        else "FlashAttention (Online-Softmax SRAM Tile)"
    )
    if fused_modifiers:
        title_mode += " + " + "+".join(fused_modifiers)

    tile_cfg: dict[str, Any] = {
        "B_r": best_br,
        "B_c": best_bc,
        "d_qk": d_qk,
        "d_v": d_v,
        "n_q": n_q,
        "n_kv": n_kv,
        "split_kv": split_kv,
        "gqa_group": gqa_group,
        "num_warps": threads_per_cta // cap.warp_size,
        "num_stages": num_stages,
        "base_ctas": plan.base_ctas,
        "ctas": plan.ctas,
        "wave_efficiency": round(plan.wave, 4),
        "has_attn_mask": bool(has_attn_mask),
        "is_causal": bool(is_causal),
    }
    if layout != "bhsd":
        tile_cfg["layout"] = layout
    if is_causal:
        tile_cfg["causal_alignment"] = causal_alignment
    if window_size != (-1, -1):
        tile_cfg["window_size"] = list(window_size)
    tile_cfg["valid_pairs"] = int(plan.pairs)
    if h_k != h_v:
        tile_cfg["h_k"] = h_k
        tile_cfg["h_v"] = h_v
        if plan.key_group is not None:
            tile_cfg["gqa_group_k"] = plan.key_group
        if plan.value_group is not None:
            tile_cfg["gqa_group_v"] = plan.value_group
    if dropout_p > 0.0:
        tile_cfg["dropout_p"] = dropout_p
    if scale_val is not None:
        tile_cfg["scale"] = float(scale_val)
    if softcap_val is not None:
        tile_cfg["softcap"] = float(softcap_val)
    if score_ops:
        tile_cfg["score_ops"] = score_ops
    if d_qk == 0:
        notes.append(
            "Zero-width Q/K (d_qk=0): Q@K^T produces zero scores; softmax + P@V aggregation over V still executes."
        )

    k1_outputs = (
        [
            f"O_part {_fmt_shape((batch_prod, h_q, split_kv, n_q, d_v))} fp32 ({_fmt_mb(plan.partial_output)})",
            f"LSE {_fmt_shape((batch_prod, h_q, split_kv, n_q))} fp32 ({_fmt_mb(plan.lse)})",
        ]
        if is_flash_decoding
        else [f"O {o_shape_str}"]
    )
    kc1 = KernelContract(
        kernel_id="K_attn",
        title=title_mode,
        backend="flash_attention",
        op_ids=list(attn["op_ids"]),
        op_names=[nd.name for nd in op_nodes] or ["sdpa"],
        inputs=attn_inputs,
        outputs=k1_outputs,
        on_the_fly_recompute=on_the_fly,
        tile_config=tile_cfg,
        est_smem_kb=round(best_smem_b / 1024.0, 2),
        smem_limit_kb=float(device.smem_per_sm_kb),
        est_regs_per_thread=est_regs,
        est_occupancy_pct=round(tile.occupancy, 1),
        register_spill_risk=tile.risk,
        infeasible=not tile.feasible,
        hbm_bytes_unfused=plan.unfused,
        hbm_bytes_fused=plan.main,
        W_GFLOP=round(plan.work / 1e9, 4),
        T_unfused_us=round(plan.unfused_us, 3),
        T_fused_us=round(plan.main_us, 3),
        notes=notes,
    )

    if not is_flash_decoding:
        return [kc1], None

    red_regs: int = selection.decode_reduction_registers
    red_threads: int = selection.reduction_threads
    red_notes = [
        f"Log-sum-exp reduction over split_kv={split_kv} partitions: reads {_fmt_mb(scratch_bytes)} (partial O + LSE) and writes {_fmt_mb(plan.output)} final O.",
    ]
    if red_regs > int(max_regs_per_thread):
        red_notes.append(
            f"Register budget exceeded: est {red_regs} regs/thread > max_regs_per_thread={max_regs_per_thread} (spill risk=high)."
        )
    kc2 = KernelContract(
        kernel_id="K_attn_reduce",
        title="FlashDecoding LSE Reduce",
        backend="triton_fused",
        op_ids=[],
        op_names=["flash_decoding_lse_reduce"],
        inputs=[
            f"O_part {_fmt_shape((batch_prod, h_q, split_kv, n_q, d_v))} fp32",
            f"LSE {_fmt_shape((batch_prod, h_q, split_kv, n_q))} fp32",
        ],
        outputs=[f"O {o_shape_str}"],
        on_the_fly_recompute=["lse_rescale"],
        tile_config={
            "split_kv": split_kv,
            "d_v": d_v,
            "n_q": n_q,
            "n_kv": n_kv,
            "num_warps": red_threads // cap.warp_size,
            "ctas": plan.reduction_ctas,
            "has_attn_mask": bool(has_attn_mask),
            "is_causal": bool(is_causal),
            "causal_alignment": causal_alignment,
        },
        est_smem_kb=0.0,
        smem_limit_kb=float(device.smem_per_sm_kb),
        est_regs_per_thread=red_regs,
        est_occupancy_pct=round(plan.reduction_occupancy, 1),
        register_spill_risk="high" if red_regs > int(max_regs_per_thread) else "low",
        infeasible=False,
        hbm_bytes_unfused=0.0,
        hbm_bytes_fused=plan.reduction,
        W_GFLOP=round(plan.reduction_work / 1e9, 4),
        T_unfused_us=0.0,
        T_fused_us=round(plan.reduction_us, 3),
        notes=red_notes,
    )
    split_edge_meta = {
        "tensor_id": f"t{attn['anchor_id']}_split_kv",
        "shape": [batch_prod, h_q, split_kv, n_q, d_v],
        "bytes_MB": round(scratch_bytes / 1e6, 4),
        "l2_resident": fits_l2(scratch_bytes, device.l2_bytes),
        "is_skip_bypass": False,
    }
    return [kc1, kc2], split_edge_meta
