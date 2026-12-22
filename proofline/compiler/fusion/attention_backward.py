"""Fusion planning: attention backward."""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import Any

from proofline._native import attention_backward as native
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
from proofline.compiler.fusion.partial_reductions import (
    GradientReductions,
    PartialGradient,
)
from proofline.compiler.fusion.policy import AttentionPolicy, fits_l2
from proofline.config import settings
from proofline.graph.ir import OpNode
from proofline.hardware.arch_specs import ArchCapability
from proofline.hardware.devices import GPU


def _solve_flash_attention_backward_contracts(
    fkc: KernelContract,
    attn: dict[str, Any],
    device: GPU,
    b_elem: float,
    dtype: str,
    knodes: list[OpNode],
    *,
    max_regs_per_thread: int,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, dict[str, float]],
    dict[str, str],
]:
    """Synthesize FlashAttention backward contracts: explicit `B_K*_prep` (D=rowsum(dO*O)), `B_K*_bwd`,
    and deterministic partial-reduction kernels (`B_K*_dq_reduce`, `B_K*_kv_reduce`, `B_K*_mask_reduce`).

    Returns `(bwd_dicts, internal_edges, raw_work_by_kid, operand_producers)`.
    """
    from proofline.evidence.ptx_verify import _CANON_DTYPE

    kid_f = fkc.kernel_id
    prep_id = f"B_{kid_f}_prep"
    bwd_id = f"B_{kid_f}_bwd"
    dq_red_id = f"B_{kid_f}_dq_reduce"
    kv_red_id = f"B_{kid_f}_kv_reduce"
    mask_red_id = f"B_{kid_f}_mask_reduce"

    target: FlashTarget = flash_target(device, dtype)
    trace: AttentionTrace = attention_trace(attn, b_elem, backward=True)
    cap: ArchCapability = target.capability
    selection: AttentionPolicy = target.policy
    dims, storage, mods, window_size = trace.inputs
    batch_prod, b_h, h_q, h_k, h_v, n_q, n_kv, d_qk, d_v, _, _ = dims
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
    register_limit: int = cap.max_regs_per_thread_hw
    l2_b: float = float(device.l2_bytes)
    unequal_kv_heads: bool = h_k != h_v
    has_softcap: bool = mods.softcap
    attn_mask_shape: Any = attn.get("attn_mask_shape")
    q_sh: tuple[int, ...] = tuple(attn.get("q_shape") or ())
    lse_shape = (
        [max(1, batch_prod), max(1, h_q), n_q]
        if (batch_prod * h_q == b_h and b_h > 0)
        else [b_h, n_q]
    )
    lse_shape_str = _fmt_shape(lse_shape)

    plan: native.BackwardPlan = native.plan(
        target.native,
        trace.inputs,
        mask_shape=tuple(int(s) for s in (attn_mask_shape or ())),
        grad=(
            bool(attn.get("q_carries_grad", True)),
            bool(attn.get("k_carries_grad", True)),
            bool(attn.get("v_carries_grad", True)),
            bool(attn.get("attn_mask_carries_grad", False)),
        ),
        baseline_bytes=sum(nd.Q_bwd_store for nd in knodes),
        baseline_kernels=len(knodes),
        max_registers=max_regs_per_thread,
        backward_ratio=settings("graph")["sdpa_backward_ratio"],
    )
    q_needs_grad, k_needs_grad, v_needs_grad = (
        plan.active.query,
        plan.active.key,
        plan.active.value,
    )
    has_mask_grad: bool = plan.active.mask
    mask_grad_b: float = attn_mask_bytes if has_mask_grad else 0.0
    mask_lbl_base: str = "dBias" if has_bias and has_mask_grad else "dMask"
    gqa_k, gqa_v = plan.key_group, plan.value_group
    gqa_group: int = max(gqa_k, gqa_v)

    if plan.empty:
        empty_write_b: float = plan.empty_write_bytes
        t_empty_us: float = plan.empty_us
        empty_outs: list[str] = []
        if layout == "qkvpacked":
            if q_needs_grad:
                empty_outs.append(f"dQKV {q_shape_str}")
        else:
            if q_needs_grad:
                empty_outs.append(f"dQ {q_shape_str}")
            if k_needs_grad:
                empty_outs.append(f"dK {k_shape_str}")
            if v_needs_grad:
                empty_outs.append(f"dV {v_shape_str}")
        if has_mask_grad:
            m_sh_e = _fmt_shape(attn_mask_shape) if attn_mask_shape else ""
            empty_outs.append(
                f"{mask_lbl_base} {m_sh_e} ({_fmt_mb(mask_grad_b)})".replace("  ", " ")
            )
        empty_note = (
            f"Empty attention tensor (zero-length dimension): zero FLOPs; zero-initializes nonempty gradient "
            f"destinations ({_fmt_mb(empty_write_b)} HBM writes)."
            if empty_write_b > 0.0
            else "Empty attention tensor (zero-length dimension): zero backward FLOPs and zero HBM traffic."
        )
        empty_bwd = KernelContract(
            kernel_id=bwd_id,
            title="FlashAttention Backward (Empty Zero-Init)"
            if empty_write_b > 0.0
            else "FlashAttention Backward (Empty Tensor No-Op)",
            backend="triton_flash_attn_bwd",
            op_ids=list(fkc.op_ids),
            op_names=["flash_attention_bwd"],
            inputs=[f"dO {o_shape_str}"],
            outputs=empty_outs,
            tile_config={
                "B_r": 0,
                "B_c": 0,
                "d_qk": d_qk,
                "d_v": d_v,
                "n_q": n_q,
                "n_kv": n_kv,
                "gqa_group": gqa_group,
                "has_mask_grad": has_mask_grad,
                "emitted_cotangent_tids": [],
            },
            est_smem_kb=0.0,
            smem_limit_kb=float(device.smem_per_sm_kb),
            est_regs_per_thread=0,
            est_occupancy_pct=0.0,
            register_spill_risk="low",
            infeasible=False,
            hbm_bytes_unfused=empty_write_b,
            hbm_bytes_fused=empty_write_b,
            W_GFLOP=0.0,
            T_unfused_us=round(t_empty_us, 3),
            T_fused_us=round(t_empty_us, 3),
            notes=[empty_note],
            fp_error_bound={
                "status": "unavailable",
                "reason": "empty attention tensor",
                "dtype": str(dtype),
            },
        )
        raw_w_empty = {
            bwd_id: {
                "w_tc": 0.0,
                "w_alu": 0.0,
                "w_sfu": 0.0,
                "w_tc_unfused": 0.0,
                "w_alu_unfused": 0.0,
                "w_sfu_unfused": 0.0,
                "hbm_fused": empty_write_b,
                "hbm_unfused": empty_write_b,
                "t_fused_us": t_empty_us,
                "t_unfused_us": t_empty_us,
            }
        }
        empty_prods = {
            "q": bwd_id if q_needs_grad else "",
            "k": bwd_id if k_needs_grad else "",
            "v": bwd_id if v_needs_grad else "",
            "mask": bwd_id if has_mask_grad else "",
            "terminal": bwd_id,
        }
        return (
            [
                {
                    **asdict(empty_bwd),
                    "pass_type": "backward",
                    "bwd_role": "attn_bwd",
                    "critical_path": True,
                    "overlappable_with": None,
                    "fwd_kernel_id": kid_f,
                }
            ],
            [],
            raw_w_empty,
            empty_prods,
        )

    valid_pairs: int = plan.pairs
    tile = plan.allocation
    best_br, best_bc, best_threads = tile.rows, tile.columns, tile.threads
    best_smem_b: float = tile.shared
    best_raw_regs, resident_ctas = int(tile.registers), int(tile.resident)
    est_occ, spill_risk = tile.occupancy, tile.risk
    infeasible: bool = not tile.feasible
    prep_regs: int = selection.reduction_registers
    prep_threads: int = selection.reduction_threads
    lse_bytes: float = plan.lse_bytes
    w_prep, hbm_prep, t_prep_us = (
        plan.preprocess.adds,
        plan.preprocess.traffic,
        plan.preprocess.duration_us,
    )
    dt_key = str(dtype).lower().strip()
    safe_dt = _CANON_DTYPE.get(dt_key, "bf16")

    # Soundness gate: D = rowsum(dO * O) is a bilinear product-then-reduce, not a plain sum of bounded scalars
    prep_fp_bnd: dict[str, Any] = {
        "status": "unavailable",
        "kind": "attn_bwd_preprocess",
        "dtype": safe_dt if dt_key in _CANON_DTYPE else str(dtype),
        "accum_dtype": "fp32",
        "reduction_len": int(d_v),
        "input_bound": settings("verify_ptx")["input_bound"],
        "reason": "D = rowsum(dO * O) requires a bilinear product-then-reduce FP error template (plain sum bound is unsound)",
        "permutation_invariant": False,
    }

    prep_kc = KernelContract(
        kernel_id=prep_id,
        title=f"FlashAttention Bwd Preprocess D ({kid_f})",
        backend="triton_attn_bwd_preprocess",
        op_ids=list(fkc.op_ids),
        op_names=["attn_bwd_preprocess_D"],
        inputs=[f"dO {o_shape_str}", f"O {o_shape_str}"],
        outputs=[f"D {lse_shape_str} fp32 ({_fmt_mb(lse_bytes)})"],
        on_the_fly_recompute=[],
        tile_config={
            "B_r": best_br,
            "d_v": d_v,
            "n_q": n_q,
            "num_warps": prep_threads // cap.warp_size,
            "ctas": plan.row_ctas,
            "reduction_len": max(1, d_v),
        },
        est_smem_kb=0.0,
        smem_limit_kb=float(device.smem_per_sm_kb),
        est_regs_per_thread=prep_regs,
        est_occupancy_pct=round(plan.reduction_occupancy, 1),
        register_spill_risk="high" if prep_regs > int(max_regs_per_thread) else "low",
        infeasible=False,
        hbm_bytes_unfused=hbm_prep,
        hbm_bytes_fused=hbm_prep,
        W_GFLOP=round(w_prep / 1e9, 4),
        T_unfused_us=round(t_prep_us, 3),
        T_fused_us=round(t_prep_us, 3),
        notes=[
            f"Computes per-row softmax backward correction D = rowsum(dO * O) in FP32 ({_fmt_mb(lse_bytes)})."
        ],
        fp_error_bound=prep_fp_bnd,
    )

    needs_dq_reduce: bool = plan.partial.query
    needs_k_head_reduce: bool = plan.partial.key
    needs_v_head_reduce: bool = plan.partial.value
    needs_mask_reduce: bool = plan.partial.mask
    needs_kv_reduce: bool = needs_k_head_reduce or needs_v_head_reduce
    n_kv_blocks: int = plan.blocks
    broadcast_reduce_axes: list[str] = [
        ("batch", "head", "query", "key")[axis] for axis in plan.broadcast_axes
    ]
    mask_cta_writers: int = plan.mask_writers
    dq_sched_mode: str = (
        "deterministic_dq_buffer"
        if needs_dq_reduce
        else ("single_kv_tile_direct" if q_needs_grad else "skipped_detached_q")
    )
    dq_part_bytes, dk_part_bytes, dv_part_bytes = (
        plan.query_part,
        plan.key_part,
        plan.value_part,
    )
    dmask_part_bytes: float = plan.mask_part
    q_single_bytes: float = plan.query_bytes
    w_tc_bwd, w_sm_bwd, w_alu_extra_bwd = plan.tensor, plan.sfu, plan.alu
    hbm_bwd_fused, hbm_bwd_unfused = plan.traffic, plan.baseline_traffic
    t_bwd_fused_us, t_bwd_unfused_us = plan.duration_us, plan.baseline_us

    # Soundness gate: backward FlashAttention adjoints (dQ, dK, dV) lack a verified bilinear/adjoint FP template
    # (never attach forward FlashAttention intervals as backward bounds!)
    bwd_domain_valid: bool = plan.row_domain == "valid"
    bwd_domain_issue: str | None = None
    if plan.row_domain == "mask":
        bwd_domain_issue = "arbitrary attn_mask may mask all keys in a query row (LSE = -inf; P = exp(S - LSE) risks -inf - (-inf) = NaN unless guarded)"
    elif plan.row_domain == "leading_rows":
        bwd_domain_issue = (
            "bottom_right causal alignment leaves leading query rows empty (LSE = -inf)"
        )

    bwd_fp_bnd: dict[str, Any] = {
        "status": "unavailable",
        "kind": "flash_attention_bwd",
        "dtype": safe_dt if dt_key in _CANON_DTYPE else str(dtype),
        "accum_dtype": "fp32",
        "reduction_len": int(n_kv),
        "head_dim": int(d_qk),
        "has_attn_mask": has_attn_mask,
        "is_causal": is_causal,
        "domain_valid": bwd_domain_valid,
        "may_overflow": False,
        "domain_issue": bwd_domain_issue,
        "reason": (
            bwd_domain_issue
            if bwd_domain_issue is not None
            else "FlashAttention backward adjoints (dQ, dK, dV) require dedicated backward bilinear/adjoint FP templates"
        ),
        "dq_scheduling": dq_sched_mode,
        "atomic_writers": 1,
        "permutation_invariant": False,
    }
    if scale_val is not None and math.isfinite(float(scale_val)):
        bwd_fp_bnd["score_scale"] = float(scale_val)
    if needs_dq_reduce:
        bwd_fp_bnd["atomic_add_comparison"] = {
            "dq_scheduling": "fp32_atomic_add",
            "atomic_writers": n_kv_blocks,
            "status": "unavailable",
            "reason": "non-deterministic cross-CTA fp32 atomicAdd alternative (backward FP template unavailable)",
        }

    bwd_mods: list[str] = []
    if is_causal:
        bwd_mods.append("causal_mask")
    if window_size != (-1, -1):
        bwd_mods.append(f"window={window_size[0]}:{window_size[1]}")
    if has_bias:
        bwd_mods.append("attn_bias")
    if has_attn_mask:
        bwd_mods.append("attn_mask")
    if has_softcap and softcap_val is not None:
        bwd_mods.append(f"softcap={float(softcap_val):g}")
    elif has_softcap:
        bwd_mods.append("softcap")
    if dropout_p > 0.0:
        bwd_mods.append(f"dropout={dropout_p:g}")
    if scale_val is not None:
        bwd_mods.append(f"scale={float(scale_val):g}")
    if unequal_kv_heads:
        bwd_mods.append(f"GQA(Gk={gqa_k},Gv={gqa_v})")
    elif gqa_k >= 2:
        bwd_mods.append(f"GQA(G={gqa_k})")

    bwd_title = "FlashAttention Backward (SRAM Recompute S,P)"
    if bwd_mods:
        bwd_title += " + " + "+".join(bwd_mods)

    bwd_notes: list[str] = []
    if infeasible:
        bwd_notes.append(
            f"INFEASIBLE: backward tile (Br={best_br}, Bc={best_bc}, threads={best_threads}) requires "
            f"{best_smem_b / 1024.0:.1f} KB SMEM (limit {device.smem_per_sm_kb:.1f} KB/SM) and "
            f"{best_raw_regs} regs/thread (HW limit {register_limit}, resident_ctas={resident_ctas}, 0.0% occupancy)."
        )
    else:
        bwd_notes.append(
            f"SRAM-recomputes S=QK^T and P=exp(S-LSE) from compact fp32 LSE ({_fmt_mb(lse_bytes)}) "
            f"with tile (Br={best_br}, Bc={best_bc}, P/dS={int(plan.packed_score_width)}B, valid_pairs={valid_pairs})."
        )
    if plan.reread_bytes > 0.0:
        bwd_notes.append(
            f"KV-outer loop across {n_kv_blocks} KV blocks charges {_fmt_mb(plan.reread_bytes)} HBM reread of Q and dO exceeding fast/L2 reuse capacity."
        )
    if needs_kv_reduce:
        bwd_notes.append(
            f"Asymmetric GQA (Hq={h_q}, Hk={h_k}, Hv={h_v}) writes per-query-head FP32 partials and reduces them deterministically in {kv_red_id} (zero atomics)."
        )
    elif gqa_k >= 2:
        bwd_notes.append(
            f"GQA dK/dV head-group reduction (G={gqa_k}: {h_q}Q->{h_kv}KV): accumulate dK, dV locally "
            f"in FP32 registers across {gqa_k} query heads per KV CTA before single coalesced write."
        )
    if needs_dq_reduce:
        bwd_notes.append(
            f"Deterministic dQ scheduling ({dq_sched_mode}) writes uniquely indexed FP32 partials ({_fmt_mb(dq_part_bytes)}) "
            f"across {n_kv_blocks} KV blocks and reduces them in explicit kernel {dq_red_id}."
        )
    if needs_mask_reduce:
        bwd_notes.append(
            f"Broadcast {mask_lbl_base} over axes {broadcast_reduce_axes} ({mask_cta_writers} CTA writers) writes FP32 partials "
            f"({_fmt_mb(dmask_part_bytes)}) merged deterministically in {mask_red_id}."
        )
    if has_softcap:
        bwd_notes.append(
            "Includes softcap VJP (tanh replay + 1 - tanh^2 chain-rule scaling) in backward compute."
        )
    if dropout_p > 0.0:
        bwd_notes.append(
            "Consumes saved 16-byte Philox RNG (seed, offset) state to replay the exact forward dropout mask."
        )
    if best_raw_regs > int(max_regs_per_thread):
        bwd_notes.append(
            f"Backward register pressure exceeds max_regs_per_thread={max_regs_per_thread} (est {best_raw_regs} regs/thread)."
        )

    if layout == "qkvpacked":
        bwd_inputs = [
            f"dO {o_shape_str}",
            f"QKV {q_shape_str}",
            f"O {o_shape_str}",
            f"LSE {lse_shape_str} fp32",
            f"D {lse_shape_str} fp32",
        ]
    else:
        bwd_inputs = [
            f"dO {o_shape_str}",
            f"Q {q_shape_str}",
            f"K {k_shape_str}",
            f"V {v_shape_str}",
            f"O {o_shape_str}",
            f"LSE {lse_shape_str} fp32",
            f"D {lse_shape_str} fp32",
        ]
    if (has_attn_mask or has_bias) and attn_mask_bytes > 0.0:
        bwd_inputs.append(f"attn_mask ({_fmt_mb(attn_mask_bytes)})")
    if dropout_p > 0.0:
        bwd_inputs.append("PhiloxRNG [2] int64 (16 B)")

    dq_part_shape = [n_kv_blocks, max(1, batch_prod), max(1, h_q), n_q, d_qk]
    dq_part_shape_str = _fmt_shape(dq_part_shape)
    dk_part_shape = [max(1, batch_prod), max(1, h_q), n_kv, d_qk]
    dv_part_shape = [max(1, batch_prod), max(1, h_q), n_kv, d_v]
    dk_part_shape_str = _fmt_shape(dk_part_shape)
    dv_part_shape_str = _fmt_shape(dv_part_shape)
    dqkv_alloc_name = f"dQKV_{kid_f}"

    bwd_outputs: list[str] = []
    if layout == "qkvpacked":
        if q_needs_grad:
            if needs_dq_reduce:
                bwd_outputs.append(
                    f"dQ_part {dq_part_shape_str} fp32 ({_fmt_mb(dq_part_bytes)})"
                )
                bwd_outputs.append(
                    f"dQKV[:,:,1:3,:,:] (KV slice of {dqkv_alloc_name} {q_shape_str})"
                )
            else:
                bwd_outputs.append(f"dQKV {q_shape_str}")
    else:
        if q_needs_grad:
            if needs_dq_reduce:
                bwd_outputs.append(
                    f"dQ_part {dq_part_shape_str} fp32 ({_fmt_mb(dq_part_bytes)})"
                )
            else:
                bwd_outputs.append(f"dQ {q_shape_str}")
        if k_needs_grad:
            if needs_k_head_reduce:
                bwd_outputs.append(
                    f"dK_part {dk_part_shape_str} fp32 ({_fmt_mb(dk_part_bytes)})"
                )
            else:
                bwd_outputs.append(f"dK {k_shape_str}")
        if v_needs_grad:
            if needs_v_head_reduce:
                bwd_outputs.append(
                    f"dV_part {dv_part_shape_str} fp32 ({_fmt_mb(dv_part_bytes)})"
                )
            else:
                bwd_outputs.append(f"dV {v_shape_str}")
    if has_mask_grad:
        m_sh_str = _fmt_shape(attn_mask_shape) if attn_mask_shape else ""
        if needs_mask_reduce:
            mp_sh = [mask_cta_writers, *(int(s) for s in (attn_mask_shape or ()))]
            bwd_outputs.append(
                f"{mask_lbl_base}_part {_fmt_shape(mp_sh)} fp32 ({_fmt_mb(dmask_part_bytes)})"
            )
        else:
            bwd_outputs.append(
                f"{mask_lbl_base} {m_sh_str} ({_fmt_mb(mask_grad_b)})".replace(
                    "  ", " "
                )
            )

    bwd_tile_cfg: dict[str, Any] = {
        "B_r": best_br,
        "B_c": best_bc,
        "d_qk": d_qk,
        "d_v": d_v,
        "n_q": n_q,
        "n_kv": n_kv,
        "valid_pairs": int(valid_pairs),
        "p_ds_storage_bytes": int(plan.packed_score_width),
        "gqa_group": gqa_group,
        "gqa_group_k": gqa_k,
        "gqa_group_v": gqa_v,
        "gqa_dk_head_group_reduce": bool(gqa_k >= 2 and k_needs_grad),
        "gqa_dv_head_group_reduce": bool(gqa_v >= 2 and v_needs_grad),
        "gqa_dk_dv_head_group_reduce": bool(
            (gqa_k >= 2 and k_needs_grad) or (gqa_v >= 2 and v_needs_grad)
        ),
        "n_kv_blocks": n_kv_blocks,
        "dq_accum_mode": dq_sched_mode,
        "uses_global_atomic_add": False,
        "num_warps": best_threads // cap.warp_size,
        "num_stages": 2,
        "ctas": plan.ctas,
        "wave_efficiency": round(plan.wave_efficiency, 4),
        "has_attn_mask": has_attn_mask,
        "has_mask_grad": has_mask_grad,
        "is_causal": is_causal,
        "emitted_cotangent_tids": [],
    }
    if broadcast_reduce_axes:
        bwd_tile_cfg["broadcast_reduce_axes"] = broadcast_reduce_axes
        bwd_tile_cfg["mask_cta_writers"] = mask_cta_writers
    if layout == "qkvpacked" and needs_dq_reduce:
        bwd_tile_cfg["packed_output_allocation"] = {
            "buffer": dqkv_alloc_name,
            "full_shape": list(q_sh),
            "written_slice": "[:, :, 1:3, :, :] (K, V)",
            "disjoint_companion_writer": dq_red_id,
        }
    if layout != "bhsd":
        bwd_tile_cfg["layout"] = layout
    if is_causal:
        bwd_tile_cfg["causal_alignment"] = causal_alignment
    if window_size != (-1, -1):
        bwd_tile_cfg["window_size"] = list(window_size)
    if scale_val is not None:
        bwd_tile_cfg["scale"] = float(scale_val)
    if has_softcap:
        bwd_tile_cfg["has_softcap"] = True
        if softcap_val is not None:
            bwd_tile_cfg["softcap"] = float(softcap_val)
    if dropout_p > 0.0:
        bwd_tile_cfg["dropout_p"] = dropout_p
    if score_ops:
        bwd_tile_cfg["score_ops"] = score_ops

    recomp_list = ["recompute_S=QK^T", "recompute_P=exp(S-LSE)", *bwd_mods]
    if dropout_p > 0.0:
        recomp_list.append("recompute_dropout_mask(PhiloxRNG)")

    bwd_kc = KernelContract(
        kernel_id=bwd_id,
        title=bwd_title,
        backend="triton_flash_attn_bwd",
        op_ids=list(fkc.op_ids),
        op_names=["flash_attention_bwd", *bwd_mods],
        inputs=bwd_inputs,
        outputs=bwd_outputs,
        on_the_fly_recompute=recomp_list,
        tile_config=bwd_tile_cfg,
        est_smem_kb=round(best_smem_b / 1024.0, 2),
        smem_limit_kb=float(device.smem_per_sm_kb),
        est_regs_per_thread=best_raw_regs,
        est_occupancy_pct=round(est_occ, 1),
        register_spill_risk=spill_risk,
        infeasible=infeasible,
        hbm_bytes_unfused=hbm_bwd_unfused,
        hbm_bytes_fused=hbm_bwd_fused,
        W_GFLOP=round((w_tc_bwd + w_sm_bwd + w_alu_extra_bwd) / 1e9, 4),
        T_unfused_us=round(t_bwd_unfused_us, 3),
        T_fused_us=round(t_bwd_fused_us, 3),
        notes=bwd_notes,
        fp_error_bound=bwd_fp_bnd,
    )

    prep_dict = {
        **asdict(prep_kc),
        "pass_type": "backward",
        "bwd_role": "attn_preprocess",
        "critical_path": True,
        "overlappable_with": None,
        "fwd_kernel_id": kid_f,
    }
    bwd_dict = {
        **asdict(bwd_kc),
        "pass_type": "backward",
        "bwd_role": "attn_bwd",
        "critical_path": True,
        "overlappable_with": None,
        "fwd_kernel_id": kid_f,
    }
    prep_to_bwd_edge = {
        "src_kernel": prep_id,
        "dst_kernel": bwd_id,
        "tensor_id": f"D_{kid_f}",
        "fwd_tensor_id": f"{kid_f}_O",
        "shape": lse_shape,
        "bytes": round(lse_bytes),
        "bytes_MB": round(lse_bytes / 1e6, 4),
        "l2_resident": fits_l2(lse_bytes, l2_b),
        "is_skip_bypass": False,
        "fan_in_count": 1,
        "grad_accum_fused": False,
        "saved_hbm_passes": 0,
        "saved_hbm_MB": 0.0,
    }
    out_dicts: list[dict[str, Any]] = [prep_dict, bwd_dict]
    out_edges: list[dict[str, Any]] = [prep_to_bwd_edge]
    raw_work: dict[str, dict[str, float]] = {
        prep_id: {
            "w_tc": 0.0,
            "w_alu": w_prep,
            "w_sfu": 0.0,
            "w_tc_unfused": 0.0,
            "w_alu_unfused": w_prep,
            "w_sfu_unfused": 0.0,
            "hbm_fused": hbm_prep,
            "hbm_unfused": hbm_prep,
            "t_fused_us": t_prep_us,
            "t_unfused_us": t_prep_us,
        },
        bwd_id: {
            "w_tc": w_tc_bwd,
            "w_alu": w_alu_extra_bwd,
            "w_sfu": w_sm_bwd,
            "w_tc_unfused": w_tc_bwd,
            "w_alu_unfused": w_alu_extra_bwd,
            "w_sfu_unfused": w_sm_bwd,
            "hbm_fused": hbm_bwd_fused,
            "hbm_unfused": hbm_bwd_unfused,
            "t_fused_us": t_bwd_fused_us,
            "t_unfused_us": t_bwd_unfused_us,
        },
    }
    operand_producers: dict[str, Any] = {
        "q": bwd_id if q_needs_grad else "",
        "k": bwd_id if k_needs_grad else "",
        "v": bwd_id if v_needs_grad else "",
        "mask": bwd_id if has_mask_grad else "",
        "terminal": bwd_id,
    }

    merges: GradientReductions = GradientReductions(
        owner=fkc,
        source=bwd_id,
        native_baseline=mods.native_sdpa,
        dtype=safe_dt if dt_key in _CANON_DTYPE else str(dtype),
        l2_bytes=l2_b,
        smem_limit_kb=float(device.smem_per_sm_kb),
        registers=prep_regs,
        register_limit=max_regs_per_thread,
        occupancy=plan.reduction_occupancy,
        warps=prep_threads // cap.warp_size,
        kernels=out_dicts,
        edges=out_edges,
        work=raw_work,
        producers=operand_producers,
    )
    if needs_dq_reduce:
        dq_out_lbl = (
            f"dQKV[:,:,0,:,:] (Q slice of {dqkv_alloc_name} {q_shape_str})"
            if layout == "qkvpacked"
            else f"dQ {q_shape_str}"
        )
        dq_red_tile: dict[str, Any] = {
            "n_kv_blocks": n_kv_blocks,
            "reduction_len": n_kv_blocks,
        }
        allocation: dict[str, Any] | None = None
        dq_red_notes = [
            (
                f"Deterministically sums {n_kv_blocks} FP32 dQ partial buffers ({_fmt_mb(dq_part_bytes)}, "
                f"{int(plan.query_merge.adds)} adds) and casts to {dtype} final dQ ({_fmt_mb(q_single_bytes)})."
            )
        ]
        if layout == "qkvpacked":
            allocation = {
                "buffer": dqkv_alloc_name,
                "full_shape": list(q_sh),
                "written_slice": "[:, :, 0, :, :] (Q)",
                "disjoint_companion_writer": bwd_id,
            }
            dq_red_notes.append(
                f"Writes the disjoint Q slice [:,:,0,:,:] into shared preallocated {dqkv_alloc_name} {q_shape_str} "
                f"(companion kernel {bwd_id} writes disjoint K,V slices [:,:,1:3,:,:])."
            )
            kv_cnt_p = (1 if k_needs_grad else 0) + (1 if v_needs_grad else 0)
            kv_slice_b = float(kv_cnt_p) * q_single_bytes
            q_sl_sh = (
                [int(q_sh[0]), int(q_sh[1]), 1, int(q_sh[3]), int(q_sh[4])]
                if len(q_sh) == 5
                else list(q_sh)
            )
            kv_sl_sh = (
                [
                    int(q_sh[0]),
                    int(q_sh[1]),
                    max(1, kv_cnt_p),
                    int(q_sh[3]),
                    int(q_sh[4]),
                ]
                if len(q_sh) == 5
                else list(q_sh)
            )
            operand_producers["_packed_edge_slices"] = {
                dq_red_id: {
                    "bytes": round(q_single_bytes),
                    "shape": q_sl_sh,
                    "slice": "[:, :, 0:1, :, :] (Q)",
                },
                bwd_id: {
                    "bytes": round(kv_slice_b),
                    "shape": kv_sl_sh,
                    "slice": "[:, :, 1:3, :, :] (K, V)",
                },
            }
        merges.emit(
            name=dq_red_id,
            title="Deterministic dQ Partial Reduce",
            operator="dq_reduce",
            partials=[
                PartialGradient(
                    "Q", "dQ", dq_part_shape, dq_part_bytes, n_kv_blocks, dq_out_lbl
                )
            ],
            reduction=plan.query_merge,
            tile=dq_red_tile,
            ctas=plan.row_ctas,
            allocation=allocation,
            notes=dq_red_notes,
            error_kind="dq_partial_reduce",
            error_source="FlashAttention dQ",
            reduction_len=n_kv_blocks,
        )
        operand_producers["terminal"] = dq_red_id

    # 4. Explicit Deterministic Unequal-GQA K/V Head-Group Reduction Kernel (`h_k != h_v`)
    if needs_kv_reduce:
        kv_parts: list[PartialGradient] = []
        if needs_k_head_reduce:
            kv_parts.append(
                PartialGradient(
                    "K", "dK", dk_part_shape, dk_part_bytes, gqa_k, f"dK {k_shape_str}"
                )
            )
        if needs_v_head_reduce:
            kv_parts.append(
                PartialGradient(
                    "V", "dV", dv_part_shape, dv_part_bytes, gqa_v, f"dV {v_shape_str}"
                )
            )
        merges.emit(
            name=kv_red_id,
            title="Asymmetric GQA dK/dV Head-Group Reduce",
            operator="kv_head_reduce",
            partials=kv_parts,
            reduction=plan.kv_merge,
            tile={"gqa_group_k": gqa_k, "gqa_group_v": gqa_v},
            notes=[
                (
                    f"Deterministically sums asymmetric GQA query-head partials (Gk={gqa_k}, Gv={gqa_v}) "
                    f"into final dK/dV ({int(plan.kv_merge.adds)} adds, zero cross-CTA atomics)."
                )
            ],
            error_kind="kv_head_reduce",
            error_source="asymmetric GQA",
            reduction_len=max(gqa_k, gqa_v),
        )

    # 5. Explicit Deterministic Broadcast dMask/dBias Partial Reduction Kernel
    if needs_mask_reduce:
        mp_sh_list = [mask_cta_writers, *(int(s) for s in (attn_mask_shape or ()))]
        m_sh_str = _fmt_shape(attn_mask_shape) if attn_mask_shape else ""
        mask_label: str = (
            f"{mask_lbl_base} {m_sh_str} ({_fmt_mb(mask_grad_b)})".replace("  ", " ")
        )
        merges.emit(
            name=mask_red_id,
            title=f"Broadcast {mask_lbl_base} Reduce",
            operator="mask_grad_reduce",
            partials=[
                PartialGradient(
                    "mask",
                    mask_lbl_base,
                    mp_sh_list,
                    dmask_part_bytes,
                    mask_cta_writers,
                    mask_label,
                )
            ],
            reduction=plan.mask_merge,
            tile={
                "broadcast_reduce_axes": broadcast_reduce_axes,
                "n_cta_partials": mask_cta_writers,
                "reduction_len": mask_cta_writers,
            },
            notes=[
                (
                    f"Deterministically sums {mask_cta_writers} FP32 {mask_lbl_base} partials over broadcast axes "
                    f"{broadcast_reduce_axes} ({int(plan.mask_merge.adds)} adds, zero cross-CTA atomics)."
                )
            ],
            error_kind="mask_grad_reduce",
            error_source="FlashAttention mask/bias",
            reduction_len=mask_cta_writers,
        )

    return out_dicts, out_edges, raw_work, operand_producers
