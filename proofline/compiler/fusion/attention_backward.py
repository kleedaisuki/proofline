"""Fusion planning: attention backward."""
from __future__ import annotations

import math
from dataclasses import asdict
from typing import Any

from proofline.compiler.fusion.contracts import (
    KernelContract,
    _fmt_mb,
    _fmt_shape,
    _max_warps_per_sm,
)
from proofline.compiler.fusion.partial_reductions import (
    GradientReductions,
    PartialGradient,
)
from proofline.compiler.fusion.policy import (
    AttentionSearch,
    attention_search,
    fits_l2,
    register_risk,
)
from proofline.config import settings
from proofline.graph.autodiff_bounds import (
    OpNode,
    _hong_kung_sdpa_io,
)
from proofline.graph.custom_ops import _windowed_valid_pairs
from proofline.graph.operator_policy import work
from proofline.hardware.arch_specs import ArchCapability, get_arch_capability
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
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, float]], dict[str, str]]:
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

    batch_prod = max(0, int(attn.get("batch", 1)))
    b_h = max(0, int(attn.get("b_heads", 0)))
    h_q = max(0, int(attn.get("h_q", 0)))
    h_kv = max(0, int(attn.get("h_kv", h_q)))
    h_k = max(0, int(attn.get("h_k", h_kv)))
    h_v = max(0, int(attn.get("h_v", h_kv)))
    kv_heads_total = max(0, int(attn.get("kv_heads_total", batch_prod * h_kv if h_kv > 0 else b_h)))
    k_heads_total = max(0, int(attn.get("k_heads_total", kv_heads_total)))
    v_heads_total = max(0, int(attn.get("v_heads_total", kv_heads_total)))
    n_q = max(0, int(attn.get("n_q", 0)))
    n_kv = max(0, int(attn.get("n_kv", 0)))
    d_qk = max(0, int(attn.get("d_qk", 0)))
    d_v = max(0, int(attn.get("d_v", 0)))
    is_causal = bool(attn.get("is_causal", False))
    causal_alignment = str(attn.get("causal_alignment", "top_left"))
    ws_raw = attn.get("window_size")
    window_size = (
        (int(ws_raw[0]), int(ws_raw[1]))
        if isinstance(ws_raw, (tuple, list)) and len(ws_raw) == 2
        else (-1, -1)
    )
    has_bias = bool(attn.get("has_bias", False))
    has_attn_mask = bool(attn.get("has_attn_mask", False))
    attn_mask_bytes = float(attn.get("attn_mask_bytes", 0.0))
    attn_mask_is_float = bool(attn.get("attn_mask_is_float", has_bias))
    attn_mask_is_bool = bool(attn.get("attn_mask_is_bool", False))
    attn_mask_carries_grad = bool(attn.get("attn_mask_carries_grad", False))
    attn_mask_shape = attn.get("attn_mask_shape")
    dropout_p = float(attn.get("dropout_p", 0.0))
    scale_val = attn.get("scale", None)
    softcap_val = attn.get("softcap", None)
    has_softcap = bool(attn.get("has_softcap", False) or softcap_val is not None)
    score_ops = list(attn.get("score_ops") or ())
    layout = str(attn.get("layout", "bhsd"))
    q_sh: tuple[int, ...] = tuple(attn.get("q_shape") or ())
    k_sh = attn.get("k_shape")
    v_sh = attn.get("v_shape")
    o_sh = attn.get("out_shape")
    source = str(attn.get("source", "manual_unfused_attention"))

    q_needs_grad = bool(attn.get("q_carries_grad", True))
    k_needs_grad = bool(attn.get("k_carries_grad", True))
    v_needs_grad = bool(attn.get("v_carries_grad", True))
    if layout == "qkvpacked":
        k_needs_grad = q_needs_grad
        v_needs_grad = q_needs_grad
    has_trainable_bias = bool(has_bias and attn_mask_carries_grad)
    has_mask_grad = bool(
        (has_attn_mask and attn_mask_is_float and (not attn_mask_is_bool) and attn_mask_carries_grad)
        or has_trainable_bias
    )
    mask_grad_b = attn_mask_bytes if has_mask_grad else 0.0
    mask_lbl_base = "dBias" if has_trainable_bias else "dMask"

    gqa_k = (h_q // h_k) if (h_q > 0 and h_k > 0 and h_q % h_k == 0) else 1
    gqa_v = (h_q // h_v) if (h_q > 0 and h_v > 0 and h_q % h_v == 0) else 1
    gqa_group = gqa_k if h_k == h_v else max(gqa_k, gqa_v)
    unequal_kv_heads = bool(h_k != h_v)

    f_tc = float(device.peak_flops(dtype))
    f_alu = float(device.peak_flops("fp32"))
    f_sfu = float(device.sfu_flops())
    bw = float(device.BW)
    tau_g = float(device.tau_graph)
    l2_b = float(device.l2_bytes)
    n_sm = max(1, int(device.sm_count))
    max_warps_sm = float(_max_warps_per_sm(device))
    smem_limit_b = float(device.smem_per_sm_kb) * 1024.0
    reg_file_words = int(float(device.regfile_per_sm_kb) * 1024.0 / 4.0)
    hbm_fast_bytes = max(float(device.sram_bytes), float(device.sm_sram_bytes))

    q_shape_str = _fmt_shape(q_sh) if q_sh else _fmt_shape((batch_prod, h_q, n_q, d_qk))
    k_shape_str = _fmt_shape(k_sh) if k_sh else _fmt_shape((batch_prod, h_k, n_kv, d_qk))
    v_shape_str = _fmt_shape(v_sh) if v_sh else _fmt_shape((batch_prod, h_v, n_kv, d_v))
    o_shape_str = _fmt_shape(o_sh) if o_sh else _fmt_shape((batch_prod, h_q, n_q, d_v))
    lse_shape = [max(1, batch_prod), max(1, h_q), n_q] if (batch_prod * h_q == b_h and b_h > 0) else [b_h, n_q]
    lse_shape_str = _fmt_shape(lse_shape)
    lse_bytes = float(b_h * n_q) * 4.0

    q_bytes = float(math.prod(int(s) for s in q_sh)) * b_elem if q_sh else float(b_h * n_q * d_qk) * b_elem
    k_bytes = float(math.prod(int(s) for s in k_sh)) * b_elem if k_sh else float(k_heads_total * n_kv * d_qk) * b_elem
    v_bytes = float(math.prod(int(s) for s in v_sh)) * b_elem if v_sh else float(v_heads_total * n_kv * d_v) * b_elem
    o_bytes = float(math.prod(int(s) for s in o_sh)) * b_elem if o_sh else float(b_h * n_q * d_v) * b_elem

    # Empty attention zero-dim guard: charge zero-init writes for every nonempty trainable gradient destination (including mask/bias)!
    if b_h == 0 or n_q == 0 or n_kv == 0 or d_v == 0:
        empty_write_b = 0.0
        empty_outs: list[str] = []
        if layout == "qkvpacked":
            if q_needs_grad:
                empty_write_b += q_bytes if q_bytes > 0.0 else 0.0
                empty_outs.append(f"dQKV {q_shape_str}")
        else:
            if q_needs_grad:
                empty_write_b += q_bytes if q_bytes > 0.0 else 0.0
                empty_outs.append(f"dQ {q_shape_str}")
            if k_needs_grad:
                empty_write_b += k_bytes if k_bytes > 0.0 else 0.0
                empty_outs.append(f"dK {k_shape_str}")
            if v_needs_grad:
                empty_write_b += v_bytes if v_bytes > 0.0 else 0.0
                empty_outs.append(f"dV {v_shape_str}")
        if has_mask_grad:
            empty_write_b += mask_grad_b if mask_grad_b > 0.0 else 0.0
            m_sh_e = _fmt_shape(attn_mask_shape) if attn_mask_shape else ""
            empty_outs.append(f"{mask_lbl_base} {m_sh_e} ({_fmt_mb(mask_grad_b)})".replace("  ", " "))
        t_empty_us = max(empty_write_b / bw, tau_g) * 1e6
        empty_note = (
            f"Empty attention tensor (zero-length dimension): zero FLOPs; zero-initializes nonempty gradient "
            f"destinations ({_fmt_mb(empty_write_b)} HBM writes)."
            if empty_write_b > 0.0
            else "Empty attention tensor (zero-length dimension): zero backward FLOPs and zero HBM traffic."
        )
        empty_bwd = KernelContract(
            kernel_id=bwd_id,
            title="FlashAttention Backward (Empty Zero-Init)" if empty_write_b > 0.0 else "FlashAttention Backward (Empty Tensor No-Op)",
            backend="triton_flash_attn_bwd",
            op_ids=list(fkc.op_ids),
            op_names=["flash_attention_bwd"],
            inputs=[f"dO {o_shape_str}"],
            outputs=empty_outs,
            tile_config={
                "B_r": 0, "B_c": 0, "d_qk": d_qk, "d_v": d_v, "n_q": n_q, "n_kv": n_kv,
                "gqa_group": gqa_group, "has_mask_grad": has_mask_grad,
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
            fp_error_bound={"status": "unavailable", "reason": "empty attention tensor", "dtype": str(dtype)},
        )
        raw_w_empty = {
            bwd_id: {
                "w_tc": 0.0, "w_alu": 0.0, "w_sfu": 0.0,
                "w_tc_unfused": 0.0, "w_alu_unfused": 0.0, "w_sfu_unfused": 0.0,
                "hbm_fused": empty_write_b, "hbm_unfused": empty_write_b,
                "t_fused_us": t_empty_us, "t_unfused_us": t_empty_us,
            }
        }
        empty_prods = {
            "q": bwd_id if q_needs_grad else "",
            "k": bwd_id if k_needs_grad else "",
            "v": bwd_id if v_needs_grad else "",
            "mask": bwd_id if has_mask_grad else "",
            "terminal": bwd_id,
        }
        return [
            {
                **asdict(empty_bwd),
                "pass_type": "backward",
                "bwd_role": "attn_bwd",
                "critical_path": True,
                "overlappable_with": None,
                "fwd_kernel_id": kid_f,
            }
        ], [], raw_w_empty, empty_prods

    score_bytes = float(b_h * n_q * n_kv) * b_elem

    # Independent FlashAttention backward SMEM + unclamped register pressure solver
    # Match P and dS tile storage precision to b_elem (never pretend FP32 uses 2-byte P/dS!)
    num_stages = 2
    p_ds_elem = max(2.0, float(b_elem))

    cap: ArchCapability = get_arch_capability(device)
    search: AttentionSearch = attention_search(cap.warp_size, cap.max_threads_per_cta)
    register_limit: int = cap.max_regs_per_thread_hw
    # Double-buffer Q and dO. P and dS each occupy one Br*Bc tile.
    # Keep both dK and dV in registers, plus index/MMA registers.
    best_br, best_bc, best_threads, best_smem_b, raw_regs, found_feasible = search.backward.allocate(
        ((num_stages * (d_qk + d_v) + d_qk) * b_elem + 8, (d_qk + d_v) * b_elem,
         2 * p_ds_elem, 0, d_qk + d_v, 1, search.policy.backward_reg_base, search.policy.backward_reg_floor),
        max(search.policy.rows),
        (smem_limit_b * search.policy.preferred_smem_fraction, smem_limit_b),
        reg_file_words,
        register_limit,
    )
    best_raw_regs: int = int(raw_regs)
    infeasible: bool = not found_feasible

    max_ctas_by_reg = 0 if best_raw_regs > register_limit else (reg_file_words // max(1, best_raw_regs * best_threads))
    max_ctas_by_smem = int(smem_limit_b // max(1.0, best_smem_b))
    resident_ctas = min(max_ctas_by_reg, max_ctas_by_smem)
    if resident_ctas <= 0 or best_smem_b > smem_limit_b or best_raw_regs > register_limit:
        infeasible = True
        est_occ = 0.0
    else:
        active_warps = resident_ctas * (best_threads // cap.warp_size)
        est_occ = min(100.0, 100.0 * float(active_warps) / max_warps_sm)
    spill_risk = register_risk(best_raw_regs, max_regs_per_thread, search.policy)

    # 1. Explicit Preprocess Kernel: D = rowsum(dO * O)
    w_prep = 2.0 * float(b_h * n_q * d_v)
    hbm_prep = 2.0 * o_bytes + lse_bytes
    t_prep_us = max(w_prep / f_alu, hbm_prep / bw, tau_g) * 1e6
    prep_regs: int = search.policy.reduction_registers
    prep_threads: int = search.policy.reduction_threads
    prep_ctas_reg = reg_file_words // max(1, prep_regs * prep_threads)
    prep_occ = min(100.0, 100.0 * float(prep_ctas_reg * (prep_threads // cap.warp_size)) / max_warps_sm) if prep_ctas_reg > 0 else 0.0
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
            "ctas": max(1, b_h * math.ceil(n_q / float(max(1, best_br)))),
            "reduction_len": max(1, d_v),
        },
        est_smem_kb=0.0,
        smem_limit_kb=float(device.smem_per_sm_kb),
        est_regs_per_thread=prep_regs,
        est_occupancy_pct=round(prep_occ, 1),
        register_spill_risk="high" if prep_regs > int(max_regs_per_thread) else "low",
        infeasible=False,
        hbm_bytes_unfused=hbm_prep,
        hbm_bytes_fused=hbm_prep,
        W_GFLOP=round(w_prep / 1e9, 4),
        T_unfused_us=round(t_prep_us, 3),
        T_fused_us=round(t_prep_us, 3),
        notes=[f"Computes per-row softmax backward correction D = rowsum(dO * O) in FP32 ({_fmt_mb(lse_bytes)})."],
        fp_error_bound=prep_fp_bnd,
    )

    # 2. Main FlashAttention Backward Kernel (~2.5x matmul FLOPs scaled by exact windowed+causal valid_pairs & operand liveness)
    valid_pairs = _windowed_valid_pairs(
        n_q, n_kv, causal=is_causal, window_size=window_size, alignment=causal_alignment
    )
    # Matmuls: S=QK^T (d_qk), dP=dOV^T (d_v) always; dQ=dSK (d_qk), dK=dS^TQ (d_qk), dV=P^TdO (d_v) iff operand needs grad!
    w_tc_bwd: float = work(
        "attention_dot",
        pairs=b_h * valid_pairs,
        qk=(1 + int(q_needs_grad) + int(k_needs_grad)) * d_qk,
        value=(1 + int(v_needs_grad)) * d_v,
    )
    w_sm_bwd = 8.0 * float(b_h * valid_pairs)
    w_alu_extra_bwd = 0.0
    if has_attn_mask or has_bias:
        w_alu_extra_bwd += 2.0 * float(b_h * valid_pairs)
    if has_softcap:
        # Softcap VJP: recompute t = tanh(S / c) + dS_raw = dS_cap * (1 - t^2)
        w_sm_bwd += 2.0 * float(b_h * valid_pairs)
        w_alu_extra_bwd += 3.0 * float(b_h * valid_pairs)
    if dropout_p > 0.0:
        # Philox RNG replay + mask apply in backward
        w_alu_extra_bwd += 2.0 * float(b_h * valid_pairs)
    w_bwd_tot = w_tc_bwd + w_sm_bwd + w_alu_extra_bwd

    n_kv_blocks = max(1, math.ceil(n_kv / float(max(1, best_bc))))
    if unequal_kv_heads:
        cta_kv_groups = max(1, b_h)
    else:
        cta_kv_groups = max(1, b_h // max(1, gqa_k))
    bwd_ctas = cta_kv_groups * n_kv_blocks
    waves = max(1, math.ceil(bwd_ctas / float(n_sm)))
    wave_eff = float(bwd_ctas) / float(waves * n_sm)

    # Deterministic partial reductions: never allow cross-CTA atomic races on dQ, unequal-GQA dK/dV, or broadcast dMask!
    needs_dq_reduce = bool(q_needs_grad and n_kv_blocks > 1)
    needs_k_head_reduce = bool(unequal_kv_heads and k_needs_grad and gqa_k > 1)
    needs_v_head_reduce = bool(unequal_kv_heads and v_needs_grad and gqa_v > 1)
    needs_kv_reduce = bool(needs_k_head_reduce or needs_v_head_reduce)

    # Broadcast reduction analysis for dMask / dBias across CTA-partitioned axes
    broadcast_reduce_axes: list[str] = []
    mask_cta_writers = 1
    mask_numel = 0
    if has_mask_grad:
        score_4d = (max(1, batch_prod), max(1, h_q), max(1, n_q), max(1, n_kv))
        if attn_mask_shape and len(attn_mask_shape) > 0:
            m_sh_t = tuple(int(s) for s in attn_mask_shape)
            mask_numel = int(math.prod(m_sh_t))
            padded_m = (1,) * max(0, 4 - len(m_sh_t)) + m_sh_t[-4:]
        else:
            mask_numel = int(max(1, round(attn_mask_bytes / max(b_elem, 1.0))))
            padded_m = score_4d
        ax_names = ("batch", "head", "query", "key")
        for ax_i in range(4):
            if padded_m[ax_i] == 1 and score_4d[ax_i] > 1:
                broadcast_reduce_axes.append(ax_names[ax_i])
        head_ctas_per_b = max(1, cta_kv_groups // max(1, batch_prod))
        b_writers = max(1, batch_prod) if (padded_m[0] == 1 and batch_prod > 1) else 1
        h_writers = head_ctas_per_b if (padded_m[1] == 1 and head_ctas_per_b > 1) else 1
        kv_writers = n_kv_blocks if (padded_m[3] == 1 and n_kv_blocks > 1) else 1
        mask_cta_writers = b_writers * h_writers * kv_writers
    needs_mask_reduce = bool(has_mask_grad and mask_cta_writers > 1 and attn_mask_bytes > 0.0)
    dmask_part_bytes = float(mask_cta_writers * mask_numel) * 4.0 if needs_mask_reduce else 0.0
    mask_write_in_bwd = dmask_part_bytes if needs_mask_reduce else mask_grad_b

    dq_sched_mode = (
        "deterministic_dq_buffer" if needs_dq_reduce else ("single_kv_tile_direct" if q_needs_grad else "skipped_detached_q")
    )
    rng_b = 16.0 if dropout_p > 0.0 else 0.0

    # Partial FP32 buffers written by B_K*_bwd and deterministically merged by explicit reducer kernels
    q_single_bytes = float(b_h * n_q * d_qk) * b_elem
    dq_part_bytes = float(n_kv_blocks) * float(b_h * n_q * d_qk) * 4.0 if needs_dq_reduce else 0.0
    dq_write_in_bwd = dq_part_bytes if needs_dq_reduce else (q_single_bytes if q_needs_grad else 0.0)
    dk_part_bytes = float(b_h * n_kv * d_qk) * 4.0 if needs_k_head_reduce else 0.0
    dv_part_bytes = float(b_h * n_kv * d_v) * 4.0 if needs_v_head_reduce else 0.0
    k_write_in_bwd = dk_part_bytes if needs_k_head_reduce else (k_bytes if k_needs_grad else 0.0)
    v_write_in_bwd = dv_part_bytes if needs_v_head_reduce else (v_bytes if v_needs_grad else 0.0)

    # KV-outer loop rereads active (Q, dO) across (n_kv_blocks - 1) extra KV tiles whenever exceeding fast/L2 reuse capacity!
    active_q_do_bytes = (q_single_bytes + o_bytes) * (float(valid_pairs) / float(max(1, n_q * n_kv)))
    fast_reuse_cap = max(l2_b, hbm_fast_bytes)
    kv_outer_reread_b = float(n_kv_blocks - 1) * max(0.0, active_q_do_bytes - fast_reuse_cap) if n_kv_blocks > 1 else 0.0

    if layout == "qkvpacked":
        # QKV input read once (q_bytes = 3*B*S*H*D*b_elem); writes K,V slices + dQ (or dQ_part)
        kv_write_b = ((2.0 / 3.0) * q_bytes) if (k_needs_grad or v_needs_grad) else 0.0
        compulsory_bwd_hbm = (
            q_bytes + kv_write_b + dq_write_in_bwd + 2.0 * o_bytes + 2.0 * lse_bytes
            + attn_mask_bytes + mask_write_in_bwd + rng_b + kv_outer_reread_b
        )
    else:
        compulsory_bwd_hbm = (
            q_bytes + dq_write_in_bwd
            + k_bytes + k_write_in_bwd
            + v_bytes + v_write_in_bwd
            + 2.0 * o_bytes
            + 2.0 * lse_bytes
            + attn_mask_bytes
            + mask_write_in_bwd
            + rng_b
            + kv_outer_reread_b
        )

    # Enforce Hong-Kung / Dao Thm 2 fast-memory I/O lower bound on backward SDPA
    q_hk_fwd_ref = _hong_kung_sdpa_io(
        b_h, n_q, n_kv, max(1, max(d_qk, d_v)), int(max(1, round(b_elem))),
        q_single_bytes + k_bytes + v_bytes + o_bytes,
        hbm_fast_bytes,
        is_causal=is_causal,
    )
    q_hk_bwd_floor = settings("graph")["sdpa_backward_ratio"] * q_hk_fwd_ref
    hbm_bwd_fused = max(compulsory_bwd_hbm, q_hk_bwd_floor)

    if source == "native_sdpa":
        hbm_bwd_unfused = max(float(sum(nd.Q_bwd_store for nd in knodes)) if knodes else hbm_bwd_fused, hbm_bwd_fused)
    else:
        # Unfused manual attention backward materializes S, P, dP, dS in HBM (~5x N^2 score matrix!)
        hbm_bwd_unfused = max(hbm_bwd_fused, hbm_bwd_fused + 5.0 * score_bytes)

    if source == "native_sdpa":
        # Apples-to-apples wave_eff for already-fused native SDPA baseline
        t_bwd_unfused_us = max(
            (w_tc_bwd / f_tc) / max(wave_eff, search.policy.min_wave_fraction),
            (w_sm_bwd / f_sfu) / max(wave_eff, search.policy.min_wave_fraction),
            (w_alu_extra_bwd / f_alu) / max(wave_eff, search.policy.min_wave_fraction),
            hbm_bwd_unfused / bw,
            float(max(1, len(knodes))) * tau_g,
        ) * 1e6
    else:
        t_bwd_unfused_us = max(
            w_tc_bwd / f_tc,
            w_sm_bwd / f_sfu,
            w_alu_extra_bwd / f_alu,
            hbm_bwd_unfused / bw,
            float(max(1, len(knodes))) * tau_g,
        ) * 1e6
    t_bwd_fused_us = max(
        (w_tc_bwd / f_tc) / max(wave_eff, search.policy.min_wave_fraction),
        (w_sm_bwd / f_sfu) / max(wave_eff, search.policy.min_wave_fraction),
        (w_alu_extra_bwd / f_alu) / max(wave_eff, search.policy.min_wave_fraction),
        hbm_bwd_fused / bw,
        tau_g,
    ) * 1e6

    # Soundness gate: backward FlashAttention adjoints (dQ, dK, dV) lack a verified bilinear/adjoint FP template
    # (never attach forward FlashAttention intervals as backward bounds!)
    bwd_domain_valid = True
    bwd_domain_issue: str | None = None
    if has_attn_mask:
        bwd_domain_valid = False
        bwd_domain_issue = "arbitrary attn_mask may mask all keys in a query row (LSE = -inf; P = exp(S - LSE) risks -inf - (-inf) = NaN unless guarded)"
    elif is_causal and causal_alignment == "bottom_right" and n_q > n_kv:
        bwd_domain_valid = False
        bwd_domain_issue = "bottom_right causal alignment leaves leading query rows empty (LSE = -inf)"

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
            f"with tile (Br={best_br}, Bc={best_bc}, P/dS={int(p_ds_elem)}B, valid_pairs={valid_pairs})."
        )
    if kv_outer_reread_b > 0.0:
        bwd_notes.append(
            f"KV-outer loop across {n_kv_blocks} KV blocks charges {_fmt_mb(kv_outer_reread_b)} HBM reread of Q and dO exceeding fast/L2 reuse capacity."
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
        bwd_notes.append("Includes softcap VJP (tanh replay + 1 - tanh^2 chain-rule scaling) in backward compute.")
    if dropout_p > 0.0:
        bwd_notes.append("Consumes saved 16-byte Philox RNG (seed, offset) state to replay the exact forward dropout mask.")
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
                bwd_outputs.append(f"dQ_part {dq_part_shape_str} fp32 ({_fmt_mb(dq_part_bytes)})")
                bwd_outputs.append(f"dQKV[:,:,1:3,:,:] (KV slice of {dqkv_alloc_name} {q_shape_str})")
            else:
                bwd_outputs.append(f"dQKV {q_shape_str}")
    else:
        if q_needs_grad:
            if needs_dq_reduce:
                bwd_outputs.append(f"dQ_part {dq_part_shape_str} fp32 ({_fmt_mb(dq_part_bytes)})")
            else:
                bwd_outputs.append(f"dQ {q_shape_str}")
        if k_needs_grad:
            if needs_k_head_reduce:
                bwd_outputs.append(f"dK_part {dk_part_shape_str} fp32 ({_fmt_mb(dk_part_bytes)})")
            else:
                bwd_outputs.append(f"dK {k_shape_str}")
        if v_needs_grad:
            if needs_v_head_reduce:
                bwd_outputs.append(f"dV_part {dv_part_shape_str} fp32 ({_fmt_mb(dv_part_bytes)})")
            else:
                bwd_outputs.append(f"dV {v_shape_str}")
    if has_mask_grad:
        m_sh_str = _fmt_shape(attn_mask_shape) if attn_mask_shape else ""
        if needs_mask_reduce:
            mp_sh = [mask_cta_writers, *(int(s) for s in (attn_mask_shape or ()))]
            bwd_outputs.append(f"{mask_lbl_base}_part {_fmt_shape(mp_sh)} fp32 ({_fmt_mb(dmask_part_bytes)})")
        else:
            bwd_outputs.append(f"{mask_lbl_base} {m_sh_str} ({_fmt_mb(mask_grad_b)})".replace("  ", " "))

    bwd_tile_cfg: dict[str, Any] = {
        "B_r": best_br,
        "B_c": best_bc,
        "d_qk": d_qk,
        "d_v": d_v,
        "n_q": n_q,
        "n_kv": n_kv,
        "valid_pairs": int(valid_pairs),
        "p_ds_storage_bytes": int(p_ds_elem),
        "gqa_group": gqa_group,
        "gqa_group_k": gqa_k,
        "gqa_group_v": gqa_v,
        "gqa_dk_head_group_reduce": bool(gqa_k >= 2 and k_needs_grad),
        "gqa_dv_head_group_reduce": bool(gqa_v >= 2 and v_needs_grad),
        "gqa_dk_dv_head_group_reduce": bool((gqa_k >= 2 and k_needs_grad) or (gqa_v >= 2 and v_needs_grad)),
        "n_kv_blocks": n_kv_blocks,
        "dq_accum_mode": dq_sched_mode,
        "uses_global_atomic_add": False,
        "num_warps": best_threads // cap.warp_size,
        "num_stages": num_stages,
        "ctas": bwd_ctas,
        "wave_efficiency": round(wave_eff, 4),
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
        W_GFLOP=round(w_bwd_tot / 1e9, 4),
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
        "bytes": int(round(lse_bytes)),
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
            "w_tc": 0.0, "w_alu": w_prep, "w_sfu": 0.0,
            "w_tc_unfused": 0.0, "w_alu_unfused": w_prep, "w_sfu_unfused": 0.0,
            "hbm_fused": hbm_prep, "hbm_unfused": hbm_prep,
            "t_fused_us": t_prep_us, "t_unfused_us": t_prep_us,
        },
        bwd_id: {
            "w_tc": w_tc_bwd, "w_alu": w_alu_extra_bwd, "w_sfu": w_sm_bwd,
            "w_tc_unfused": w_tc_bwd, "w_alu_unfused": w_alu_extra_bwd, "w_sfu_unfused": w_sm_bwd,
            "hbm_fused": hbm_bwd_fused, "hbm_unfused": hbm_bwd_unfused,
            "t_fused_us": t_bwd_fused_us, "t_unfused_us": t_bwd_unfused_us,
        },
    }
    operand_producers: dict[str, Any] = {
        "q": bwd_id if q_needs_grad else "",
        "k": bwd_id if k_needs_grad else "",
        "v": bwd_id if v_needs_grad else "",
        "mask": bwd_id if has_mask_grad else "",
        "terminal": bwd_id,
    }

    red_regs: int = search.policy.reduction_registers
    red_threads: int = search.policy.reduction_threads
    red_ctas_reg = reg_file_words // max(1, red_regs * red_threads)
    red_occ = min(100.0, 100.0 * float(red_ctas_reg * (red_threads // cap.warp_size)) / max_warps_sm) if red_ctas_reg > 0 else 0.0

    merges: GradientReductions = GradientReductions(
        owner=fkc,
        source=bwd_id,
        native_baseline=source == "native_sdpa",
        dtype=safe_dt if dt_key in _CANON_DTYPE else str(dtype),
        alu=f_alu,
        bandwidth=bw,
        dispatch=tau_g,
        l2_bytes=l2_b,
        smem_limit_kb=float(device.smem_per_sm_kb),
        registers=red_regs,
        register_limit=max_regs_per_thread,
        occupancy=red_occ,
        warps=red_threads // cap.warp_size,
        kernels=out_dicts,
        edges=out_edges,
        work=raw_work,
        producers=operand_producers,
    )
    if needs_dq_reduce:
        w_dq_red = float(n_kv_blocks - 1) * float(b_h * n_q * d_qk)
        hbm_dq_red = dq_part_bytes + q_single_bytes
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
            f"Deterministically sums {n_kv_blocks} FP32 dQ partial buffers ({_fmt_mb(dq_part_bytes)}, "
            f"{int(w_dq_red)} adds) and casts to {dtype} final dQ ({_fmt_mb(q_single_bytes)})."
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
            q_sl_sh = [int(q_sh[0]), int(q_sh[1]), 1, int(q_sh[3]), int(q_sh[4])] if len(q_sh) == 5 else list(q_sh)
            kv_sl_sh = [int(q_sh[0]), int(q_sh[1]), max(1, kv_cnt_p), int(q_sh[3]), int(q_sh[4])] if len(q_sh) == 5 else list(q_sh)
            operand_producers["_packed_edge_slices"] = {
                dq_red_id: {
                    "bytes": int(round(q_single_bytes)),
                    "shape": q_sl_sh,
                    "slice": "[:, :, 0:1, :, :] (Q)",
                },
                bwd_id: {
                    "bytes": int(round(kv_slice_b)),
                    "shape": kv_sl_sh,
                    "slice": "[:, :, 1:3, :, :] (K, V)",
                },
            }
        merges.emit(
            name=dq_red_id,
            title="Deterministic dQ Partial Reduce",
            operator="dq_reduce",
            partials=[PartialGradient("Q", "dQ", dq_part_shape, dq_part_bytes, n_kv_blocks, dq_out_lbl)],
            adds=w_dq_red,
            traffic=hbm_dq_red,
            tile=dq_red_tile,
            ctas=max(1, b_h * math.ceil(n_q / best_br)),
            allocation=allocation,
            notes=dq_red_notes,
            error_kind="dq_partial_reduce",
            error_source="FlashAttention dQ",
            reduction_len=n_kv_blocks,
        )
        operand_producers["terminal"] = dq_red_id

    # 4. Explicit Deterministic Unequal-GQA K/V Head-Group Reduction Kernel (`h_k != h_v`)
    if needs_kv_reduce:
        w_kv_red = (
            (float(gqa_k - 1) * float(k_heads_total * n_kv * d_qk) if needs_k_head_reduce else 0.0)
            + (float(gqa_v - 1) * float(v_heads_total * n_kv * d_v) if needs_v_head_reduce else 0.0)
        )
        hbm_kv_red = (
            (dk_part_bytes + k_bytes if needs_k_head_reduce else 0.0)
            + (dv_part_bytes + v_bytes if needs_v_head_reduce else 0.0)
        )
        kv_parts: list[PartialGradient] = []
        if needs_k_head_reduce:
            kv_parts.append(PartialGradient("K", "dK", dk_part_shape, dk_part_bytes, gqa_k, f"dK {k_shape_str}"))
        if needs_v_head_reduce:
            kv_parts.append(PartialGradient("V", "dV", dv_part_shape, dv_part_bytes, gqa_v, f"dV {v_shape_str}"))
        merges.emit(
            name=kv_red_id,
            title="Asymmetric GQA dK/dV Head-Group Reduce",
            operator="kv_head_reduce",
            partials=kv_parts,
            adds=w_kv_red,
            traffic=hbm_kv_red,
            tile={"gqa_group_k": gqa_k, "gqa_group_v": gqa_v},
            notes=[
                f"Deterministically sums asymmetric GQA query-head partials (Gk={gqa_k}, Gv={gqa_v}) "
                f"into final dK/dV ({int(w_kv_red)} adds, zero cross-CTA atomics)."
            ],
            error_kind="kv_head_reduce",
            error_source="asymmetric GQA",
            reduction_len=max(gqa_k, gqa_v),
        )

    # 5. Explicit Deterministic Broadcast dMask/dBias Partial Reduction Kernel
    if needs_mask_reduce:
        w_m_red = float(mask_cta_writers - 1) * float(mask_numel)
        hbm_m_red = dmask_part_bytes + mask_grad_b
        mp_sh_list = [mask_cta_writers, *(int(s) for s in (attn_mask_shape or ()))]
        m_sh_str = _fmt_shape(attn_mask_shape) if attn_mask_shape else ""
        mask_label: str = f"{mask_lbl_base} {m_sh_str} ({_fmt_mb(mask_grad_b)})".replace("  ", " ")
        merges.emit(
            name=mask_red_id,
            title=f"Broadcast {mask_lbl_base} Reduce",
            operator="mask_grad_reduce",
            partials=[
                PartialGradient("mask", mask_lbl_base, mp_sh_list, dmask_part_bytes, mask_cta_writers, mask_label)
            ],
            adds=w_m_red,
            traffic=hbm_m_red,
            tile={
                "broadcast_reduce_axes": broadcast_reduce_axes,
                "n_cta_partials": mask_cta_writers,
                "reduction_len": mask_cta_writers,
            },
            notes=[
                f"Deterministically sums {mask_cta_writers} FP32 {mask_lbl_base} partials over broadcast axes "
                f"{broadcast_reduce_axes} ({int(w_m_red)} adds, zero cross-CTA atomics)."
            ],
            error_kind="mask_grad_reduce",
            error_source="FlashAttention mask/bias",
            reduction_len=mask_cta_writers,
        )

    return out_dicts, out_edges, raw_work, operand_producers
