"""Fusion planning: attention forward."""
from __future__ import annotations

import math
from typing import Any

from proofline.compiler.fusion.contracts import (
    KernelContract,
    _fmt_mb,
    _fmt_shape,
    _max_warps_per_sm,
)
from proofline.compiler.fusion.policy import (
    AttentionPolicy,
    AttentionSearch,
    attention_search,
    fits_l2,
    register_risk,
)
from proofline.graph.autodiff_bounds import (
    OpNode,
)
from proofline.graph.custom_ops import _windowed_valid_pairs
from proofline.graph.operator_policy import AttentionWork, attention_work
from proofline.hardware.arch_specs import ArchCapability, get_arch_capability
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
    batch_prod = max(0, int(attn["batch"]))
    b_h = max(0, int(attn["b_heads"]))
    h_q = max(0, int(attn["h_q"]))
    h_kv = max(0, int(attn["h_kv"]))
    h_k = max(0, int(attn.get("h_k", h_kv)))
    h_v = max(0, int(attn.get("h_v", h_kv)))
    kv_heads_total = max(0, int(attn.get("kv_heads_total", batch_prod * h_kv if h_kv > 0 else b_h)))
    k_heads_total = max(0, int(attn.get("k_heads_total", batch_prod * h_k if h_k > 0 else kv_heads_total)))
    v_heads_total = max(0, int(attn.get("v_heads_total", batch_prod * h_v if h_v > 0 else kv_heads_total)))
    n_q = max(0, int(attn["n_q"]))
    n_kv = max(0, int(attn["n_kv"]))
    d_qk = max(0, int(attn["d_qk"]))
    d_v = max(0, int(attn["d_v"]))
    is_causal = bool(attn.get("is_causal", False))
    causal_alignment = str(attn.get("causal_alignment", "top_left"))
    has_bias = bool(attn.get("has_bias", False))
    has_attn_mask = bool(attn.get("has_attn_mask", False))
    attn_mask_bytes = float(attn.get("attn_mask_bytes", 0.0))
    dropout_p = float(attn.get("dropout_p", 0.0))
    scale_val = attn.get("scale", None)
    softcap_val = attn.get("softcap", None)
    score_ops = list(attn.get("score_ops") or ())
    layout = str(attn.get("layout", "bhsd"))
    q_sh = attn.get("q_shape")
    k_sh = attn.get("k_shape")
    v_sh = attn.get("v_shape")
    o_sh = attn.get("out_shape")
    source = str(attn.get("source", "manual_unfused_attention"))
    # Pack symmetric GQA head groups ONLY when K and V share the exact same head count dividing h_q!
    gqa_group = max(1, h_q // h_k) if (h_q > 0 and h_k > 0 and h_k == h_v and h_q % h_k == 0) else 1
    max_warps_sm = float(_max_warps_per_sm(device))

    f_tc = float(device.peak_flops(dtype))
    f_alu = float(device.peak_flops("fp32"))
    f_sfu = float(device.sfu_flops())
    bw = float(device.BW)
    tau_g = float(device.tau_graph)
    l2_b = float(device.l2_bytes)
    n_sm = max(1, int(device.sm_count))

    q_shape_str = _fmt_shape(q_sh) if q_sh else _fmt_shape((batch_prod, h_q, n_q, d_qk))
    k_shape_str = _fmt_shape(k_sh) if k_sh else _fmt_shape((batch_prod, h_k, n_kv, d_qk))
    v_shape_str = _fmt_shape(v_sh) if v_sh else _fmt_shape((batch_prod, h_v, n_kv, d_v))
    o_shape_str = _fmt_shape(o_sh) if o_sh else _fmt_shape((batch_prod, h_q, n_q, d_v))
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

    # Explicit zero-dimension / empty attention guard (d_qk == 0 with n_kv > 0 still runs softmax + P@V!)
    if b_h == 0 or n_q == 0 or n_kv == 0 or d_v == 0:
        o_empty_b = float(math.prod(int(s) for s in o_sh)) * b_elem if o_sh else float(b_h * n_q * d_v) * b_elem
        if o_empty_b > 0.0:
            hbm_empty_unfused = float(sum(nd.Q_fwd for nd in op_nodes)) if op_nodes else o_empty_b
            hbm_empty_fused = (
                float(op_nodes[0].Q_fwd)
                if (source == "native_sdpa" and len(op_nodes) == 1)
                else o_empty_b
            )
            empty_t_u = round(max(hbm_empty_unfused / bw, float(max(1, len(op_nodes))) * tau_g) * 1e6, 3)
            empty_t_f = round(max(hbm_empty_fused / bw, tau_g) * 1e6, 3)
            empty_note = (
                "Empty K/V attention tensor (zero-length inner dimension): zero FLOPs; "
                f"non-empty output O ({_fmt_mb(o_empty_b)}) is still written to HBM."
            )
        else:
            hbm_empty_unfused = 0.0
            hbm_empty_fused = 0.0
            empty_t_u = round(tau_g * 1e6, 3)
            empty_t_f = empty_t_u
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
            title="FlashAttention (Empty Tensor No-Op)" if o_empty_b <= 0.0 else "FlashAttention (Empty K/V Output Init)",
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
            hbm_bytes_unfused=hbm_empty_unfused,
            hbm_bytes_fused=hbm_empty_fused,
            W_GFLOP=0.0,
            T_unfused_us=empty_t_u,
            T_fused_us=empty_t_f,
            notes=[empty_note],
        )
        return [kc_empty], None

    smem_limit_b = float(device.smem_per_sm_kb) * 1024.0
    cap: ArchCapability = get_arch_capability(device)
    search: AttentionSearch = attention_search(cap.warp_size, cap.max_threads_per_cta)
    register_limit: int = cap.max_regs_per_thread_hw
    selection: AttentionPolicy = search.policy
    num_stages: int = 2
    reg_file_words: int = int(float(device.regfile_per_sm_kb) * 1024.0 / 4.0)
    # Q and row stats scale with Br, double-buffered K/V with Bc, scores with Br*Bc.
    # Per-lane registers cover a FP32 output accumulator plus MMA fragments.
    query_count: int = n_q * gqa_group
    row_bound: int = max(selection.rows)
    if query_count <= selection.short_query_rows:
        row_bound = max(min(selection.rows), selection.max_query_multiplier * query_count)
    best_br, best_bc, best_threads, best_smem_b, raw_regs, found_feasible = search.forward.allocate(
        (d_qk * b_elem + 8, num_stages * (d_qk + d_v) * b_elem, 2, d_v, 0, 4, selection.forward_reg_base, selection.forward_reg_floor),
        row_bound,
        (smem_limit_b * selection.preferred_smem_fraction, smem_limit_b),
        reg_file_words,
        register_limit,
    )
    best_raw_regs: int = int(raw_regs)
    infeasible: bool = not found_feasible

    # GQA head-group CTA packing: pack `gqa_group` Q-heads sharing 1 KV-head per CTA
    q_rows_per_kv_group = n_q * gqa_group
    q_blocks = max(1, math.ceil(q_rows_per_kv_group / float(best_br)))
    cta_kv_groups = max(1, b_h // max(1, gqa_group))
    base_ctas = cta_kv_groups * q_blocks

    # FlashDecoding Split-KV (inference decode only, when SM grid is under-subscribed)
    split_kv = 1
    is_flash_decoding = False
    if (
        eval_mode and not infeasible and n_q <= selection.decode_query_limit
        and base_ctas < int(selection.decode_grid_fraction * n_sm) and n_kv >= best_bc * 2
    ):
        max_splits: int = max(1, n_kv // max(selection.decode_min_split_tokens, best_bc))
        want_splits: int = max(1, math.ceil((selection.decode_target_waves * n_sm) / base_ctas))
        split_kv = min(max_splits, want_splits, selection.decode_max_splits)
        is_flash_decoding = split_kv > 1

    base_waves = max(1, math.ceil(base_ctas / float(n_sm)))
    base_wave_eff = float(base_ctas) / float(base_waves * n_sm)
    total_ctas = base_ctas * split_kv
    waves = max(1, math.ceil(total_ctas / float(n_sm)))
    wave_eff = float(total_ctas) / float(waves * n_sm)

    # Register pressure & architecture-aware residency occupancy (NEVER clamp >255 raw regs or 0 resident CTAs!)
    threads_per_cta = best_threads
    est_regs = best_raw_regs
    max_ctas_by_reg = 0 if est_regs > register_limit else (reg_file_words // max(1, est_regs * threads_per_cta))
    max_ctas_by_smem = int(smem_limit_b // max(1.0, best_smem_b))
    resident_ctas = min(max_ctas_by_reg, max_ctas_by_smem)
    if resident_ctas <= 0 or best_smem_b > smem_limit_b or est_regs > register_limit:
        infeasible = True
        est_occ = 0.0
    else:
        active_warps = resident_ctas * (threads_per_cta // cap.warp_size)
        est_occ = min(100.0, 100.0 * float(active_warps) / max_warps_sm)

    spill_risk = register_risk(est_regs, max_regs_per_thread, search.policy)

    # HBM traffic before vs. after online-softmax tiling (exact independent K/V shapes & d_v)
    q_bytes = float(math.prod(int(s) for s in q_sh)) * b_elem if q_sh else float(b_h * n_q * d_qk) * b_elem
    k_bytes = float(math.prod(int(s) for s in k_sh)) * b_elem if k_sh else float(k_heads_total * n_kv * d_qk) * b_elem
    v_bytes = float(math.prod(int(s) for s in v_sh)) * b_elem if v_sh else float(v_heads_total * n_kv * d_v) * b_elem
    o_bytes = float(math.prod(int(s) for s in o_sh)) * b_elem if o_sh else float(b_h * n_q * d_v) * b_elem
    hbm_unfused = float(sum(nd.Q_fwd for nd in op_nodes)) if op_nodes else (q_bytes + k_bytes + v_bytes + o_bytes + attn_mask_bytes)

    if source == "native_sdpa" and not attn.get("absorbed_gqa"):
        # Native SDPA anchor already tracks exact deduplicated/broadcast Q, K, V, mask, and O bytes
        base_io_bytes = float(op_nodes[0].Q_fwd)
        if len(op_nodes) > 1:
            last_ob = float(op_nodes[-1].attrs.get("out_bytes", o_bytes))
            first_ob = float(op_nodes[0].attrs.get("out_bytes", o_bytes))
            base_io_bytes = max(0.0, base_io_bytes - first_ob + last_ob)
            o_bytes = last_ob
    else:
        if layout == "qkvpacked":
            in_qkv_bytes = q_bytes
        elif attn.get("aliased_qk", False):
            in_qkv_bytes = q_bytes + v_bytes
        else:
            in_qkv_bytes = q_bytes + k_bytes + v_bytes
        base_io_bytes = in_qkv_bytes + o_bytes + attn_mask_bytes

    partial_o_bytes = float(split_kv * b_h * n_q * d_v) * 4.0 if is_flash_decoding else 0.0
    lse_bytes = float(split_kv * b_h * n_q) * 4.0 if is_flash_decoding else 0.0
    scratch_bytes = partial_o_bytes + lse_bytes

    if is_flash_decoding:
        # K1 reads Q, K, V, mask and writes O_part + LSE; K2 reads O_part + LSE and writes O
        hbm_k1 = max(0.0, base_io_bytes - o_bytes) + scratch_bytes
        hbm_k2 = scratch_bytes + o_bytes
    else:
        hbm_k1 = base_io_bytes
        hbm_k2 = 0.0

    # Exact causal + sliding-window valid (i, j) pairs using operator alignment (`top_left` for SDPA, `bottom_right` for FA 2.1+)
    ws_fwd_raw = attn.get("window_size")
    window_size_fwd = (
        (int(ws_fwd_raw[0]), int(ws_fwd_raw[1]))
        if isinstance(ws_fwd_raw, (tuple, list)) and len(ws_fwd_raw) == 2
        else (-1, -1)
    )
    has_softcap_fwd = bool(attn.get("has_softcap", False) or softcap_val is not None)
    valid_pairs = _windowed_valid_pairs(
        n_q, n_kv, causal=is_causal, window_size=window_size_fwd, alignment=causal_alignment
    )
    work: AttentionWork = attention_work(
        float(b_h * valid_pairs), d_qk, d_v,
        masked=has_attn_mask or has_bias,
        softcap=has_softcap_fwd,
        dropout=dropout_p > 0.0 and source == "native_sdpa",
    )
    w_tc: float = work.tensor
    w_sm: float = work.scalar
    w_tot: float = work.total

    # Apples-to-apples Roofline + SFU + wave_eff + launch overhead model for unfused vs fused
    if source == "native_sdpa":
        t_unfused_us = max(
            (w_tc / f_tc) / max(base_wave_eff, search.policy.min_wave_fraction),
            (w_sm / f_sfu) / max(base_wave_eff, search.policy.min_wave_fraction),
            hbm_unfused / bw,
            float(max(1, len(op_nodes))) * tau_g,
        ) * 1e6
    else:
        t_unfused_us = max(
            w_tc / f_tc,
            w_sm / f_sfu,
            hbm_unfused / bw,
            float(max(1, len(op_nodes))) * tau_g,
        ) * 1e6

    t_k1_us = max(
        (w_tc / f_tc) / max(wave_eff, search.policy.min_wave_fraction),
        (w_sm / f_sfu) / max(wave_eff, search.policy.min_wave_fraction),
        hbm_k1 / bw,
        tau_g,
    ) * 1e6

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
    if infeasible:
        notes.append(
            f"INFEASIBLE: minimum tile (Br={best_br}, Bc={best_bc}, threads={threads_per_cta}) requires "
            f"{best_smem_b / 1024.0:.1f} KB SMEM (limit {device.smem_per_sm_kb:.1f} KB/SM) and "
            f"{est_regs} regs/thread (HW limit {register_limit}, resident_ctas={resident_ctas}, 0.0% occupancy)."
        )
    elif hbm_unfused > hbm_k1 + hbm_k2:
        notes.append(
            f"Online-softmax SRAM tiling (Br={best_br}, Bc={best_bc}, {num_stages}-stage double-buffered K/V; FP32 O & m_i/l_i in regs) "
            f"reduces HBM traffic by {_fmt_mb(hbm_unfused - (hbm_k1 + hbm_k2))}."
        )
    else:
        notes.append(
            f"Online-softmax SRAM tiling (Br={best_br}, Bc={best_bc}, {num_stages}-stage double-buffered K/V; FP32 O & m_i/l_i in regs)."
        )
    if is_flash_decoding:
        notes.append(
            f"FlashDecoding Split-KV={split_kv} expands grid from {base_ctas} to {total_ctas} CTAs across {n_sm} SMs "
            f"(wave fill={wave_eff * 100:.1f}%), writing {_fmt_mb(scratch_bytes)} partial O+LSE for the explicit LSE Reduce kernel."
        )
    if gqa_group >= 2:
        notes.append(
            f"GQA head-group packing (G={gqa_group}: {h_q}Q/{h_kv}KV): pack {gqa_group} Q-heads per CTA "
            f"({base_ctas} base CTAs) to load each K/V tile once from HBM."
        )
    if est_regs > int(max_regs_per_thread):
        notes.append(
            f"Register budget exceeded: est {est_regs} regs/thread > max_regs_per_thread={max_regs_per_thread} (spill risk=high)."
        )
    if cap.has_async_copy:
        from proofline.hardware.arch_specs import recommend_async_pipeline_note

        notes.append(recommend_async_pipeline_note(device, num_stages, op_family="attention"))

    title_mode = "FlashDecoding (Split-KV Online-Softmax)" if is_flash_decoding else "FlashAttention (Online-Softmax SRAM Tile)"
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
        "base_ctas": base_ctas,
        "ctas": total_ctas,
        "wave_efficiency": round(wave_eff, 4),
        "has_attn_mask": bool(has_attn_mask),
        "is_causal": bool(is_causal),
    }
    if layout != "bhsd":
        tile_cfg["layout"] = layout
    if is_causal:
        tile_cfg["causal_alignment"] = causal_alignment
    if window_size_fwd != (-1, -1):
        tile_cfg["window_size"] = list(window_size_fwd)
    tile_cfg["valid_pairs"] = int(valid_pairs)
    if h_k != h_v:
        tile_cfg["h_k"] = h_k
        tile_cfg["h_v"] = h_v
        if h_k > 0 and h_q % h_k == 0:
            tile_cfg["gqa_group_k"] = h_q // h_k
        if h_v > 0 and h_q % h_v == 0:
            tile_cfg["gqa_group_v"] = h_q // h_v
    if dropout_p > 0.0:
        tile_cfg["dropout_p"] = dropout_p
    if scale_val is not None:
        tile_cfg["scale"] = float(scale_val)
    if softcap_val is not None:
        tile_cfg["softcap"] = float(softcap_val)
    if score_ops:
        tile_cfg["score_ops"] = score_ops
    if d_qk == 0:
        notes.append("Zero-width Q/K (d_qk=0): Q@K^T produces zero scores; softmax + P@V aggregation over V still executes.")

    k1_outputs = (
        [
            f"O_part {_fmt_shape((batch_prod, h_q, split_kv, n_q, d_v))} fp32 ({_fmt_mb(partial_o_bytes)})",
            f"LSE {_fmt_shape((batch_prod, h_q, split_kv, n_q))} fp32 ({_fmt_mb(lse_bytes)})",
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
        est_occupancy_pct=round(est_occ, 1),
        register_spill_risk=spill_risk,
        infeasible=infeasible,
        hbm_bytes_unfused=hbm_unfused,
        hbm_bytes_fused=hbm_k1,
        W_GFLOP=round(w_tot / 1e9, 4),
        T_unfused_us=round(t_unfused_us, 3),
        T_fused_us=round(t_k1_us, 3),
        notes=notes,
    )

    if not is_flash_decoding:
        return [kc1], None

    # Explicit 2nd kernel: FlashDecoding LSE Reduce (reads partial O + LSE, writes final O)
    w_red = float(split_kv * b_h * n_q * (3 * d_v + 4))
    t_k2_us = max(w_red / f_alu, hbm_k2 / bw, tau_g) * 1e6
    red_regs: int = selection.decode_reduction_registers
    red_threads: int = search.policy.reduction_threads
    red_ctas_reg = reg_file_words // max(1, red_regs * red_threads)
    red_occ = min(100.0, 100.0 * float(red_ctas_reg * (red_threads // cap.warp_size)) / max_warps_sm) if red_ctas_reg > 0 else 0.0
    red_notes = [
        f"Log-sum-exp reduction over split_kv={split_kv} partitions: reads {_fmt_mb(scratch_bytes)} (partial O + LSE) and writes {_fmt_mb(o_bytes)} final O.",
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
            "ctas": max(1, b_h * n_q),
            "has_attn_mask": bool(has_attn_mask),
            "is_causal": bool(is_causal),
            "causal_alignment": causal_alignment,
        },
        est_smem_kb=0.0,
        smem_limit_kb=float(device.smem_per_sm_kb),
        est_regs_per_thread=red_regs,
        est_occupancy_pct=round(red_occ, 1),
        register_spill_risk="high" if red_regs > int(max_regs_per_thread) else "low",
        infeasible=False,
        hbm_bytes_unfused=0.0,
        hbm_bytes_fused=hbm_k2,
        W_GFLOP=round(w_red / 1e9, 4),
        T_unfused_us=0.0,
        T_fused_us=round(t_k2_us, 3),
        notes=red_notes,
    )
    split_edge_meta = {
        "tensor_id": f"t{attn['anchor_id']}_split_kv",
        "shape": [batch_prod, h_q, split_kv, n_q, d_v],
        "bytes_MB": round(scratch_bytes / 1e6, 4),
        "l2_resident": fits_l2(scratch_bytes, l2_b),
        "is_skip_bypass": False,
    }
    return [kc1, kc2], split_edge_meta
