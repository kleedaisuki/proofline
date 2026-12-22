"""Attention geometry selection, resource accounting and reporting."""

from __future__ import annotations

import math
from typing import Any

from proofline._native import nongemm, occupancy
from proofline._utils import ceil_div as _ceil_div
from proofline._utils import require_pos_int as _require_pos_int
from proofline.hardware.arch_specs import (
    ArchCapability,
    _occupancy_limits,
    get_arch_capability,
    recommend_async_pipeline_note,
)
from proofline.hardware.devices import (
    GPU,
    _dtype_key,
    dtype_bytes,
)
from proofline.scheduling.attention_cost import AttentionCost, Tile
from proofline.scheduling.causal_tiles import (
    _causal_qblock_kv_counts,
    _exact_causal_active_pairs,
)
from proofline.scheduling.defaults import INHERIT, Default, ScheduleDefaults
from proofline.scheduling.layout_analyzer import (
    analyze_smem_bank_conflicts,
)
from proofline.scheduling.non_gemm_common import (
    _admit,
    _assert_finite_json,
    _cached_plan,
    _require_bool,
    _require_str,
    _safe_float,
    _safe_fsum,
    _strip_private,
    _validate_device_numbers,
)
from proofline.scheduling.nongemm_policy import Attention, resolve_policy


def _audit_smem_matrix_layout(rows: int, cols: int, elem_bytes: int, dev: GPU) -> dict[str, Any]:
    """Audit column-access SMEM bank layout and verify final padded/swizzled conflict-free status."""
    eb: int = max(1, int(elem_bytes))
    vec_b: int = eb
    for cand_v in (16, 8, 4, 2, 1):
        if cand_v >= eb and (cand_v % eb == 0) and (cand_v // eb) <= cols:
            vec_b = cand_v
            break
    base: dict[str, Any] = analyze_smem_bank_conflicts(
        rows,
        cols,
        eb,
        access_mode="col",
        vec_bytes=vec_b,
        device=dev,
    )
    swiz_fix: dict[str, Any] | None = base.get("xor_swizzle_fix")
    if isinstance(swiz_fix, dict) and bool(swiz_fix.get("conflict_free")):
        cp: dict[str, Any] = swiz_fix.get("cute_params") or {}
        return {
            "uses_swizzle": True,
            "pad_elems": 0,
            "conflict_free": True,
            "desc": f"Swizzle<{cp.get('B', 0)},{cp.get('M', 0)},{cp.get('S', 0)}>",
        }
    if bool(base.get("conflict_free")):
        return {
            "uses_swizzle": False,
            "pad_elems": 0,
            "conflict_free": True,
            "desc": "none",
        }
    pad_fix: dict[str, Any] | None = base.get("padding_fix")
    if isinstance(pad_fix, dict) and int(pad_fix.get("pad_elems") or 0) > 0:
        pad_elems: int = int(pad_fix["pad_elems"])
        return {
            "uses_swizzle": False,
            "pad_elems": pad_elems,
            "conflict_free": bool(pad_fix.get("conflict_free")),
            "desc": f"pad+{pad_elems}e",
        }
    return {
        "uses_swizzle": False,
        "pad_elems": 0,
        "conflict_free": False,
        "desc": "none",
    }


def solve_attention_schedule(
    *,
    batch: int | Default = INHERIT,
    num_q_heads: int | Default = INHERIT,
    q_len: int | Default = INHERIT,
    kv_len: int | Default = INHERIT,
    head_dim: int | Default = INHERIT,
    num_kv_heads: int | None | Default = INHERIT,
    v_head_dim: int | None | Default = INHERIT,
    causal: bool | Default = INHERIT,
    policy: str | Default = INHERIT,
    dtype: Any = None,
    kv_dtype: Any | None | Default = INHERIT,
    device: GPU | str | None = None,
    mla_kv_lora_rank: int | None | Default = INHERIT,
    mla_rope_dim: int | Default = INHERIT,
    paged_kv_block_size: int | None | Default = INHERIT,
    top_k: int | Default = INHERIT,
    max_regs_per_thread: int | Default = INHERIT,
    target_name: str = "attention",
) -> dict[str, Any]:
    """Competitively search FlashAttention / GQA / MLA / FlashDecoding tile & split-KV schedules."""
    defaults: ScheduleDefaults = ScheduleDefaults()
    num_kv_heads = defaults.optional("kv_heads", num_kv_heads)
    v_head_dim = defaults.optional("v_head_dim", v_head_dim)
    mla_kv_lora_rank = defaults.optional("mla_rank", mla_kv_lora_rank)
    paged_kv_block_size = defaults.optional("paged_kv_block", paged_kv_block_size)
    if causal is INHERIT:
        causal = defaults.values["causal"]
    if kv_dtype is INHERIT:
        kv_dtype = defaults.values["kv_dtype"]
    b_i: int = defaults.count("batch", batch)
    hq_i: int = defaults.count("heads", num_q_heads, "num_q_heads")
    ql_i: int = defaults.count("q_len", q_len)
    kvl_i: int = defaults.count("kv_len", kv_len)
    d_qk_in: int = defaults.count("head_dim", head_dim)
    d_v_in: int = _require_pos_int(v_head_dim if v_head_dim is not None else d_qk_in, "v_head_dim")
    causal_b: bool = _require_bool(causal, "causal")
    top_k_i: int = defaults.count("top_k", top_k)
    max_regs_i: int = defaults.count("max_regs", max_regs_per_thread, "max_regs_per_thread")
    tgt_str: str = _require_str(target_name, "target_name")

    if mla_kv_lora_rank is not None:
        mla_rank_i: int | None = _require_pos_int(mla_kv_lora_rank, "mla_kv_lora_rank")
        mla_rope_i: int = defaults.count("mla_rope_dim", mla_rope_dim)
        # Absorbed latent MLA contract: all Q heads share 1 compressed KV latent head of dim (r + d_rope), V dim = r
        hkv_i: int = 1
        d_qk: int = mla_rank_i + mla_rope_i
        d_v: int = mla_rank_i
        mla_contract: str | None = "absorbed_latent_attention(excludes_up_down_projections)"
    else:
        mla_rank_i = None
        mla_rope_i = 0
        hkv_i = _require_pos_int(num_kv_heads if num_kv_heads is not None else hq_i, "num_kv_heads")
        if hq_i % hkv_i != 0:
            raise ValueError(f"num_q_heads ({hq_i}) must be divisible by num_kv_heads ({hkv_i})")
        d_qk = d_qk_in
        d_v = d_v_in
        mla_contract = None

    page_blk_i: int | None = (
        _require_pos_int(paged_kv_block_size, "paged_kv_block_size")
        if paged_kv_block_size is not None
        else None
    )

    dev: GPU = defaults.device(device)
    dk: str = _dtype_key(defaults.dtype(dtype))
    kv_dk: str = _dtype_key(kv_dtype) if kv_dtype is not None else dk
    b_q: float = _safe_float(dtype_bytes(dk), "b_q")
    b_kv: float = _safe_float(dtype_bytes(kv_dk), "b_kv")
    if b_q < 1.0 or b_kv < 1.0:
        raise ValueError(
            f"Sub-byte packed attention dtype ({dk}/{kv_dk}) requires explicit dequant kernel modeling."
        )
    _validate_device_numbers(dev, dk)
    return _solve_attention_schedule_impl(
        resolve_policy(defaults.policy("attention", policy), Attention),
        b_i,
        hq_i,
        ql_i,
        kvl_i,
        d_qk,
        d_v,
        hkv_i,
        mla_rank_i,
        mla_rope_i,
        mla_contract,
        page_blk_i,
        causal_b,
        dk,
        kv_dk,
        dev,
        top_k_i,
        max_regs_i,
        tgt_str,
    )


@_cached_plan
def _solve_attention_schedule_impl(
    policy: Attention,
    b_i: int,
    hq_i: int,
    ql_i: int,
    kvl_i: int,
    d_qk: int,
    d_v: int,
    hkv_i: int,
    mla_rank_i: int | None,
    mla_rope_i: int,
    mla_contract: str | None,
    page_blk_i: int | None,
    causal_b: bool,
    dk: str,
    kv_dk: str,
    dev: GPU,
    top_k_i: int,
    max_regs_i: int,
    tgt_str: str,
) -> dict[str, Any]:
    cap: ArchCapability = get_arch_capability(dev)
    limits: occupancy.Limits = _occupancy_limits(dev)
    b_q: float = _safe_float(dtype_bytes(dk), "b_q")
    b_kv: float = _safe_float(dtype_bytes(kv_dk), "b_kv")
    n_sm, f_tc, f_fp32, f_sfu, bw, tau_g_s, l2_b = _validate_device_numbers(dev, dk)

    gqa_group: int = hq_i // hkv_i
    machine: nongemm.Machine = nongemm.Machine(f_tc, f_fp32, f_sfu, bw, tau_g_s, n_sm)
    is_decode: bool = ql_i <= policy.decode_max_rows
    variant: str = (
        "mla"
        if mla_rank_i is not None
        else ("mqa" if hkv_i == 1 and hq_i > 1 else ("gqa" if gqa_group > 1 else "mha"))
    )

    active_pairs, causal_row_imbalance_x = _exact_causal_active_pairs(ql_i, kvl_i, causal_b)
    qk_flops: float = _safe_float(2 * b_i * hq_i * active_pairs * d_qk, "qk_flops")
    pv_flops: float = _safe_float(2 * b_i * hq_i * active_pairs * d_v, "pv_flops")
    total_mma_flops: float = _safe_float(qk_flops + pv_flops, "total_mma_flops")
    base_exp2_ops: float = _safe_float(b_i * hq_i * active_pairs, "base_exp2_ops")

    # Unify masked-Q reading contract across compulsory floor, non-split, and split-KV:
    # completely causally masked Q rows (when causal=True and q_len > kv_len) never need to read Q from HBM,
    # while output O still accounts for writing the full output tensor.
    active_q_rows: int = min(ql_i, kvl_i) if causal_b else ql_i
    q_compulsory_bytes: float = (
        _safe_float(b_i * hq_i * active_q_rows * d_qk, "q_active_elems") * b_q
    )
    o_bytes: float = _safe_float(b_i * hq_i * ql_i * d_v, "o_elems") * b_q
    if mla_rank_i is not None:
        kv_bytes_per_pos: float = _safe_float(mla_rank_i + mla_rope_i, "mla_kv_dim") * b_kv
        kv_comp_bytes: float = _safe_float(b_i * kvl_i, "mla_kv_pos") * kv_bytes_per_pos
    else:
        kv_bytes_per_pos = _safe_float(d_qk + d_v, "kv_dim") * b_kv
        kv_comp_bytes = _safe_float(b_i * hkv_i * kvl_i, "kv_pos") * kv_bytes_per_pos
    q_comp_total: float = _safe_fsum([q_compulsory_bytes, kv_comp_bytes, o_bytes], "q_comp_total")
    t_lb_s: float = max(total_mma_flops / f_tc, base_exp2_ops / f_sfu, q_comp_total / bw, tau_g_s)

    if is_decode:
        shortest: int = min(policy.decode_rows)
        br_opts: tuple[int, ...] = (
            policy.decode_rows if ql_i * gqa_group >= shortest else (shortest,)
        )
        bc_opts: tuple[int, ...] = policy.decode_columns
        warp_opts: tuple[int, ...] = policy.warps if cap.has_wgmma else policy.decode_warps
        split_opts: tuple[int, ...] = policy.decode_splits
    else:
        br_opts = policy.rows
        bc_opts = policy.columns
        warp_opts = policy.warps
        split_opts = policy.splits

    stage_opts: tuple[int, ...] = (
        policy.async_stages if (cap.has_cp_async or cap.has_tma) else policy.sync_stages
    )
    can_overlap_sfu_hw: bool = bool(cap.has_wgmma or cap.has_tcgen05)

    # Pre-cache independent K and V SMEM bank-conflict audits OUTSIDE the 5-deep loop!
    k_cols: int = (mla_rank_i + mla_rope_i) if mla_rank_i is not None else d_qk
    v_cols: int = d_v
    b_kv_i: int = int(round(b_kv))
    k_bank_cache: dict[int, dict[str, Any]] = {}
    v_bank_cache: dict[int, dict[str, Any]] = {}
    for bc in bc_opts:
        k_bank_cache[bc] = _audit_smem_matrix_layout(bc, k_cols, b_kv_i, dev)
        if mla_rank_i is not None or v_cols == k_cols:
            v_bank_cache[bc] = k_bank_cache[bc]
        else:
            v_bank_cache[bc] = _audit_smem_matrix_layout(bc, v_cols, b_kv_i, dev)

    feasible: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    rej_hist: dict[str, int] = {}
    attempted: int = 0

    def _rec_rej(bucket: str, cfg: dict[str, Any], reason: str) -> None:
        rej_hist[bucket] = rej_hist.get(bucket, 0) + 1
        if len(rejected) < 12:
            rejected.append({"bucket": bucket, "tile": cfg, "reason": reason})

    rates: AttentionCost = AttentionCost(
        policy=policy,
        machine=machine,
        processors=n_sm,
        alu_rate=f_fp32,
        scalar_rate=f_sfu,
        bandwidth=bw,
        launch=tau_g_s,
        l2_bytes=l2_b,
        queries=ql_i,
        keys=kvl_i,
        causal=causal_b,
        decode=is_decode,
        query_width=d_qk,
        value_width=d_v,
        query_bytes=b_q,
        page_size=page_blk_i,
        total_mma_flops=total_mma_flops,
        useful_pairs=base_exp2_ops,
        compulsory_kv_bytes=kv_comp_bytes,
        kv_bytes_per_pos=kv_bytes_per_pos,
        output_bytes=o_bytes,
        minimum=t_lb_s,
        batch_heads=b_i * hq_i,
        latent=mla_rank_i is not None,
    )

    for br in br_opts:
        # Strict within-KV-head GQA packing (NEVER cross KV-head boundaries!)
        gqa_packed: int = min(gqa_group, max(1, br // max(1, ql_i))) if is_decode else 1
        head_groups_per_kv: int = _ceil_div(gqa_group, gqa_packed)
        head_groups_per_batch: int = hkv_i * head_groups_per_kv
        q_blocks: int = _ceil_div(ql_i, br) if not is_decode else 1

        # True M-tail utilization across ALL Q-blocks
        if is_decode:
            m_tail_eff: float = float(ql_i * gqa_group) / float(head_groups_per_kv * br)
        else:
            m_tail_eff = float(ql_i) / float(q_blocks * br)
        m_tail_eff = min(1.0, max(1e-6, m_tail_eff))

        for bc in bc_opts:
            if bc > max(policy.oversize_floor, kvl_i * policy.oversize_multiple):
                continue
            kv_blocks_total: int = max(1, _ceil_div(kvl_i, bc))
            k_lay: dict[str, Any] = k_bank_cache[bc]
            v_lay: dict[str, Any] = v_bank_cache[bc]
            k_pad: int = int(k_lay["pad_elems"])
            v_pad: int = int(v_lay["pad_elems"])
            both_conflict_free: bool = bool(k_lay["conflict_free"] and v_lay["conflict_free"])
            swizzle_str: str = (
                k_lay["desc"]
                if (mla_rank_i is not None or k_lay["desc"] == v_lay["desc"])
                else f"K:{k_lay['desc']},V:{v_lay['desc']}"
            )

            q_stat_base: dict[str, Any] = _causal_qblock_kv_counts(
                ql_i, kvl_i, br, bc, causal_b, split_kv=1
            )
            active_base_ctas: int = (
                b_i * head_groups_per_batch * int(q_stat_base["active_q_blocks"])
            )

            for split_kv in split_opts:
                if split_kv > 1 and (
                    kv_blocks_total < split_kv or active_base_ctas >= n_sm * policy.max_split_waves
                ):
                    continue
                q_stat: dict[str, Any] = (
                    q_stat_base
                    if split_kv == 1
                    else _causal_qblock_kv_counts(ql_i, kvl_i, br, bc, causal_b, split_kv=split_kv)
                )
                tile: Tile = Tile(
                    br,
                    bc,
                    split_kv,
                    q_blocks,
                    head_groups_per_kv,
                    q_stat,
                    b_i * head_groups_per_batch,
                    gqa_packed,
                )
                estimates: dict[bool, dict[str, Any]] = {}

                for nw in warp_opts:
                    threads: int = nw * cap.warp_size
                    if threads > cap.max_threads_per_cta:
                        continue
                    o_acc_regs: int = _ceil_div(br * d_v, threads)
                    s_acc_regs: int = _ceil_div(br * bc, threads)
                    stat_regs: int = 2 * max(1, _ceil_div(br, max(1, nw * 8)))
                    est_regs: int = min(
                        512, o_acc_regs + s_acc_regs + stat_regs + policy.register_reserve
                    )

                    for ns in stage_opts:
                        attempted += 1
                        cfg_tag: dict[str, Any] = {
                            "Br": br,
                            "Bc": bc,
                            "num_warps": nw,
                            "num_stages": ns,
                            "split_kv": split_kv,
                            "gqa_packed_heads": gqa_packed,
                        }
                        reg_cap: int = min(max_regs_i, cap.max_regs_per_thread_hw)
                        if est_regs > reg_cap:
                            _rec_rej(
                                "register_cap_exceeded",
                                cfg_tag,
                                f"Estimated {est_regs} regs/thread > cap {reg_cap}.",
                            )
                            continue

                        # Exact SMEM including independent K and V layout padding bytes
                        if mla_rank_i is not None:
                            kv_tile_bytes: float = bc * (mla_rank_i + mla_rope_i + k_pad) * b_kv
                        else:
                            kv_tile_bytes = bc * ((d_qk + k_pad) + (d_v + v_pad)) * b_kv
                        q_tile_bytes: float = br * d_qk * b_q
                        p_tile_bytes: float = br * bc * b_q
                        barrier_scratch_bytes: int = (
                            policy.async_barrier_bytes
                            if (cap.has_tma or cap.has_cp_async)
                            else policy.sync_barrier_bytes
                        )
                        smem_bytes: int = int(
                            math.ceil(
                                q_tile_bytes
                                + ns * kv_tile_bytes
                                + p_tile_bytes
                                + barrier_scratch_bytes
                            )
                        )
                        smem_kb: float = smem_bytes / 1024.0
                        if smem_kb > cap.max_smem_per_cta_kb:
                            _rec_rej(
                                "smem_cap_exceeded",
                                cfg_tag,
                                f"Staged SMEM {smem_kb:.1f} KiB > {cap.max_smem_per_cta_kb:.0f} KiB/CTA on {cap.arch}.",
                            )
                            continue

                        admitted, active_ctas_sm, occ_pct_val, occ_lim, cliff = _admit(
                            limits, cap.occupancy_model_supported, est_regs, threads, smem_bytes
                        )
                        if not admitted:
                            _rec_rej(
                                "occupancy_infeasible", cfg_tag, f"0 resident CTAs/SM ({occ_lim})."
                            )
                            continue

                        # Staging and warp count affect admission, but admitted tiles share
                        # work and traffic for each of the two SFU overlap regimes.
                        overlap_mode: bool = can_overlap_sfu_hw and nw >= policy.overlap_min_warps
                        allocation: dict[str, Any] = {
                            "num_warps": nw,
                            "num_stages": ns,
                            "staged_smem_kb": round(smem_kb, 2),
                            "est_regs_per_thread": est_regs,
                            "occupancy_pct": round(occ_pct_val, 2)
                            if occ_pct_val is not None
                            else None,
                            "active_ctas_per_sm": active_ctas_sm,
                            "occupancy_limiter": occ_lim,
                            "next_reg_cliff_down": cliff,
                            "_raw_occ": occ_pct_val if occ_pct_val is not None else -1.0,
                        }
                        if overlap_mode not in estimates:
                            estimates[overlap_mode] = tile.estimate(rates, overlap_mode) | {
                                "m_tail_efficiency": round(m_tail_eff, 4),
                                "smem_limit_per_cta_kb": round(cap.max_smem_per_cta_kb, 1),
                                "smem_swizzle": swizzle_str,
                                "smem_bank_conflict_free": both_conflict_free,
                            }
                        feasible.append(estimates[overlap_mode] | allocation)

    feasible.sort(key=lambda c: (c["_raw_est_s"], c["_raw_ws"], -c["_raw_occ"]))
    top_candidates: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for c in feasible:
        sig: tuple[Any, ...] = (c["schedule_kind"], c["Br"], c["Bc"], c["split_kv"], c["num_warps"])
        if sig in seen:
            continue
        seen.add(sig)
        top_candidates.append(c)
        if len(top_candidates) >= top_k_i:
            break

    best: dict[str, Any] | None = top_candidates[0] if top_candidates else None
    t_lb_us: float = t_lb_s * 1e6

    alerts: list[str] = []
    if best is not None:
        if best["_raw_sfu_ratio"] >= policy.sfu_alert:
            alerts.append(
                f"SFU exp2 pressure is high (t_sfu/t_mma = {best['sfu_to_mma_ratio']:.2f}x on {cap.arch}); "
                + (
                    "overlap MMA with softmax via warp-specialized producer/consumer warpgroups."
                    if can_overlap_sfu_hw
                    else "SFU MUFU.EX2 partially serializes with MMA on non-warp-specialized warps."
                )
            )
        if causal_b and not is_decode and best["_raw_causal_imb"] > policy.imbalance_alert:
            if best.get("schedule_order") == "persistent_zigzag_causal":
                alerts.append(
                    f"Causal mask retains {best['cta_causal_imbalance_x']:.2f}x residual CTA-level KV-tile imbalance "
                    "even after persistent zig-zag pairing."
                )
            elif best.get("_can_try_zigzag"):
                alerts.append(
                    f"Causal mask retains {best['cta_causal_imbalance_x']:.2f}x CTA-level KV-tile imbalance; "
                    "persistent zig-zag pairing was evaluated but did not improve modeled stage-1 latency for this configuration."
                )
            else:
                alerts.append(
                    f"Causal mask creates {best['cta_causal_imbalance_x']:.2f}x split-KV shard imbalance across active CTAs; "
                    "consider dynamic tile work-stealing."
                )
        if page_blk_i is not None and not best["paged_kv_aligned"]:
            alerts.append(
                f"Paged KV block size ({page_blk_i}) does not divide Bc={best['Bc']}; align page block size."
            )
        if cap.has_tmem:
            alerts.append(
                "sm100 tcgen05 path uses Tensor Memory (TMEM) for accumulators; validate TMEM column budget separately."
            )
        if dk != kv_dk:
            alerts.append(
                f"Mixed Q({dk})/KV({kv_dk}) precision requires on-the-fly KV dequantization before MMA (extra ALU/register overhead)."
            )

    report: dict[str, Any] = {
        "target": tgt_str,
        "op_family": "attention",
        "variant": variant,
        "phase": "decode" if is_decode else "prefill",
        "device": dev.name,
        "arch": cap.arch,
        "problem": {
            "batch": b_i,
            "num_q_heads": hq_i,
            "num_kv_heads": hkv_i,
            "gqa_group": gqa_group,
            "q_len": ql_i,
            "kv_len": kvl_i,
            "head_dim": d_qk,
            "v_head_dim": d_v,
            "causal": causal_b,
            "dtype": dk,
            "kv_dtype": kv_dk,
            "mla_kv_lora_rank": mla_rank_i,
            "mla_rope_dim": mla_rope_i if mla_rank_i is not None else None,
            "mla_contract": mla_contract,
            "paged_kv_block_size": page_blk_i,
            "sfu_execution_policy": "issued_tile_lanes(Br*Bc_per_active_tile_plus_tile_rescales)",
            "kv_hbm_bound_policy": "in_bounds_valid_positions_clamped_to_kv_len(empty_masked_qblocks_excluded)",
            "q_hbm_bound_policy": "compulsory_uses_active_q_rows;candidates_charge_tile_aligned_active_q_blocks",
        },
        "work_summary": {
            "active_qk_pairs_per_head": active_pairs,
            "causal_row_imbalance_x": round(causal_row_imbalance_x, 3),
            "W_mma_GFLOP": round(total_mma_flops / 1e9, 4),
            "base_exp2_MOPS": round(base_exp2_ops / 1e6, 4),
            "Q_compulsory_MB": round(q_comp_total / 1e6, 4),
            "kv_fits_l2": bool(kv_comp_bytes <= policy.kv_cache_fraction * l2_b),
            "T_abs_floor_us": round(t_lb_us, 3),
            "model_lower_bound_us": round(t_lb_us, 3),
        },
        "pipeline_isa_note": recommend_async_pipeline_note(
            dev, best["num_stages"] if best else 2, op_family="attention"
        ),
        "n_candidates_evaluated": attempted,
        "n_feasible": len(feasible),
        "rejection_histogram": rej_hist,
        "best_schedule": _strip_private(best) if best else None,
        "top_candidates": [_strip_private(c) for c in top_candidates],
        "rejected_candidates": rejected[:8],
        "alerts": alerts,
        "evidence": {
            "shapes_causal_pairs_flops_compulsory_hbm": "DERIVED",
            "cta_counts_smem_swizzle_workspace": "DERIVED",
            "register_pressure_occupancy_sfu_overlap_latency": "ESTIMATED",
            "wall_clock_speedup": "UNMEASURED",
        },
    }
    return _assert_finite_json(report)
