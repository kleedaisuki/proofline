"""Compare grouped, padded and independent expert schedules."""

from __future__ import annotations

import math
from typing import Any, NamedTuple, Sequence

from proofline._native import nongemm, occupancy
from proofline._utils import ceil_div as _ceil_div
from proofline.hardware.arch_specs import (
    ArchCapability,
    _occupancy_limits,
    get_arch_capability,
)
from proofline.hardware.devices import (
    GPU,
    _dtype_key,
    dtype_bytes,
)
from proofline.scheduling.defaults import INHERIT, Default, ScheduleDefaults
from proofline.scheduling.expert_routing import (
    _build_routing_counts,
)
from proofline.scheduling.non_gemm_common import (
    _admit,
    _assert_finite_json,
    _cached_plan,
    _require_bool,
    _require_str,
    _safe_float,
    _safe_fsum,
    _safe_int_ratio,
    _strip_private,
    _validate_device_numbers,
)
from proofline.scheduling.nongemm_policy import MoE, resolve_policy


class _Strategy(NamedTuple):
    name: str
    seconds: float
    waste: float
    launches: int
    tiles: int
    efficiency: float
    binding: str


def solve_moe_grouped_gemm_schedule(
    *,
    num_experts: int | Default = INHERIT,
    total_tokens: int | Default = INHERIT,
    top_k_experts: int | Default = INHERIT,
    hidden_dim: int | Default = INHERIT,
    ffn_dim: int | Default = INHERIT,
    routing_counts: Sequence[int] | None = None,
    skew_factor: float | Default = INHERIT,
    gated_mlp: bool | Default = INHERIT,
    policy: str | Default = INHERIT,
    dtype: Any = None,
    weight_dtype: Any | None | Default = INHERIT,
    device: GPU | str | None = None,
    top_k: int | Default = INHERIT,
    max_regs_per_thread: int | Default = INHERIT,
    target_name: str = "moe_grouped_gemm",
) -> dict[str, Any]:
    """Compare persistent grouped GEMM, padded batched GEMM, and per-expert loop under unified per-stage timing."""
    defaults: ScheduleDefaults = ScheduleDefaults()
    if gated_mlp is INHERIT:
        gated_mlp = defaults.values["gated_mlp"]
    if skew_factor is INHERIT:
        skew_factor = defaults.values["skew"]
    if weight_dtype is INHERIT:
        weight_dtype = defaults.values["weight_dtype"]
    e_num: int = defaults.count("experts", num_experts, "num_experts")
    t_tok: int = defaults.count("tokens", total_tokens, "total_tokens")
    tk_e: int = defaults.count("top_k_experts", top_k_experts)
    if tk_e > e_num:
        raise ValueError(f"top_k_experts ({tk_e}) cannot exceed num_experts ({e_num})")
    h_dim: int = defaults.count("hidden", hidden_dim, "hidden_dim")
    f_dim: int = defaults.count("ffn", ffn_dim, "ffn_dim")
    gated_b: bool = _require_bool(gated_mlp, "gated_mlp")
    top_k_i: int = defaults.count("top_k", top_k)
    max_regs_i: int = defaults.count("max_regs", max_regs_per_thread, "max_regs_per_thread")
    tgt_str: str = _require_str(target_name, "target_name")
    if isinstance(skew_factor, bool) or not isinstance(skew_factor, (int, float)):
        raise ValueError(f"skew_factor must be finite and >= 1.0, got {skew_factor!r}")
    sk_f_check: float = _safe_float(skew_factor, "skew_factor")
    if (isinstance(skew_factor, int) and skew_factor < 1) or (
        not isinstance(skew_factor, int) and sk_f_check < 1.0
    ):
        raise ValueError(f"skew_factor must be finite and >= 1.0, got {skew_factor!r}")

    dev: GPU = defaults.device(device)
    dk: str = _dtype_key(defaults.dtype(dtype))
    w_dk: str = _dtype_key(weight_dtype) if weight_dtype is not None else dk
    _validate_device_numbers(dev, dk)

    counts, routing_source = _build_routing_counts(e_num, t_tok, tk_e, routing_counts, skew_factor)
    counts_t: tuple[int, ...] = tuple(counts)
    skew_out: int | float | None = skew_factor if routing_counts is None else None
    return _solve_moe_grouped_gemm_schedule_impl(
        resolve_policy(defaults.policy("moe", policy), MoE),
        e_num,
        t_tok,
        tk_e,
        h_dim,
        f_dim,
        counts_t,
        routing_source,
        skew_out,
        gated_b,
        dk,
        w_dk,
        dev,
        top_k_i,
        max_regs_i,
        tgt_str,
    )


@_cached_plan
def _solve_moe_grouped_gemm_schedule_impl(
    policy: MoE,
    e_num: int,
    t_tok: int,
    tk_e: int,
    h_dim: int,
    f_dim: int,
    counts_t: tuple[int, ...],
    routing_source: str,
    skew_out: float | int | None,
    gated_b: bool,
    dk: str,
    w_dk: str,
    dev: GPU,
    top_k_i: int,
    max_regs_i: int,
    tgt_str: str,
) -> dict[str, Any]:
    cap: ArchCapability = get_arch_capability(dev)
    limits: occupancy.Limits = _occupancy_limits(dev)
    b_act: float = _safe_float(dtype_bytes(dk), "b_act")
    b_w: float = _safe_float(dtype_bytes(w_dk), "b_w")
    n_sm, f_tc, _f_fp32, _f_sfu, bw, tau_g_s, l2_b = _validate_device_numbers(dev, dk)
    counts: list[int] = list(counts_t)
    active_counts: list[int] = [c for c in counts if c > 0]
    e_active: int = len(active_counts)
    n_assign: int = sum(active_counts)
    if n_assign == 0:
        raise ValueError("Total routed tokens across experts must be > 0")

    max_m: int = max(active_counts)
    min_m: int = min(active_counts)
    mean_m: float = _safe_float(n_assign, "n_assign") / _safe_float(e_active, "e_active")
    sorted_ac: list[int] = sorted(active_counts)
    mid: int = e_active // 2
    median_m: float = (
        _safe_float(sorted_ac[mid], "median_m")
        if (e_active % 2 == 1)
        else _safe_float(
            0.5 * _safe_float(sorted_ac[mid - 1] + sorted_ac[mid], "median_m_sum"), "median_m"
        )
    )
    imbalance_ratio: float = _safe_float(max_m, "max_m") / max(mean_m, 1e-12)

    # Explicit SwiGLU fused-epilogue contract:
    # Stage 1 (up+gate with fused SiLU*gate epilogue): assumes paired/interleaved [up_i, gate_i] weight columns so
    # each CTA N-tile computes matched up/gate halves without writing 2*F to HBM (activation ALU folded into epilogue).
    # Stage 2 (down): reads inter [N, F] + W_down [E, F, H], writes Y [N, H].
    n_up: int = (2 * f_dim) if gated_b else f_dim
    n_down: int = h_dim
    w_up_useful: float = _safe_float(2 * n_assign * h_dim * n_up, "w_up_useful")
    w_dn_useful: float = _safe_float(2 * n_assign * f_dim * n_down, "w_dn_useful")
    w_useful_flops: float = _safe_float(w_up_useful + w_dn_useful, "w_useful_flops")

    w_up_bytes_per_exp: float = _safe_float(h_dim * n_up, "w_up_elems") * b_w
    w_dn_bytes_per_exp: float = _safe_float(f_dim * n_down, "w_dn_elems") * b_w
    weight_bytes_active: float = _safe_float(
        float(e_active) * (w_up_bytes_per_exp + w_dn_bytes_per_exp), "weight_bytes_active"
    )
    act_up_bytes: float = _safe_float(n_assign * (h_dim + f_dim), "act_up_elems") * b_act
    act_dn_bytes: float = _safe_float(n_assign * (f_dim + h_dim), "act_dn_elems") * b_act
    q_comp_bytes: float = _safe_float(
        weight_bytes_active + act_up_bytes + act_dn_bytes, "q_comp_bytes"
    )

    machine: nongemm.Machine = nongemm.Machine(f_tc, _f_fp32, _f_sfu, bw, tau_g_s, n_sm)
    bm_opts, bn_opts, bk_opts = policy.block_m, policy.block_n, policy.block_k
    warp_opts: tuple[int, ...] = policy.warps
    stage_opts: tuple[int, ...] = (
        policy.async_stages if (cap.has_cp_async or cap.has_tma) else policy.sync_stages
    )
    # Compress equal counts without reordering: exact dominant-resource tie
    # handling depends on the first winning projection, not the histogram.
    histogram: dict[int, int] = {}
    expert_order: list[int] = [histogram.setdefault(m, len(histogram)) for m in active_counts]
    resources: tuple[str, ...] = (
        "weight_and_act_hbm_bandwidth",
        "tensor_core_compute",
        "launch_overhead",
    )

    feasible: list[dict[str, Any]] = []
    rej_hist: dict[str, int] = {}
    attempted: int = 0

    def project(
        bm: int,
        bn: int,
        bk: int,
        quantized_tokens: int,
        padded_tokens: int,
        padded_act_scale: float,
        tile_m_waste_pct: float,
        padded_waste_pct: float,
    ) -> tuple[_Strategy, ...]:
        tiles_n_up: int = _ceil_div(n_up, bn)
        tiles_n_dn: int = _ceil_div(n_down, bn)
        k_up_q: int = _ceil_div(h_dim, bk) * bk
        k_dn_q: int = _ceil_div(f_dim, bk) * bk
        tile_up: int = 2 * bm * bn * k_up_q
        tile_down: int = 2 * bm * bn * k_dn_q

        def projection(m_tiles: int, activation: float) -> nongemm.Projection:
            up: int = m_tiles * tiles_n_up
            down: int = m_tiles * tiles_n_dn
            return nongemm.Projection(
                _safe_float(up * tile_up, "up_flops"),
                _safe_float(down * tile_down, "down_flops"),
                _safe_float(_ceil_div(up, n_sm) * n_sm * tile_up, "up_slot_flops"),
                _safe_float(_ceil_div(down, n_sm) * n_sm * tile_down, "down_slot_flops"),
                activation,
            )

        def batch(tokens: int, scale: float) -> tuple[float, float, str]:
            pair: nongemm.Projection = projection(tokens // bm, act_up_bytes * scale)
            times, efficiency, winner = machine.grouped(
                [pair], [0], e_active * w_up_bytes_per_exp, e_active * w_dn_bytes_per_exp
            )
            return _safe_fsum(times, "batch"), efficiency, resources[winner]

        tiles_grp_up, tiles_grp_dn = (
            quantized_tokens // bm * tiles_n_up,
            quantized_tokens // bm * tiles_n_dn,
        )
        tiles_pad_up, tiles_pad_dn = (
            padded_tokens // bm * tiles_n_up,
            padded_tokens // bm * tiles_n_dn,
        )
        t_grp_s, eff_grp, bind_grp = batch(quantized_tokens, 1.0)
        t_pad_s, eff_pad, bind_pad = batch(padded_tokens, padded_act_scale)
        pairs: list[nongemm.Projection] = [
            projection(
                _ceil_div(m, bm),
                _safe_float(m * (h_dim + f_dim), "expert_activation") * b_act,
            )
            for m in histogram
        ]
        durations, eff_loop, limiter = machine.grouped(
            pairs, expert_order, w_up_bytes_per_exp, w_dn_bytes_per_exp
        )
        t_loop_s: float = _safe_fsum(durations, "t_loop_s")
        bind_loop: str = resources[limiter]
        n_loop_launches: int = e_active * 2

        # Persistent projection issues no more tile slots than either padded
        # or sequential scheduling. Permit only numerical summation roundoff.
        def dominated(seconds: float, variant: str) -> float:
            if seconds < t_grp_s - max(1e-18, 1e-12 * t_grp_s):
                raise AssertionError(
                    f"MoE dominance violation for ({bm},{bn},{bk}): {variant} {seconds} < grouped {t_grp_s}"
                )
            return max(t_grp_s, seconds)

        return (
            _Strategy(
                "persistent_grouped_gemm",
                t_grp_s,
                tile_m_waste_pct,
                2,
                tiles_grp_up + tiles_grp_dn,
                eff_grp,
                bind_grp,
            ),
            _Strategy(
                "padded_batched_gemm",
                dominated(t_pad_s, "padded"),
                padded_waste_pct,
                2,
                tiles_pad_up + tiles_pad_dn,
                eff_pad,
                bind_pad,
            ),
            _Strategy(
                "per_expert_loop",
                dominated(t_loop_s, "loop"),
                tile_m_waste_pct,
                n_loop_launches,
                tiles_grp_up + tiles_grp_dn,
                eff_loop,
                bind_loop,
            ),
        )

    for bm in bm_opts:
        quantized_tokens: int = sum(_ceil_div(c, bm) * bm for c in active_counts)
        tile_m_waste_pct: float = 100.0 * _safe_int_ratio(
            quantized_tokens - n_assign, max(quantized_tokens, 1), "tile_m_waste_ratio"
        )
        padded_per_exp: int = _ceil_div(max_m, bm) * bm
        padded_tokens: int = e_active * padded_per_exp
        padded_waste_pct: float = 100.0 * _safe_int_ratio(
            padded_tokens - n_assign, max(padded_tokens, 1), "padded_waste_ratio"
        )
        padded_act_scale: float = _safe_int_ratio(padded_tokens, n_assign, "padded_act_scale")

        for bn in bn_opts:
            for bk in bk_opts:
                # Warp count and staging influence admission, while work depends
                # only on the accepted tile geometry.
                plans: tuple[_Strategy, ...] | None = None
                for nw in warp_opts:
                    threads: int = nw * cap.warp_size
                    if threads > cap.max_threads_per_cta:
                        continue
                    est_regs: int = min(512, _ceil_div(bm * bn, threads) + policy.register_reserve)
                    if est_regs > min(max_regs_i, cap.max_regs_per_thread_hw):
                        rej_hist["register_cap_exceeded"] = rej_hist.get(
                            "register_cap_exceeded", 0
                        ) + 3 * len(stage_opts)
                        attempted += 3 * len(stage_opts)
                        continue
                    for ns in stage_opts:
                        smem_bytes: int = int(math.ceil(ns * (bm * bk * b_act + bk * bn * b_w)))
                        smem_kb: float = smem_bytes / 1024.0
                        if smem_kb > cap.max_smem_per_cta_kb:
                            rej_hist["smem_cap_exceeded"] = rej_hist.get("smem_cap_exceeded", 0) + 3
                            attempted += 3
                            continue
                        admitted, active_ctas_sm, occ_pct_val, occ_lim, cliff = _admit(
                            limits, cap.occupancy_model_supported, est_regs, threads, smem_bytes
                        )
                        if not admitted:
                            rej_hist["occupancy_infeasible"] = (
                                rej_hist.get("occupancy_infeasible", 0) + 3
                            )
                            attempted += 3
                            continue

                        if plans is None:
                            plans = project(
                                bm,
                                bn,
                                bk,
                                quantized_tokens,
                                padded_tokens,
                                padded_act_scale,
                                tile_m_waste_pct,
                                padded_waste_pct,
                            )
                        for strat_name, t_s, pad_waste, n_launches, tot_tiles, w_eff, bind in plans:
                            attempted += 1
                            feasible.append(
                                {
                                    "schedule_kind": strat_name,
                                    "BLOCK_M": bm,
                                    "BLOCK_N": bn,
                                    "BLOCK_K": bk,
                                    "num_warps": nw,
                                    "num_stages": ns,
                                    "kernel_launches": n_launches,
                                    "total_tiles": tot_tiles,
                                    "wave_efficiency": round(w_eff, 4),
                                    "padding_waste_pct": round(pad_waste, 2),
                                    "staged_smem_kb": round(smem_kb, 2),
                                    "smem_limit_per_cta_kb": round(cap.max_smem_per_cta_kb, 1),
                                    "est_regs_per_thread": est_regs,
                                    "occupancy_pct": round(occ_pct_val, 2)
                                    if occ_pct_val is not None
                                    else None,
                                    "active_ctas_per_sm": active_ctas_sm,
                                    "requires_paired_up_gate_layout": bool(gated_b and bn < n_up),
                                    "contiguous_up_gate_layout_compatible": bool(
                                        (not gated_b) or bn >= n_up
                                    ),
                                    "est_effective_us": round(t_s * 1e6, 3),
                                    "binding": bind,
                                    "_raw_est_s": t_s,
                                    "_raw_waste": pad_waste,
                                }
                            )

    _moe_strat_rank: dict[str, int] = {
        "persistent_grouped_gemm": 0,
        "padded_batched_gemm": 1,
        "per_expert_loop": 2,
    }
    feasible.sort(
        key=lambda c: (
            c["_raw_est_s"],
            c["_raw_waste"],
            _moe_strat_rank.get(c["schedule_kind"], 99),
            c["kernel_launches"],
        )
    )
    top_candidates: list[dict[str, Any]] = []
    seen_sig: set[tuple[Any, ...]] = set()
    for c in feasible:
        sig: tuple[Any, ...] = (c["schedule_kind"], c["BLOCK_M"], c["BLOCK_N"])
        if sig in seen_sig:
            continue
        seen_sig.add(sig)
        top_candidates.append(c)
        if len(top_candidates) >= top_k_i:
            break

    strategy_comparison: dict[str, dict[str, Any] | None] = {}
    for strat in ("persistent_grouped_gemm", "padded_batched_gemm", "per_expert_loop"):
        b_st: dict[str, Any] | None = next(
            (c for c in feasible if c["schedule_kind"] == strat), None
        )
        strategy_comparison[strat] = _strip_private(b_st) if b_st else None

    best: dict[str, Any] | None = top_candidates[0] if top_candidates else None
    t_lb_us: float = max(w_useful_flops / f_tc, q_comp_bytes / bw, 2.0 * tau_g_s) * 1e6

    # Remainder-preserving uniform baseline across the same `e_active` and `n_assign`!
    u_base, u_rem = divmod(n_assign, e_active)
    uniform_counts: list[int] = [u_base + (1 if i < u_rem else 0) for i in range(e_active)]
    if best:
        u_q: int = sum(_ceil_div(c, best["BLOCK_M"]) * best["BLOCK_M"] for c in uniform_counts)
        uniform_waste_bm: float | None = 100.0 * _safe_int_ratio(
            u_q - n_assign, max(u_q, 1), "uniform_waste_bm"
        )
    else:
        uniform_waste_bm = None

    mma_isa, _, _, _ = cap.mma_atom(dk)
    mixed_note: str = (
        f" (mixed {dk}/{w_dk} requires on-the-fly weight dequant)" if dk != w_dk else ""
    )
    isa_note: str = (
        f"Use {mma_isa} with TMA grouped tensor-map descriptors{mixed_note}"
        if cap.has_tma
        else f"Use {mma_isa} with device-side pointer/stride descriptor array (no TMA on {cap.arch}){mixed_note}"
    )

    report: dict[str, Any] = {
        "target": tgt_str,
        "op_family": "moe_grouped_gemm",
        "device": dev.name,
        "arch": cap.arch,
        "problem": {
            "num_experts": e_num,
            "active_experts": e_active,
            "total_tokens": t_tok,
            "top_k_experts": tk_e,
            "requested_assignments": t_tok * tk_e,
            "total_routed_assignments": n_assign,
            "hidden_dim": h_dim,
            "ffn_dim": f_dim,
            "gated_mlp": gated_b,
            "swiglu_activation_contract": (
                "fused_epilogue_paired_up_gate_layout(excludes_silu_alu,N*(2H+2F)_HBM;requires_paired_layout_when_BLOCK_N<2*F)"
                if gated_b
                else "two_proj_N*(2H+2F)_HBM"
            ),
            "strategy_dominance_caveat": (
                "Idealized resource lower bound without descriptor-setup or dynamic-scheduler overhead: "
                "for identical (BM, BN, BK), persistent_grouped_gemm <= padded_batched_gemm and <= per_expert_loop; "
                "at low skew, real padded batched GEMM can win if descriptor/dispatch overhead dominates."
            ),
            "dtype": dk,
            "weight_dtype": w_dk,
            "routing_source": routing_source,
            "skew_factor": skew_out,
        },
        "routing_stats": {
            "min_tokens_per_active_expert": min_m,
            "median_tokens_per_active_expert": round(median_m, 2),
            "mean_tokens_per_active_expert": round(mean_m, 2),
            "max_tokens_per_active_expert": max_m,
            "imbalance_max_over_mean_x": round(imbalance_ratio, 3),
            "uniform_bm_tile_waste_pct": round(uniform_waste_bm, 2)
            if uniform_waste_bm is not None
            else None,
        },
        "work_summary": {
            "W_useful_GFLOP": round(w_useful_flops / 1e9, 4),
            "active_weights_MB": round(weight_bytes_active / 1e6, 3),
            "Q_compulsory_MB": round(q_comp_bytes / 1e6, 3),
            "weights_fit_l2": bool(weight_bytes_active <= policy.weight_cache_fraction * l2_b),
            "T_abs_floor_us": round(t_lb_us, 3),
            "model_lower_bound_us": round(t_lb_us, 3),
        },
        "pipeline_isa_note": isa_note,
        "n_candidates_evaluated": attempted,
        "n_feasible": len(feasible),
        "rejection_histogram": rej_hist,
        "best_schedule": _strip_private(best) if best else None,
        "top_candidates": [_strip_private(c) for c in top_candidates],
        "strategy_comparison": strategy_comparison,
        "evidence": {
            "routing_histogram_flops_weight_bytes_padding_waste": "DERIVED",
            "cta_counts_smem": "DERIVED",
            "register_pressure_occupancy_latency": "ESTIMATED",
            "wall_clock_speedup": "UNMEASURED",
        },
    }
    return _assert_finite_json(report)
