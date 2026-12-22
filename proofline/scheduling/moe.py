"""Compare grouped, padded and independent expert schedules."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from proofline._native import moe_search, nongemm, occupancy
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
    _assert_finite_json,
    _cached_plan,
    _require_bool,
    _require_str,
    _safe_float,
    _safe_int_ratio,
    _validate_device_numbers,
)
from proofline.scheduling.nongemm_policy import MoE, resolve_policy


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

    n_up: int = (2 * f_dim) if gated_b else f_dim
    n_down: int = h_dim
    machine: nongemm.Machine = nongemm.Machine(f_tc, _f_fp32, _f_sfu, bw, tau_g_s, n_sm)
    bm_opts, bn_opts, bk_opts = policy.block_m, policy.block_n, policy.block_k
    warp_opts: tuple[int, ...] = policy.warps
    stage_opts: tuple[int, ...] = (
        policy.async_stages if (cap.has_cp_async or cap.has_tma) else policy.sync_stages
    )
    resources: tuple[str, ...] = (
        "weight_and_act_hbm_bandwidth",
        "tensor_core_compute",
        "launch_overhead",
    )

    plan: moe_search.Plan = moe_search.search(
        moe_search.Search(
            machine,
            limits,
            bm_opts,
            bn_opts,
            bk_opts,
            warp_opts,
            stage_opts,
            min(policy.register_reserve, 512),
            min(max_regs_i, cap.max_regs_per_thread_hw),
            b_act,
            b_w,
        ),
        h_dim,
        f_dim,
        gated_b,
        counts_t,
        min(top_k_i, 3 * len(bm_opts) * len(bn_opts)),
    )
    names: tuple[str, ...] = ("persistent_grouped_gemm", "padded_batched_gemm", "per_expert_loop")

    # Exact output counts are useful even when they exceed 64 bits. Only
    # expand displayed shapes; candidates sharing M reuse the same row count.
    blocks: dict[int, tuple[int, int]] = {}

    def render(c: moe_search.Choice) -> dict[str, Any]:
        if c.block_m not in blocks:
            blocks[c.block_m] = (
                sum(_ceil_div(v, c.block_m) for v in active_counts),
                e_active * _ceil_div(max_m, c.block_m),
            )
        grouped, padded = blocks[c.block_m]
        rows: int = padded if c.strategy == 1 else grouped
        columns: int = _ceil_div(n_up, c.block_n) + _ceil_div(n_down, c.block_n)
        paired: bool = gated_b and c.block_n < n_up
        return {
            "schedule_kind": names[c.strategy],
            "BLOCK_M": c.block_m,
            "BLOCK_N": c.block_n,
            "BLOCK_K": c.block_k,
            "num_warps": c.warps,
            "num_stages": c.stages,
            "kernel_launches": 2 * e_active if c.strategy == 2 else 2,
            "total_tiles": rows * columns,
            "wave_efficiency": round(c.efficiency, 4),
            "padding_waste_pct": round(c.waste, 2),
            "staged_smem_kb": round(c.smem_bytes / 1024.0, 2),
            "smem_limit_per_cta_kb": round(cap.max_smem_per_cta_kb, 1),
            "est_regs_per_thread": c.registers,
            "occupancy_pct": round(c.occupancy_pct, 1) if cap.occupancy_model_supported else None,
            "active_ctas_per_sm": c.resident if cap.occupancy_model_supported else None,
            "requires_paired_up_gate_layout": paired,
            "contiguous_up_gate_layout_compatible": not paired,
            "est_effective_us": round(c.seconds * 1e6, 3),
            "binding": resources[c.binding],
        }

    rej_hist: dict[str, int] = {
        reason: count
        for reason, count in (
            ("register_cap_exceeded", plan.register_rejections),
            ("smem_cap_exceeded", plan.shared_rejections),
            ("occupancy_infeasible", plan.residency_rejections),
        )
        if count
    }
    top_candidates: list[dict[str, Any]] = [render(c) for c in plan.choices]
    strategy_comparison: dict[str, dict[str, Any] | None] = {
        name: render(c) if c is not None else None
        for name, c in zip(names, plan.best_by_strategy, strict=True)
    }
    best: dict[str, Any] | None = top_candidates[0] if top_candidates else None
    t_lb_us: float = plan.floor_seconds * 1e6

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
            "W_useful_GFLOP": round(plan.useful_flops / 1e9, 4),
            "active_weights_MB": round(plan.weight_bytes / 1e6, 3),
            "Q_compulsory_MB": round(plan.compulsory_bytes / 1e6, 3),
            "weights_fit_l2": bool(plan.weight_bytes <= policy.weight_cache_fraction * l2_b),
            "T_abs_floor_us": round(t_lb_us, 3),
            "model_lower_bound_us": round(t_lb_us, 3),
        },
        "pipeline_isa_note": isa_note,
        "n_candidates_evaluated": plan.attempted,
        "n_feasible": plan.feasible,
        "rejection_histogram": rej_hist,
        "best_schedule": dict(best) if best else None,
        "top_candidates": top_candidates,
        "strategy_comparison": strategy_comparison,
        "evidence": {
            "routing_histogram_flops_weight_bytes_padding_waste": "DERIVED",
            "cta_counts_smem": "DERIVED",
            "register_pressure_occupancy_latency": "ESTIMATED",
            "wall_clock_speedup": "UNMEASURED",
        },
    }
    return _assert_finite_json(report)
