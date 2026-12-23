"""Features for op_autoopt."""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from typing import Any

from proofline._native import timing_features as timing
from proofline.compiler.forge.policy import TUNING, Tuning
from proofline.hardware.arch_specs import ArchCapability, _occupancy_limits
from proofline.hardware.devices import GPU, dtype_bytes


def _extract_physical_features(
    obj: Mapping[str, Any] | Sequence[float],
) -> tuple[float, float, float, float] | None:
    """Extract `(t_compute_us, t_memory_us, t_l2_us, t_launch_us)` from a candidate/trial mapping or 4-sequence."""
    if isinstance(obj, Mapping):
        src: Mapping[str, Any] = obj
        pf = obj.get("physical_features")
        if isinstance(pf, Mapping):
            src = pf
        elif isinstance(obj.get("features"), Mapping):
            src = obj["features"]
        vals: list[float] = []
        for aliases in (
            ("t_compute_us", "t_compute", "t_comp"),
            ("t_memory_us", "t_memory", "t_mem"),
            ("t_l2_us", "t_l2"),
            ("t_launch_us", "t_launch"),
        ):
            found: float | None = None
            for k in aliases:
                if k in src and src[k] is not None:
                    v = src[k]
                    if isinstance(v, bool) or not isinstance(v, numbers.Real):
                        return None
                    fv = float(v)
                    if not math.isfinite(fv) or fv < 0.0:
                        return None
                    found = fv
                    break
            if found is None:
                return None
            vals.append(found)
        return (vals[0], vals[1], vals[2], vals[3])
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)) and len(obj) == 4:
        out: list[float] = []
        for v in obj:
            if isinstance(v, bool) or not isinstance(v, numbers.Real):
                return None
            fv = float(v)
            if not math.isfinite(fv) or fv < 0.0:
                return None
            out.append(fv)
        return (out[0], out[1], out[2], out[3])
    return None


def _attach_physical_features(
    cand: dict[str, Any],
    t_compute_us: float,
    t_memory_us: float,
    t_l2_us: float,
    t_launch_us: float,
) -> None:
    tc = round(max(0.0, float(t_compute_us)), 4)
    tm = round(max(0.0, float(t_memory_us)), 4)
    tl2 = round(max(0.0, float(t_l2_us)), 4)
    tl = round(max(0.0, float(t_launch_us)), 4)
    cand["t_compute_us"] = tc
    cand["t_memory_us"] = tm
    cand["t_l2_us"] = tl2
    cand["t_launch_us"] = tl
    cand["physical_features"] = {
        "t_compute_us": tc,
        "t_memory_us": tm,
        "t_l2_us": tl2,
        "t_launch_us": tl,
    }


_Features = tuple[float, float, float, float]
_Matrix = tuple[float, float, float, float, float, float]
_Machine = tuple[float, float, float, float, float]


def _normalize_core_features(
    t_comp_raw: float,
    t_mem_raw: float,
    t_l2_raw: float,
    t_launch_us: float,
    predicted_wall_us: float,
) -> _Features:
    return timing.normalize((t_comp_raw, t_mem_raw, t_l2_raw, t_launch_us), predicted_wall_us)


def _dispatch_us(dev: GPU, mode: str, plan: Mapping[str, Any]) -> float:
    entries: dict[str, Any] = {str(r["regime"]): r for r in plan.get("regimes", [])}
    if mode in entries:
        return float(entries[mode].get("launch_overhead_us", 0.0))
    return (dev.eager_tau if "eager" in mode else dev.tau_graph) * 1e6


def _product(
    fam: str,
    spec: Mapping[str, Any],
    dev: GPU,
    rates: tuple[float, float, float],
    policy: Tuning,
) -> tuple[_Matrix, _Machine]:
    peak, bandwidth, element_bytes = rates
    cache_bandwidth: float = (
        dev.l2_bw_gbs * 1e9
        if dev.l2_bw_gbs is not None
        else bandwidth * policy.cache_bandwidth_factor
    )
    return (
        (
            int(spec["m"]),
            int(spec["n"]),
            int(spec["k"]),
            int(spec["batch"]),
            2.0 if fam == "fused_mlp" else 1.0,
            element_bytes,
        ),
        (peak, bandwidth, max(cache_bandwidth, 1.0), dev.sram_bytes, dev.tau_graph * 1e6),
    )


def _rates(dev: GPU, dtype: str, config: Mapping[str, Any]) -> tuple[float, float, float]:
    peak: float = dev.peak_flops(dtype, sparse_24=bool(config.get("sparse_24", False)))
    return (max(float(peak), 1.0), max(float(dev.BW), 1.0), float(dtype_bytes(dtype)))


def _knob(cfg: Mapping[str, Any], schedule: Mapping[str, Any], key: str, default: int) -> int:
    minimum: int = 16 if key.startswith("BLOCK_") else 1
    return max(minimum, int(cfg.get(key) or schedule.get(key, default)))


def _decompose_family_features(
    fam: str,
    spec: Mapping[str, Any],
    dev: GPU,
    dtype: str,
    bs: Mapping[str, Any],
    lp: Mapping[str, Any],
    launch_mode: str,
    predicted_wall_us: float,
    cfg: Mapping[str, Any],
) -> _Features:
    """Bind captured shape, schedule and policy facts to a native family model."""
    policy: Tuning = TUNING["default"]
    budget: tuple[float, float] = (_dispatch_us(dev, launch_mode, lp), predicted_wall_us)
    rates: tuple[float, float, float] = _rates(dev, str(cfg.get("dtype") or dtype), cfg)

    if fam in ("gemm", "fused_mlp"):
        product, machine = _product(fam, spec, dev, rates, policy)
        traffic_mib: Any = bs.get("est_dram_traffic_mib")
        dram: float = (
            float(traffic_mib) * 1024**2
            if isinstance(traffic_mib, numbers.Real) and not isinstance(traffic_mib, bool)
            else 0.0
        )
        return timing.matrix(
            budget,
            product,
            machine,
            (
                _knob(cfg, bs, "BLOCK_M", 128),
                _knob(cfg, bs, "BLOCK_N", 128),
                dram,
                float(bs.get("est_l2_reuse_ratio") or 0.0),
            ),
        )

    if fam == "attention":
        return timing.attention(
            budget,
            rates,
            (
                int(spec["batch"]),
                int(spec["num_q_heads"]),
                int(spec["num_kv_heads"] or spec["num_q_heads"]),
                int(spec["q_len"]),
                int(spec["kv_len"]),
                int(spec["head_dim"]),
            ),
            (
                float(bs.get("t_mma_us") or 0.0),
                float(bs.get("t_sfu_exp2_us") or 0.0),
                float(bs.get("t_hbm_us") or 0.0),
            ),
            (policy.cache_resident_fraction, policy.cache_miss_fraction),
            dev.sram_bytes,
        )

    if fam == "moe":
        return timing.experts(
            budget,
            rates,
            (
                int(spec["total_tokens"]),
                int(spec["top_k_experts"]),
                int(spec["num_experts"]),
                int(spec["hidden_dim"]),
                int(spec["ffn_dim"]),
            ),
            policy.expert_resident_fraction
            if bs.get("weights_fit_l2")
            else policy.cache_miss_fraction,
        )

    recurrent: bool = fam == "recurrent_megakernel"
    cached: bool = recurrent or bool(bs.get("second_pass_l2_resident_est"))
    return timing.reduction(
        budget,
        (max(dev.peak_flops("fp32"), 1.0), rates[1], rates[2]),
        (
            int(spec["num_rows"]),
            int(spec["hidden_dim"]),
            int(spec["recurrent_steps"]) if recurrent else 1,
            max(dev.sfu_flops(), 1.0),
        ),
        policy.cache_resident_fraction if cached else policy.cache_miss_fraction,
    )


def _decompose_generic_features(
    predicted_wall_us: float,
    dev: GPU,
    launch_mode: str,
) -> _Features:
    policy: Tuning = TUNING["default"]
    return timing.generic(
        (_dispatch_us(dev, launch_mode.lower(), {}), predicted_wall_us),
        policy.generic_launch_cap,
        policy.generic_compute_ratio,
        policy.generic_l2_ratio,
    )


def _estimate_neighbor_metrics(
    fam: str,
    spec: Mapping[str, Any],
    dev: GPU,
    cap: ArchCapability,
    dtype: str,
    bs: Mapping[str, Any],
    lp: Mapping[str, Any],
    nb_cfg: Mapping[str, Any],
    fallback_wall_us: float,
) -> tuple[float, float, int, _Features]:
    policy: Tuning = TUNING["default"]
    eff_dt: str = str(nb_cfg.get("dtype") or dtype)
    launch_mode: str = str(
        nb_cfg.get("launch_mode") or lp.get("recommended_regime", "cuda_graph_capture")
    )
    persistent: bool = bool(nb_cfg.get("persistent"))
    launch_scale: float = policy.persistent_launch_factor if persistent else 1.0
    if fam in ("gemm", "fused_mlp"):
        product, machine = _product(fam, spec, dev, _rates(dev, eff_dt, nb_cfg), policy)
        wall, shared, registers, features = timing.neighbor(
            product,
            machine,
            _occupancy_limits(dev),
            dev.sm_count,
            _dispatch_us(dev, launch_mode, lp) * launch_scale,
            (
                _knob(nb_cfg, bs, "BLOCK_M", 128),
                _knob(nb_cfg, bs, "BLOCK_N", 128),
                _knob(nb_cfg, bs, "BLOCK_K", 32),
                _knob(nb_cfg, bs, "num_stages", 2),
                _knob(nb_cfg, bs, "num_warps", 4),
                _knob(nb_cfg, bs, "split_k", 1),
                int(nb_cfg.get("max_regs_per_thread") or cap.max_regs_per_thread_hw),
                bool(nb_cfg.get("fp32_accum", True)),
            ),
            (
                policy.register_overhead,
                policy.spill_allowance,
                1.0 + policy.spill_penalty,
                policy.wave_efficiency_floor,
                policy.persistent_wave_recovery if persistent else 0.0,
                policy.cache_hit_limit,
                policy.persistent_hit_factor if persistent else 1.0,
            ),
            policy.pipeline_penalties,
        )
        return round(wall, 4), shared, registers, features

    smem_kb: float = round(float(bs.get("staged_smem_kb", bs.get("smem_kb", 16.0))), 2)
    max_r: int = int(nb_cfg.get("max_regs_per_thread") or bs.get("est_regs_per_thread", 64))
    est_regs: int = min(int(cap.max_regs_per_thread_hw), max(32, max_r))
    tc, tm, tl2, tl = _decompose_family_features(
        fam, spec, dev, eff_dt, bs, lp, launch_mode, fallback_wall_us, nb_cfg
    )
    if nb_cfg.get("fast_math_sfu"):
        tc *= policy.fast_math_factor
    tl *= launch_scale
    return round(max(tc, tm + tl2) + tl, 4), smem_kb, est_regs, (tc, tm, tl2, tl)
