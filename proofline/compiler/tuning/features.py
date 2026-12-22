"""Features for op_autoopt."""

from __future__ import annotations

import math
import numbers
from typing import Any, Mapping, Sequence

from proofline._native import launch
from proofline.compiler.forge.policy import TUNING
from proofline.hardware.arch_specs import compute_sm_occupancy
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


def _normalize_core_features(
    t_comp_raw: float,
    t_mem_raw: float,
    t_l2_raw: float,
    t_launch_us: float,
    predicted_wall_us: float,
) -> tuple[float, float, float, float]:
    """Scale `(t_comp, t_mem, t_l2)` uniformly so `max(t_comp, t_mem + t_l2) + t_launch == predicted_wall_us`."""
    wall = max(0.0, float(predicted_wall_us))
    tl = max(0.0, min(float(t_launch_us), wall))
    core_target = max(0.0, wall - tl)
    tc_r = max(0.0, float(t_comp_raw))
    tm_r = max(0.0, float(t_mem_raw))
    tl2_r = max(0.0, float(t_l2_raw))
    core_raw = max(tc_r, tm_r + tl2_r)
    if core_raw <= 1e-12:
        return (0.0, core_target, 0.0, tl)
    scale = core_target / core_raw
    return (tc_r * scale, tm_r * scale, tl2_r * scale, tl)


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
) -> tuple[float, float, float, float]:
    policy = TUNING["default"]
    reg_entries = {str(r["regime"]): r for r in lp.get("regimes", [])}
    reg_info = reg_entries.get(str(launch_mode))
    if reg_info is not None:
        t_launch = float(reg_info.get("launch_overhead_us", 0.0))
    else:
        t_launch = (float(dev.eager_tau) if "eager" in str(launch_mode) else float(dev.tau_graph)) * 1e6

    eff_dt = str(cfg.get("dtype") or dtype)
    bpe = float(dtype_bytes(eff_dt))
    bw = max(float(dev.BW), 1.0)
    l2_bw = (
        float(dev.l2_bw_gbs if dev.l2_bw_gbs is not None else (bw / 1e9) * policy.cache_bandwidth_factor)
        * 1e9
    )
    f_peak = max(float(dev.peak_flops(eff_dt, sparse_24=bool(cfg.get("sparse_24", False)))), 1.0)

    if fam in ("gemm", "fused_mlp"):
        m = int(spec["m"])
        n = int(spec["n"])
        k = int(spec["k"])
        batch = int(spec["batch"])
        mult = 2.0 if fam == "fused_mlp" else 1.0
        flops = mult * 2.0 * float(batch * m * n * k)
        t_comp_raw = (flops / f_peak) * 1e6
        dram_mib = bs.get("est_dram_traffic_mib")
        cold_bytes = mult * float(batch) * float(m * k + k * n + m * n) * bpe
        if isinstance(dram_mib, numbers.Real) and not isinstance(dram_mib, bool) and float(dram_mib) > 0.0:
            dram_bytes = float(dram_mib) * (1024.0**2)
        else:
            dram_bytes = cold_bytes
        bm = max(16, int(cfg.get("BLOCK_M") or bs.get("BLOCK_M", 128)))
        bn = max(16, int(cfg.get("BLOCK_N") or bs.get("BLOCK_N", 128)))
        tiles_m = max(1, math.ceil(m / bm))
        tiles_n = max(1, math.ceil(n / bn))
        naive_ab = mult * float(batch) * float(tiles_n * m * k + tiles_m * k * n) * bpe
        l2_reuse = float(bs.get("est_l2_reuse_ratio", 0.0) or 0.0)
        l2_bytes = max(0.0, naive_ab * l2_reuse) if l2_reuse > 0.0 else max(0.0, naive_ab - dram_bytes)
        t_mem_raw = (dram_bytes / bw) * 1e6
        t_l2_raw = (l2_bytes / max(l2_bw, 1.0)) * 1e6
        return _normalize_core_features(t_comp_raw, t_mem_raw, t_l2_raw, t_launch, predicted_wall_us)

    if fam == "attention":
        t_mma = float(bs.get("t_mma_us", 0.0) or 0.0)
        t_sfu = float(bs.get("t_sfu_exp2_us", 0.0) or 0.0)
        t_hbm = float(bs.get("t_hbm_us", 0.0) or 0.0)
        if t_mma <= 0.0 and t_hbm <= 0.0:
            batch = int(spec["batch"])
            hq = int(spec["num_q_heads"])
            hkv = int(spec["num_kv_heads"] or hq)
            q_len = int(spec["q_len"])
            kv_len = int(spec["kv_len"])
            hd = int(spec["head_dim"])
            t_mma = (4.0 * float(batch * hq * q_len * kv_len * hd) / f_peak) * 1e6
            t_hbm = (float(batch * (hq * q_len * 2 + hkv * kv_len * 2) * hd) * bpe / bw) * 1e6
        kv_bytes = float(int(spec["kv_len"]) * int(spec["head_dim"]) * 2) * bpe
        l2_frac = (
            policy.cache_resident_fraction
            if (dev.sram_bytes > 0.0 and kv_bytes <= dev.sram_bytes)
            else policy.cache_miss_fraction
        )
        return _normalize_core_features(t_mma + t_sfu, t_hbm, t_hbm * l2_frac, t_launch, predicted_wall_us)

    if fam == "moe":
        tokens = int(spec["total_tokens"])
        top_k = int(spec["top_k_experts"])
        num_e = int(spec["num_experts"])
        hd = int(spec["hidden_dim"])
        ffn = int(spec["ffn_dim"])
        active_e = min(num_e, max(1, int(round(num_e * (1.0 - (1.0 - top_k / float(num_e)) ** tokens)))))
        flops = 6.0 * float(tokens * top_k * hd * ffn)
        hbm_b = (3.0 * float(active_e * hd * ffn) + float(tokens * top_k) * float(2 * hd + 2 * ffn)) * bpe
        t_comp_raw = (flops / f_peak) * 1e6
        t_mem_raw = (hbm_b / bw) * 1e6
        l2_frac = (
            policy.expert_resident_fraction if bool(bs.get("weights_fit_l2")) else policy.cache_miss_fraction
        )
        return _normalize_core_features(
            t_comp_raw, t_mem_raw, t_mem_raw * l2_frac, t_launch, predicted_wall_us
        )

    # reduction / recurrent_megakernel
    rows = int(spec["num_rows"])
    hd = int(spec["hidden_dim"])
    steps = int(spec["recurrent_steps"]) if fam == "recurrent_megakernel" else 1
    elems = float(rows * hd * steps)
    f_fp32 = max(float(dev.peak_flops("fp32")), 1.0)
    f_sfu = max(float(dev.sfu_flops()), 1.0)
    t_comp_raw = (elems * 5.0 / f_fp32 + elems * 1.0 / f_sfu) * 1e6
    t_mem_raw = (elems * 2.0 * bpe / bw) * 1e6
    l2_frac = (
        policy.cache_resident_fraction
        if (bool(bs.get("second_pass_l2_resident_est")) or fam == "recurrent_megakernel")
        else policy.cache_miss_fraction
    )
    return _normalize_core_features(t_comp_raw, t_mem_raw, t_mem_raw * l2_frac, t_launch, predicted_wall_us)


def _decompose_generic_features(
    predicted_wall_us: float,
    dev: GPU,
    launch_mode: str,
) -> tuple[float, float, float, float]:
    policy = TUNING["default"]
    wall = max(0.0, float(predicted_wall_us))
    lm = str(launch_mode).lower()
    raw_launch = (float(dev.eager_tau) if "eager" in lm else float(dev.tau_graph)) * 1e6
    t_launch = min(raw_launch, wall * policy.generic_launch_cap)
    core = max(0.0, wall - t_launch)
    t_mem = core / (1.0 + policy.generic_l2_ratio)
    t_l2 = core - t_mem
    t_comp = core * policy.generic_compute_ratio
    return _normalize_core_features(t_comp, t_mem, t_l2, t_launch, wall)


def _estimate_neighbor_metrics(
    fam: str,
    spec: Mapping[str, Any],
    dev: GPU,
    cap: Any,
    dtype: str,
    bs: Mapping[str, Any],
    lp: Mapping[str, Any],
    nb_cfg: Mapping[str, Any],
    fallback_wall_us: float,
) -> tuple[float, float, int, tuple[float, float, float, float]]:
    """Compute physics-grounded `(pred_wall_us, smem_kb, est_regs, (tc, tm, tl2, tl))` for a neighbor config."""
    policy = TUNING["default"]
    eff_dt = str(nb_cfg.get("dtype") or dtype)
    bpe = float(dtype_bytes(eff_dt))
    launch_mode = str(nb_cfg.get("launch_mode") or lp.get("recommended_regime", "cuda_graph_capture"))
    reg_entries = {str(r["regime"]): r for r in lp.get("regimes", [])}
    t_launch = float(
        reg_entries[launch_mode]["launch_overhead_us"]
        if launch_mode in reg_entries
        else ((dev.eager_tau if "eager" in launch_mode else dev.tau_graph) * 1e6)
    )
    if bool(nb_cfg.get("persistent", False)):
        t_launch *= policy.persistent_launch_factor

    if fam in ("gemm", "fused_mlp"):
        m = int(spec["m"])
        n = int(spec["n"])
        k = int(spec["k"])
        batch = int(spec["batch"])
        mult = 2.0 if fam == "fused_mlp" else 1.0
        bm = max(16, int(nb_cfg.get("BLOCK_M") or bs.get("BLOCK_M", 128)))
        bn = max(16, int(nb_cfg.get("BLOCK_N") or bs.get("BLOCK_N", 128)))
        bk = max(16, int(nb_cfg.get("BLOCK_K") or bs.get("BLOCK_K", 32)))
        ns = max(1, int(nb_cfg.get("num_stages") or bs.get("num_stages", 2)))
        nw = max(1, int(nb_cfg.get("num_warps") or bs.get("num_warps", 4)))
        sk = max(1, int(nb_cfg.get("split_k") or bs.get("split_k", 1)))
        pers = bool(nb_cfg.get("persistent", False))
        fp32_acc = bool(nb_cfg.get("fp32_accum", True))

        smem_kb = round(((bm * bk + bn * bk) * bpe * ns) / 1024.0, 2)
        acc_elems = float(bm * bn) / float(max(1, nw * int(cap.warp_size)))
        raw_regs = max(32, int(math.ceil(acc_elems * (1.0 if fp32_acc else 0.5) + policy.register_overhead)))
        max_r = int(nb_cfg.get("max_regs_per_thread") or cap.max_regs_per_thread_hw)
        est_regs = min(int(cap.max_regs_per_thread_hw), max(32, min(max_r, raw_regs)))

        res_ctas = 1
        if cap.occupancy_model_supported:
            threads_cta = min(int(cap.max_threads_per_cta), nw * int(cap.warp_size))
            occ = compute_sm_occupancy(est_regs, threads_cta, smem_kb * 1024.0, dev)
            res_ctas = int(occ.get("resident_ctas_per_sm") or 0)

        wave_cap: int = max(1, int(dev.sm_count) * max(1, res_ctas))
        f_peak: float = max(
            float(dev.peak_flops(eff_dt, sparse_24=bool(nb_cfg.get("sparse_24", False)))), 1.0
        )
        bw: float = max(float(dev.BW), 1.0)
        l2_bw: float = (
            dev.l2_bw_gbs * 1e9 if dev.l2_bw_gbs is not None else bw * policy.cache_bandwidth_factor
        )
        spill: float = policy.spill_penalty if raw_regs > max_r + policy.spill_allowance else 0.0
        pipeline: float = policy.pipeline_penalties[ns - 1] if ns <= len(policy.pipeline_penalties) else 0.0
        features: tuple[float, float, float, float] = launch.neighbor(
            (m, n, k, batch, mult, bpe),
            (f_peak, bw, max(1.0, l2_bw), dev.sram_bytes, dev.tau_graph * 1e6),
            (bm, bn, sk, wave_cap, t_launch),
            (
                policy.wave_efficiency_floor,
                policy.persistent_wave_recovery if pers else 0.0,
                1.0 + spill,
                policy.cache_hit_limit,
                policy.persistent_hit_factor if pers else 1.0,
                1.0 + pipeline,
            ),
        )
        tc, tm, tl2, tl = features
        return round(max(tc, tm + tl2) + tl, 4), smem_kb, est_regs, features

    # Non-GEMM families: adjust from scaffold baseline
    smem_kb = round(float(bs.get("staged_smem_kb", bs.get("smem_kb", 16.0))), 2)
    max_r = int(nb_cfg.get("max_regs_per_thread") or bs.get("est_regs_per_thread", 64))
    est_regs = min(int(cap.max_regs_per_thread_hw), max(32, max_r))
    feats = _decompose_family_features(fam, spec, dev, eff_dt, bs, lp, launch_mode, fallback_wall_us, nb_cfg)
    tc, tm, tl2, tl = feats
    if bool(nb_cfg.get("persistent", False)):
        tl *= policy.persistent_launch_factor
    if bool(nb_cfg.get("fast_math_sfu", False)):
        tc *= policy.fast_math_factor
    pred_wall = round(max(tc, tm + tl2) + tl, 4)
    return pred_wall, smem_kb, est_regs, (tc, tm, tl2, tl)
