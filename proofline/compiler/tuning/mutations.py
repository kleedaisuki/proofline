"""Mutations for op_autoopt."""

from __future__ import annotations

import copy
from typing import Any, Mapping

from proofline.compiler.kernel_forge import forge_iterate
from proofline.compiler.tuning.features import (
    _attach_physical_features,
    _decompose_family_features,
    _decompose_generic_features,
)
from proofline.compiler.tuning.overrides import _synthesize_scaffold_with_overrides
from proofline.compiler.tuning.search import (
    _SCAFFOLD_KWARGS,
    _config_signature,
    _resolve_gpu,
    _resolve_spec,
    _step_down_reg_cliff,
)
from proofline.config import effective_settings
from proofline.hardware.arch_specs import get_arch_capability
from proofline.hardware.devices import GPU


def mutate_kernel_from_evidence(
    spec: Mapping[str, Any],
    current_config: Mapping[str, Any],
    gpu: str | GPU | None = None,
    *,
    dtype: str | None = None,
    floor_us: float | None = None,
    measured_us: float | None = None,
    ptx_source: str | None = None,
    ptxas_log: str | None = None,
    sass_dump: str | None = None,
    ncu_csv: str | None = None,
    error_report: Mapping[str, Any] | None = None,
    bench_report: Mapping[str, Any] | None = None,
    schedule_hint: Mapping[str, Any] | None = None,
    target_efficiency: float | None = None,
) -> dict[str, Any]:
    """Map hardware/correctness evidence via `forge_iterate` into concrete mutated configs & runnable code."""
    options: dict[str, Any] = effective_settings("autoopt")
    gpu = options["gpu"] if gpu is None else gpu
    dtype = options["dtype"] if dtype is None else dtype
    floor_us = options["floor_us"] if floor_us is None else floor_us
    target_efficiency = options["target_eff"] if target_efficiency is None else target_efficiency
    dev = _resolve_gpu(gpu)
    cap = get_arch_capability(dev)
    cur_cfg = dict(current_config)
    forge: dict[str, Any] = effective_settings("forge")
    spec = _resolve_spec(spec)
    cur_launch = str(cur_cfg.get("launch_mode", forge["launch_mode"]))
    mode = str(spec.get("mode", "family")).strip().lower()
    fam = str(spec.get("family", options["family"])).strip().lower()

    it = forge_iterate(
        max(float(floor_us), 1e-4),
        dev,
        measured_us=measured_us,
        current_launch_mode=cur_launch,
        num_kernels_in_chain=int(spec.get("recurrent_steps", spec.get("num_kernels_in_chain", forge["kernels"]))),
        static_shapes=bool(spec.get("static_shapes", True)),
        homogeneous_batch_launches=(fam == "moe"),
        can_fuse_megakernel=(fam in ("reduction", "recurrent_megakernel")),
        target_efficiency=target_efficiency,
        ptx_source=ptx_source,
        ptxas_log=ptxas_log,
        ncu_csv=ncu_csv,
        sass_dump=sass_dump,
        error_report=error_report,
        bench_report=bench_report,
        schedule_hint=schedule_hint,
    )

    mutated_cfg = copy.deepcopy(cur_cfg)
    applied_changes: list[str] = []

    for m in it["mutations"]:
        mid = str(m["mutation_id"])
        if mid.startswith("FIX_NUMERICS_") or mid == "RUN_LOCATE_ERROR":
            mutated_cfg["fp32_accum"] = True
            mutated_cfg["allow_tf32"] = False
            if "RACE" in mid or "NONDETERMINISM" in mid:
                mutated_cfg["split_k"] = 1
                applied_changes.append("disabled split_k atomics for determinism + enforced FP32 accum")
            else:
                applied_changes.append("enforced fp32_accum=True & allow_tf32=False (IEEE dot)")
        elif mid.startswith("UPGRADE_LAUNCH_"):
            rec_mode = str(it["launch_plan"]["recommended_regime"])
            mutated_cfg["launch_mode"] = rec_mode
            if rec_mode in ("persistent_megakernel", "grouped_single_launch"):
                mutated_cfg["persistent"] = True
            applied_changes.append(f"upgraded launch_mode {cur_launch} -> {rec_mode}")
        elif mid in ("ELIMINATE_PTXAS_REG_SPILL", "ELIMINATE_SASS_LDL_STL"):
            old_r = int(mutated_cfg.get("max_regs_per_thread", 128))
            new_r = _step_down_reg_cliff(old_r)
            mutated_cfg["max_regs_per_thread"] = new_r
            old_st = int(mutated_cfg.get("num_stages", 3))
            mutated_cfg["num_stages"] = max(1, old_st - 1)
            if isinstance(mutated_cfg.get("BLOCK_M"), int) and mutated_cfg["BLOCK_M"] > 32:
                mutated_cfg["BLOCK_M"] = max(32, mutated_cfg["BLOCK_M"] // 2)
            applied_changes.append(f"capped max_regs {old_r}->{new_r} and num_stages {old_st}->{mutated_cfg['num_stages']} to eliminate register spill")
        elif mid == "APPLY_SMEM_XOR_SWIZZLE":
            mutated_cfg["swizzle_xor"] = True
            applied_changes.append("enabled CuTe XOR SMEM swizzle / +8 bank padding")
        elif mid == "HIDE_HBM_LATENCY_PIPELINE":
            old_st = int(mutated_cfg.get("num_stages", 2))
            mutated_cfg["num_stages"] = min(5, old_st + 1)
            applied_changes.append(f"increased async pipeline depth num_stages {old_st}->{mutated_cfg['num_stages']}")
        elif mid == "FIX_SM_WAVE_TAIL":
            old_sk = int(mutated_cfg.get("split_k", 1))
            mutated_cfg["split_k"] = min(8, max(2, old_sk * 2))
            applied_changes.append(f"increased split_k {old_sk}->{mutated_cfg['split_k']} to fill SM waves")
        elif mid == "VECTORIZE_128B_LOADS":
            mutated_cfg["vectorize_128b"] = True
            applied_changes.append("enforced 16B-aligned contiguous inner-dim loads (LDG.E.128)")
        elif mid == "CROSS_REG_OCCUPANCY_CLIFF":
            old_r = int(mutated_cfg.get("max_regs_per_thread", 128))
            new_r = _step_down_reg_cliff(old_r)
            mutated_cfg["max_regs_per_thread"] = new_r
            applied_changes.append(f"crossed register occupancy cliff max_regs {old_r}->{new_r}")
        elif mid == "FIX_WARP_COALESCING":
            mutated_cfg["coalesced_transpose"] = True
            applied_changes.append("enabled 32B warp-coalesced inner-dim access / transposed staging")
        elif mid == "REDUCE_MIO_SFU_PRESSURE":
            mutated_cfg["fast_math_sfu"] = True
            applied_changes.append("replaced slow libm exp/rsqrt with fast-math SFU / exp2 approximations")

    # Re-synthesize executable scaffold when mode=='family' and changes were made
    mutated_code: str | None = None
    mutated_pred_us = float(it["launch_plan"]["recommended_wall_us"])
    mutated_smem_kb: float | None = None
    mutated_regs: int | None = None
    mutated_feats: tuple[float, float, float, float] | None = None
    if mode == "family" and applied_changes:
        shape_kw = {k: v for k, v in spec.items() if k in _SCAFFOLD_KWARGS}
        max_r = min(cap.max_regs_per_thread_hw, max(16, int(mutated_cfg.get("max_regs_per_thread", 128))))
        eff_dt = str(mutated_cfg.get("dtype") or dtype)
        eff_backend = str(mutated_cfg.get("backend", "triton")) if mutated_cfg.get("backend") in ("triton", "cuda") else "triton"
        sc_m = _synthesize_scaffold_with_overrides(
            fam,
            dev,
            dtype=eff_dt,
            backend=eff_backend,
            include_launch_wrapper=True,
            max_regs_per_thread=max_r,
            config_overrides=mutated_cfg,
            fallback_dtype=dtype,
            **shape_kw,
        )
        mutated_code = sc_m["code"]
        bs_m = sc_m["schedule_summary"]
        lp_m = sc_m["launch_plan"]
        mutated_pred_us = float(lp_m["recommended_wall_us"])
        mutated_smem_kb = round(float(bs_m.get("staged_smem_kb", bs_m.get("smem_kb", 16.0))), 2)
        mutated_regs = min(max_r, int(bs_m.get("est_regs_per_thread", max_r)))
        m_launch = str(mutated_cfg.get("launch_mode") or lp_m["recommended_regime"])
        mutated_feats = _decompose_family_features(fam, spec, dev, eff_dt, bs_m, lp_m, m_launch, mutated_pred_us, mutated_cfg)

    res: dict[str, Any] = {
        "kind": "operator_evidence_mutation",
        "verdict": it["verdict"],
        "should_stop": bool(it["should_stop"]),
        "forge_iteration": it,
        "previous_config": cur_cfg,
        "mutated_config": mutated_cfg,
        "config_signature": _config_signature(mutated_cfg),
        "applied_changes": applied_changes,
        "predicted_wall_us": round(mutated_pred_us, 4),
        "code": mutated_code,
    }
    if mutated_smem_kb is not None:
        res["smem_kb"] = mutated_smem_kb
    if mutated_regs is not None:
        res["regs_per_thread"] = mutated_regs
    if mutated_feats is not None:
        _attach_physical_features(res, *mutated_feats)
    else:
        _attach_physical_features(
            res,
            *_decompose_generic_features(
                mutated_pred_us,
                dev,
                str(mutated_cfg.get("launch_mode", cur_launch)),
            ),
        )
    return res
