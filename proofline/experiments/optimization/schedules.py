"""Schedule selectors and hardware feasibility checks."""

from __future__ import annotations

import json
import math
from typing import Any, Mapping, SupportsFloat, SupportsIndex

from proofline._native import hardware
from proofline._utils import opt_finite_nonneg as _opt_finite_nonneg
from proofline._utils import strict_bool as _strict_bool
from proofline.config import settings
from proofline.experiments.optimization.runtime import (
    _normalize_bound_label,
    _sanitize_json,
    _strict_int,
    as_mapping,
    option_values,
)
from proofline.hardware.arch_specs import compute_sm_occupancy, get_arch_capability
from proofline.hardware.devices import GPU, _dtype_key, dtype_bytes
from proofline.scheduling.non_gemm_solvers import (
    solve_attention_schedule,
    solve_fused_reduction_schedule,
    solve_moe_grouped_gemm_schedule,
)
from proofline.scheduling.schedule_solver import solve_gemm_schedule

_VALID_SCHEDULE_CANDIDATE_KINDS = frozenset({"gemm", "attention", "reduction", "moe", "triton_config"})
_MIB_TO_MB = (1024.0 ** 2) / 1e6
_SOLVER_CONTROL_CFG_KEYS = frozenset(
    {
        "max_regs_per_thread",
        "allow_split_k",
        "allow_stream_k",
        "allow_warp_spec",
        "epilogue_ops",
        "mla_kv_lora_rank",
        "mla_rope_dim",
        "paged_kv_block_size",
        "kv_dtype",
        "v_head_dim",
        "skew_factor",
        "gated_mlp",
        "routing_counts",
        "weight_dtype",
        "op_kind",
    }
)
_CFG_SELECTOR_ALIASES = {
    "BLOCK_SIZE_M": ("BLOCK_SIZE_M", "BLOCK_M"),
    "BLOCK_M": ("BLOCK_M", "BLOCK_SIZE_M"),
    "BLOCK_SIZE_N": ("BLOCK_SIZE_N", "BLOCK_N"),
    "BLOCK_N": ("BLOCK_N", "BLOCK_SIZE_N"),
    "BLOCK_SIZE_K": ("BLOCK_SIZE_K", "BLOCK_K"),
    "BLOCK_K": ("BLOCK_K", "BLOCK_SIZE_K"),
    "SPLIT_K": ("SPLIT_K", "split_k"),
    "split_k": ("split_k", "SPLIT_K"),
}


def _optional_dim(value: object, key: str) -> int | None:
    return None if value is None else _strict_int(value, key, min_val=1)


def _routing_counts(value: object) -> tuple[int, ...] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)):
        raise ValueError("routing_counts must be a sequence of non-negative integers, not str/bytes")
    return tuple(
        _strict_int(count, f"routing_counts[{i}]", min_val=0)
        for i, count in enumerate(option_values(value, "routing_counts"))
    )


def _skew_factor(value: object) -> float:
    if isinstance(value, (str, bytes, bytearray, memoryview, SupportsFloat, SupportsIndex)):
        return float(value)
    raise ValueError(f"skew_factor must be numeric, got {value!r}")


def _schedule_matches_selector(sched: Mapping[str, Any], selectors: Mapping[str, Any]) -> bool:
    tc: Mapping[str, object] = as_mapping(sched.get("triton_config"))
    for sk, sval in selectors.items():
        aliases = _CFG_SELECTOR_ALIASES.get(sk, (sk,))
        found = False
        matched = False
        for ak in aliases:
            if ak in sched:
                found = True
                matched = sched[ak] == sval or str(sched[ak]).strip().lower() == str(sval).strip().lower()
                break
            if ak in tc:
                found = True
                matched = tc[ak] == sval or str(tc[ak]).strip().lower() == str(sval).strip().lower()
                break
        if not found or not matched:
            return False
    return True


def _extract_schedule_ws_mb(best: Mapping[str, Any]) -> float | None:
    for mib_key in ("stream_k_workspace_mib", "split_k_workspace_mib", "split_kv_workspace_mib"):
        if best.get(mib_key) is not None:
            v_mib = _opt_finite_nonneg(best.get(mib_key))
            if v_mib is None:
                return None
            return v_mib * _MIB_TO_MB
    if best.get("workspace_mb") is not None:
        v_mb = _opt_finite_nonneg(best.get("workspace_mb"))
        if v_mb is None:
            return None
        return v_mb
    for sk_k in ("split_k", "split_kv", "split_row"):
        if best.get(sk_k) is not None:
            sk_num = _opt_finite_nonneg(best.get(sk_k))
            if sk_num is None or sk_num > 1.0:
                return None
    skind = str(best.get("schedule_kind") or "").lower()
    if any(tok in skind for tok in ("split_k", "split_kv", "stream_k", "stream-k")):
        return None
    return 0.0


def _evaluate_schedule_candidate(
    cand: Mapping[str, Any],
    gpu: GPU,
    dtype: str,
    *,
    max_regs_per_thread: int,
    memory_budget_mb: float | None,
) -> dict[str, Any]:
    kind = str(cand.get("kind") or "").strip().lower()
    if kind not in _VALID_SCHEDULE_CANDIDATE_KINDS:
        raise ValueError(f"Unsupported schedule candidate kind={kind!r}; expected one of {sorted(_VALID_SCHEDULE_CANDIDATE_KINDS)}")
    prob = cand.get("problem")
    if not isinstance(prob, Mapping):
        raise ValueError(f"Schedule candidate {cand.get('id')!r} requires a 'problem' dict")
    cfg: Mapping[str, object] = as_mapping(cand.get("config"))
    dimensions: Mapping[str, Any] = settings("optimization_shapes")[kind]
    tiles: Mapping[str, Any] = settings("optimization_tiles")
    cap = get_arch_capability(gpu)
    b_elem = float(dtype_bytes(dtype))
    cand_max_regs = _strict_int(cfg.get("max_regs_per_thread", max_regs_per_thread), "max_regs_per_thread", min_val=1, max_val=255)
    hw_reg_cap = int(cap.max_regs_per_thread_hw)
    eff_reg_cap = min(cand_max_regs, max_regs_per_thread, hw_reg_cap)
    smem_limit_bytes = int(round(float(cap.max_smem_per_cta_kb) * 1024.0))

    if kind in ("triton_config", "gemm"):
        raw_wd_eval = cfg.get("weight_dtype") if cfg.get("weight_dtype") is not None else prob.get("weight_dtype")
        if raw_wd_eval is not None:
            wd_norm = _dtype_key(raw_wd_eval)
            act_norm = _dtype_key(dtype)
            if wd_norm != act_norm:
                return {
                    "feasible": False,
                    "prune_reason": "PRUNED_UNSUPPORTED_MIXED_WEIGHT_DTYPE",
                    "prune_detail": (
                        f"{kind} schedule solver does not model mixed weight_dtype={wd_norm!r} != "
                        f"activation dtype={act_norm!r}; supply homogeneous dtype or evaluate empirically."
                    ),
                    "est_latency_us": None,
                    "est_mem_mb": None,
                    "binding": "unsupported_mixed_dtype",
                }

    if kind == "triton_config":
        raw_epi_tr = cfg.get("epilogue_ops") if cfg.get("epilogue_ops") is not None else prob.get("epilogue_ops")
        if raw_epi_tr:
            epi_norm = (raw_epi_tr,) if isinstance(raw_epi_tr, str) else option_values(raw_epi_tr, "epilogue_ops")
            if epi_norm:
                return {
                    "feasible": False,
                    "prune_reason": "PRUNED_UNSUPPORTED_TRITON_EPILOGUE",
                    "prune_detail": (
                        f"triton_config analytical evaluator does not model epilogue_ops={epi_norm!r}; "
                        "use kind='gemm' schedule solver or evaluate a module candidate."
                    ),
                    "est_latency_us": None,
                    "est_mem_mb": None,
                    "binding": "unsupported_triton_epilogue",
                }
        bm = _strict_int(cfg.get("BLOCK_M", cfg.get("BLOCK_SIZE_M", tiles["BLOCK_M"])), "BLOCK_M", min_val=16)
        bn = _strict_int(cfg.get("BLOCK_N", cfg.get("BLOCK_SIZE_N", tiles["BLOCK_N"])), "BLOCK_N", min_val=16)
        bk = _strict_int(cfg.get("BLOCK_K", cfg.get("BLOCK_SIZE_K", tiles["BLOCK_K"])), "BLOCK_K", min_val=16)
        nw = _strict_int(cfg.get("num_warps", tiles["num_warps"]), "num_warps", min_val=1, max_val=32)
        ns = _strict_int(cfg.get("num_stages", tiles["num_stages"]), "num_stages", min_val=1, max_val=16)
        m_v = _strict_int(prob.get("M", dimensions["M"]), "problem.M", min_val=1)
        n_v = _strict_int(prob.get("N", dimensions["N"]), "problem.N", min_val=1)
        k_v = _strict_int(prob.get("K", dimensions["K"]), "problem.K", min_val=1)
        batch_v = _strict_int(prob.get("batch", dimensions["batch"]), "problem.batch", min_val=1)
        split_k = _strict_int(cfg.get("SPLIT_K", cfg.get("split_k", tiles["split_k"])), "split_k", min_val=1, max_val=64)

        if (nw & (nw - 1)) != 0:
            return {
                "feasible": False,
                "prune_reason": "PRUNED_INVALID_TRITON_CONFIG",
                "prune_detail": f"Triton requires a power-of-two num_warps, got num_warps={nw}",
                "est_latency_us": None,
                "est_mem_mb": None,
                "binding": "triton_config",
            }
        for _tn, _tv in (("BLOCK_M", bm), ("BLOCK_N", bn), ("BLOCK_K", bk)):
            if (_tv & (_tv - 1)) != 0:
                return {
                    "feasible": False,
                    "prune_reason": "PRUNED_INVALID_TRITON_CONFIG",
                    "prune_detail": f"Triton requires power-of-two tile dimensions, got {_tn}={_tv}",
                    "est_latency_us": None,
                    "est_mem_mb": None,
                    "binding": "triton_config",
                }

        threads = nw * cap.warp_size
        staged_smem_bytes = int(math.ceil(ns * (bm * bk + bk * bn) * b_elem))
        # FP32 accumulator registers per thread + pipeline overhead
        est_regs = int(math.ceil((bm * bn) / float(threads))) + tiles["base_registers"] + tiles["registers_per_stage"] * min(ns, tiles["register_stage_cap"])
        ws_mb = (float(batch_v) * m_v * n_v * 4.0 * split_k) / 1e6 if split_k > 1 else 0.0
        if staged_smem_bytes > smem_limit_bytes:
            return {
                "feasible": False,
                "prune_reason": "PRUNED_INFEASIBLE_SMEM",
                "prune_detail": f"staged_smem={staged_smem_bytes / 1024.0:.1f} KiB > limit={cap.max_smem_per_cta_kb:.1f} KiB",
                "est_latency_us": None,
                "est_mem_mb": ws_mb,
                "binding": "smem_limit",
            }
        if est_regs > eff_reg_cap:
            return {
                "feasible": False,
                "prune_reason": "PRUNED_INFEASIBLE_REGS",
                "prune_detail": f"est_regs={est_regs} > reg_cap={eff_reg_cap}",
                "est_latency_us": None,
                "est_mem_mb": ws_mb,
                "binding": "register_limit",
            }
        occ = compute_sm_occupancy(est_regs, threads, float(staged_smem_bytes), gpu)
        res_ctas_raw = occ.get("resident_ctas_per_sm")
        if res_ctas_raw is None:
            return {
                "feasible": False,
                "prune_reason": "PRUNED_UNSUPPORTED_OCCUPANCY_BACKEND",
                "prune_detail": f"Occupancy model unsupported for device/arch ({gpu.name}/{gpu.arch})",
                "est_latency_us": None,
                "est_mem_mb": ws_mb,
                "binding": "occupancy_unsupported",
            }
        res_ctas = int(res_ctas_raw)
        if res_ctas < 1:
            return {
                "feasible": False,
                "prune_reason": "PRUNED_ZERO_RESIDENT_CTAS",
                "prune_detail": f"0 resident CTAs/SM (regs={est_regs}, smem={staged_smem_bytes / 1024.0:.1f} KiB, threads={threads})",
                "est_latency_us": None,
                "est_mem_mb": ws_mb,
                "binding": "occupancy_zero",
            }
        if memory_budget_mb is not None and ws_mb > memory_budget_mb:
            return {
                "feasible": False,
                "prune_reason": "PRUNED_EXCEEDS_MEMORY_BUDGET",
                "prune_detail": f"split_k workspace={ws_mb:.2f} MB > budget={memory_budget_mb:.2f} MB",
                "est_latency_us": None,
                "est_mem_mb": ws_mb,
                "binding": "memory_budget",
            }
        # Wave-quantized effective latency estimate (compute vs HBM with tail-wave factor)
        n_ctas = batch_v * math.ceil(m_v / bm) * math.ceil(n_v / bn) * split_k
        sm_count = max(1, int(gpu.sm_count or 1))
        cap_wave = max(1, sm_count * res_ctas)
        n_waves = math.ceil(n_ctas / cap_wave)
        wave_eff = float(n_ctas) / float(n_waves * cap_wave)
        total_flops = 2.0 * float(batch_v) * m_v * n_v * k_v
        # Split-K workspace partials are written by split-K CTAs AND read back by the reduction stage (>= 2x workspace traffic).
        total_bytes = float(batch_v) * (m_v * k_v + k_v * n_v + m_v * n_v) * b_elem + 2.0 * ws_mb * 1e6
        # Wave occupancy derates the hardware floor. Dispatch is paid once,
        # independent of the number of waves in the launch.
        throughput: float = gpu.peak_flops(dtype)
        seconds: float
        binding: str
        _, seconds, binding, _ = hardware.rank(
            [(total_flops, total_bytes, 0.0, throughput)], gpu.BW, 0.0
        )[0]
        eff_us: float = (seconds / max(wave_eff, tiles["wave_floor"]) + gpu.tau_graph) * 1e6
        return {
            "feasible": True,
            "prune_reason": None,
            "prune_detail": None,
            "est_latency_us": eff_us,
            "est_mem_mb": ws_mb,
            "binding": binding,
            "metrics": {
                "staged_smem_kb": round(staged_smem_bytes / 1024.0, 2),
                "est_regs_per_thread": est_regs,
                "occupancy_pct": round(float(occ["occupancy_pct"]), 2),
                "resident_ctas_per_sm": int(occ["resident_ctas_per_sm"]),
                "wave_efficiency": round(wave_eff, 4),
                "n_ctas": n_ctas,
            },
        }

    selectors = {str(k): v for k, v in cfg.items() if str(k) not in _SOLVER_CONTROL_CFG_KEYS}
    solver_top_k = tiles["selector_pool_size"] if (selectors or memory_budget_mb is not None) else 1

    if kind == "gemm":
        for req_dim in ("M", "N", "K"):
            if req_dim not in prob:
                return {
                    "feasible": False,
                    "prune_reason": "PRUNED_INVALID_SCHEDULE_SPEC",
                    "prune_detail": f"GEMM schedule missing required problem.{req_dim}",
                    "est_latency_us": None,
                    "est_mem_mb": None,
                    "binding": "invalid_spec",
                }
        rep = solve_gemm_schedule(
            _strict_int(prob["M"], "problem.M", min_val=1),
            _strict_int(prob["N"], "problem.N", min_val=1),
            _strict_int(prob["K"], "problem.K", min_val=1),
            batch=_strict_int(prob.get("batch", dimensions["batch"]), "problem.batch", min_val=1),
            dtype=dtype,
            device=gpu,
            epilogue_ops=tuple(
                str(op) for op in option_values(
                    cfg.get("epilogue_ops", prob.get("epilogue_ops", ())), "epilogue_ops"
                )
            ),
            top_k=solver_top_k,
            allow_split_k=_strict_bool(cfg.get("allow_split_k", True), "config.allow_split_k"),
            allow_stream_k=_strict_bool(cfg.get("allow_stream_k", True), "config.allow_stream_k"),
            allow_warp_spec=_strict_bool(cfg.get("allow_warp_spec", True), "config.allow_warp_spec"),
            max_regs_per_thread=eff_reg_cap,
        )
    elif kind == "attention":
        raw_vhd_e = cfg.get("v_head_dim")
        if raw_vhd_e is None:
            raw_vhd_e = prob.get("v_head_dim")
        raw_kvd_e = cfg.get("kv_dtype")
        if raw_kvd_e is None:
            raw_kvd_e = prob.get("kv_dtype")
        raw_mla_r_e = cfg.get("mla_kv_lora_rank")
        if raw_mla_r_e is None:
            raw_mla_r_e = prob.get("mla_kv_lora_rank")
        raw_mla_rope_e = cfg.get("mla_rope_dim")
        if raw_mla_rope_e is None:
            raw_mla_rope_e = prob.get("mla_rope_dim", dimensions["mla_rope_dim"])
        raw_paged_e = cfg.get("paged_kv_block_size")
        if raw_paged_e is None:
            raw_paged_e = prob.get("paged_kv_block_size")
        rep = solve_attention_schedule(
            batch=_strict_int(prob.get("batch", dimensions["batch"]), "problem.batch", min_val=1),
            num_q_heads=_strict_int(prob.get("num_q_heads", dimensions["num_q_heads"]), "problem.num_q_heads", min_val=1),
            num_kv_heads=prob.get("num_kv_heads"),
            q_len=_strict_int(prob.get("q_len", dimensions["q_len"]), "problem.q_len", min_val=1),
            kv_len=_strict_int(prob.get("kv_len", dimensions["kv_len"]), "problem.kv_len", min_val=1),
            head_dim=_strict_int(prob.get("head_dim", dimensions["head_dim"]), "problem.head_dim", min_val=1),
            v_head_dim=_optional_dim(raw_vhd_e, "v_head_dim"),
            causal=_strict_bool(prob.get("causal", dimensions["causal"]), "problem.causal"),
            dtype=dtype,
            kv_dtype=raw_kvd_e,
            device=gpu,
            mla_kv_lora_rank=_optional_dim(raw_mla_r_e, "mla_kv_lora_rank"),
            mla_rope_dim=_strict_int(raw_mla_rope_e, "mla_rope_dim", min_val=1),
            paged_kv_block_size=_optional_dim(raw_paged_e, "paged_kv_block_size"),
            top_k=solver_top_k,
            max_regs_per_thread=eff_reg_cap,
        )
    elif kind == "reduction":
        raw_opk_c = cfg.get("op_kind")
        raw_opk_p = prob.get("op_kind")
        if (
            raw_opk_c is not None
            and raw_opk_p is not None
            and str(raw_opk_c).strip().lower() != str(raw_opk_p).strip().lower()
        ):
            raise ValueError(
                f"Conflicting reduction op_kind: problem.op_kind={raw_opk_p!r} != config.op_kind={raw_opk_c!r}"
            )
        eff_opk = raw_opk_c if raw_opk_c is not None else (raw_opk_p if raw_opk_p is not None else dimensions["op_kind"])
        rep = solve_fused_reduction_schedule(
            num_rows=_strict_int(prob.get("num_rows", dimensions["num_rows"]), "problem.num_rows", min_val=1),
            hidden_dim=_strict_int(prob.get("hidden_dim", dimensions["hidden_dim"]), "problem.hidden_dim", min_val=1),
            op_kind=str(eff_opk),
            dtype=dtype,
            device=gpu,
            top_k=solver_top_k,
            max_regs_per_thread=eff_reg_cap,
        )
    else:  # moe
        rep = solve_moe_grouped_gemm_schedule(
            num_experts=_strict_int(prob.get("num_experts", dimensions["num_experts"]), "problem.num_experts", min_val=1),
            total_tokens=_strict_int(prob.get("total_tokens", dimensions["total_tokens"]), "problem.total_tokens", min_val=1),
            top_k_experts=_strict_int(prob.get("top_k_experts", dimensions["top_k_experts"]), "problem.top_k_experts", min_val=1),
            hidden_dim=_strict_int(prob.get("hidden_dim", dimensions["hidden_dim"]), "problem.hidden_dim", min_val=1),
            ffn_dim=_strict_int(prob.get("ffn_dim", dimensions["ffn_dim"]), "problem.ffn_dim", min_val=1),
            routing_counts=_routing_counts(cfg.get("routing_counts", prob.get("routing_counts"))),
            skew_factor=_skew_factor(cfg.get("skew_factor", prob.get("skew_factor", dimensions["skew_factor"]))),
            gated_mlp=_strict_bool(cfg.get("gated_mlp", prob.get("gated_mlp", dimensions["gated_mlp"])), "gated_mlp"),
            dtype=dtype,
            weight_dtype=cfg.get("weight_dtype", prob.get("weight_dtype")),
            device=gpu,
            top_k=solver_top_k,
            max_regs_per_thread=eff_reg_cap,
        )

    pool: list[Mapping[str, Any]] = []
    seen_pool_keys: set[str] = set()
    for s_list in (
        [rep.get("best_schedule")] if isinstance(rep.get("best_schedule"), Mapping) else [],
        rep.get("top_candidates") or [],
        rep.get("alternatives") or [],
    ):
        if isinstance(s_list, list):
            for s_item in s_list:
                if isinstance(s_item, Mapping):
                    s_key = json.dumps(_sanitize_json(dict(s_item)), sort_keys=True)
                    if s_key not in seen_pool_keys:
                        seen_pool_keys.add(s_key)
                        pool.append(s_item)

    if selectors:
        matched_pool = [cand_s for cand_s in pool if _schedule_matches_selector(cand_s, selectors)]
        if not matched_pool:
            return {
                "feasible": False,
                "prune_reason": "PRUNED_UNMATCHED_OR_INFEASIBLE_CONFIG",
                "prune_detail": f"No feasible {kind} schedule matches config={selectors} under reg_cap={eff_reg_cap}",
                "est_latency_us": None,
                "est_mem_mb": None,
                "binding": "infeasible",
            }
    else:
        matched_pool = pool
        if not matched_pool:
            return {
                "feasible": False,
                "prune_reason": "PRUNED_NO_FEASIBLE_SCHEDULE",
                "prune_detail": f"0 feasible schedules for {kind} under reg_cap={eff_reg_cap}",
                "est_latency_us": None,
                "est_mem_mb": None,
                "binding": "infeasible",
            }

    best: Mapping[str, Any] | None = None
    if memory_budget_mb is not None:
        first_over_budget: tuple[Mapping[str, Any], float, float] | None = None
        first_unknown_mem: tuple[Mapping[str, Any], float] | None = None
        for cand_s in matched_pool:
            cand_est = _opt_finite_nonneg(cand_s.get("est_effective_us"))
            if cand_est is None or cand_est <= 0.0:
                continue
            cand_ws = _extract_schedule_ws_mb(cand_s)
            if cand_ws is not None and cand_ws <= memory_budget_mb:
                best = cand_s
                break
            if cand_ws is not None and first_over_budget is None:
                first_over_budget = (cand_s, cand_est, cand_ws)
            elif cand_ws is None and first_unknown_mem is None:
                first_unknown_mem = (cand_s, cand_est)
        if best is None:
            if first_over_budget is not None and first_unknown_mem is not None:
                _, ov_est, ov_ws = first_over_budget
                return {
                    "feasible": False,
                    "prune_reason": "PRUNED_UNKNOWN_MEMORY",
                    "prune_detail": (
                        f"Some matching schedules exceeded budget ({ov_ws:.2f} MB > {memory_budget_mb:.2f} MB) "
                        f"and others had unknown workspace footprint; cannot verify memory_budget_mb={memory_budget_mb:.2f} MB"
                    ),
                    "est_latency_us": ov_est,
                    "est_mem_mb": None,
                    "binding": "memory_budget",
                }
            if first_over_budget is not None:
                _, ov_est, ov_ws = first_over_budget
                return {
                    "feasible": False,
                    "prune_reason": "PRUNED_EXCEEDS_MEMORY_BUDGET",
                    "prune_detail": f"workspace={ov_ws:.2f} MB > budget={memory_budget_mb:.2f} MB across all matching schedules",
                    "est_latency_us": ov_est,
                    "est_mem_mb": ov_ws,
                    "binding": "memory_budget",
                }
            if first_unknown_mem is not None:
                _, uk_est = first_unknown_mem
                return {
                    "feasible": False,
                    "prune_reason": "PRUNED_UNKNOWN_MEMORY",
                    "prune_detail": f"Schedule workspace footprint is unknown; cannot verify memory_budget_mb={memory_budget_mb:.2f} MB",
                    "est_latency_us": uk_est,
                    "est_mem_mb": None,
                    "binding": "memory_budget",
                }
            best = matched_pool[0]
    else:
        best = matched_pool[0]

    est_us = _opt_finite_nonneg(best.get("est_effective_us"))
    ws_mb = _extract_schedule_ws_mb(best)
    if est_us is None or est_us <= 0.0:
        return {
            "feasible": False,
            "prune_reason": "PRUNED_NONFINITE_ESTIMATE",
            "prune_detail": "Solver returned missing or non-positive est_effective_us",
            "est_latency_us": None,
            "est_mem_mb": ws_mb,
            "binding": "unknown",
        }
    return {
        "feasible": True,
        "prune_reason": None,
        "prune_detail": None,
        "est_latency_us": est_us,
        "est_mem_mb": ws_mb,
        "binding": _normalize_bound_label(best.get("binding")),
        "metrics": {
            "schedule_kind": best.get("schedule_kind"),
            "occupancy_pct": best.get("occupancy_pct"),
            "staged_smem_kb": best.get("staged_smem_kb"),
            "est_regs_per_thread": best.get("est_regs_per_thread"),
        },
    }
