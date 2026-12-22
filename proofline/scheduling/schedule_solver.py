"""Public schedule orchestration: lower a typed policy, select native rows and format reports."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Sequence

from proofline.config import current_config
from proofline.hardware.arch_specs import (
    ArchCapability,
    get_arch_capability,
    recommend_async_pipeline_note,
)
from proofline.hardware.devices import GPU, _dtype_key
from proofline.scheduling.certificate import prove_schedule_z3 as prove_schedule_z3
from proofline.scheduling.defaults import INHERIT, Default, ScheduleDefaults
from proofline.scheduling.gemm_domain import Reference, Report, Search, enumerate_gemm
from proofline.scheduling.gemm_domain import (
    _simulate_l2_swizzle_reuse as _simulate_l2_swizzle_reuse,
)
from proofline.scheduling.gemm_domain import (
    _simulate_stream_k_partitions as _simulate_stream_k_partitions,
)
from proofline.scheduling.policies import GemmPolicy, resolve_policy
from proofline.scheduling.spatial import solve_2d_tile_pareto as solve_2d_tile_pareto


@dataclass(frozen=True)
class _Query:
    m: int
    n: int
    k: int
    batch: int
    dtype: str
    device: GPU
    policy: GemmPolicy
    top_k: int
    split: bool
    stream: bool
    specialized: bool
    max_registers: int


def _search(q: _Query) -> Search:
    return enumerate_gemm(
        q.m,
        q.n,
        q.k,
        q.batch,
        _dtype_key(q.dtype),
        q.device,
        allow_split_k=q.split,
        allow_stream_k=q.stream,
        allow_warp_spec=q.specialized,
        max_regs_per_thread=q.max_registers,
        exhaustive_for_proof=False,
        raw_dtype=q.dtype,
        policy=q.policy,
        top_k=q.top_k,
    )


def _search_cache() -> Callable[[_Query], Search]:
    # A configuration owns its own solutions. In particular, changing the ISA
    # table can change feasibility without changing the model or the GPU row.
    return lru_cache(maxsize=256)(_search)


def _contract_cache() -> Callable[[ArchCapability, GemmPolicy, str, int], Report]:
    return lru_cache(maxsize=256)(_contract)


def _contract(cap: ArchCapability, policy: GemmPolicy, dk: str, k_i: int) -> Report:
    from proofline.evidence._fp_bounds import infer_fp_error_bound

    fp_dt = dk if dk in ("fp32", "bf16", "fp16", "fp8") else "bf16"
    fp32_accum_bound = infer_fp_error_bound(
        "gemm", dtype=fp_dt, accum_dtype="fp32", reduction_len=k_i
    )
    fp32_atol_raw = fp32_accum_bound.get("atol")
    fp32_rtol_raw = fp32_accum_bound.get("rtol")
    fp16_accum_contract: dict[str, Any] = {
        "supported_speedup_mult": cap.fp16_accum_peak_mult if dk == "fp16" else 1.0,
        "recommended_accum": "fp32",
        "reason": (
            "Preserve FP32 accumulation (BF16 dynamic range up to 65536+ exceeds FP16 max 65504; do not downcast BF16 accumulation to FP16)."
            if dk == "bf16"
            else "Preserve FP32 accumulation by default for numerical parity."
        ),
        "fp32_accum_atol": round(float(fp32_atol_raw), 6)
        if fp32_atol_raw is not None and math.isfinite(float(fp32_atol_raw))
        else None,
        "fp32_accum_rtol": round(float(fp32_rtol_raw), 6)
        if fp32_rtol_raw is not None and math.isfinite(float(fp32_rtol_raw))
        else None,
        "fp32_accum_may_overflow": fp32_accum_bound.get("may_overflow"),
    }
    # BF16 and FP16 differ in exponent range despite equal storage widths.
    if cap.fp16_accum_peak_mult > 1.0 and dk == "fp16":
        fp16_bound = infer_fp_error_bound(
            "gemm", dtype="fp16", accum_dtype="fp16", reduction_len=k_i
        )
        dom_valid = fp16_bound.get("domain_valid")
        may_ov = fp16_bound.get("may_overflow")
        fp16_atol_raw = fp16_bound.get("atol")
        fp16_atol_ok = fp16_atol_raw is not None and math.isfinite(float(fp16_atol_raw))
        fp16_safe_under_default_bound = bool(
            dom_valid is True
            and may_ov is False
            and fp16_atol_ok
            and float(fp16_atol_raw) < policy.fp16_max_atol
            and k_i <= policy.fp16_max_k
        )
        fp16_accum_contract = {
            "supported_speedup_mult": cap.fp16_accum_peak_mult,
            "recommended_accum": "fp16_requires_input_bound_validation"
            if fp16_safe_under_default_bound
            else "fp32",
            "fp16_accum_domain_valid": dom_valid,
            "fp16_accum_may_overflow": may_ov,
            "fp16_accum_atol_under_default_bound": round(float(fp16_atol_raw), 6)
            if fp16_atol_ok
            else None,
            "fp32_accum_atol_under_default_bound": fp16_accum_contract["fp32_accum_atol"],
            "reason": (
                f"{cap.arch} offers up to {cap.fp16_accum_peak_mult:.1f}x FP16-accum Tensor Core peak for FP16 inputs "
                f"(K={k_i}, default [-6,6] bound: domain_valid={dom_valid}, may_overflow={may_ov}, atol={fp16_atol_raw}); "
                + (
                    "requires validating actual activation/weight range & downstream tolerance before enabling FP16 accum."
                    if fp16_safe_under_default_bound
                    else "inductive overflow/error risk favors preserving FP32 accumulation."
                )
            ),
        }

    return fp16_accum_contract


def _candidate(row: Report) -> Report:
    # Copy just the owned containers. Report dictionaries have scalar leaves;
    # caller mutations must never affect another call or the cached search.
    public: Report = row.copy()
    for key in ("_raw_smem_kb", "_raw_est_us", "_raw_occ_pct", "_raw_ws_alloc_b"):
        del public[key]
    for key in ("triton_config", "smem_bank_audit", "mma_atom"):
        public[key] = row[key].copy()
    return public


def _rejections(domain: Search, policy: GemmPolicy) -> list[Report]:
    rejected_summary: list[Report] = [{**r, "tile": r["tile"].copy()} for r in domain.rejected]
    if policy.ranking[0] != "latency":
        return rejected_summary
    best_split_k: Report | None = next(
        (c for c in domain.rows if c["schedule_kind"] == "split_k_two_stage"), None
    )
    best_zero_ws: Report | None = next(
        (c for c in domain.rows if c["schedule_kind"] == "data_parallel"), None
    )
    if best_zero_ws is not None and best_split_k is not None:
        if best_zero_ws["_raw_est_us"] < best_split_k["_raw_est_us"] - policy.dominance_epsilon_us:
            rejected_summary.insert(
                0,
                {
                    "schedule_kind": "split_k_two_stage",
                    "tile": {
                        "BLOCK_M": best_split_k["BLOCK_M"],
                        "BLOCK_N": best_split_k["BLOCK_N"],
                        "BLOCK_K": best_split_k["BLOCK_K"],
                        "split_k": best_split_k["split_k"],
                    },
                    "bucket": "dominated_by_zero_workspace",
                    "reason": (
                        f"Slower than zero-workspace {best_zero_ws['BLOCK_M']}x{best_zero_ws['BLOCK_N']} "
                        f"({best_zero_ws['est_effective_us']:.2f} us vs {best_split_k['est_effective_us']:.2f} us): "
                        f"Split-K={best_split_k['split_k']} allocates {best_split_k['split_k_workspace_mib']:.2f} MiB "
                        f"FP32 workspace ({best_split_k['workspace_vs_weights_pct']:.1f}% of weight size, "
                        f"{best_split_k['workspace_io_mib']:.2f} MiB R+W traffic) + reduction kernel."
                    ),
                },
            )

    return rejected_summary


def solve_gemm_schedule(
    m: int | Default = INHERIT,
    n: int | Default = INHERIT,
    k: int | Default = INHERIT,
    *,
    batch: int | Default = INHERIT,
    dtype: Any = None,
    policy: str | Default = INHERIT,
    device: GPU | str | None = None,
    epilogue_ops: Sequence[str] = (),
    top_k: int | Default = INHERIT,
    allow_split_k: bool = True,
    allow_stream_k: bool = True,
    allow_warp_spec: bool = True,
    target_name: str = "gemm",
    max_regs_per_thread: int | Default = INHERIT,
) -> dict[str, Any]:
    """Competitively search low-level GEMM kernel schedules and return Top-K plans + rejected explanations."""
    defaults: ScheduleDefaults = ScheduleDefaults()
    dev: GPU = defaults.device(device)
    q: _Query = _Query(
        defaults.count("m", m),
        defaults.count("n", n),
        defaults.count("k", k),
        defaults.count("batch", batch),
        str(defaults.dtype(dtype)),
        dev,
        resolve_policy(defaults.policy("gemm", policy), GemmPolicy),
        defaults.count("top_k", top_k),
        bool(allow_split_k),
        bool(allow_stream_k),
        bool(allow_warp_spec),
        defaults.count("max_regs", max_regs_per_thread, "max_regs_per_thread"),
    )
    ep_list: tuple[str, ...] = tuple(str(op) for op in epilogue_ops if str(op).strip())
    try:
        hash(dev)
    except TypeError:
        domain: Search = _search(q)
    else:
        domain = current_config().memoize(_search_cache)(q)
    return _report(q, domain, ep_list, str(target_name))


def _report(q: _Query, domain: Search, ep_list: tuple[str, ...], target_name: str) -> Report:
    ref: Reference = domain.reference
    cap: ArchCapability = get_arch_capability(q.device)
    policy: GemmPolicy = q.policy
    dk: str = _dtype_key(q.dtype)
    numerics: Report = current_config().memoize(_contract_cache)(cap, policy, dk, q.k)
    best: Report | None = domain.rows[0] if domain.rows else None
    signed_delta_us: float = ref.duration_us - best["_raw_est_us"] if best is not None else 0.0
    est_saved_vs_naive_us: float = max(0.0, signed_delta_us)
    rows: list[Report] = [_candidate(r) for r in domain.rows]
    top_candidates: list[Report] = rows[: domain.selected]
    alternatives: list[Report] = rows[domain.selected :]
    rejected_summary: list[Report] = _rejections(domain, policy)
    # Native selection already guarantees distinct schedule/tile/split signatures.
    autotune_configs: list[Report] = [row["triton_config"] for row in rows[: policy.autotune_limit]]
    falsification_conditions: list[str] = [
        "Reject custom Triton schedule if idle-GPU wall-clock latency regresses vs cuBLASLt (`F.linear` / `torch._scaled_mm`).",
        f"Reject if matched `ptxas --verbose` shows register spilling (`spill stores > 0`) or exceeds {cap.max_smem_per_cta_kb:.0f} KiB/CTA SMEM.",
        "If Split-K/Stream-K is selected, verify L2 residency of FP32 partials; if partials evict weights, prefer smaller zero-workspace `(BM, BN)`.",
        "Validate forward + backward numerical parity against FP32 reference whenever changing reduction order or accumulation precision.",
    ]

    return {
        "target": target_name,
        "problem": {"batch": q.batch, "M": q.m, "N": q.n, "K": q.k, "dtype": dk},
        "device": q.device.name,
        "arch": cap.arch,
        "pipeline_isa_note": recommend_async_pipeline_note(
            q.device, best["num_stages"] if best else 2, op_family="gemm"
        ),
        "baseline_assumed_tile": {
            "BLOCK_M": ref.bm,
            "BLOCK_N": ref.bn,
            "cta_count": ref.ctas,
            "wave_efficiency": round(ref.wave, 4),
            "m_tail_utilization_pct": round(ref.m_utilization * 100.0, 1),
            "n_tail_utilization_pct": round(ref.n_utilization * 100.0, 1),
            "est_us": round(ref.duration_us, 3),
        },
        "n_candidates_evaluated": domain.attempted,
        "n_feasible": domain.feasible,
        "rejection_histogram": domain.histogram.copy(),
        "best_schedule": top_candidates[0].copy() if top_candidates else None,
        "top_candidates": top_candidates,
        "alternatives": alternatives,
        "rejected_candidates": rejected_summary[: policy.explain_limit],
        "est_delta_vs_naive_us": round(signed_delta_us, 3),
        "est_saved_vs_naive_us": round(est_saved_vs_naive_us, 3),
        "epilogue_fusion": {
            "ops": ep_list,
            "eliminated_hbm_mib": round((ref.epilogue_bytes if ep_list else 0.0) / (1024.0**2), 4),
            "eliminated_launches": int(bool(ep_list)),
            "est_saved_us": round(ref.epilogue_us, 3) if ep_list else 0.0,
            "recommended_backend": (
                "cuBLASLt epilogue / CUTLASS EVT / fused Triton epilogue" if ep_list else "none"
            ),
        },
        "numerical_contract": numerics.copy(),
        "triton_autotune_configs": autotune_configs,
        "falsification_conditions": falsification_conditions,
        "evidence": {
            "shape_and_mma_atom": "STATIC",
            "cta_count_tail_smem_workspace_swizzle": "DERIVED",
            "register_pressure_occupancy_l2_reuse_latency": "ESTIMATED",
            "wall_clock_speedup": "UNMEASURED",
        },
    }
