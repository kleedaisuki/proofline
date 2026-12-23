"""Normalize measured evidence and render the native kernel refinement plan."""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from proofline._native import refinement
from proofline._native.refinement import Action
from proofline._utils import sanitize_json as _sanitize_json
from proofline._utils import strict_bool as _strict_bool
from proofline._utils import strict_float as _strict_float
from proofline._utils import strict_int as _strict_int
from proofline.compiler.forge.common import _LAUNCH_MODES, _resolve_gpu
from proofline.compiler.forge.launches import plan_launch_strategy
from proofline.compiler.forge.policy import LAUNCH, TUNING
from proofline.config import effective_settings
from proofline.hardware.arch_specs import ArchCapability, get_arch_capability
from proofline.hardware.devices import GPU


def _reading(value: object) -> float | None:
    if (
        isinstance(value, numbers.Real)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    ):
        return float(value)
    return None


def _evidence_section(report: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    """Read an optional structured section once; older reports use flat fields."""
    section: object = report.get(key)
    return section if isinstance(section, Mapping) else {}


@dataclass(frozen=True, slots=True)
class _Capture:
    facts: refinement.Evidence
    summary: dict[str, Any]
    findings: list[Mapping[str, Any]]
    compiled: list[tuple[str, int, int]]
    error_cause: str
    culprit: str
    local_spills: int
    bank_conflicts: float


def _capture(
    cap: ArchCapability,
    measured_us: float | None,
    ptx_source: str | None,
    ptxas_log: str | None,
    ncu_csv: Any,
    sass_dump: Any,
    error_report: Mapping[str, Any] | None,
    bench_report: Mapping[str, Any] | None,
    schedule_hint: Mapping[str, Any] | None,
) -> _Capture:
    """Parse labels alongside numeric facts; native action ordinals index this capture."""
    facts: refinement.Evidence = refinement.Evidence()
    evidence_summary: dict[str, Any] = {}
    findings: list[Mapping[str, Any]] = []
    compiled: list[tuple[str, int, int]] = []
    eff_rc: str = "UNKNOWN"
    culprit: str = "kernel"
    local_spills: int = 0
    bc_val: float = 0.0
    vr: Mapping[str, Any] = {}

    # Soundness gate: PTX static/symbolic verification (`ptx_verify.py` emits summary.n_high & severity high/medium/low)
    if ptx_source is not None:
        from proofline.evidence.ptx_verify import verify_ptx_kernel

        vr = verify_ptx_kernel(ptx_source, arch=cap.arch, use_z3=False)
        vr_sum: Mapping[str, Any] = _evidence_section(vr, "summary")
        n_high: int = int(vr_sum.get("n_high", vr.get("error_count", 0)) or 0)
        n_med: int = int(vr_sum.get("n_medium", vr.get("warning_count", 0)) or 0)
        vr_status: str = str(vr.get("status", "")).lower()
        evidence_summary["ptx_verify"] = {
            "status": vr.get("status"),
            "n_high": n_high,
            "n_medium": n_med,
        }
        findings = [
            f
            for f in vr.get("findings", ())
            if str(f.get("severity", "")).lower() in ("high", "error", "critical")
        ]
        facts.verifier_failed = vr_status == "fail"
        facts.ptx_errors = len(findings)
    # Correctness / Parity gate (`bench_report` from `bench.py` or `error_report` from `locate_operator_error`)
    if isinstance(bench_report, Mapping):
        verdict_b: str = str(bench_report.get("verdict", "")).upper()
        parity_blk: Mapping[str, Any] = _evidence_section(bench_report, "parity")
        if (
            verdict_b == "PARITY_FAILED"
            or bench_report.get("parity_passed") is False
            or parity_blk.get("passed") is False
        ):
            facts.benchmark_failed = True
        if measured_us is None:
            cand_blk: Mapping[str, Any] = _evidence_section(
                bench_report, "candidate_us"
            )
            cand_m: float | None = _reading(
                cand_blk.get("median_us", bench_report.get("candidate_median_us"))
            )
            if cand_m is not None and cand_m > 0:
                measured_us = cand_m
        paired_blk: Mapping[str, Any] = _evidence_section(
            bench_report, "paired_comparison"
        )
        sp_med: Any = paired_blk.get(
            "speedup_median_x", bench_report.get("speedup_median_x")
        )
        evidence_summary["bench"] = {"verdict": verdict_b, "speedup_x": sp_med}

    if isinstance(error_report, Mapping):
        err_sum: Mapping[str, Any] = _evidence_section(error_report, "summary")
        err_passed: Any = error_report.get("passed")
        rc: str = str(
            err_sum.get("primary_root_cause")
            or error_report.get("root_cause")
            or error_report.get("root_cause_classification")
            or ""
        ).upper()
        pass_causes: tuple[str, ...] = (
            "NONE_PASSED",
            "WITHIN_TOLERANCE",
            "NONE",
            "PASS",
            "MATCH",
        )
        if err_passed is not True and (
            err_passed is False or (rc and rc not in pass_causes)
        ):
            eff_rc = rc if (rc and rc not in pass_causes) else "UNKNOWN"
            facts.benchmark_failed = True
            facts.diagnosed_error = True
            facts.nondeterministic = "RACE" in eff_rc or "NONDETERMINISM" in eff_rc
            culprit_raw: Any = err_sum.get("primary_culprit_op")
            if isinstance(culprit_raw, Mapping):
                culprit = str(
                    culprit_raw.get("path") or culprit_raw.get("name") or "kernel"
                )
            elif culprit_raw:
                culprit = str(culprit_raw)
            else:
                culprit = str(error_report.get("primary_culprit_layer") or "kernel")
    # Compiled & Measured Microarchitecture Evidence (`ptxas`, `SASS`, `NCU`)
    if ptxas_log is not None:
        from proofline.evidence.ptx_perf import parse_ptxas_log

        px: dict[str, Any] = parse_ptxas_log(ptxas_log)
        kernels_px: list[dict[str, Any]] = (
            px.get("kernels", []) if isinstance(px, Mapping) else []
        )
        evidence_summary["ptxas"] = {
            "num_kernels": len(kernels_px),
            "any_spill": bool(px.get("any_spill"))
            if isinstance(px, Mapping)
            else False,
        }
        spill_facts: list[tuple[bool, int]] = []
        for kp in kernels_px:
            spills: int = int(kp.get("spill_store_bytes", 0) or 0) + int(
                kp.get("spill_load_bytes", 0) or 0
            )
            regs: int = int(kp.get("registers", 0) or 0)
            k_lbl: str = str(kp.get("kernel", kp.get("name", "")))
            compiled.append((k_lbl, spills, regs))
            spill_facts.append((spills > 0 or bool(kp.get("has_register_spill")), regs))
        facts.compiled(spill_facts)
    if sass_dump is not None:
        from proofline.evidence.hw_evidence import parse_sass_dump

        sd: dict[str, Any] = parse_sass_dump(sass_dump)
        local_spills = int(sd.get("total_stl_local_stores", 0) or 0) + int(
            sd.get("total_ldl_local_loads", 0) or 0
        )
        vec_pct: Any = sd.get("aggregate_ldg_vector_128_plus_pct")
        evidence_summary["sass"] = {
            "local_mem_insts": local_spills,
            "ldg_vector_128_plus_pct": vec_pct,
        }
        facts.local_memory = local_spills > 0 or bool(sd.get("any_local_mem_access"))
        facts.vector_share_pct = _reading(vec_pct)
    if ncu_csv is not None:
        from proofline.evidence.hw_evidence import parse_ncu_csv

        ncu: dict[str, Any] = parse_ncu_csv(ncu_csv)
        ks_n: list[dict[str, Any]] = (
            ncu.get("kernels", []) if isinstance(ncu, Mapping) else []
        )
        if ks_n:
            k0: dict[str, Any] = ks_n[0]
            evidence_summary["ncu"] = {
                "kernel": k0.get("kernel_name"),
                "duration_us": k0.get("duration_us"),
                "achieved_occupancy_pct": k0.get("achieved_occupancy_pct"),
                "dominant_stall": k0.get("dominant_stall"),
            }
            duration: float | None = _reading(k0.get("duration_us"))
            if measured_us is None and duration is not None and duration > 0:
                measured_us = duration
            bc_total: Any = k0.get("smem_bank_conflicts_total")
            bc_ld: Any = k0.get("smem_bank_conflicts_ld")
            bc_st: Any = k0.get("smem_bank_conflicts_st")
            bc_any: bool = bool(
                (ncu.get("aggregate") or {}).get("any_smem_bank_conflict_observed")
            )
            bc_val = float(
                bc_total
                if isinstance(bc_total, numbers.Real)
                else (float(bc_ld or 0.0) + float(bc_st or 0.0))
            )
            facts.bank_conflicts = bc_any or bc_val > 0.0
            facts.sectors = _reading(k0.get("gmem_load_sectors_per_req"))
            stalls: Mapping[str, Any] = _evidence_section(k0, "warp_stalls_pct")
            facts.long_scoreboard_pct = _reading(stalls.get("long_scoreboard"))
            facts.mio_throttle_pct = _reading(stalls.get("mio_throttle"))

    if isinstance(schedule_hint, Mapping):
        facts.wave_efficiency = _reading(
            schedule_hint.get(
                "wave_efficiency", schedule_hint.get("sm_wave_efficiency")
            )
        )

    facts.measured_us = measured_us
    return _Capture(
        facts,
        evidence_summary,
        findings,
        compiled,
        eff_rc,
        culprit,
        local_spills,
        bc_val,
    )


def _render_steps(
    decision: refinement.Plan,
    capture: _Capture,
    cap: ArchCapability,
    launch_plan: Mapping[str, Any],
    cur_reg_info: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Project priority-ordered native decisions onto the public Forge report."""
    mutations: list[dict[str, Any]] = []
    blockers: list[str] = []
    facts: refinement.Evidence = capture.facts
    eff_rc, culprit = capture.error_cause, capture.culprit
    current_launch_mode: str = cur_reg_info["regime"]
    best_reg: str = launch_plan["recommended_regime"]
    for step in decision.steps:
        if step.action == Action.PTX:
            f: Mapping[str, Any] = capture.findings[step.source]
            blockers.append(
                f"PTX soundness error [{f.get('code')}]: {f.get('message')}"
            )
            mutations.append(
                {
                    "mutation_id": f"FIX_PTX_{f.get('code', 'SOUNDNESS')}",
                    "priority": step.priority,
                    "category": "soundness",
                    "provenance": "STATIC",
                    "trigger": str(f.get("message", "")),
                    "action": str(
                        f.get(
                            "fix",
                            "Insert missing synchronization barrier or fix index width.",
                        )
                    ),
                }
            )
        elif step.action == Action.PARSE:
            blockers.append(
                "PTX verification reported status=fail (parse error or unverified kernel)."
            )
            mutations.append(
                {
                    "mutation_id": "FIX_PTX_PARSE_OR_SOUNDNESS",
                    "priority": step.priority,
                    "category": "soundness",
                    "provenance": "STATIC",
                    "trigger": f"verify_ptx_kernel returned status={capture.summary['ptx_verify']['status']!r}",
                    "action": "Inspect PTX syntax/entry declarations and resolve static verification failure.",
                }
            )
        elif step.action == Action.NUMERICS:
            fix_map: dict[str, str] = {
                "TF32_MANTISSA_TRUNCATION": "Set allow_tf32=False (input_precision='ieee') or cast inner dot operands to FP32.",
                "NONFINITE_NAN_OR_OVERFLOW": "Add safe max-subtraction / clamp before exp/div and accumulate in FP32.",
                "PRECISION_ACCUM_OR_DTYPE_LOSS": "Promote reduction/dot accumulator strictly to tl.float32 before final store cast.",
                "NONDETERMINISM_OR_RACE": "Replace unordered atomic_add / race-prone reduction with deterministic 2-stage workspace merge.",
                "NON_DETERMINISTIC_OR_RACE": "Replace unordered atomic_add / race-prone reduction with deterministic 2-stage workspace merge.",
                "SEMANTIC_OR_FORMULA_BUG": f"Inspect mathematical formula & boundary masks in culprit '{culprit}' against FP32 witness.",
                "EXCEEDS_STATIC_ROUNDING_BOUND": f"Inspect FP accumulation error in culprit '{culprit}' exceeding static IEEE rounding bound.",
                "STATIC_VERIFICATION_FAILED": f"Resolve static verification failure reported for culprit '{culprit}'.",
            }
            blockers.append(f"Numerical parity failure ({eff_rc}) at {culprit}")
            mutations.append(
                {
                    "mutation_id": f"FIX_NUMERICS_{eff_rc}",
                    "priority": step.priority,
                    "category": "numerical_parity",
                    "provenance": "MEASURED",
                    "trigger": f"locate_operator_error classified root_cause={eff_rc} at {culprit}",
                    "action": fix_map.get(
                        eff_rc,
                        f"Resolve {eff_rc} discrepancy at {culprit} before timing optimizations.",
                    ),
                }
            )
        elif step.action == Action.LOCATE:
            blockers.append("Benchmark numerical parity gate failed.")
            mutations.append(
                {
                    "mutation_id": "RUN_LOCATE_ERROR",
                    "priority": step.priority,
                    "category": "numerical_parity",
                    "provenance": "MEASURED",
                    "trigger": "bench_report verdict=PARITY_FAILED",
                    "action": "Run `proofline locate-error` to isolate TF32 truncation vs overflow vs formula bug.",
                }
            )
        elif step.action == Action.LAUNCH:
            saved_launch_us: float = step.saved_us
            mutations.append(
                {
                    "mutation_id": f"UPGRADE_LAUNCH_{best_reg.upper()}",
                    "priority": step.priority,
                    "category": "launch_overhead",
                    "provenance": "DERIVED",
                    "trigger": f"current launch mode '{current_launch_mode}' incurs ~{cur_reg_info['launch_overhead_us']:.1f} us ({cur_reg_info['launch_tax_pct']:.1f}% tax)",
                    "action": f"Switch dispatch to '{best_reg}' (est. saves ~{saved_launch_us:.1f} us/call; {cur_reg_info['total_wall_us'] / max(launch_plan['recommended_wall_us'], 1e-6):.2f}x wall-clock gain).",
                    "est_saved_us": round(saved_launch_us, 3),
                }
            )
        elif step.action == Action.COMPILED_SPILL:
            k_lbl, spills, regs = capture.compiled[step.source]
            mutations.append(
                {
                    "mutation_id": "ELIMINATE_PTXAS_REG_SPILL",
                    "priority": step.priority,
                    "category": "registers",
                    "provenance": "COMPILED",
                    "trigger": f"ptxas kernel '{k_lbl}' spills {spills} B to local memory (regs={regs})",
                    "action": "Reduce BLOCK_M/BLOCK_N or num_stages by 1, or cap maxregcount to eliminate LDL/STL local-memory traffic.",
                }
            )
        elif step.action == Action.OCCUPANCY:
            k_lbl, spills, regs = capture.compiled[step.source]
            mutations.append(
                {
                    "mutation_id": "CROSS_REG_OCCUPANCY_CLIFF",
                    "priority": step.priority,
                    "category": "occupancy",
                    "provenance": "COMPILED",
                    "trigger": f"ptxas kernel '{k_lbl}' uses {regs} regs/thread (caps concurrent warps/SM on {cap.arch})",
                    "action": "Trim live accumulator/pointer registers below next cliff (128 or 96 or 64) to double active CTAs/SM.",
                }
            )
        elif step.action == Action.LOCAL_SPILL:
            mutations.append(
                {
                    "mutation_id": "ELIMINATE_SASS_LDL_STL",
                    "priority": step.priority,
                    "category": "registers",
                    "provenance": "COMPILED",
                    "trigger": f"SASS contains {capture.local_spills} LDL/STL local-memory instructions",
                    "action": "Shrink tile accumulators or lower num_stages (confirm with ptxas spill bytes) so live state stays in registers.",
                }
            )
        elif step.action == Action.VECTORIZE:
            vec_pct: float | None = facts.vector_share_pct
            assert vec_pct is not None
            mutations.append(
                {
                    "mutation_id": "VECTORIZE_128B_LOADS",
                    "priority": step.priority,
                    "category": "memory_coalescing",
                    "provenance": "COMPILED",
                    "trigger": f"SASS 128-bit+ vectorized LDG share is only {float(vec_pct):.1f}%",
                    "action": "Align innermost stride to 16B and annotate `tl.multiple_of` / `tl.max_contiguous` (or `float4` loads in CUDA).",
                }
            )
        elif step.action == Action.SWIZZLE:
            mutations.append(
                {
                    "mutation_id": "APPLY_SMEM_XOR_SWIZZLE",
                    "priority": step.priority,
                    "category": "smem_bank_conflicts",
                    "provenance": "MEASURED",
                    "trigger": f"NCU observed shared-memory bank conflicts ({capture.bank_conflicts:.0f} conflicts)",
                    "action": "Apply CuTe XOR Swizzle<B,M,S> (or +8-elem row padding) to SMEM tile layout.",
                }
            )
        elif step.action == Action.COALESCE:
            sec: float | None = facts.sectors
            assert sec is not None
            mutations.append(
                {
                    "mutation_id": "FIX_WARP_COALESCING",
                    "priority": step.priority,
                    "category": "memory_coalescing",
                    "provenance": "MEASURED",
                    "trigger": f"NCU global load sectors/req = {float(sec):.2f} (ideal coalesced <= 4.0)",
                    "action": "Transpose non-contiguous operand or pack contiguous warp lanes along stride-1 dimension.",
                }
            )
        elif step.action == Action.PIPELINE:
            long_sb: float | None = facts.long_scoreboard_pct
            assert long_sb is not None
            mutations.append(
                {
                    "mutation_id": "HIDE_HBM_LATENCY_PIPELINE",
                    "priority": step.priority,
                    "category": "latency_hiding",
                    "provenance": "MEASURED",
                    "trigger": f"NCU long_scoreboard stall = {float(long_sb):.1f}%",
                    "action": "Increase async pipeline `num_stages` (+1/+2 with cp.async/TMA) and enable L2 tile swizzling (`GROUP_M=8`).",
                }
            )
        elif step.action == Action.FAST_MATH:
            mio: float | None = facts.mio_throttle_pct
            assert mio is not None
            mutations.append(
                {
                    "mutation_id": "REDUCE_MIO_SFU_PRESSURE",
                    "priority": step.priority,
                    "category": "sfu_smem",
                    "provenance": "MEASURED",
                    "trigger": f"NCU mio_throttle stall = {float(mio):.1f}%",
                    "action": "Use pre-scaled `exp2(x * log2e)`, pack GQA heads, or reduce shared-memory traffic per FMA.",
                }
            )
        elif step.action == Action.SPLIT:
            weff: float | None = facts.wave_efficiency
            assert weff is not None
            mutations.append(
                {
                    "mutation_id": "FIX_SM_WAVE_TAIL",
                    "priority": step.priority,
                    "category": "wave_quantization",
                    "provenance": "DERIVED",
                    "trigger": f"SM wave efficiency is {float(weff) * 100:.1f}% (< 80%)",
                    "action": "Enable Split-K / Stream-K / split_kv or smaller CTA tile so active CTAs evenly fill all SMs.",
                }
            )
    return mutations, blockers


def refine_kernel(
    seed: Mapping[str, Any],
    kernel_floor_us: float,
    gpu: GPU | str | None = None,
    *,
    measured_us: float | None = None,
    current_launch_mode: str | None = None,
    num_kernels_in_chain: int | None = None,
    static_shapes: bool = True,
    homogeneous_batch_launches: bool = False,
    can_fuse_megakernel: bool = False,
    target_efficiency: float | None = None,
    ptx_source: str | None = None,
    ptxas_log: str | None = None,
    ncu_csv: Any = None,
    sass_dump: Any = None,
    error_report: Mapping[str, Any] | None = None,
    bench_report: Mapping[str, Any] | None = None,
    schedule_hint: Mapping[str, Any] | None = None,
) -> tuple[refinement.Plan, dict[str, Any]]:
    """Single closed-loop kernel refinement step: Soundness -> Parity -> Launch Tax -> Microarch Mutations -> Stop Gate.

    Consumes any subset of static/compiled/measured evidence and emits priority-ordered concrete
    kernel & launch mutations plus an agent-ready `next_iteration_prompt`.
    """
    options: dict[str, Any] = effective_settings("forge")
    current_launch_mode = (
        options["launch_mode"] if current_launch_mode is None else current_launch_mode
    )
    num_kernels_in_chain = (
        options["kernels"] if num_kernels_in_chain is None else num_kernels_in_chain
    )
    target_efficiency = (
        options["target_eff"] if target_efficiency is None else target_efficiency
    )
    floor_us: float = _strict_float(
        kernel_floor_us, "kernel_floor_us", exclusive_min=0.0
    )
    if current_launch_mode not in _LAUNCH_MODES:
        raise ValueError(
            f"current_launch_mode must be one of {_LAUNCH_MODES}, got {current_launch_mode!r}"
        )
    n_k: int = _strict_int(num_kernels_in_chain, "num_kernels_in_chain", min_val=1)
    _strict_bool(static_shapes, "static_shapes")
    _strict_bool(homogeneous_batch_launches, "homogeneous_batch_launches")
    _strict_bool(can_fuse_megakernel, "can_fuse_megakernel")
    tgt_eff: float = _strict_float(
        target_efficiency, "target_efficiency", min_val=0.1, max_val=1.0
    )
    if measured_us is not None:
        _strict_float(measured_us, "measured_us", exclusive_min=0.0)

    dev: GPU = _resolve_gpu(gpu)
    cap: ArchCapability = get_arch_capability(dev)

    capture: _Capture = _capture(
        cap,
        measured_us,
        ptx_source,
        ptxas_log,
        ncu_csv,
        sass_dump,
        error_report,
        bench_report,
        schedule_hint,
    )
    facts: refinement.Evidence = capture.facts
    measured_us = facts.measured_us
    launch_plan: dict[str, Any] = plan_launch_strategy(
        floor_us / float(n_k),
        dev,
        num_kernels_in_chain=n_k,
        static_shapes=static_shapes,
        homogeneous_batch_launches=homogeneous_batch_launches,
        can_fuse_megakernel=can_fuse_megakernel,
    )
    cur_reg_info: dict[str, Any] = next(
        (r for r in launch_plan["regimes"] if r["regime"] == current_launch_mode),
        launch_plan["regimes"][0],
    )
    best_reg: str = launch_plan["recommended_regime"]
    best_wall_floor: float = float(launch_plan["recommended_wall_us"])
    review: refinement.LaunchReview = refinement.LaunchReview(
        cur_reg_info["total_wall_us"],
        cur_reg_info["launch_tax_pct"],
        best_wall_floor,
        best_reg != current_launch_mode,
        best_reg in ("persistent_megakernel", "grouped_single_launch"),
    )
    policy: refinement.Policy = refinement.Policy(
        tgt_eff,
        LAUNCH["default"].upgrade_ratio,
        LAUNCH["default"].launch_tax_pct,
        cap.max_regs_per_thread_hw,
        TUNING["default"].register_cliffs,
    )
    config: refinement.Schedule = refinement.Schedule(
        seed.get("BLOCK_M"),
        seed.get("max_regs_per_thread"),
        seed.get("num_stages"),
        seed.get("split_k"),
    )
    decision: refinement.Plan = refinement.refine(facts, review, policy, config)
    eff_vs_floor: float | None = decision.efficiency
    remaining_headroom_x: float | None = decision.headroom
    verdict: str = decision.goal.name
    should_stop: bool = decision.goal == refinement.Goal.STOP_NEAR_MODEL_FLOOR
    mutations, blockers = _render_steps(
        decision, capture, cap, launch_plan, cur_reg_info
    )
    top_actions: list[str] = [
        f"[{m['mutation_id']}] {m['action']}" for m in mutations[:3]
    ]
    next_prompt: str = (
        f"Proofline Forge Verdict: {verdict} on {dev.name} ({cap.arch}). "
        + (
            f"Measured={measured_us:.2f} us vs modeled wall floor={best_wall_floor:.2f} us (efficiency={eff_vs_floor * 100:.1f}%). "
            if (measured_us and eff_vs_floor)
            else ""
        )
        + (
            "Execute next: " + " | ".join(top_actions)
            if top_actions
            else "Run paired `proofline bench` + `ptxas --verbose` / `ncu --csv` to expose remaining bottlenecks."
        )
    )

    return decision, _sanitize_json(
        {
            "kind": "kernel_forge_iterate",
            "device": dev.name,
            "arch": cap.arch,
            "verdict": verdict,
            "should_stop": should_stop,
            "blockers": blockers,
            "kernel_floor_us": round(floor_us, 3),
            "modeled_best_wall_floor_us": round(best_wall_floor, 3),
            "measured_us": round(measured_us, 3) if measured_us is not None else None,
            "efficiency_vs_model_floor": round(eff_vs_floor, 4)
            if eff_vs_floor is not None
            else None,
            "remaining_headroom_x": round(remaining_headroom_x, 3)
            if remaining_headroom_x is not None
            else None,
            "launch_plan": launch_plan,
            "mutations": mutations,
            "evidence_summary": capture.summary,
            "next_iteration_prompt": next_prompt,
        }
    )
