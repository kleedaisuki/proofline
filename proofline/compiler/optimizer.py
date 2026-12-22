"""
optimizer -- Multi-Layer Low-Level GPU Kernel & Counterfactual Graph Optimization Planner.

Unifies Proofline's hardware capability model (`arch_specs`), tensor layout/stride/coalescing &
SMEM bank-conflict analyzer (`layout_analyzer`), multi-candidate GEMM/2D-SRAM schedule & Z3
constraint solver (`schedule_solver`), fusion blueprint (`fusion_blueprint`), and PTX/ptxas/Inductor
static performance auditor (`ptx_perf`) into a single layered planner (`optimize_module`,
`proofline optimize`, MCP `proofline_optimize`):

  Depths (`--depth`):
    - `graph`       : baseline + canonical DAG + tensor layout/stride/copy analysis + self-consistent counterfactual plans
    - `kernel`      : + fusion blueprint + dense GEMM / exact 1x1-Conv competitive tile/Split-K/Stream-K solver
    - `warp`        : + warp 32B sector coalescing + SMEM 32-bank/XOR-swizzle + register-cliff occupancy + Little's Law + optional Z3 schedule certificate
    - `instruction` : + ISA MMA/TMA pipeline contract + FP16-accum precision gate + external PTX / ptxas-log / Inductor / trace audits

Strict scientific & mathematical invariants:
  - Every counterfactual plan (`P0..P3`) comes from a SINGLE internally consistent execution model
    with matched `(phase, eval_mode, dtype, device)` scope — never splicing time from one plan with
    HBM from another, and never double-counting epilogue savings on top of an already fused plan.
  - Non-finite floats are never silently converted to `0.0`: required cost inputs are validated
    before comparisons/sorting, and missing metrics are encoded explicitly as `None`.
  - Per-claim evidence provenance strictly separates `STATIC`, `DERIVED`, `ESTIMATED`, `COMPILED`
    (matched backend log only), and `MEASURED` (paired speedup remains `UNMEASURED` on single traces).
"""

from __future__ import annotations

import math
from typing import Any

import torch.nn as nn

from proofline.compiler.canonical import trace_canonical_dag
from proofline.compiler.fusion_blueprint import plan_fusion_blueprint
from proofline.compiler.megakernel import analyze_inter_kernel_boundaries
from proofline.compiler.plans.certification import (
    evaluate_blueprint_step_certification as evaluate_blueprint_step_certification,
)
from proofline.compiler.plans.certification import (
    evaluate_megakernel_certification as evaluate_megakernel_certification,
)
from proofline.compiler.plans.comparison import Comparison, compare_execution_plans
from proofline.compiler.plans.constraints import _budget_tol_mb as _budget_tol_mb
from proofline.compiler.plans.constraints import (
    _extract_primary_baseline_act_mb as _extract_primary_baseline_act_mb,
)
from proofline.compiler.plans.constraints import (
    _infer_blueprint_has_work_standalone as _infer_blueprint_has_work_standalone,
)
from proofline.compiler.plans.constraints import (
    _infer_blueprint_scope as _infer_blueprint_scope,
)
from proofline.compiler.plans.constraints import (
    _matches_serialized_ratio as _matches_serialized_ratio,
)
from proofline.compiler.plans.constraints import _raw_first as _raw_first
from proofline.compiler.plans.constraints import (
    _require_finite_nonneg,
    _round_preserve_pos,
)
from proofline.compiler.plans.constraints import (
    _validate_kernel_lat_entry as _validate_kernel_lat_entry,
)
from proofline.compiler.plans.diagnostics import schedule_diagnostics
from proofline.compiler.plans.frontier import Frontier
from proofline.compiler.plans.manifest import (
    _validate_blueprint_completeness as _validate_blueprint_completeness,
)
from proofline.compiler.plans.occupancy import occupancy_snapshot
from proofline.compiler.plans.presentation import (
    _revalidate_plan_paired_benchmark as _revalidate_plan_paired_benchmark,
)
from proofline.compiler.plans.presentation import (
    format_optimization_plan as format_optimization_plan,
)
from proofline.compiler.plans.provenance import Evidence, gather_evidence
from proofline.compiler.plans.scaffold import (
    _emit_triton_autotune_scaffold as _emit_triton_autotune_scaffold,
)
from proofline.compiler.plans.schedules import (
    _DEPTH_RANK,
    Schedules,
    _aligned_eval_mode,
    plan_schedules,
)
from proofline.compiler.plans.schedules import VALID_DEPTHS as VALID_DEPTHS
from proofline.config import effective_settings
from proofline.graph.autodiff_bounds import (
    ComputeDAG,
    dag_from_torch_module,
    evaluate_dag_bounds,
)
from proofline.graph.meter import _parse_dtype, report_from_dag
from proofline.graph.trace import require_complete_dag, require_complete_report
from proofline.hardware.arch_specs import (
    get_arch_capability,
)
from proofline.hardware.devices import GPU, parse_device_spec
from proofline.scheduling.layout_analyzer import analyze_dag_layouts


def _sanitize_json_tree(obj: Any) -> Any:
    """Convert non-finite floats to `None` (NEVER `0.0`!) so JSON stays strict without fabricating zero costs."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_tree(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_tree(v) for v in obj]
    return obj


def optimize_module(
    model: nn.Module,
    example_input: Any,
    gpu: GPU | str | None = None,
    *,
    dtype: str | None = None,
    depth: str | None = None,
    top_k: int | None = None,
    eval_mode: bool | None = None,
    include_backward: bool = False,
    recompute_policy: str = "auto",
    memory_budget_mb: float | None = None,
    max_regs_per_thread: int | None = None,
    emit_triton: bool = False,
    use_z3: bool = False,
    ptx_source: str | None = None,
    ptxas_log: str | None = None,
    inductor_code: str | None = None,
    trace_json: str | None = None,
    ncu_csv: str | None = None,
    sass_dump: str | None = None,
    inductor_cache: str | None = None,
    target_kernel_name: str | None = None,
    bench_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Produce a layered, hardware-grounded low-level optimization plan for a PyTorch `nn.Module`."""
    defaults: dict[str, Any] = effective_settings("optimize")
    if depth is None:
        depth = defaults["depth"]
    if top_k is None:
        top_k = defaults["top_k"]
    if max_regs_per_thread is None:
        max_regs_per_thread = defaults["max_regs"]
    if gpu is None:
        gpu = defaults["gpu"]
    d_norm = str(depth).strip().lower()
    if d_norm not in VALID_DEPTHS:
        raise ValueError(f"depth must be one of {VALID_DEPTHS}, got {depth!r}")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0 or top_k > 20:
        raise ValueError(f"top_k must be an integer in [1, 20], got {top_k!r}")
    if not isinstance(include_backward, bool):
        raise ValueError(f"include_backward must be a bool, got {include_backward!r}")
    if eval_mode is None:
        eff_eval_mode = not include_backward
    else:
        if not isinstance(eval_mode, bool):
            raise ValueError(f"eval_mode must be a bool or None, got {eval_mode!r}")
        eff_eval_mode = eval_mode
    if not isinstance(emit_triton, bool):
        raise ValueError(f"emit_triton must be a bool, got {emit_triton!r}")
    if not isinstance(use_z3, bool):
        raise ValueError(f"use_z3 must be a bool, got {use_z3!r}")
    if (
        isinstance(max_regs_per_thread, bool)
        or not isinstance(max_regs_per_thread, int)
        or max_regs_per_thread < 1
        or max_regs_per_thread > 255
    ):
        raise ValueError(f"max_regs_per_thread must be an integer in [1, 255], got {max_regs_per_thread!r}")
    if recompute_policy not in ("auto", "store_all", "recompute_cheap"):
        raise ValueError(
            f"recompute_policy must be one of ('auto', 'store_all', 'recompute_cheap'), got {recompute_policy!r}"
        )
    if memory_budget_mb is not None:
        if (
            isinstance(memory_budget_mb, bool)
            or not isinstance(memory_budget_mb, (int, float))
            or not math.isfinite(float(memory_budget_mb))
            or float(memory_budget_mb) <= 0.0
        ):
            raise ValueError(f"memory_budget_mb must be a finite number > 0 or None, got {memory_budget_mb!r}")
        if not include_backward:
            raise ValueError("memory_budget_mb requires include_backward=True")

    dtype = defaults["dtype"] if dtype is None else dtype
    _parse_dtype(dtype)
    if isinstance(gpu, str):
        device, _ = parse_device_spec(gpu)
    else:
        device = gpu

    cap = get_arch_capability(device)
    d_rank = _DEPTH_RANK[d_norm]
    phase_scope = "fwd_bwd" if include_backward else "fwd"

    # 1. Graph & Layout layer under unified execution contract (preserves every submodule's exact `.training` flag end-to-end!)
    from proofline.experiments.bench import build_workload_identity

    workload_identity = build_workload_identity(
        model,
        example_input,
        dtype=dtype,
        eval_mode=eff_eval_mode,
        phase_scope=phase_scope,
    )
    with _aligned_eval_mode(model, eff_eval_mode):
        raw_dag: ComputeDAG = dag_from_torch_module(
            model, example_input, dtype=dtype, gpu=device, eval_mode=eff_eval_mode, enable_grad=include_backward
        )
        require_complete_dag(raw_dag)
        m_rep: dict[str, Any] = report_from_dag(raw_dag, device, dtype=dtype)
        require_complete_report(m_rep)
        canon_dag, canon_stats = trace_canonical_dag(
            model, example_input, dtype=dtype, gpu=device, eval_mode=eff_eval_mode
        )
    ev_canon = evaluate_dag_bounds(canon_dag, device, phase="train_store" if include_backward else "forward")
    ev_canon_fwd = evaluate_dag_bounds(canon_dag, device, phase="forward") if include_backward else ev_canon
    layout_rep = analyze_dag_layouts(raw_dag, device)

    t_eager_fwd_us = _require_finite_nonneg(m_rep["T_eager_us"], "T_eager_us")
    t_stage_fwd_us = _require_finite_nonneg(m_rep["T_stage_fwd_us"], "T_stage_fwd_us")
    t_stage_train_us = _require_finite_nonneg(m_rep["T_stage_train_us"], "T_stage_train_us")
    t_canon_stage_us = _require_finite_nonneg(ev_canon["T_stage_floor_us"], "T_canon_stage_us")
    t_abs_floor_us = _require_finite_nonneg(ev_canon["T_abs_floor_us"], "T_abs_floor_us")
    t_fwd_abs_floor_us = _require_finite_nonneg(ev_canon_fwd["T_abs_floor_us"], "T_abs_floor_fwd_us")
    hbm_unfused_mb = _require_finite_nonneg(m_rep["Q_unfused_MB"], "Q_unfused_MB")
    _require_finite_nonneg(m_rep["Q_fused_MB"], "Q_fused_MB")
    # Fail closed on missing canonical stage HBM — NEVER cross-splice from `m_rep["Q_fused_MB"]`!
    if "Q_stage_MB" not in ev_canon or ev_canon["Q_stage_MB"] is None:
        raise ValueError("evaluate_dag_bounds did not return required canonical 'Q_stage_MB'")
    hbm_canon_stage_mb = _require_finite_nonneg(ev_canon["Q_stage_MB"], "Q_canon_stage_MB")

    schedules: Schedules = plan_schedules(
        model,
        example_input,
        raw_dag,
        device,
        dtype=dtype,
        eff_eval_mode=eff_eval_mode,
        include_backward=include_backward,
        max_regs_per_thread=max_regs_per_thread,
        memory_budget_mb=memory_budget_mb,
        phase_scope=phase_scope,
        recompute_policy=recompute_policy,
        top_k=top_k,
        d_rank=d_rank,
        plan_fusion_blueprint=plan_fusion_blueprint,
    )
    evidence: Evidence = gather_evidence(
        model,
        example_input,
        raw_dag,
        device,
        cap,
        dtype,
        eff_eval_mode,
        schedules,
        layout_rep,
        ptx_source=ptx_source,
        ptxas_log=ptxas_log,
        inductor_code=inductor_code,
        trace_json=trace_json,
        ncu_csv=ncu_csv,
        sass_dump=sass_dump,
        inductor_cache=inductor_cache,
        target_kernel_name=target_kernel_name,
        bench_report=bench_report,
        workload_identity=workload_identity,
    )
    warp_summary, instruction_summary = schedule_diagnostics(
        schedules,
        layout_rep,
        evidence.reports,
        device,
        cap,
        dtype,
        d_rank,
        max_regs_per_thread,
        use_z3,
    )

    # 5b. Inter-Kernel Boundary Tax & Persistent Megakernel Analysis (strictly eval-mode forward inference ONLY!)
    if eff_eval_mode and not include_backward:
        megakernel_rep: dict[str, Any] = dict(
            analyze_inter_kernel_boundaries(
                canon_dag,
                device,
                dtype=dtype,
                blueprint=schedules.bp_raw if schedules.bp_val_info["whole_plan_feasible"] else None,
                t_abs_floor_us=t_abs_floor_us,
                max_regs_per_thread=max_regs_per_thread,
            )
        )
    else:
        excl_regime = "training_scope_excluded" if include_backward else "train_mode_forward_excluded"
        excl_reason = (
            "persistent_megakernel_analysis_is_forward_inference_only"
            if include_backward
            else "persistent_megakernel_analysis_requires_eval_mode_inference"
        )
        megakernel_rep = {
            "applicable": False,
            "model": raw_dag.name,
            "device": device.name,
            "arch": cap.arch,
            "dtype": dtype,
            "n_stages": len(canon_dag.nodes),
            "n_boundaries": max(0, len(canon_dag.nodes) - 1),
            "n_dep_boundaries": 0,
            "megakernel_feasible": False,
            "certified_megakernel_feasible": False,
            "certified_bounds_consistent": False,
            "certified_speedup_vs_seq_graph_x": None,
            "regime": excl_regime,
            "infeasibility_reasons": [excl_reason],
            "recommendation": "Persistent megakernel boundary analysis applies strictly to eval-mode forward inference (eval_mode=True, include_backward=False).",
            "evidence_tier": "UNAVAILABLE",
        }

    comparison: Comparison = compare_execution_plans(
        schedules,
        raw_dag,
        device,
        megakernel_rep=megakernel_rep,
        canon_stats=canon_stats,
        layout_rep=layout_rep,
        m_rep=m_rep,
        phase_scope=phase_scope,
        include_backward=include_backward,
        eff_eval_mode=eff_eval_mode,
        d_rank=d_rank,
        memory_budget_mb=memory_budget_mb,
        t_abs_floor_us=t_abs_floor_us,
        t_fwd_abs_floor_us=t_fwd_abs_floor_us,
        t_canon_stage_us=t_canon_stage_us,
        t_eager_fwd_us=t_eager_fwd_us,
        hbm_canon_stage_mb=hbm_canon_stage_mb,
        hbm_unfused_mb=hbm_unfused_mb,
        evaluate_dag_bounds=evaluate_dag_bounds,
    )
    frontier: Frontier = comparison.frontier

    # Optional Triton autotune + benchmark scaffold (prefer first FEASIBLE schedule!)
    triton_scaffold: str | None = None
    if emit_triton and schedules.kernel_schedules:
        ks_triton = next(
            (ks for ks in schedules.kernel_schedules if ks.get("best_schedule") is not None),
            schedules.kernel_schedules[0],
        )
        triton_scaffold = _emit_triton_autotune_scaffold(ks_triton, device, dtype, include_backward=include_backward)

    validation_protocol = [
        "1. Numerical parity: validate forward (and backward `gradcheck` if training) against FP32 PyTorch reference before benchmarking.",
        f"2. Compiler check: inspect matched `ptxas --verbose` output for 0 spills and SMEM <= {cap.max_smem_per_cta_kb:.0f} KiB/CTA on {cap.arch}.",
        "3. Pre-GPU audit: run `proofline lint-triton` and `proofline verify-ptx --perf --strict` on generated kernels.",
        "4. Paired idle-GPU benchmark: verify GPU util <= 5% via `nvidia-smi`, benchmark baseline vs candidate on identical inputs/dtype/mode, and reject any regression.",
    ]

    arch_capability_snapshot: dict[str, Any] = occupancy_snapshot(
        cap,
        device,
        schedules.kernel_schedules,
        schedules.non_gemm_schedules,
    )
    result: dict[str, Any] = {
        "model": raw_dag.name,
        "device": device.name,
        "arch": cap.arch,
        "dtype": dtype,
        "depth": d_norm,
        "workload_identity": workload_identity,
        "execution_contract": {
            "phase_scope": phase_scope,
            "eval_mode": eff_eval_mode,
            "include_backward": include_backward,
            "recompute_policy": recompute_policy if include_backward else None,
            "memory_budget_mb": float(memory_budget_mb) if memory_budget_mb is not None else None,
            "activation_budget_evaluated": comparison.budget_evaluated,
            "max_regs_per_thread": max_regs_per_thread,
        },
        "arch_capability_snapshot": arch_capability_snapshot,
        "bounds_summary_us": {
            "T_eager_us": _round_preserve_pos(t_eager_fwd_us, 3),
            "T_eager_fwd_us": _round_preserve_pos(t_eager_fwd_us, 3),
            "T_baseline_phase_us": _round_preserve_pos(comparison.baseline_us, 3),
            "baseline_phase_is_proxy": comparison.is_baseline_proxy,
            "T_stage_fwd_us": _round_preserve_pos(t_stage_fwd_us, 3),
            "T_stage_train_us": _round_preserve_pos(t_stage_train_us, 3),
            "T_canonical_stage_us": _round_preserve_pos(t_canon_stage_us, 3),
            "T_abs_floor_us": _round_preserve_pos(t_abs_floor_us, 3),
            "T_abs_floor_us_raw": t_abs_floor_us,
            "T_abs_floor_fwd_us": _round_preserve_pos(t_fwd_abs_floor_us, 3),
            "T_abs_floor_fwd_us_raw": t_fwd_abs_floor_us,
            "dag_work_valid": schedules.dag_work_valid,
            "compiler_captures_headroom_pct": frontier.compiler_captures_pct,
            "headroom_status": frontier.headroom_status,
            "unconstrained_compiler_captures_headroom_pct": frontier.unconstrained_compiler_captures_pct,
            "unconstrained_headroom_status": frontier.unconstrained_headroom_status,
            "inconsistent_bounds": frontier.inconsistent_bounds,
            "inconsistent_bounds_reason": frontier.inconsistent_bounds_reason,
            "inconsistent_plan_ids": frontier.inconsistent_plan_ids,
            "below_floor_plan_ids": frontier.below_floor_plan_ids,
            "upstream_veto_plan_ids": frontier.upstream_veto_plan_ids,
            "inconsistent_bounds_reasons_by_plan": frontier.inconsistent_reasons_by_plan,
        },
        "canonical_stats": canon_stats,
        "layout_analysis": layout_rep,
        "inter_kernel_boundary_analysis": megakernel_rep,
        "counterfactual_plans": frontier.counterfactual_plans,
        "pareto_frontier_unconstrained": frontier.pareto_unconstrained,
        "pareto_frontier_effort_latency": frontier.pareto_frontier,
        "pareto_frontier": frontier.pareto_frontier,
        "budget_feasible_pareto_frontier": frontier.budget_verified_pareto if comparison.budget_requested else None,
        "epilogue_fusion_opportunities": comparison.epilogue_opportunities,
        "blueprint_summary": schedules.blueprint_summary,
        "gemm_schedule_coverage": schedules.gemm_coverage_info,
        "kernel_schedules": schedules.kernel_schedules,
        "non_gemm_schedules": schedules.non_gemm_schedules,
        "schedule_assignments": schedules.schedule_assignments,
        "warp_analysis": warp_summary,
        "instruction_analysis": instruction_summary,
        "external_evidence": evidence.reports,
        "triton_scaffold": triton_scaffold,
        "evidence_tiers": {
            **evidence.tiers,
            "inter_kernel_megakernel_model": str(megakernel_rep.get("evidence_tier", "UNAVAILABLE")),
        },
        "validation_protocol": validation_protocol,
    }
    return _sanitize_json_tree(result)
