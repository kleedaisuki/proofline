"""Reconcile optional measurements separately from model predictions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch.nn as nn

from proofline._utils import opt_finite_nonneg as _opt_finite_nonneg
from proofline.compiler.plans.schedules import Schedules, _aligned_eval_mode
from proofline.graph.autodiff_bounds import ComputeDAG
from proofline.hardware.arch_specs import ArchCapability
from proofline.hardware.devices import GPU


@dataclass(frozen=True)
class Evidence:
    reports: dict[str, Any]
    tiers: dict[str, str]


def gather_evidence(
    model: nn.Module,
    example_input: Any,
    raw_dag: ComputeDAG,
    device: GPU,
    cap: ArchCapability,
    dtype: str,
    eff_eval_mode: bool,
    schedules: Schedules,
    layout_rep: dict[str, Any],
    *,
    ptx_source: str | None,
    ptxas_log: str | None,
    inductor_code: str | None,
    trace_json: str | None,
    ncu_csv: str | None,
    sass_dump: str | None,
    inductor_cache: str | None,
    target_kernel_name: str | None,
    bench_report: dict[str, Any] | None,
    workload_identity: dict[str, Any],
) -> Evidence:
    ptx_perf_rep: dict[str, Any] | None = None
    ptxas_rep: dict[str, Any] | None = None
    inductor_rep: dict[str, Any] | None = None
    trace_rep: dict[str, Any] | None = None

    if ptx_source is not None:
        from proofline.evidence.ptx_perf import audit_ptx_performance

        ptx_perf_rep = audit_ptx_performance(ptx_source, device=device, ptxas_log=ptxas_log)
        ptxas_rep = ptx_perf_rep.get("ptxas_compiled")
    elif ptxas_log is not None:
        from proofline.evidence.ptx_perf import parse_ptxas_log

        ptxas_rep = parse_ptxas_log(ptxas_log, device=device)

    if inductor_code is not None:
        from proofline.presentation.ecosystem import analyze_inductor_gap

        with _aligned_eval_mode(model, eff_eval_mode):
            inductor_rep = analyze_inductor_gap(model, example_input, inductor_code, gpu=device, dtype=dtype)

    if trace_json is not None:
        from proofline.evidence.recurrent_and_gap import attribute_from_profiler_trace

        with _aligned_eval_mode(model, eff_eval_mode):
            trace_rep = attribute_from_profiler_trace(
                trace_json, model=model, example_input=example_input, gpu=device, dtype=dtype
            )

    # Full prediction snapshot passed to hardware reconciliation (includes GEMM + non-GEMM schedules + device/arch!)
    hw_rec_rep: dict[str, Any] | None = None
    if any(x is not None for x in (ncu_csv, sass_dump, inductor_cache)):
        from proofline.evidence.hw_evidence import reconcile_hardware_evidence

        pred_snapshot = {
            "model": raw_dag.name,
            "device": device.name,
            "arch": cap.arch,
            "dtype": dtype,
            "kernel_schedules": schedules.kernel_schedules,
            "non_gemm_schedules": schedules.non_gemm_schedules,
            "layout_analysis": layout_rep,
        }
        hw_rec_rep = reconcile_hardware_evidence(
            pred_snapshot,
            ncu_csv=ncu_csv,
            sass_dump=sass_dump,
            inductor_cache=inductor_cache,
            ptxas_log=ptxas_rep,
            device=device,
            target_kernel_name=target_kernel_name,
        )

    bench_val_info: dict[str, Any] | None = None
    paired_ev = "UNMEASURED"
    if bench_report is not None:
        from proofline.experiments.bench import validate_bench_report

        b_ok, b_tier, b_reason = validate_bench_report(
            bench_report,
            expected_device=device.name,
            expected_dtype=dtype,
            expected_workload=workload_identity,
            require_workload_binding=True,
        )
        paired_ev = b_tier if b_ok else ("UNMATCHED_WORKLOAD" if b_tier == "UNMATCHED_WORKLOAD" else "UNMEASURED")
        bench_val_info = {"valid": b_ok, "derived_evidence_tier": paired_ev, "reason": b_reason}

    external_evidence = {
        "ptx_performance_audit": ptx_perf_rep,
        "ptxas_compiled_audit": ptxas_rep,
        "inductor_gap_audit": inductor_rep,
        "profiler_trace_audit": trace_rep,
        "hardware_reconciliation": hw_rec_rep,
        "paired_benchmark": bench_report if isinstance(bench_report, dict) else None,
        "paired_benchmark_validation": bench_val_info,
    }

    ptx_ev = "STATIC" if (ptx_perf_rep is not None and ptx_perf_rep.get("n_kernels", 0) > 0) else "UNAVAILABLE"
    if ptx_perf_rep is not None:
        ptxas_ev = str((ptx_perf_rep.get("evidence") or {}).get("ptxas_registers_and_spills", "UNAVAILABLE"))
    elif ptxas_rep is not None:
        ptxas_ev = str(ptxas_rep.get("evidence", "UNAVAILABLE"))
    else:
        ptxas_ev = "UNAVAILABLE"
    ind_ev = (
        "STATIC"
        if (inductor_rep is not None and len(inductor_rep.get("triton_kernel_details") or ()) > 0)
        else ("UNPARSED" if inductor_rep is not None else "UNAVAILABLE")
    )
    _trace_busy = _opt_finite_nonneg(trace_rep.get("gpu_busy_us_per_step")) if isinstance(trace_rep, dict) else None
    trace_ev = (
        "MEASURED"
        if (_trace_busy is not None and _trace_busy > 0.0)
        else ("UNPARSED" if trace_rep is not None else "UNAVAILABLE")
    )

    rec_tiers = (hw_rec_rep or {}).get("evidence_tiers") or {}
    evidence_tiers = {
        "shapes_strides_dtypes": "STATIC",
        "cta_counts_tails_smem_swizzle_sectors": "DERIVED",
        "register_pressure_occupancy_l2_latency": "ESTIMATED",
        "ptx_instruction_audit": ptx_ev,
        "ptxas_registers_and_spills": ptxas_ev,
        "inductor_source_features": ind_ev,
        "baseline_profiler_trace": trace_ev,
        "ncu_hardware_counters": rec_tiers.get("ncu_hardware_counters", "UNAVAILABLE"),
        "sass_disassembly": rec_tiers.get("sass_disassembly", "UNAVAILABLE"),
        "inductor_cache_artifacts": rec_tiers.get("inductor_cache_artifacts", "UNAVAILABLE"),
        "paired_candidate_speedup": paired_ev,
    }

    return Evidence(external_evidence, evidence_tiers)
