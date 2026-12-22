"""Evidence-based attribution, actionable residuals and stopping decisions."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch.nn as nn

from proofline._utils import opt_finite_nonneg as _opt_finite_nonneg
from proofline.compiler.optimizer import optimize_module
from proofline.config import settings
from proofline.evidence.hw_evidence import reconcile_hardware_evidence
from proofline.evidence.ptx_perf import audit_ptx_performance, inspect_inductor_kernels
from proofline.experiments.optimization.policy import option
from proofline.experiments.optimization.runtime import (
    _finite_pos,
    _normalize_bound_label,
    _resolve_gpu_device,
    _strict_int,
    evidence_source,
)
from proofline.experiments.optimization.signals import _has_positive_hw_defect
from proofline.graph.meter import _parse_dtype, analyze
from proofline.graph.trace import require_complete_report
from proofline.hardware.devices import GPU


def diagnose_optimization_gap(
    *,
    model: nn.Module | None = None,
    example_input: Any = None,
    gpu: GPU | str | Path | None = None,
    dtype: str | None = None,
    eval_mode: bool = True,
    opt_plan: Mapping[str, Any] | None = None,
    analysis: Mapping[str, Any] | None = None,
    measured_latency_us: float | None = None,
    ptx_source: str | Path | None = None,
    ptxas_log: str | Path | None = None,
    ncu_csv: str | Path | Mapping[str, Any] | None = None,
    sass_dump: str | Path | Mapping[str, Any] | None = None,
    inductor_cache: str | Path | Mapping[str, Any] | None = None,
    inductor_code: str | Path | None = None,
    history: Sequence[Mapping[str, Any]] | None = None,
    target_efficiency: float | None = None,
    patience_no_gain: int | None = None,
    min_remaining_headroom_x: float | None = None,
) -> dict[str, Any]:
    """Decompose `T_measured - T_roofline_floor` (or static eager gap) into ranked actions + stopping decision."""
    gpu = option("gpu", gpu)
    dtype = option("dtype", dtype)
    target_efficiency = option("target_efficiency", target_efficiency)
    patience_no_gain = option("patience", patience_no_gain)
    min_remaining_headroom_x = option("min_headroom", min_remaining_headroom_x)
    if isinstance(target_efficiency, bool) or not isinstance(target_efficiency, (int, float)):
        raise ValueError(f"target_efficiency must be a finite number in (0, 1], got {target_efficiency!r}")
    target_efficiency_f = float(target_efficiency)
    if not (math.isfinite(target_efficiency_f) and 0.0 < target_efficiency_f <= 1.0):
        raise ValueError(f"target_efficiency must be in (0, 1], got {target_efficiency!r}")
    target_efficiency = target_efficiency_f
    patience_no_gain = _strict_int(patience_no_gain, "patience_no_gain", min_val=1, max_val=100)
    min_headroom = _finite_pos(min_remaining_headroom_x, "min_remaining_headroom_x")
    if measured_latency_us is not None:
        measured_latency_us = _finite_pos(measured_latency_us, "measured_latency_us")

    gpu_obj = _resolve_gpu_device(gpu)
    _parse_dtype(dtype)

    if analysis is None and model is not None:
        if example_input is None:
            raise ValueError("example_input is required when model is provided")
        analysis = analyze(model, example_input, gpu_obj, dtype=dtype, eval_mode=eval_mode)
    if analysis is not None:
        require_complete_report(analysis)
    attribution: Mapping[str, Any] = settings("gap_attribution")
    if opt_plan is None and model is not None:
        if example_input is None:
            raise ValueError("example_input is required when model is provided")
        opt_plan = optimize_module(
            model,
            example_input,
            gpu=gpu_obj,
            dtype=dtype,
            depth="kernel",
            eval_mode=eval_mode,
            include_backward=not eval_mode,
        )

    t_stage_opt: float | None = None
    t_eager_opt: float | None = None
    t_abs_opt: float | None = None
    bound_lbl = "unknown"
    if isinstance(analysis, Mapping):
        stage_keys = ("T_stage_fwd_us",) if eval_mode else ("T_stage_train_us",)
        for sk in stage_keys:
            sv = _opt_finite_nonneg(analysis.get(sk))
            if sv is not None and sv > 0.0:
                t_stage_opt = sv
                break
        t_eager_opt = (
            _opt_finite_nonneg(analysis.get("T_eager_us"))
            if eval_mode
            else _opt_finite_nonneg(analysis.get("T_eager_train_us"))
        )
        if eval_mode:
            t_abs_opt = _opt_finite_nonneg(analysis.get("T_abs_floor_fwd_us"))
        else:
            t_abs_opt = _opt_finite_nonneg(analysis.get("T_abs_floor_us"))
        bound_lbl = _normalize_bound_label(analysis.get("binding") or analysis.get("bound"))
    if isinstance(opt_plan, Mapping):
        bsum = opt_plan.get("bounds_summary_us")
        if isinstance(bsum, Mapping):
            if t_stage_opt is None or t_stage_opt <= 0.0:
                floor_keys = (
                    ("T_stage_fwd_us", "stage_fused_floor_us")
                    if eval_mode
                    else ("T_stage_train_us",)
                )
                for fk in floor_keys:
                    fv = _opt_finite_nonneg(bsum.get(fk))
                    if fv is not None and fv > 0.0:
                        t_stage_opt = fv
                        break
            if t_eager_opt is None or t_eager_opt <= 0.0:
                eager_keys = (
                    ("T_eager_us", "T_eager_fwd_us", "eager_baseline_us")
                    if eval_mode
                    else ("T_eager_train_us",)
                )
                for ek in eager_keys:
                    ev = _opt_finite_nonneg(bsum.get(ek))
                    if ev is not None and ev > 0.0:
                        t_eager_opt = ev
                        break
            if t_abs_opt is None or t_abs_opt <= 0.0:
                if eval_mode:
                    t_abs_opt = (
                        _opt_finite_nonneg(bsum.get("T_abs_floor_fwd_us"))
                        or _opt_finite_nonneg(bsum.get("T_abs_floor_us"))
                        or _opt_finite_nonneg(bsum.get("abs_floor_us"))
                    )
                else:
                    t_abs_opt = _opt_finite_nonneg(bsum.get("T_abs_floor_us"))

    # Use absolute roofline floor when present (strictly <= stage floor) so gap/efficiency/stopping reflect true hardware headroom.
    if t_abs_opt is not None and t_abs_opt > 0.0 and t_stage_opt is not None and t_stage_opt > 0.0:
        t_floor_us = min(t_stage_opt, t_abs_opt)
    elif t_abs_opt is not None and t_abs_opt > 0.0:
        t_floor_us = t_abs_opt
    elif t_stage_opt is not None and t_stage_opt > 0.0:
        t_floor_us = t_stage_opt
    else:
        t_floor_us = 0.0
    t_eager_us = t_eager_opt if (t_eager_opt is not None and t_eager_opt > 0.0) else t_floor_us
    t_abs_floor_us = t_abs_opt if (t_abs_opt is not None and t_abs_opt > 0.0) else 0.0

    has_modeled_floor = bool(t_floor_us > 0.0)
    has_measured = measured_latency_us is not None
    ref_us = float(measured_latency_us) if has_measured else max(t_eager_us, t_floor_us)
    evidence_tier = "MEASURED_VS_FLOOR" if has_measured else "STATIC_ESTIMATE"

    model_underestimate = bool(has_measured and has_modeled_floor and measured_latency_us < t_floor_us * attribution["floor_ratio"])
    floor_trustworthy = bool(has_modeled_floor and not model_underestimate)
    total_gap_us = max(0.0, ref_us - t_floor_us) if floor_trustworthy else 0.0
    achieved_eff = (
        min(1.0, t_floor_us / ref_us)
        if (floor_trustworthy and ref_us > 0.0)
        else None
    )
    if floor_trustworthy and ref_us > t_floor_us:
        _raw_hr = ref_us / t_floor_us
        rem_headroom_x: float | None = _raw_hr if math.isfinite(_raw_hr) else None
    else:
        rem_headroom_x = 1.0 if floor_trustworthy else None

    # Collect hardware evidence if supplied
    recon_rep: dict[str, Any] | None = None
    if any(x is not None for x in (ncu_csv, sass_dump, inductor_cache, ptxas_log)):
        recon_rep = reconcile_hardware_evidence(
            dict(opt_plan) if isinstance(opt_plan, Mapping) else None,
            ncu_csv=evidence_source(ncu_csv),
            sass_dump=evidence_source(sass_dump),
            inductor_cache=evidence_source(inductor_cache),
            ptxas_log=ptxas_log,
            device=gpu_obj,
        )
    ptx_rep = audit_ptx_performance(ptx_source, device=gpu_obj, ptxas_log=ptxas_log) if ptx_source is not None else None
    ind_rep = inspect_inductor_kernels(inductor_code) if inductor_code is not None else None

    buckets: list[dict[str, Any]] = []
    attributed_us = 0.0

    def _add_bucket(
        bucket: str,
        est_us: float,
        tier: str,
        action_type: str,
        guidance: str,
        *,
        target: str = "model",
        signals: list[str] | None = None,
    ) -> None:
        nonlocal attributed_us
        capped = max(0.0, min(est_us, max(0.0, total_gap_us - attributed_us))) if (floor_trustworthy and total_gap_us > 0.0) else 0.0
        if capped <= 0.0 and not signals:
            return
        attributed_us += capped
        exp_sp_raw = (ref_us / max(1e-9, ref_us - capped)) if (floor_trustworthy and ref_us > 0.0 and capped > 0.0) else (1.0 if floor_trustworthy else None)
        exp_sp = exp_sp_raw if (exp_sp_raw is not None and math.isfinite(exp_sp_raw)) else None
        raw_share = (100.0 * (capped / total_gap_us)) if (floor_trustworthy and total_gap_us > 0.0) else 0.0
        if not math.isfinite(raw_share):
            raw_share = 0.0
        buckets.append(
            {
                "bucket": bucket,
                "estimated_gap_us": round(capped, 4) if floor_trustworthy else None,
                "share_of_gap_pct": round(raw_share, 2) if floor_trustworthy else None,
                "_share_of_gap_pct_raw": raw_share,
                "expected_speedup_x": round(exp_sp, 4) if exp_sp is not None else None,
                "evidence_tier": tier,
                "action_type": action_type,
                "target": target,
                "guidance": guidance,
                "signals": list(signals or []),
            }
        )

    # Bucket 1 & 2: Structural copies & unfused intermediate HBM savings (evaluated before dispatch overhead so static gaps are not pre-empted by launch overhead)
    if isinstance(opt_plan, Mapping):
        lay = opt_plan.get("layout_analysis")
        if isinstance(lay, Mapping):
            copy_us = _opt_finite_nonneg(lay.get("est_explicit_copy_us")) or 0.0
            n_copies = int(lay.get("n_copy_events") or 0)
            n_align = int(lay.get("n_alignment_issues") or 0)
            n_coal = int(lay.get("n_coalescing_hotspots") or 0)
            if copy_us > 0.0 or n_copies > 0 or n_align > 0 or n_coal > 0:
                sigs = []
                if n_copies > 0:
                    sigs.append(f"copy_events={n_copies} (est {copy_us:.2f} us)")
                if n_align > 0:
                    sigs.append(f"alignment_issues={n_align}")
                if n_coal > 0:
                    sigs.append(f"coalescing_hotspots={n_coal}")
                _add_bucket(
                    "implicit_copy_and_layout",
                    copy_us,
                    "STATIC_BOUND",
                    "eliminate_copies_and_align_layout",
                    "Remove redundant `.contiguous()`/transpose materializations and pad/align innermost strides to 16B.",
                    signals=sigs,
                )

        # Unfused intermediate HBM traffic / fusion blueprint savings
        plans_list = opt_plan.get("counterfactual_plans")
        if isinstance(plans_list, list):
            p0_lat = None
            best_fused_lat = None
            best_fused_id = None
            for pl in plans_list:
                if not isinstance(pl, Mapping):
                    continue
                pid = str(pl.get("plan_id") or "")
                lat_p = _opt_finite_nonneg(pl.get("est_latency_us_raw", pl.get("est_latency_us")))
                if lat_p is None:
                    continue
                if pid.startswith("P0"):
                    p0_lat = lat_p
                elif pl.get("feasible") is True and pl.get("certified_feasible") is True and pl.get("bounds_consistent") is not False:
                    if best_fused_lat is None or lat_p < best_fused_lat:
                        best_fused_lat = lat_p
                        best_fused_id = pid
            if p0_lat is not None and best_fused_lat is not None and p0_lat > best_fused_lat:
                _add_bucket(
                    "unfused_intermediate_hbm",
                    p0_lat - best_fused_lat,
                    "STATIC_BOUND",
                    "fuse_memory_bound_stages",
                    f"Apply fusion plan {best_fused_id} to eliminate intermediate HBM round-trips.",
                    target=str(best_fused_id),
                    signals=[f"{best_fused_id}: {p0_lat:.2f} us -> {best_fused_lat:.2f} us"],
                )

        # Tail-wave / low occupancy from solved kernel schedules
        k_scheds = opt_plan.get("kernel_schedules")
        if isinstance(k_scheds, list):
            low_occ_sigs: list[str] = []
            for ks in k_scheds:
                if not isinstance(ks, Mapping):
                    continue
                bs = ks.get("best_schedule")
                if isinstance(bs, Mapping):
                    occ_p = _opt_finite_nonneg(bs.get("occupancy_pct"))
                    if occ_p is not None and occ_p < attribution["low_occupancy_pct"]:
                        low_occ_sigs.append(f"{ks.get('target')}: occupancy={occ_p:.1f}%")
            if low_occ_sigs:
                _add_bucket(
                    "tail_wave_or_low_occupancy",
                    0.0,
                    "DERIVED",
                    "retune_tile_splitk_or_warps",
                    "Reduce register/SMEM footprint or enable Split-K/Stream-K to raise active CTAs/SM.",
                    signals=low_occ_sigs[:attribution["signal_limit"]],
                )

    # Bucket 3: Launch & eager dispatch overhead (ONLY when an explicit stage floor exists — never absorb unknown stage-to-absolute-roofline gap into launch overhead!)
    if (
        t_stage_opt is not None
        and 0.0 < t_stage_opt < t_eager_us
        and floor_trustworthy
        and not has_measured
        and total_gap_us > 0.0
    ):
        _add_bucket(
            "launch_and_dispatch_overhead",
            t_eager_us - t_stage_opt,
            "STATIC_BOUND",
            "capture_cuda_graph_or_fuse_small_ops",
            "Capture static subgraphs with CUDA Graphs or fuse sequential small ops via torch.compile / Triton.",
            signals=[f"T_eager_us={t_eager_us:.2f} vs T_stage_floor_us={t_stage_opt:.2f}"],
        )

    # Buckets 5-7: Hardware-evidenced defects (spills, bank conflicts, uncoalesced GMEM)
    spill_sigs: list[str] = []
    bc_sigs: list[str] = []
    gmem_sigs: list[str] = []
    has_ncu_gmem_sig = False
    has_sass_gmem_sig = False
    if isinstance(recon_rep, Mapping):
        for chk in (recon_rep.get("reconciliation_checks") or []):
            if not isinstance(chk, Mapping):
                continue
            cname = str(chk.get("check") or "")
            cst = str(chk.get("status") or "")
            pred = str(chk.get("predicted") or "")
            obs = str(chk.get("observed") or "")
            if not _has_positive_hw_defect(cname, cst, pred, obs):
                continue
            if cname == "register_spills":
                spill_sigs.append(f"reconcile[{cst}]: {obs}")
            elif cname == "smem_bank_conflicts":
                bc_sigs.append(f"reconcile[{cst}]: {obs}")
            elif cname == "ncu_gmem_coalescing":
                has_ncu_gmem_sig = True
                gmem_sigs.append(f"reconcile[{cst}]: {obs}")
            elif cname == "sass_gmem_vectorization":
                has_sass_gmem_sig = True
                gmem_sigs.append(f"reconcile[{cst}]: {obs}")
    if isinstance(ptx_rep, Mapping):
        for fd in (ptx_rep.get("findings") or []):
            if not isinstance(fd, Mapping):
                continue
            code = str(fd.get("code") or "")
            if "SPILL" in code or "LOCAL-MEM" in code:
                spill_sigs.append(f"{code}: {fd.get('fix') or fd.get('detail')}")
            elif "SCALAR-GMEM" in code:
                gmem_sigs.append(f"{code}: {fd.get('fix') or fd.get('detail')}")
    inductor_defect_sigs: list[str] = []
    inductor_parse_sigs: list[str] = []
    if isinstance(ind_rep, Mapping):
        if ind_rep.get("parse_error"):
            inductor_parse_sigs.append(f"parse_error: {ind_rep.get('parse_error')}")
        for emb_err in (ind_rep.get("embedded_parse_errors") or ())[:3]:
            inductor_parse_sigs.append(f"embedded_parse_error: {emb_err}")
        for k_it in (ind_rep.get("kernels") or ()):
            if not isinstance(k_it, Mapping):
                continue
            kn = str(k_it.get("kernel") or "kernel")
            if k_it.get("heuristic_strided_lane_index"):
                gmem_sigs.append(f"inductor[{kn}]: heuristic strided lane index; check warp sector coalescing.")
            for iss in (k_it.get("issues") or ()):
                iss_s = str(iss)
                if "coalesc" in iss_s.lower() or "strided" in iss_s.lower():
                    msg = f"inductor[{kn}]: {iss_s}"
                    if msg not in gmem_sigs:
                        gmem_sigs.append(msg)
                else:
                    inductor_defect_sigs.append(f"inductor[{kn}]: {iss_s}")
    if inductor_defect_sigs:
        _add_bucket(
            "inductor_kernel_structure",
            max(0.0, total_gap_us - attributed_us) * attribution["inductor_kernel_structure"] if (has_measured and total_gap_us > 0.0) else 0.0,
            "STATIC",
            "refine_inductor_triton_kernel",
            "Inspect generated TorchInductor Triton kernels for non-persistent reductions or global atomics.",
            signals=inductor_defect_sigs[:attribution["signal_limit"]],
        )
    if inductor_parse_sigs:
        _add_bucket(
            "inductor_code_parse_warning",
            0.0,
            "UNPARSED",
            "provide_valid_inductor_output_code",
            "Inductor source failed to parse cleanly; supply valid `output_code.py` source before relying on static Triton diagnostics.",
            signals=inductor_parse_sigs[:attribution["signal_limit"]],
        )

    if spill_sigs:
        _add_bucket(
            "register_spill_or_pressure",
            max(0.0, total_gap_us - attributed_us) * attribution["register_spill_or_pressure"] if (has_measured and total_gap_us > 0.0) else 0.0,
            "COMPILED",
            "reduce_tile_or_stages_to_eliminate_spill",
            "Shrink accumulator tile size, lower `num_stages`, or cap `max_regs` to eliminate local-memory register spills.",
            signals=spill_sigs[:attribution["signal_limit"]],
        )
    if bc_sigs:
        _add_bucket(
            "smem_bank_conflicts",
            max(0.0, total_gap_us - attributed_us) * attribution["smem_bank_conflicts"] if (has_measured and total_gap_us > 0.0) else 0.0,
            "MEASURED",
            "apply_xor_smem_swizzle",
            "Use XOR swizzling or +8B/+16B row padding on shared-memory tiles to eliminate bank conflicts.",
            signals=bc_sigs[:attribution["signal_limit"]],
        )
    if gmem_sigs:
        gmem_tier = "MEASURED" if has_ncu_gmem_sig else ("COMPILED" if has_sass_gmem_sig else "STATIC")
        _add_bucket(
            "gmem_uncoalesced_or_scalar_loads",
            max(0.0, total_gap_us - attributed_us) * attribution["gmem_uncoalesced_or_scalar_loads"] if (has_measured and total_gap_us > 0.0) else 0.0,
            gmem_tier,
            "vectorize_gmem_loads_128bit",
            "Ensure contiguous warp-level memory access and 128-bit vectorized loads (`float4` / `tl.load` contiguous).",
            signals=gmem_sigs[:attribution["signal_limit"]],
        )

    # Bucket 8: Explicit unattributed residual (NEVER silently inflate attribution to 100% or report 0.0 gap when no floor exists)
    unattributed_us = max(0.0, total_gap_us - attributed_us) if floor_trustworthy else 0.0
    if (floor_trustworthy and unattributed_us > 1e-6) or (has_measured and not has_modeled_floor):
        unattr_raw_share = (100.0 * (unattributed_us / total_gap_us)) if (floor_trustworthy and total_gap_us > 0.0) else 0.0
        if not math.isfinite(unattr_raw_share):
            unattr_raw_share = 0.0
        unattr_sp_raw = (
            (ref_us / max(1e-9, ref_us - unattributed_us))
            if (floor_trustworthy and ref_us > 0.0 and unattributed_us > 0.0)
            else (1.0 if floor_trustworthy else None)
        )
        unattr_sp = unattr_sp_raw if (unattr_sp_raw is not None and math.isfinite(unattr_sp_raw)) else None
        buckets.append(
            {
                "bucket": "unattributed_residual",
                "estimated_gap_us": round(unattributed_us, 4) if floor_trustworthy else None,
                "share_of_gap_pct": round(unattr_raw_share, 2) if floor_trustworthy else None,
                "_share_of_gap_pct_raw": unattr_raw_share,
                "expected_speedup_x": round(unattr_sp, 4) if unattr_sp is not None else None,
                "evidence_tier": "UNATTRIBUTED",
                "action_type": "supply_model_floor_or_profiler_evidence" if not has_modeled_floor else "collect_ncu_ptx_or_chrome_trace",
                "target": "profiler_evidence",
                "guidance": (
                    "Supply baseline model/analysis or collect NCU CSV, ptxas log, or PyTorch Chrome trace to attribute measured latency."
                    if not has_modeled_floor
                    else "Collect NCU CSV, ptxas log, or PyTorch Chrome trace to attribute remaining latency gap."
                ),
                "signals": [
                    f"no modeled floor for measured={measured_latency_us:.2f} us"
                    if not has_modeled_floor
                    else f"unattributed={unattributed_us:.2f} us of total_gap={total_gap_us:.2f} us"
                ],
            }
        )

    buckets.sort(key=lambda b: (b["bucket"] == "unattributed_residual", -float(b["estimated_gap_us"] or 0.0), b["bucket"]))

    # Stopping Oracle
    no_gain_streak = 0
    if history:
        for h in reversed(list(history)):
            if not isinstance(h, Mapping):
                break
            st = str(h.get("status") or "")
            if st == "ACCEPTED_NO_SIGNIFICANT_GAIN":
                no_gain_streak += 1
            else:
                break

    should_stop = False
    stop_reason = "CONTINUE"
    stop_detail = "Actionable optimization headroom remains."
    if model_underestimate:
        should_stop = True
        stop_reason = "NEEDS_HARDWARE_CALIBRATION"
        stop_detail = (
            f"Measured latency ({measured_latency_us:.2f} us) is below modeled floor ({t_floor_us:.2f} us); "
            "run `calibrate_for_autoloop` or supply a calibrated machine profile before trusting floor headroom."
        )
    elif has_measured and has_modeled_floor and achieved_eff is not None and achieved_eff >= float(target_efficiency):
        should_stop = True
        stop_reason = "TARGET_EFFICIENCY_REACHED"
        stop_detail = f"Achieved {achieved_eff * 100.0:.1f}% of modeled hardware floor (target >= {target_efficiency * 100.0:.1f}%)."
    elif has_measured and has_modeled_floor and rem_headroom_x is not None and rem_headroom_x < min_headroom:
        should_stop = True
        stop_reason = "HEADROOM_BELOW_THRESHOLD"
        stop_detail = f"Remaining theoretical headroom ({rem_headroom_x:.3f}x) is below min_remaining_headroom_x={min_headroom:.3f}x."
    elif no_gain_streak >= patience_no_gain:
        should_stop = True
        stop_reason = "DIMINISHING_RETURNS_PATIENCE_EXCEEDED"
        stop_detail = f"{no_gain_streak} consecutive iterations without statistically distinguishable speedup (patience={patience_no_gain})."
    elif not has_modeled_floor:
        stop_detail = "No modeled roofline floor was provided; supply model/analysis before evaluating headroom stopping."
    elif (not has_measured) and total_gap_us <= 0.0:
        stop_detail = "No measured latency supplied and static eager gap is zero; measure on target hardware to evaluate residual headroom."

    has_positive_attributed_other = any(
        b["bucket"] != "unattributed_residual" and float(b["estimated_gap_us"] or 0.0) > 0.0 for b in buckets
    )
    filtered_action_buckets = [
        b
        for b in buckets
        if b["bucket"] != "unattributed_residual"
        or (not has_positive_attributed_other)
        or float(b.get("_share_of_gap_pct_raw") or 0.0) >= attribution["min_action_share_pct"]
    ]
    next_actions = [
        {
            "priority": i + 1,
            "action_type": b["action_type"],
            "bucket": b["bucket"],
            "target": b["target"],
            "expected_gap_us": b["estimated_gap_us"],
            "expected_speedup_x": b["expected_speedup_x"],
            "evidence_tier": b["evidence_tier"],
            "guidance": b["guidance"],
        }
        for i, b in enumerate(filtered_action_buckets)
    ]
    clean_buckets = [{k: v for k, v in b.items() if k != "_share_of_gap_pct_raw"} for b in buckets]

    return {
        "device": gpu_obj.name,
        "arch": gpu_obj.arch,
        "dtype": dtype,
        "eval_mode": eval_mode,
        "evidence_tier": evidence_tier,
        "baseline_bound": bound_lbl,
        "latency_summary_us": {
            "modeled_stage_floor_us": round(t_stage_opt, 4) if (t_stage_opt is not None and t_stage_opt > 0.0) else None,
            "modeled_abs_floor_us": round(t_abs_floor_us, 4) if t_abs_floor_us > 0.0 else None,
            "modeled_effective_floor_us": round(t_floor_us, 4) if has_modeled_floor else None,
            "modeled_eager_us": round(t_eager_opt, 4) if (t_eager_opt is not None and t_eager_opt > 0.0) else None,
            "measured_latency_us": round(float(measured_latency_us), 4) if has_measured else None,
            "reference_latency_us": round(ref_us, 4) if ref_us > 0.0 else None,
            "total_gap_us": round(total_gap_us, 4) if floor_trustworthy else None,
            "attributed_gap_us": round(attributed_us, 4) if floor_trustworthy else None,
            "unattributed_gap_us": round(unattributed_us, 4) if floor_trustworthy else None,
            "achieved_efficiency": round(achieved_eff, 4) if achieved_eff is not None else None,
            "remaining_headroom_x": round(rem_headroom_x, 4) if rem_headroom_x is not None else None,
        },
        "gap_buckets": clean_buckets,
        "next_actions": next_actions,
        "stopping_decision": {
            "should_stop": should_stop,
            "stop_reason": stop_reason,
            "detail": stop_detail,
            "no_gain_streak": no_gain_streak,
            "patience_no_gain": patience_no_gain,
            "target_efficiency": float(target_efficiency),
            "min_remaining_headroom_x": min_headroom,
        },
    }
