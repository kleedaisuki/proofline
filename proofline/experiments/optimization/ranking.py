"""Rank complete workload-compatible estimates, keeping uncertainty explicit."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch.nn as nn

from proofline._utils import opt_finite_nonneg as _opt_finite_nonneg
from proofline.config import settings
from proofline.experiments.bench import build_workload_identity
from proofline.experiments.optimization.frontier import classify_candidates
from proofline.experiments.optimization.memory import (
    _estimate_module_peak_mem_mb,
    _extract_peak_mem_mb,
    _extract_primary_est_us,
)
from proofline.experiments.optimization.policy import option
from proofline.experiments.optimization.residuals import OnlineResidualCalibrator
from proofline.experiments.optimization.runtime import (
    _finite_pos,
    _normalize_bound_label,
    _resolve_gpu_device,
    _strict_int,
)
from proofline.experiments.optimization.workload import (
    _candidate_pattern_signature,
    _schedule_workload_signature_check,
)
from proofline.graph.meter import _parse_dtype, analyze
from proofline.graph.trace import require_complete_report
from proofline.hardware.devices import GPU, _dtype_key


def rank_candidates(
    baseline: nn.Module | Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
    *,
    evaluate_schedule: Callable[..., dict[str, Any]],
    example_input: Any,
    gpu: GPU | str | Path | None,
    dtype: str | None,
    eval_mode: bool,
    top_k: int | None,
    min_expected_speedup_x: float | None,
    memory_budget_mb: float | None,
    max_regs_per_thread: int | None,
    reject_non_bottleneck_only: bool,
    prune_pareto_dominated: bool,
    online_calibrator: OnlineResidualCalibrator | None,
    failure_blacklist: Sequence[Mapping[str, Any]] | None,
    expected_workload: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Zero-GPU millisecond pruner & ranker for module rewrites and kernel schedule candidates."""
    gpu = option("gpu", gpu)
    dtype = option("dtype", dtype)
    top_k = option("top_k", top_k)
    max_regs_per_thread = option("max_regs", max_regs_per_thread)
    min_expected_speedup_x = option("min_speedup", min_expected_speedup_x)
    if not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes)):
        raise ValueError("candidates must be a sequence of candidate dicts")
    top_k = _strict_int(top_k, "top_k", min_val=1, max_val=200)
    max_regs_per_thread = _strict_int(max_regs_per_thread, "max_regs_per_thread", min_val=1, max_val=255)
    min_sp = _finite_pos(min_expected_speedup_x, "min_expected_speedup_x")
    if memory_budget_mb is not None:
        memory_budget_mb = _finite_pos(memory_budget_mb, "memory_budget_mb")
    ratios: Mapping[str, Any] = settings("workload_match")
    _parse_dtype(dtype)
    gpu_obj = _resolve_gpu_device(gpu)

    # 1. Baseline zero-GPU analysis
    if isinstance(baseline, Mapping):
        require_complete_report(baseline)
        base_est_us = _opt_finite_nonneg(baseline.get("est_latency_us"))
        if base_est_us is not None and base_est_us <= 0.0:
            base_est_us = None
        if base_est_us is None:
            base_est_us = _extract_primary_est_us(baseline, eval_mode=eval_mode)
        if base_est_us is None or base_est_us <= 0.0:
            raise ValueError("baseline mapping must include a positive modeled latency estimate (e.g. T_stage_fwd_us or T_stage_train_us)")
        base_w = _opt_finite_nonneg(baseline.get("W_GFLOP"))
        base_q = _opt_finite_nonneg(baseline.get("Q_MB"))
        base_ops = _opt_finite_nonneg(baseline.get("n_ops"))
        base_bound = _normalize_bound_label(baseline.get("binding") or baseline.get("bound"))
        base_mem = _extract_peak_mem_mb(baseline)
    elif isinstance(baseline, nn.Module):
        if example_input is None:
            raise ValueError("example_input is required when baseline is an nn.Module")
        base_an = analyze(baseline, example_input, gpu_obj, dtype=dtype, eval_mode=eval_mode)
        base_est_us = _extract_primary_est_us(base_an, eval_mode=eval_mode)
        if base_est_us is None or base_est_us <= 0.0:
            raise ValueError("baseline module analysis did not produce a positive latency estimate")
        base_w = _opt_finite_nonneg(base_an.get("W_GFLOP"))
        base_q = _opt_finite_nonneg(base_an.get("Q_MB"))
        base_ops = _opt_finite_nonneg(base_an.get("n_ops"))
        base_bound = _normalize_bound_label(base_an.get("binding") or base_an.get("bound"))
        base_mem = _extract_peak_mem_mb(base_an)
        if base_mem is None:
            base_mem = _estimate_module_peak_mem_mb(baseline, example_input, gpu_obj, dtype=dtype, eval_mode=eval_mode)
    else:
        raise TypeError(f"baseline must be nn.Module or analysis dict, got {type(baseline).__name__}")

    base_cal_us = (
        online_calibrator.predict_us(base_est_us)
        if (online_calibrator and base_est_us is not None and base_est_us > 0.0)
        else base_est_us
    )
    bl_sigs: dict[str, str] = {}
    bl_tag_rules: list[tuple[frozenset[str], str, str | None]] = []
    bl_id_rules: list[tuple[str, str, str | None]] = []
    norm_prune_dt = _dtype_key(dtype)
    for b_entry in (failure_blacklist or ()):
        if not isinstance(b_entry, Mapping):
            continue
        reason_s = str(b_entry.get("reason") or "prior_failure")
        entry_dt_raw = b_entry.get("dtype")
        entry_dt = _dtype_key(entry_dt_raw) if (isinstance(entry_dt_raw, str) and entry_dt_raw.strip()) else None
        if b_entry.get("pattern_sig"):
            bl_sigs[str(b_entry["pattern_sig"])] = reason_s
        if b_entry.get("match_by_id") is True and isinstance(b_entry.get("candidate_id"), str) and b_entry["candidate_id"].strip():
            bl_id_rules.append((b_entry["candidate_id"].strip(), reason_s, entry_dt))
        if b_entry.get("match_by_tags") is True:
            b_tags = frozenset(str(t).strip().lower() for t in (b_entry.get("tags") or ()) if str(t).strip())
            if b_tags:
                bl_tag_rules.append((b_tags, reason_s, entry_dt))

    seen_ids: set[str] = set()
    feasible_records: list[dict[str, Any]] = []
    pruned_records: list[dict[str, Any]] = []

    for idx, raw_cand in enumerate(candidates):
        if not isinstance(raw_cand, Mapping):
            raise ValueError(f"candidates[{idx}] must be a mapping, got {type(raw_cand).__name__}")
        if "id" in raw_cand:
            raw_id_v = raw_cand["id"]
            if not isinstance(raw_id_v, str) or not raw_id_v.strip():
                raise ValueError(f"candidates[{idx}].id must be a non-empty string, got {raw_id_v!r}")
            cid = raw_id_v.strip()
        else:
            cid = f"cand_{idx}"
        if cid in seen_ids:
            raise ValueError(f"Duplicate or empty candidate id: {cid!r}")
        seen_ids.add(cid)
        pat_sig = _candidate_pattern_signature(raw_cand, dtype=dtype)
        tags = [str(t) for t in (raw_cand.get("tags") or ()) if str(t).strip()]
        norm_tags = {t.strip().lower() for t in tags if t.strip()}
        notes = str(raw_cand.get("notes") or "")

        bl_reason: str | None = bl_sigs.get(pat_sig)
        if bl_reason is None:
            for b_cid, r_s, b_dt in bl_id_rules:
                if b_cid == cid and (b_dt is None or b_dt == norm_prune_dt):
                    bl_reason = f"{r_s} (candidate_id={b_cid})"
                    break
        if bl_reason is None and norm_tags:
            for b_tags, r_s, b_dt in bl_tag_rules:
                if b_tags.issubset(norm_tags) and (b_dt is None or b_dt == norm_prune_dt):
                    bl_reason = f"{r_s} (tag={','.join(sorted(b_tags))})"
                    break
        def _add_pruned(
            reason: str,
            detail: str,
            *,
            kind: str | None = None,
            feasible: bool = False,
            est_us: float | None = None,
            cal_us: float | None = None,
            sp_x: float | None = None,
            mem_mb: float | None = None,
            binding: str | None = None,
        ) -> None:
            rec: dict[str, Any] = {"id": cid}
            if kind is not None:
                rec["kind"] = kind
            rec.update({
                "pattern_sig": pat_sig, "tags": tags, "notes": notes, "feasible": feasible,
                "prune_reason": reason, "prune_detail": detail,
                "est_latency_us": round(est_us, 4) if est_us is not None else None,
                "calibrated_latency_us": round(cal_us, 4) if cal_us is not None else None,
                "est_speedup_vs_baseline_x": round(sp_x, 4) if sp_x is not None else None,
                "est_mem_mb": round(mem_mb, 4) if mem_mb is not None else None,
            })
            if binding is not None:
                rec["binding"] = binding
            pruned_records.append(rec)

        if bl_reason is not None:
            _add_pruned("PRUNED_BLACKLISTED_PATTERN", f"Matches blacklisted failure pattern ({bl_reason})")
            continue

        raw_cand_mem = raw_cand.get("memory_budget_mb")
        if raw_cand_mem is not None:
            raw_cand_mem = _finite_pos(raw_cand_mem, f"candidates[{cid}].memory_budget_mb")
            cand_mem_budget = min(memory_budget_mb, raw_cand_mem) if memory_budget_mb is not None else raw_cand_mem
        else:
            cand_mem_budget = memory_budget_mb

        eff_expected_workload = expected_workload
        if eff_expected_workload is None and isinstance(baseline, Mapping) and isinstance(baseline.get("workload_identity"), Mapping):
            eff_expected_workload = baseline["workload_identity"]
        expected_shape_digest = (
            str(eff_expected_workload["input_shape_digest"])
            if isinstance(eff_expected_workload, Mapping) and eff_expected_workload.get("input_shape_digest")
            else None
        )
        expected_layout_digest = (
            str(eff_expected_workload["input_layout_digest"])
            if isinstance(eff_expected_workload, Mapping) and eff_expected_workload.get("input_layout_digest")
            else None
        )

        if "model" in raw_cand and raw_cand["model"] is not None:
            mod = raw_cand["model"]
            if not isinstance(mod, nn.Module):
                raise TypeError(f"candidates[{cid}].model must be an nn.Module, got {type(mod).__name__}")
            has_cand_inp = "example_input" in raw_cand and raw_cand["example_input"] is not None
            c_inp = raw_cand["example_input"] if has_cand_inp else example_input
            if c_inp is None:
                raise ValueError(f"example_input is required to evaluate module candidate {cid!r}")
            is_standalone_mod = raw_cand.get("standalone_kernel") is True
            is_unbound_mapping_baseline = (
                isinstance(baseline, Mapping)
                and expected_shape_digest is None
                and not is_standalone_mod
            )
            if (
                expected_shape_digest is not None
                or expected_layout_digest is not None
                or (has_cand_inp and not is_standalone_mod)
            ):
                wl_mismatch_detail: str | None = None
                try:
                    wl_cand = build_workload_identity(mod, c_inp, dtype=dtype, eval_mode=eval_mode)
                    cand_digest = wl_cand["input_shape_digest"]
                    cand_layout = wl_cand.get("input_layout_digest")
                    wl_base = (
                        build_workload_identity(mod, example_input, dtype=dtype, eval_mode=eval_mode)
                        if example_input is not None
                        else None
                    )
                    req_shape = (
                        expected_shape_digest
                        if expected_shape_digest is not None
                        else (wl_base["input_shape_digest"] if wl_base is not None else None)
                    )
                    req_layout = (
                        expected_layout_digest
                        if expected_layout_digest is not None
                        else (wl_base.get("input_layout_digest") if wl_base is not None else None)
                    )
                    if req_shape is None:
                        wl_mismatch_detail = (
                            "Baseline mapping lacks workload_identity input_shape_digest and top-level example_input; "
                            "cannot verify module candidate workload binding"
                        )
                    elif cand_digest != req_shape:
                        wl_mismatch_detail = "Candidate example_input shape signature differs from session/baseline workload identity"
                    elif req_layout is not None and cand_layout != req_layout:
                        wl_mismatch_detail = "Candidate example_input stride/layout signature differs from session/baseline workload identity"
                except Exception as exc:
                    wl_mismatch_detail = f"Workload identity verification failed: {type(exc).__name__}: {exc}"
                if wl_mismatch_detail is not None:
                    _add_pruned("PRUNED_WORKLOAD_MISMATCH", wl_mismatch_detail)
                    continue
            if is_unbound_mapping_baseline and (base_w is None or base_w == 0.0) and base_q is None:
                _add_pruned(
                    "PRUNED_WORKLOAD_MISMATCH",
                    "Baseline mapping lacks workload_identity (input_shape_digest) and positive W_GFLOP or Q_MB "
                    "workload metrics; supply baseline workload_identity/W_GFLOP/Q_MB or set standalone_kernel=True",
                )
                continue
            try:
                c_an = analyze(mod, c_inp, gpu_obj, dtype=dtype, eval_mode=eval_mode)
                require_complete_report(c_an)
            except Exception as exc:
                _add_pruned("PRUNED_TRACE_ERROR", f"{type(exc).__name__}: {exc}")
                continue
            est_us = _extract_primary_est_us(c_an, eval_mode=eval_mode)
            est_mem = _extract_peak_mem_mb(c_an)
            if est_mem is None:
                est_mem = _estimate_module_peak_mem_mb(mod, c_inp, gpu_obj, dtype=dtype, eval_mode=eval_mode)
            c_bound = _normalize_bound_label(c_an.get("binding") or c_an.get("bound"))
            c_w = _opt_finite_nonneg(c_an.get("W_GFLOP"))
            c_q = _opt_finite_nonneg(c_an.get("Q_MB"))
            c_ops = _opt_finite_nonneg(c_an.get("n_ops"))
            if is_unbound_mapping_baseline:
                mod_wl_err: str | None = None
                if base_w is not None:
                    if c_w is None:
                        mod_wl_err = (
                            "Module candidate analysis did not produce W_GFLOP to bind against baseline mapping; "
                            "supply baseline workload_identity or set standalone_kernel=True"
                        )
                    elif base_w > 0.0:
                        ratio_mw = c_w / base_w
                        if ratio_mw < ratios["min_ratio"] or ratio_mw > ratios["max_ratio"]:
                            mod_wl_err = (
                                f"Module candidate FLOPs ({c_w:.4g} GFLOP) deviate from unstructured baseline mapping "
                                f"({base_w:.4g} GFLOP); supply baseline workload_identity or set standalone_kernel=True"
                            )
                    elif c_w > ratios["zero_work_gflop"]:
                        mod_wl_err = (
                            f"Module candidate ({c_w:.4g} GFLOP) does not match zero-FLOP baseline mapping; "
                            "supply baseline workload_identity or set standalone_kernel=True"
                        )
                if mod_wl_err is None and base_q is not None:
                    if c_q is None:
                        mod_wl_err = (
                            "Module candidate analysis did not produce Q_MB to bind against baseline mapping; "
                            "supply baseline workload_identity or set standalone_kernel=True"
                        )
                    elif base_q > 0.0:
                        if c_q > base_q * ratios["max_ratio"]:
                            mod_wl_err = (
                                f"Module candidate HBM traffic ({c_q:.4g} MB) exceeds unstructured baseline mapping "
                                f"({base_q:.4g} MB); supply baseline workload_identity or set standalone_kernel=True"
                            )
                        elif (base_w is None or base_w == 0.0) and c_q < base_q * ratios["min_memory_only_ratio"]:
                            mod_wl_err = (
                                f"Module candidate HBM traffic ({c_q:.4g} MB) deviates from unstructured baseline mapping "
                                f"({base_q:.4g} MB); supply baseline workload_identity or set standalone_kernel=True"
                            )
                    elif c_q > 0.0:
                        mod_wl_err = (
                            f"Module candidate ({c_q:.4g} MB) does not match zero-traffic baseline mapping; "
                            "supply baseline workload_identity or set standalone_kernel=True"
                        )
                if mod_wl_err is not None:
                    _add_pruned("PRUNED_WORKLOAD_MISMATCH", mod_wl_err, mem_mb=est_mem, binding=c_bound)
                    continue
            if est_us is None or est_us <= 0.0:
                _add_pruned(
                    "PRUNED_UNKNOWN_LATENCY",
                    "Zero-GPU analysis did not produce a finite positive latency estimate",
                    mem_mb=est_mem, binding=c_bound,
                )
                continue
            cal_us = online_calibrator.predict_us(est_us) if online_calibrator else est_us
            sp_x_raw = (base_cal_us / cal_us) if (base_cal_us is not None and base_cal_us > 0.0 and cal_us > 0.0) else None
            sp_x = sp_x_raw if (sp_x_raw is not None and math.isfinite(sp_x_raw)) else None
            if cand_mem_budget is not None and est_mem is None:
                _add_pruned(
                    "PRUNED_UNKNOWN_MEMORY",
                    f"Unknown candidate memory footprint cannot verify budget={cand_mem_budget:.2f} MB",
                    est_us=est_us, cal_us=cal_us, sp_x=sp_x, binding=c_bound,
                )
                continue
            if cand_mem_budget is not None and est_mem is not None and est_mem > cand_mem_budget:
                _add_pruned(
                    "PRUNED_EXCEEDS_MEMORY_BUDGET",
                    f"est_mem={est_mem:.2f} MB > budget={cand_mem_budget:.2f} MB",
                    est_us=est_us, cal_us=cal_us, sp_x=sp_x, mem_mb=est_mem, binding=c_bound,
                )
                continue

            # Non-bottleneck no-op filter: e.g., baseline is launch/memory-bound, candidate only trimmed non-bottleneck resources without meaningful latency gain
            is_non_bottleneck_noop = False
            trimmed_parts: list[str] = []
            if reject_non_bottleneck_only and sp_x is not None and sp_x < max(1.01, min_sp):
                w_reduced = bool(base_w is not None and c_w is not None and c_w < base_w * ratios["reduction_ratio"])
                q_reduced = bool(base_q is not None and c_q is not None and c_q < base_q * ratios["reduction_ratio"])
                if base_bound == "launch" and (base_ops is None or c_ops is None or c_ops >= base_ops) and (w_reduced or q_reduced):
                    is_non_bottleneck_noop = True
                elif (
                    base_bound == "memory"
                    and w_reduced
                    and (base_q is None or c_q is None or c_q >= base_q * 0.99)
                    and (base_ops is None or c_ops is None or c_ops >= base_ops)
                ):
                    is_non_bottleneck_noop = True
                elif (
                    base_bound == "compute"
                    and q_reduced
                    and (base_w is None or c_w is None or c_w >= base_w * 0.99)
                ):
                    is_non_bottleneck_noop = True
                if is_non_bottleneck_noop:
                    if w_reduced and base_w is not None and c_w is not None:
                        trimmed_parts.append(f"W_GFLOP ({base_w:.4g}->{c_w:.4g})")
                    if q_reduced and base_q is not None and c_q is not None:
                        trimmed_parts.append(f"Q_MB ({base_q:.4g}->{c_q:.4g})")

            if is_non_bottleneck_noop:
                trimmed_desc = " and ".join(trimmed_parts) if trimmed_parts else "non-bottleneck work"
                _add_pruned(
                    "PRUNED_NON_BOTTLENECK_NO_GAIN",
                    f"Baseline is {base_bound}-bound; candidate reduced {trimmed_desc} "
                    f"without alleviating the active bottleneck (est speedup {sp_x:.3f}x)",
                    feasible=True, est_us=est_us, cal_us=cal_us, sp_x=sp_x, mem_mb=est_mem, binding=c_bound,
                )
                continue

            if sp_x is not None and sp_x < min_sp:
                _add_pruned(
                    "PRUNED_BELOW_MIN_SPEEDUP",
                    f"est speedup {sp_x:.3f}x < min_expected_speedup_x={min_sp:.3f}x",
                    feasible=True, est_us=est_us, cal_us=cal_us, sp_x=sp_x, mem_mb=est_mem, binding=c_bound,
                )
                continue

            feasible_records.append(
                {
                    "id": cid,
                    "kind": "module",
                    "pattern_sig": pat_sig,
                    "tags": tags,
                    "notes": notes,
                    "feasible": True,
                    "est_latency_us": round(est_us, 4),
                    "est_latency_us_raw": est_us,
                    "calibrated_latency_us": round(cal_us, 4),
                    "calibrated_latency_us_raw": cal_us,
                    "est_speedup_vs_baseline_x": round(sp_x, 4) if sp_x is not None else None,
                    "est_mem_mb": round(est_mem, 4) if est_mem is not None else None,
                    "est_mem_mb_raw": est_mem,
                    "mem_domain": "module_working_set",
                    "binding": c_bound,
                    "metrics": {
                        "W_GFLOP": c_w,
                        "Q_MB": c_q,
                        "n_ops": c_ops,
                        "T_eager_us": _opt_finite_nonneg(c_an.get("T_eager_us")),
                        "T_abs_floor_fwd_us": _opt_finite_nonneg(c_an.get("T_abs_floor_fwd_us")),
                    },
                }
            )
        else:
            # Low-level schedule / Triton config candidate
            s_kind = str(raw_cand.get("kind") or "schedule")
            if not eval_mode:
                _add_pruned(
                    "PRUNED_WORKLOAD_MISMATCH",
                    "Forward-only schedule solvers (triton_config/gemm/attention/reduction/moe) do not model "
                    "backward training latency and cannot be ranked against a training baseline (eval_mode=False); "
                    "use eval_mode=True or a module candidate.",
                    kind=s_kind, binding="training_schedule_unsupported",
                )
                continue
            try:
                sched_wl_err = _schedule_workload_signature_check(
                    baseline, raw_cand, base_w_gflop=base_w, base_q_mb=base_q, base_ops=base_ops, dtype=dtype,
                )
            except (ValueError, TypeError) as exc:
                _add_pruned("PRUNED_INVALID_SCHEDULE_SPEC", str(exc), kind=s_kind, binding="invalid_schedule")
                continue
            if sched_wl_err is not None:
                _add_pruned("PRUNED_WORKLOAD_MISMATCH", sched_wl_err, kind=s_kind, binding="workload_mismatch")
                continue
            try:
                s_eval = evaluate_schedule(
                    raw_cand, gpu_obj, dtype, max_regs_per_thread=max_regs_per_thread, memory_budget_mb=cand_mem_budget,
                )
            except (ValueError, TypeError) as exc:
                _add_pruned("PRUNED_INVALID_SCHEDULE_SPEC", str(exc), kind=s_kind, binding="invalid_schedule")
                continue
            if not s_eval["feasible"]:
                s_raw_est = _opt_finite_nonneg(s_eval.get("est_latency_us"))
                s_cal = online_calibrator.predict_us(s_raw_est) if (online_calibrator and s_raw_est is not None and s_raw_est > 0.0) else s_raw_est
                s_sp_raw = (base_cal_us / s_cal) if (base_cal_us is not None and base_cal_us > 0.0 and s_cal is not None and s_cal > 0.0) else None
                s_sp = s_sp_raw if (s_sp_raw is not None and math.isfinite(s_sp_raw)) else None
                s_eval_mem = float(s_eval["est_mem_mb"]) if s_eval.get("est_mem_mb") is not None else None
                _add_pruned(
                    s_eval["prune_reason"], s_eval["prune_detail"], kind=s_kind,
                    est_us=s_raw_est, cal_us=s_cal, sp_x=s_sp, mem_mb=s_eval_mem, binding=s_eval["binding"],
                )
                continue
            est_us = float(s_eval["est_latency_us"])
            cal_us = online_calibrator.predict_us(est_us) if online_calibrator else est_us
            sp_x_raw = (base_cal_us / cal_us) if (base_cal_us is not None and base_cal_us > 0.0 and cal_us > 0.0) else None
            sp_x = sp_x_raw if (sp_x_raw is not None and math.isfinite(sp_x_raw)) else None
            s_mem = _opt_finite_nonneg(s_eval.get("est_mem_mb"))
            if sp_x is not None and sp_x < min_sp:
                _add_pruned(
                    "PRUNED_BELOW_MIN_SPEEDUP",
                    f"est speedup {sp_x:.3f}x < min_expected_speedup_x={min_sp:.3f}x",
                    kind=s_kind, feasible=True, est_us=est_us, cal_us=cal_us, sp_x=sp_x, mem_mb=s_mem, binding=s_eval["binding"],
                )
                continue
            feasible_records.append(
                {
                    "id": cid,
                    "kind": str(raw_cand.get("kind") or "schedule"),
                    "pattern_sig": pat_sig,
                    "tags": tags,
                    "notes": notes,
                    "feasible": True,
                    "est_latency_us": round(est_us, 4),
                    "est_latency_us_raw": est_us,
                    "calibrated_latency_us": round(cal_us, 4),
                    "calibrated_latency_us_raw": cal_us,
                    "est_speedup_vs_baseline_x": round(sp_x, 4) if sp_x is not None else None,
                    "est_mem_mb": round(s_mem, 4) if s_mem is not None else None,
                    "est_mem_mb_raw": s_mem,
                    "mem_domain": "kernel_workspace",
                    "binding": s_eval["binding"],
                    "metrics": s_eval.get("metrics", {}),
                }
            )

    pareto_ids, provably_dom_ids = classify_candidates(
        feasible_records, lat_key="calibrated_latency_us_raw", mem_key="est_mem_mb_raw"
    )
    for rec in feasible_records:
        rec["pareto_optimal"] = rec["id"] in pareto_ids

    if prune_pareto_dominated:
        survivors: list[dict[str, Any]] = []
        for rec in feasible_records:
            if rec["id"] not in provably_dom_ids:
                survivors.append(rec)
            else:
                if rec.get("est_mem_mb_raw") is None:
                    p_detail = (
                        "Strictly dominated: another feasible candidate has 0 MB memory and strictly lower calibrated_latency_us"
                    )
                else:
                    p_detail = "Strictly dominated in (calibrated_latency_us, est_mem_mb) by another feasible candidate"
                pruned_records.append(
                    {
                        **rec,
                        "prune_reason": "PRUNED_PARETO_DOMINATED",
                        "prune_detail": p_detail,
                    }
                )
        feasible_records = survivors

    # Sort primarily by calibrated latency (ascending), tie-break by Pareto optimality, then memory, then ID
    feasible_records.sort(
        key=lambda r: (
            float(r["calibrated_latency_us_raw"]),
            0 if r["pareto_optimal"] else 1,
            float(r["est_mem_mb_raw"]) if r.get("est_mem_mb_raw") is not None else float("inf"),
            r["id"],
        )
    )

    kept = feasible_records[:top_k]
    for rank_i, rec in enumerate(kept, start=1):
        rec["rank"] = rank_i
    for overflow in feasible_records[top_k:]:
        pruned_records.append(
            {
                **overflow,
                "prune_reason": "PRUNED_BELOW_TOP_K",
                "prune_detail": f"Ranked outside top_k={top_k}",
            }
        )

    total_n = len(candidates)
    pruned_n = len(pruned_records)
    saved_pct = (100.0 * pruned_n / total_n) if total_n > 0 else 0.0

    return {
        "device": gpu_obj.name,
        "arch": gpu_obj.arch,
        "dtype": dtype,
        "eval_mode": eval_mode,
        "direction": "lower_is_better",
        "baseline": {
            "est_latency_us": round(base_est_us, 4) if base_est_us is not None else None,
            "calibrated_latency_us": round(base_cal_us, 4) if base_cal_us is not None else None,
            "bound": base_bound,
            "est_mem_mb": round(base_mem, 4) if base_mem is not None else None,
        },
        "calibration_applied": bool(online_calibrator is not None and online_calibrator.fit_parameters()["improved"]),
        "kept": kept,
        "pruned": pruned_records,
        "pareto_frontier": sorted(pareto_ids),
        "pruning_summary": {
            "total_candidates": total_n,
            "kept_count": len(kept),
            "pruned_count": pruned_n,
            "gpu_trials_saved_pct": round(saved_pct, 2),
        },
    }
