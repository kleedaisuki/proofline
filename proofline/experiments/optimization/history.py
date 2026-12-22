"""Read and validate the session format before binding to a live optimization loop."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from proofline._utils import opt_finite_nonneg as _opt_finite_nonneg
from proofline.experiments.optimization.residuals import OnlineResidualCalibrator
from proofline.experiments.optimization.runtime import (
    _finite_nonneg,
    _finite_pos,
    _gpu_from_serialized_dict,
    _strict_int,
)
from proofline.graph.meter import _parse_dtype

_SESSION_SCHEMA_VERSION = "2.1.0"


def read_session(state_path: str | Path) -> tuple[Path, dict[str, Any]]:
    p = Path(state_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"OptimizationSession state file not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != _SESSION_SCHEMA_VERSION:
        raise ValueError(f"Unsupported or corrupted OptimizationSession file: {p}")
    cfg = data.get("config")
    base = data.get("baseline")
    best = data.get("best_candidate")
    if not (isinstance(cfg, dict) and isinstance(base, dict) and isinstance(best, dict)):
        raise ValueError(f"Corrupted OptimizationSession file (missing config/baseline/best_candidate): {p}")
    if "is_baseline" in best and not isinstance(best.get("is_baseline"), bool):
        raise ValueError(f"Corrupted OptimizationSession file (invalid best_candidate.is_baseline): {p}")
    if not isinstance(best.get("id"), str) or not str(best.get("id")).strip():
        raise ValueError(f"Corrupted OptimizationSession file (missing best_candidate.id): {p}")
    for req_s in ("gpu_spec", "device_name", "arch", "dtype"):
        if not isinstance(cfg.get(req_s), str) or not str(cfg.get(req_s)).strip():
            raise ValueError(f"Corrupted OptimizationSession file (missing config.{req_s}): {p}")
    gpu_prof_raw = cfg.get("gpu_profile")
    if not isinstance(gpu_prof_raw, dict):
        raise ValueError(f"Corrupted OptimizationSession file (missing or invalid config.gpu_profile): {p}")
    rebuilt_prof = _gpu_from_serialized_dict(gpu_prof_raw)
    if rebuilt_prof is None:
        raise ValueError(f"Corrupted OptimizationSession file (unparseable config.gpu_profile): {p}")
    if rebuilt_prof.name != cfg["device_name"] or rebuilt_prof.arch != cfg["arch"]:
        raise ValueError(
            f"Corrupted OptimizationSession file (config.gpu_profile {rebuilt_prof.name}/{rebuilt_prof.arch} "
            f"mismatches config.device_name/arch {cfg['device_name']}/{cfg['arch']}): {p}"
        )
    _parse_dtype(cfg["dtype"])
    if not isinstance(cfg.get("eval_mode"), bool):
        raise ValueError(f"Corrupted OptimizationSession file (invalid config.eval_mode): {p}")
    _strict_int(cfg.get("max_regs_per_thread"), "config.max_regs_per_thread", min_val=1, max_val=255)
    _strict_int(cfg.get("patience_no_gain"), "config.patience_no_gain", min_val=1, max_val=100)
    te_v = _finite_pos(cfg.get("target_efficiency"), "config.target_efficiency")
    if te_v > 1.0:
        raise ValueError(f"Corrupted OptimizationSession file (config.target_efficiency > 1.0): {p}")
    _finite_pos(cfg.get("min_expected_speedup_x"), "config.min_expected_speedup_x")
    _finite_pos(cfg.get("min_remaining_headroom_x"), "config.min_remaining_headroom_x")
    if cfg.get("memory_budget_mb") is not None:
        _finite_pos(cfg.get("memory_budget_mb"), "config.memory_budget_mb")
    if not isinstance(data.get("history"), list) or any(not isinstance(h_it, dict) for h_it in data["history"]):
        raise ValueError(f"Corrupted OptimizationSession file (invalid history): {p}")
    if "failure_blacklist" not in data or data["failure_blacklist"] is None:
        data["failure_blacklist"] = []
    if not isinstance(data["failure_blacklist"], list) or any(not isinstance(b_it, dict) for b_it in data["failure_blacklist"]):
        raise ValueError(f"Corrupted OptimizationSession file (invalid failure_blacklist): {p}")
    if "pruning_totals" not in data or data["pruning_totals"] is None:
        data["pruning_totals"] = {"batches_run": 0, "total_candidates_seen": 0, "total_pruned": 0, "total_kept": 0}
    pt_raw = data["pruning_totals"]
    if not isinstance(pt_raw, dict):
        raise ValueError(f"Corrupted OptimizationSession file (invalid pruning_totals): {p}")
    for pt_k, pt_v in pt_raw.items():
        if isinstance(pt_v, bool) or not isinstance(pt_v, int) or pt_v < 0:
            raise ValueError(f"Corrupted OptimizationSession file (invalid pruning_totals.{pt_k}): {p}")
    for req_pt_k in ("batches_run", "total_candidates_seen", "total_pruned", "total_kept"):
        pt_raw.setdefault(req_pt_k, 0)
    ld_raw = data.get("latest_diagnosis")
    if ld_raw is not None:
        if not isinstance(ld_raw, dict):
            raise ValueError(f"Corrupted OptimizationSession file (invalid latest_diagnosis): {p}")
        ld_na = ld_raw.get("next_actions")
        if ld_na is not None and not isinstance(ld_na, list):
            raise ValueError(f"Corrupted OptimizationSession file (invalid latest_diagnosis.next_actions): {p}")
        ld_sd = ld_raw.get("stopping_decision")
        if ld_sd is not None and not isinstance(ld_sd, dict):
            raise ValueError(f"Corrupted OptimizationSession file (invalid latest_diagnosis.stopping_decision): {p}")
    cal_raw = data.get("calibrator")
    if cal_raw is not None:
        if not isinstance(cal_raw, dict):
            raise ValueError(f"Corrupted OptimizationSession file (invalid calibrator): {p}")
        cal_samples = cal_raw.get("samples")
        if cal_samples is not None and (not isinstance(cal_samples, list) or any(not isinstance(s, dict) for s in cal_samples)):
            raise ValueError(f"Corrupted OptimizationSession file (invalid calibrator.samples): {p}")
        try:
            OnlineResidualCalibrator.from_dict(cal_raw).fit_parameters()
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Corrupted OptimizationSession file (invalid calibrator): {p}: {exc}") from exc
    for b_num_k in ("measured_median_us_raw", "est_latency_us", "est_latency_us_raw"):
        bv_n = base.get(b_num_k)
        if bv_n is not None:
            _finite_pos(bv_n, f"baseline.{b_num_k}")
    if base.get("measured_median_us") is not None:
        if base.get("measured_median_us_raw") is not None:
            _finite_nonneg(base.get("measured_median_us"), "baseline.measured_median_us")
        else:
            _finite_pos(base.get("measured_median_us"), "baseline.measured_median_us")
    for bc_num_k in (
        "speedup_vs_baseline_x",
        "speedup_vs_baseline_x_raw",
        "measured_median_us_raw",
        "est_latency_us",
        "est_latency_us_raw",
    ):
        bcv = best.get(bc_num_k)
        if bcv is not None:
            _finite_pos(bcv, f"best_candidate.{bc_num_k}")
    if best.get("measured_median_us") is not None:
        if best.get("measured_median_us_raw") is not None:
            _finite_nonneg(best.get("measured_median_us"), "best_candidate.measured_median_us")
        else:
            _finite_pos(best.get("measured_median_us"), "best_candidate.measured_median_us")
    for ci_k in ("speedup_ci95_x", "speedup_ci95_x_raw"):
        ci_v = best.get(ci_k)
        if ci_v is not None:
            c0 = _opt_finite_nonneg(ci_v[0]) if isinstance(ci_v, list) and len(ci_v) == 2 else None
            c1 = _opt_finite_nonneg(ci_v[1]) if isinstance(ci_v, list) and len(ci_v) == 2 else None
            if c0 is None or c1 is None or c0 > c1:
                raise ValueError(f"Corrupted OptimizationSession file (invalid best_candidate.{ci_k}): {p}")
    def _check_disp_raw_pair(mapping_obj: Mapping[str, Any], key_base: str, label_prefix: str) -> None:
        dv = mapping_obj.get(key_base)
        rv = mapping_obj.get(f"{key_base}_raw")
        if dv is not None and rv is not None:
            df = float(dv)
            rf = float(rv)
            if abs(df - round(rf, 4)) > max(1e-4, abs(rf) * 1e-6):
                raise ValueError(
                    f"Corrupted OptimizationSession file (inconsistent {label_prefix}.{key_base}={df} vs "
                    f"{label_prefix}.{key_base}_raw={rf}): {p}"
                )

    _check_disp_raw_pair(base, "measured_median_us", "baseline")
    _check_disp_raw_pair(base, "est_latency_us", "baseline")
    _check_disp_raw_pair(best, "measured_median_us", "best_candidate")
    _check_disp_raw_pair(best, "est_latency_us", "best_candidate")
    _check_disp_raw_pair(best, "speedup_vs_baseline_x", "best_candidate")
    ci_disp = best.get("speedup_ci95_x")
    ci_raw = best.get("speedup_ci95_x_raw")
    if isinstance(ci_disp, list) and isinstance(ci_raw, list) and len(ci_disp) == 2 and len(ci_raw) == 2:
        for ci_i in (0, 1):
            cdf = float(ci_disp[ci_i])
            crf = float(ci_raw[ci_i])
            if abs(cdf - round(crf, 4)) > max(1e-4, abs(crf) * 1e-6):
                raise ValueError(
                    f"Corrupted OptimizationSession file (inconsistent best_candidate.speedup_ci95_x[{ci_i}]={cdf} "
                    f"vs speedup_ci95_x_raw[{ci_i}]={crf}): {p}"
                )
    wl = base.get("workload_identity")
    if not isinstance(wl, dict) or any(
        not isinstance(wl.get(k), str) or not str(wl.get(k)).strip()
        for k in ("input_shape_digest", "input_layout_digest", "baseline_class")
    ):
        raise ValueError(f"Corrupted OptimizationSession file (missing baseline workload_identity): {p}")
    b_pcnt = wl.get("baseline_param_count")
    if b_pcnt is not None and (isinstance(b_pcnt, bool) or not isinstance(b_pcnt, int) or b_pcnt < 0):
        raise ValueError(f"Corrupted OptimizationSession file (invalid baseline_param_count): {p}")
    if b_pcnt is not None and b_pcnt > 0:
        b_pdig = wl.get("baseline_param_digest")
        if not isinstance(b_pdig, str) or not b_pdig.strip():
            raise ValueError(f"Corrupted OptimizationSession file (missing baseline_param_digest): {p}")
    cd = base.get("code_digest")
    if not isinstance(cd, str) or not cd.strip():
        raise ValueError(f"Corrupted OptimizationSession file (missing baseline code_digest): {p}")
    bd = base.get("buffer_digest")
    if not ((isinstance(bd, str) and bool(bd.strip())) or (bd is None and base.get("buffer_digest_meta") is True)):
        raise ValueError(f"Corrupted OptimizationSession file (missing baseline buffer_digest): {p}")
    return p, data
