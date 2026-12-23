"""Validate recorded runtime constraints before interpreting latency samples."""

from __future__ import annotations

from proofline._native import paired
from proofline.experiments.measurement.contracts import (
    _CUDA_IDLE_OK_RE,
    _CUDA_IDLE_SKIPPED_RE,
    _VALID_BACKEND_RE,
    MIN_INFERENCE_BLOCKS,
    MIN_INFERENCE_ITERS,
)
from proofline.experiments.measurement.device import _normalize_gpu_model_tokens
from proofline.experiments.measurement.workload import (
    _parse_bench_dtype_strict,
)

from .records import (
    Environment,
    Protocol,
    Record,
    Validation,
    _finite_nonneg_num,
    _finite_num,
    _safe_parse_bounded_int,
)


def environment(env: Record, wi: Record) -> Environment | Validation:
    # Validate formatter-required environment metadata
    env_seed = env.get("seed")
    env_l2_bytes = env.get("l2_flush_bytes")
    env_warmup = env.get("warmup")
    if isinstance(env_seed, bool) or not isinstance(env_seed, int) or env_seed < 0 or env_seed > (2**63 - 1):
        return False, "UNMEASURED", "missing_or_invalid_env_seed"
    if isinstance(env_l2_bytes, bool) or not isinstance(env_l2_bytes, int) or env_l2_bytes < 0:
        return False, "UNMEASURED", "missing_or_invalid_env_l2_flush_bytes"
    if isinstance(env_warmup, bool) or not isinstance(env_warmup, int) or env_warmup < 0:
        return False, "UNMEASURED", "missing_or_invalid_env_warmup"
    if not isinstance(env.get("cache_perturbation_status"), str):
        return False, "UNMEASURED", "missing_or_invalid_env_cache_perturbation_status"
    # Validate protocol boundary, version, and idle-gate metadata
    if not isinstance(env.get("torch_version"), str) or not env["torch_version"].strip():
        return False, "UNMEASURED", "missing_or_invalid_env_torch_version"
    env_cuda_ver = env.get("cuda_version")
    if env_cuda_ver is not None and (not isinstance(env_cuda_ver, str) or not env_cuda_ver.strip()):
        return False, "UNMEASURED", "invalid_env_cuda_version"
    env_idle_gate = env.get("idle_gate")
    if not isinstance(env_idle_gate, str) or not env_idle_gate.strip():
        return False, "UNMEASURED", "missing_or_invalid_env_idle_gate"
    if env.get("timing_boundary_contract") != "single_device_current_stream_with_heuristic_post_event_drain_audit":
        return False, "UNMEASURED", f"invalid_env_timing_boundary_contract({env.get('timing_boundary_contract')!r})"
    if env.get("drain_audit_is_heuristic") is not True:
        return False, "UNMEASURED", "invalid_env_drain_audit_is_heuristic"
    if env.get("history_audit_mode") not in (
        "full_strong_snapshot",
        "compact_weakref_sha256",
        "hybrid_strong_then_compact",
    ):
        return False, "UNMEASURED", f"missing_or_invalid_env_history_audit_mode({env.get('history_audit_mode')!r})"
    # Lock producer-declared inference sample thresholds
    env_min_iters = env.get("min_inference_iters")
    env_min_blocks = env.get("min_inference_blocks")
    if isinstance(env_min_iters, bool) or not isinstance(env_min_iters, int) or env_min_iters != MIN_INFERENCE_ITERS:
        return False, "UNMEASURED", f"missing_or_invalid_env_min_inference_iters({env_min_iters!r})"
    if (
        isinstance(env_min_blocks, bool)
        or not isinstance(env_min_blocks, int)
        or env_min_blocks != MIN_INFERENCE_BLOCKS
    ):
        return False, "UNMEASURED", f"missing_or_invalid_env_min_inference_blocks({env_min_blocks!r})"

    # Required environment fields, backend/device consistency, & internal consistency with workload_identity
    dev_name = env.get("device_name")
    env_backend = env.get("backend")
    env_dtype = env.get("dtype")
    env_dk = env.get("dtype_canonical")
    env_tdt = env.get("torch_dtype")
    env_eval = env.get("eval_mode")
    if not isinstance(dev_name, str) or not dev_name.strip():
        return False, "UNMEASURED", "missing_device_name"
    if not isinstance(env_backend, str) or not env_backend.strip():
        return False, "UNMEASURED", "missing_backend"
    b_low = env_backend.strip().lower()
    d_low = dev_name.strip().lower()
    if not _VALID_BACKEND_RE.match(b_low):
        return False, "UNMEASURED", f"invalid_backend_syntax({env_backend!r})"
    if b_low in ("cpu", "cpu:0") and d_low not in ("cpu", "cpu:0"):
        return False, "UNMEASURED", f"inconsistent_cpu_backend_vs_device_name({env_backend!r} vs {dev_name!r})"
    env_allow_shared = env.get("allow_shared_gpu")
    if not isinstance(env_allow_shared, bool):
        return False, "UNMEASURED", "missing_or_invalid_env_allow_shared_gpu"
    env_idle_status = env.get("idle_gate_status")
    env_idle_dev_idx = env.get("idle_gate_device_index")
    if b_low.startswith("cuda"):
        expected_cuda_idx = _safe_parse_bounded_int(b_low.split(":", 1)[1]) if ":" in b_low else 0
        if expected_cuda_idx is None:
            return False, "UNMEASURED", f"invalid_cuda_backend_device_index({env_backend!r})"
        norm_cuda_dev = _normalize_gpu_model_tokens(dev_name)
        if norm_cuda_dev is None or norm_cuda_dev in (("cpu",), ("mps",)):
            return (
                False,
                "UNMEASURED",
                f"inconsistent_or_non_model_cuda_device_name({env_backend!r} vs {dev_name!r})",
            )
        if not isinstance(env_cuda_ver, str) or not env_cuda_ver.strip():
            return False, "UNMEASURED", "missing_env_cuda_version_for_cuda_backend"
        # Strict CUDA idle gate grammar, device index match, threshold bounds, and structured status lock
        if env_idle_gate == "skipped (non-CUDA backend)":
            return False, "UNMEASURED", "contradictory_non_cuda_idle_gate_on_cuda_backend"
        if (
            isinstance(env_idle_dev_idx, bool)
            or not isinstance(env_idle_dev_idx, int)
            or env_idle_dev_idx != expected_cuda_idx
        ):
            return (
                False,
                "UNMEASURED",
                f"missing_or_mismatched_cuda_idle_gate_device_index({env_idle_dev_idx!r}_vs_{expected_cuda_idx})",
            )
        if env_allow_shared:
            if env_idle_gate != "bypassed (--allow-shared-gpu)" or env_idle_status != "bypassed_allow_shared_gpu":
                return (
                    False,
                    "UNMEASURED",
                    f"contradictory_cuda_idle_gate_with_allow_shared_gpu({env_idle_gate!r},{env_idle_status!r})",
                )
        else:
            m_idle_ok = _CUDA_IDLE_OK_RE.fullmatch(env_idle_gate)
            m_idle_sk = _CUDA_IDLE_SKIPPED_RE.fullmatch(env_idle_gate)
            if m_idle_ok:
                g_idx = _safe_parse_bounded_int(m_idle_ok.group(1))
                g_util = _safe_parse_bounded_int(m_idle_ok.group(2))
                g_mib = _safe_parse_bounded_int(m_idle_ok.group(3))
                if g_idx is None or g_util is None or g_mib is None:
                    return False, "UNMEASURED", f"invalid_cuda_idle_gate_numeric_overflow({env_idle_gate!r})"
                if g_idx != expected_cuda_idx:
                    return (
                        False,
                        "UNMEASURED",
                        f"cuda_idle_gate_device_index_mismatch(CUDA:{g_idx}_vs_{env_backend!r})",
                    )
                from proofline.evidence.policy import idle_limits

                limits = env.get("idle_limits", idle_limits(builtin=True))
                if (
                    not isinstance(limits, (list, tuple))
                    or len(limits) != 2
                    or any(type(value) is not int or value < 0 for value in limits)
                    or limits[0] > 100
                ):
                    return False, "UNMEASURED", "invalid_cuda_idle_gate_limits"
                if g_util > limits[0] or g_mib > limits[1]:
                    return False, "UNMEASURED", f"cuda_idle_gate_threshold_exceeded(util={g_util}%,used={g_mib}MiB)"
                if env_idle_status != "idle_ok":
                    return (
                        False,
                        "UNMEASURED",
                        f"contradictory_cuda_idle_gate_status({env_idle_status!r}_vs_'idle_ok')",
                    )
            elif m_idle_sk and m_idle_sk.group(1).strip() and "\n" not in m_idle_sk.group(1):
                if env_idle_status != "nvidia_smi_skipped":
                    return (
                        False,
                        "UNMEASURED",
                        f"contradictory_cuda_idle_gate_status({env_idle_status!r}_vs_'nvidia_smi_skipped')",
                    )
            else:
                return False, "UNMEASURED", f"invalid_cuda_idle_gate_without_allow_shared_gpu({env_idle_gate!r})"
    else:
        if (
            env_idle_gate != "skipped (non-CUDA backend)"
            or env_idle_status != "skipped_non_cuda"
            or env_idle_dev_idx is not None
        ):
            return (
                False,
                "UNMEASURED",
                f"invalid_non_cuda_idle_gate({env_idle_gate!r},{env_idle_status!r},{env_idle_dev_idx!r})",
            )
    if b_low.startswith("mps") and d_low not in ("mps", "mps:0"):
        return False, "UNMEASURED", f"inconsistent_mps_backend_vs_device_name({env_backend!r} vs {dev_name!r})"
    if not isinstance(env_dtype, str) or not env_dtype.strip():
        return False, "UNMEASURED", "missing_dtype"
    if not isinstance(env_eval, bool):
        return False, "UNMEASURED", "missing_eval_mode"
    try:
        parsed_env_tdt, canon_env_dk = _parse_bench_dtype_strict(env_dtype)
    except Exception:
        return False, "UNMEASURED", f"invalid_bench_dtype({env_dtype!r})"
    if not isinstance(env_tdt, str) or env_tdt != str(parsed_env_tdt):
        return False, "UNMEASURED", f"inconsistent_torch_dtype({env_tdt!r} vs {str(parsed_env_tdt)!r})"
    if env_dk != canon_env_dk:
        return False, "UNMEASURED", f"inconsistent_env_dtype_canonical({env_dk!r} vs {canon_env_dk!r})"
    if (
        not isinstance(wi.get("eval_mode"), bool)
        or wi.get("eval_mode") is not env_eval
        or wi.get("dtype_canonical") != canon_env_dk
        or wi.get("torch_dtype") != str(parsed_env_tdt)
    ):
        return False, "UNMEASURED", "inconsistent_environment_vs_workload_identity"

    # Strict boolean type validation on ALL required env/paired/parity/top-level booleans (no int/str truthiness!)
    for bk in (
        "eval_mode",
        "rng_isolation_intact",
        "cuda_lazy_init_crossed",
        "cuda_rng_restore_failed",
        "mps_rng_capture_failed",
        "mps_rng_restore_failed",
        "rng_restore_failed",
        "l2_flush_enabled",
        "side_stream_escape_detected",
        "cross_device_escape_detected",
        "cross_device_audit_complete",
        "post_warmup_mutation_detected",
        "timing_phase_mutation_detected",
        "delayed_mutation_detected",
        "history_audit_complete",
        "interleaved_ab_ba",
        "ab_ba_balanced",
    ):
        if not isinstance(env.get(bk), bool):
            return False, "UNMEASURED", f"invalid_or_missing_bool_env_{bk}"
    if env["l2_flush_enabled"] is not bool(env_l2_bytes > 0):
        return False, "UNMEASURED", "contradictory_l2_flush_enabled_vs_bytes"
    # Strict backend x L2 perturbation metadata invariants including `l2_coverage_ratio_vs_hw`
    l2_stat = str(env.get("cache_perturbation_status") or "")
    l2_hw = env.get("l2_cache_bytes_hw")
    l2_cov = env.get("l2_coverage_ratio_vs_hw")
    from proofline.experiments.policy import report_policy

    try:
        cap_mib: int = report_policy(env).cache_cap_mib
    except (ValueError, TypeError, OverflowError):
        return False, "UNMEASURED", "invalid_measurement_policy"
    if env_l2_bytes > cap_mib * 1024 * 1024 or (env_l2_bytes % 4) != 0:
        return False, "UNMEASURED", f"invalid_env_l2_flush_bytes_bounds_or_alignment({env_l2_bytes})"
    if not b_low.startswith("cuda"):
        if (
            env["l2_flush_enabled"]
            or env_l2_bytes != 0
            or l2_stat != "disabled"
            or l2_hw is not None
            or l2_cov is not None
        ):
            return False, "UNMEASURED", "contradictory_non_cuda_l2_perturbation_metadata"
    else:
        if l2_hw is not None and (
            isinstance(l2_hw, bool) or not isinstance(l2_hw, int) or l2_hw <= 0 or l2_hw > 10**18
        ):
            return False, "UNMEASURED", "invalid_cuda_l2_cache_bytes_hw"
        if env["l2_flush_enabled"]:
            if l2_stat != "cache_perturbation_attempted_via_zero_write":
                return False, "UNMEASURED", f"contradictory_cuda_l2_enabled_status({l2_stat!r})"
            if l2_hw is not None:
                l2_cov_f = _finite_nonneg_num(l2_cov)
                exp_cov = round(env_l2_bytes / float(l2_hw), 2)
                if l2_cov_f is None or abs(l2_cov_f - exp_cov) > 1e-9:
                    return False, "UNMEASURED", f"contradictory_cuda_l2_coverage_ratio({l2_cov!r}_vs_{exp_cov})"
            elif l2_cov is not None:
                return False, "UNMEASURED", "unexpected_cuda_l2_coverage_ratio_without_hw_size"
        else:
            valid_off = (
                l2_stat in ("disabled", "skipped_insufficient_free_vram")
                or l2_stat.startswith("skipped_mem_query_failed(")
                or l2_stat.startswith("allocation_failed(")
            )
            if not valid_off:
                return False, "UNMEASURED", f"contradictory_cuda_l2_disabled_status({l2_stat!r})"
            if l2_cov is not None:
                return False, "UNMEASURED", "contradictory_l2_coverage_ratio_when_flush_disabled"
    if env["interleaved_ab_ba"] is not True:
        return False, "UNMEASURED", "non_interleaved_ab_ba_protocol_not_accepted"
    # Dedicated backend consistency check: non-CUDA backends cannot report CUDA timed-stream escapes
    if (not b_low.startswith("cuda")) and env["side_stream_escape_detected"] is True:
        return False, "UNMEASURED", "contradictory_side_stream_escape_on_non_cuda_backend"

    return Environment(dev_name, canon_env_dk, parsed_env_tdt)


def protocol(bench_rep: Record, env: Record, pc: Record, par: Record, bu: Record, cu: Record) -> Protocol | Validation:
    for bk in (
        "timing_valid",
        "ab_ba_balanced",
        "statistically_distinguishable",
        "conflicting_metrics",
        "point_estimate_regression_ok",
        "confidence_regression_ok",
        "block_sign_test_significant",
    ):
        if not isinstance(pc.get(bk), bool):
            return False, "UNMEASURED", f"invalid_or_missing_bool_paired_{bk}"
    for bk in ("checked", "baseline_mutates_input", "candidate_mutates_input"):
        if not isinstance(par.get(bk), bool):
            return False, "UNMEASURED", f"invalid_or_missing_bool_parity_{bk}"
    if env["post_warmup_mutation_detected"] is True and not (
        par["baseline_mutates_input"] is True or par["candidate_mutates_input"] is True
    ):
        return False, "UNMEASURED", "contradictory_post_warmup_mutation_without_mutates_input"
    for bk in ("speedup_valid", "point_gate_passed", "confidence_gate_passed", "gate_passed"):
        if not isinstance(bench_rep.get(bk), bool):
            return False, "UNMEASURED", f"invalid_or_missing_bool_top_{bk}"

    par_rtol = _finite_nonneg_num(par.get("rtol"))
    par_atol = _finite_nonneg_num(par.get("atol"))
    if par_rtol is None or par_atol is None:
        return False, "UNMEASURED", "invalid_or_negative_parity_tolerances"

    target_iso = bench_rep.get("target_isolation")
    if target_iso not in ("ISOLATED_CLONE", "UNISOLATED_CALLABLE"):
        return False, "UNMEASURED", f"invalid_target_isolation({target_iso!r})"

    max_reg_raw = pc.get("max_regression_pct")
    if max_reg_raw is not None:
        max_reg_f = _finite_num(max_reg_raw)
        if max_reg_f is None:
            return False, "UNMEASURED", f"invalid_max_regression_pct({max_reg_raw!r})"
    else:
        max_reg_f = None

    # Sample counts, AB/BA counts, & timing-escape flags
    n_b = bu.get("n")
    n_c = cu.get("n")
    n_p = pc.get("n_pairs")
    env_iters = env.get("iters")
    env_ab = env.get("ab_pairs")
    env_ba = env.get("ba_pairs")
    n_blk = pc.get("n_balanced_blocks")
    if (
        isinstance(n_b, bool)
        or not isinstance(n_b, int)
        or n_b < 1
        or isinstance(n_c, bool)
        or not isinstance(n_c, int)
        or n_c != n_b
        or isinstance(n_p, bool)
        or not isinstance(n_p, int)
        or n_p != n_b
        or isinstance(env_iters, bool)
        or not isinstance(env_iters, int)
        or env_iters != n_b
        or isinstance(env_ab, bool)
        or not isinstance(env_ab, int)
        or env_ab != (n_b + 1) // 2
        or isinstance(env_ba, bool)
        or not isinstance(env_ba, int)
        or env_ba != n_b // 2
        or isinstance(n_blk, bool)
        or not isinstance(n_blk, int)
        or n_blk != n_b // 2
    ):
        return False, "UNMEASURED", "missing_or_mismatched_sample_or_ab_ba_counts"

    is_bal = bool(n_b >= 2 and (n_b % 2 == 0))
    if env["ab_ba_balanced"] is not is_bal or pc["ab_ba_balanced"] is not is_bal:
        return False, "UNMEASURED", "contradictory_ab_ba_balanced_flag"

    restored: bool = env.get("rng_isolation_intact") is not False and not any(
        env.get(flag) is True
        for flag in (
            "cuda_lazy_init_crossed",
            "cuda_rng_restore_failed",
            "mps_rng_capture_failed",
            "mps_rng_restore_failed",
            "rng_restore_failed",
        )
    )
    if paired.exclusion(
        env["cross_device_escape_detected"],
        env.get("cross_device_audit_complete") is not False,
        env["side_stream_escape_detected"],
        env["delayed_mutation_detected"],
        env["timing_phase_mutation_detected"],
        env.get("history_audit_complete") is not False,
        restored,
    ):
        if pc["timing_valid"] is True:
            return False, "UNMEASURED", "contradictory_timing_valid_with_escape_or_mutation_flag"
        return False, "UNMEASURED", str(pc.get("reason") or "timing_invalid_escape_or_mutation")

    if pc["timing_valid"] is not True:
        return False, "UNMEASURED", str(pc.get("reason") or "timing_not_valid")

    return Protocol(n_b, n_blk, is_bal, target_iso, par_rtol, par_atol, max_reg_f)
