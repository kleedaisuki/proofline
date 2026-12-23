"""Inspect hardware artifacts and compare measured or compiled facts with a schedule.

Parsing, input validation, variant selection and the individual checks live in
evidence.artifacts. This module owns their ordering and the public report contract.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from proofline.evidence.artifacts.assembly_validation import (
    _resolve_sass_artifact_arch,
    _validate_preparsed_ptxas,
    _validate_preparsed_sass,
)
from proofline.evidence.artifacts.assembly_validation import (
    _validate_sass_kernel_dict as _validate_sass_kernel_dict,
)
from proofline.evidence.artifacts.cache_validation import (
    _derive_cache_variant_spill_status as _derive_cache_variant_spill_status,
)
from proofline.evidence.artifacts.cache_validation import (
    _resolve_cache_variant_arch as _resolve_cache_variant_arch,
)
from proofline.evidence.artifacts.cache_validation import _validate_preparsed_cache
from proofline.evidence.artifacts.consensus import (
    _combine_multi_launch_check as _combine_multi_launch_check,
)
from proofline.evidence.artifacts.counter_checks import (
    LaunchGroup,
    check_binding,
    check_cache_reuse,
    check_coalescing,
    check_resources,
    check_shared_memory,
)
from proofline.evidence.artifacts.counter_validation import (
    _canonical_launch_id_key as _canonical_launch_id_key,
)
from proofline.evidence.artifacts.counter_validation import (
    _check_sum_identity as _check_sum_identity,
)
from proofline.evidence.artifacts.counter_validation import (
    _get_exact_ncu_frac as _get_exact_ncu_frac,
)
from proofline.evidence.artifacts.counter_validation import (
    _get_raw_ncu_metric as _get_raw_ncu_metric,
)
from proofline.evidence.artifacts.counter_validation import (
    _ncu_kernel_has_any_counter as _ncu_kernel_has_any_counter,
)
from proofline.evidence.artifacts.counter_validation import _validate_preparsed_ncu
from proofline.evidence.artifacts.inductor import (
    inspect_inductor_cache,
)
from proofline.evidence.artifacts.load_checks import (
    check_loads,
)
from proofline.evidence.artifacts.metrics import _apply_ncu_slot as _apply_ncu_slot
from proofline.evidence.artifacts.metrics import (
    _classify_ncu_metric_name as _classify_ncu_metric_name,
)
from proofline.evidence.artifacts.metrics import (
    _convert_bytes_to_kib as _convert_bytes_to_kib,
)
from proofline.evidence.artifacts.metrics import (
    _convert_pct_metric as _convert_pct_metric,
)
from proofline.evidence.artifacts.metrics import (
    _convert_scaled_count as _convert_scaled_count,
)
from proofline.evidence.artifacts.metrics import (
    _convert_time_to_us as _convert_time_to_us,
)
from proofline.evidence.artifacts.metrics import (
    _finalize_ncu_kernel as _finalize_ncu_kernel,
)
from proofline.evidence.artifacts.metrics import (
    _mark_ncu_slot_invalid as _mark_ncu_slot_invalid,
)
from proofline.evidence.artifacts.metrics import _store_slot as _store_slot
from proofline.evidence.artifacts.ncu import (
    _has_malformed_csv_quotes as _has_malformed_csv_quotes,
)
from proofline.evidence.artifacts.ncu import _is_ncu_header_row as _is_ncu_header_row
from proofline.evidence.artifacts.ncu import (
    _strip_concatenated_csv_boms as _strip_concatenated_csv_boms,
)
from proofline.evidence.artifacts.ncu import parse_ncu_csv
from proofline.evidence.artifacts.policy import (
    Thresholds,
    active_thresholds,
)
from proofline.evidence.artifacts.predictions import Predictions, predictions
from proofline.evidence.artifacts.sass import (
    parse_sass_dump,
)
from proofline.evidence.artifacts.sass_grammar import (
    _brackets_balanced_and_nonempty as _brackets_balanced_and_nonempty,
)
from proofline.evidence.artifacts.sass_grammar import (
    _has_valid_addr_modifiers as _has_valid_addr_modifiers,
)
from proofline.evidence.artifacts.sass_grammar import (
    _has_valid_const_addr as _has_valid_const_addr,
)
from proofline.evidence.artifacts.sass_grammar import (
    _has_valid_mem_bracket_addr as _has_valid_mem_bracket_addr,
)
from proofline.evidence.artifacts.sass_grammar import (
    _is_plausible_sass_operands as _is_plausible_sass_operands,
)
from proofline.evidence.artifacts.sass_grammar import (
    _is_valid_bare_tma_desc as _is_valid_bare_tma_desc,
)
from proofline.evidence.artifacts.sass_grammar import (
    _is_valid_desc_mem_addr as _is_valid_desc_mem_addr,
)
from proofline.evidence.artifacts.sass_grammar import (
    _is_valid_generic_sass_op as _is_valid_generic_sass_op,
)
from proofline.evidence.artifacts.sass_grammar import (
    _is_valid_tma_desc as _is_valid_tma_desc,
)
from proofline.evidence.artifacts.sass_grammar import (
    _iter_sass_statements as _iter_sass_statements,
)
from proofline.evidence.artifacts.sass_grammar import (
    _sass_declared_width_bytes_for_bounds as _sass_declared_width_bytes_for_bounds,
)
from proofline.evidence.artifacts.sass_grammar import (
    _sass_ldgsts_width_bytes as _sass_ldgsts_width_bytes,
)
from proofline.evidence.artifacts.sass_grammar import (
    _sass_ldsm_reg_multiplicity as _sass_ldsm_reg_multiplicity,
)
from proofline.evidence.artifacts.sass_grammar import (
    _sass_valid_register_indices as _sass_valid_register_indices,
)
from proofline.evidence.artifacts.sass_grammar import (
    _sass_vec_width_bytes as _sass_vec_width_bytes,
)
from proofline.evidence.artifacts.sass_grammar import (
    _split_sass_operands as _split_sass_operands,
)
from proofline.evidence.artifacts.sass_grammar import (
    _strip_sass_multiline_comments as _strip_sass_multiline_comments,
)
from proofline.evidence.artifacts.selection import (
    _extract_cache_variant_hashes as _extract_cache_variant_hashes,
)
from proofline.evidence.artifacts.selection import (
    _launch_id_equals as _launch_id_equals,
)
from proofline.evidence.artifacts.selection import (
    _select_compiler_spill_variant,
    _select_ncu_launches,
    _select_sass_kernel,
    _seq_sort_key,
)
from proofline.evidence.artifacts.source_map import (
    _extract_comment_note as _extract_comment_note,
)
from proofline.evidence.artifacts.source_map import (
    _extract_inductor_source_map as _extract_inductor_source_map,
)
from proofline.evidence.artifacts.source_map import (
    _is_triton_def_ast as _is_triton_def_ast,
)
from proofline.evidence.artifacts.source_map import (
    _tokenize_comment_notes as _tokenize_comment_notes,
)
from proofline.evidence.artifacts.symbols import (
    _match_by_target,
    _resolve_plan_schedule,
    _symbol_stem,
    _symbols_strictly_match,
)
from proofline.evidence.artifacts.triton_metadata import (
    _artifact_stem as _artifact_stem,
)
from proofline.evidence.artifacts.triton_metadata import (
    _extract_nested_arch_values as _extract_nested_arch_values,
)
from proofline.evidence.artifacts.triton_metadata import (
    _format_variant_id as _format_variant_id,
)
from proofline.evidence.artifacts.triton_metadata import (
    _is_within_root as _is_within_root,
)
from proofline.evidence.artifacts.triton_metadata import (
    _normalize_ptxas_kernel_entry as _normalize_ptxas_kernel_entry,
)
from proofline.evidence.artifacts.triton_metadata import (
    _parse_json_no_dup_keys as _parse_json_no_dup_keys,
)
from proofline.evidence.artifacts.triton_metadata import (
    _parse_triton_meta_json as _parse_triton_meta_json,
)
from proofline.evidence.artifacts.triton_metadata import (
    _resolve_nonneg_int_aliases as _resolve_nonneg_int_aliases,
)
from proofline.evidence.artifacts.values import (
    _finite_float_or_none as _finite_float_or_none,
)
from proofline.evidence.artifacts.values import _fmt_frac_safe as _fmt_frac_safe
from proofline.evidence.artifacts.values import (
    _fmt_int_safe,
    _fmt_val_safe,
    _norm_arch_exact,
    _sanitize_json,
)
from proofline.evidence.artifacts.values import (
    _frac_to_finite_float as _frac_to_finite_float,
)
from proofline.evidence.artifacts.values import _load_text_source as _load_text_source
from proofline.evidence.artifacts.values import (
    _looks_like_file_path as _looks_like_file_path,
)
from proofline.evidence.artifacts.values import (
    _parse_number_strict as _parse_number_strict,
)
from proofline.evidence.artifacts.values import (
    _safe_sectors_per_req as _safe_sectors_per_req,
)
from proofline.evidence.artifacts.values import _strict_nonneg_int as _strict_nonneg_int
from proofline.evidence.artifacts.values import (
    _valid_nonneg_domain as _valid_nonneg_domain,
)
from proofline.evidence.artifacts.values import _valid_pct_domain as _valid_pct_domain
from proofline.evidence.artifacts.values import _valid_regs_domain as _valid_regs_domain
from proofline.evidence.artifacts.wall import (
    _classify_predicted_binding as _classify_predicted_binding,
)
from proofline.evidence.artifacts.wall import (
    _derive_ncu_dominant_stall as _derive_ncu_dominant_stall,
)
from proofline.evidence.artifacts.wall import (
    _derive_ncu_wall_from_counters as _derive_ncu_wall_from_counters,
)
from proofline.hardware.arch_specs import get_arch_capability
from proofline.hardware.devices import GPU, GPU_PRESETS, parse_device_spec

__all__ = [
    "parse_ncu_csv",
    "parse_sass_dump",
    "inspect_inductor_cache",
    "reconcile_hardware_evidence",
    "format_reconciliation_report",
]


def reconcile_hardware_evidence(
    plan: dict[str, Any] | None = None,
    *,
    ncu_csv: str | Path | dict[str, Any] | None = None,
    sass_dump: str | Path | dict[str, Any] | None = None,
    inductor_cache: str | Path | dict[str, Any] | None = None,
    ptxas_log: str | Path | dict[str, Any] | None = None,
    device: GPU | str | None = None,
    target_kernel_name: str | None = None,
    launch_id: str | int | None = None,
    launch_seq: int | None = None,
    report_segment: int | None = None,
) -> dict[str, Any]:
    """Unified cross-artifact identity-bound reconciliation of Proofline predictions against NCU, SASS, cache, and ptxas."""
    if target_kernel_name is not None:
        if not isinstance(target_kernel_name, str) or not target_kernel_name.strip():
            raise ValueError(f"target_kernel_name must be a non-empty string or None, got {target_kernel_name!r}")
        target_kernel_name = target_kernel_name.strip()
    if launch_id is not None:
        if (
            isinstance(launch_id, bool)
            or (isinstance(launch_id, str) and not launch_id.strip())
            or not isinstance(launch_id, (str, int))
        ):
            raise ValueError(f"launch_id must be a non-empty string or int, got {_fmt_val_safe(launch_id)}")
    if launch_seq is not None:
        if isinstance(launch_seq, bool) or not isinstance(launch_seq, int) or launch_seq < 0:
            raise ValueError(f"launch_seq must be a non-negative int, got {_fmt_val_safe(launch_seq)}")
    if report_segment is not None:
        if isinstance(report_segment, bool) or not isinstance(report_segment, int) or report_segment < 0:
            raise ValueError(f"report_segment must be a non-negative int, got {_fmt_val_safe(report_segment)}")

    dev_obj: GPU | None = None
    device_name_label: str | None = None
    explicit_dev_arch: str | None = None
    plan_dev_arch: str | None = None
    plan_decl_arch: str | None = (
        plan["arch"].strip()
        if (isinstance(plan, dict) and isinstance(plan.get("arch"), str) and plan["arch"].strip())
        else None
    )
    if isinstance(device, str):
        dev_obj, _ = parse_device_spec(device)
        device_name_label = dev_obj.name
        explicit_dev_arch = get_arch_capability(dev_obj).arch
    elif device is not None:
        dev_obj = device
        device_name_label = dev_obj.name
        explicit_dev_arch = get_arch_capability(dev_obj).arch

    if isinstance(plan, dict) and plan.get("device"):
        plan_dev_label = str(plan["device"]).strip()
        if device_name_label is None:
            device_name_label = plan_dev_label
        matched_plan_gpu: GPU | None = None
        for pk_g, g in GPU_PRESETS.items():
            if g.name == plan_dev_label or pk_g.lower() == plan_dev_label.lower():
                matched_plan_gpu = g
                break
        if matched_plan_gpu is not None:
            plan_dev_arch = get_arch_capability(matched_plan_gpu).arch
            if dev_obj is None:
                dev_obj = matched_plan_gpu

    # Independently compare explicit device arch, plan device arch, AND plan declared arch
    arch_anchors = [
        (src_nm, arch_s)
        for src_nm, arch_s in (
            ("explicit_device", explicit_dev_arch),
            ("plan_device", plan_dev_arch),
            ("plan_declared_arch", plan_decl_arch),
        )
        if arch_s is not None
    ]
    distinct_anchor_arches = {_norm_arch_exact(a) for _, a in arch_anchors}
    plan_arch_conflict = len(distinct_anchor_arches) > 1
    arch_conflict_warnings: list[str] = []
    if plan_arch_conflict:
        anchor_desc = ", ".join(f"{src}={a!r}" for src, a in arch_anchors)
        arch_conflict_warnings.append(
            f"Architecture mismatch across plan/device anchors ({anchor_desc}); "
            "blocking cross-architecture plan-to-hardware binding."
        )
    expected_arch: str | None = explicit_dev_arch or plan_decl_arch or plan_dev_arch

    supplied_count = sum(1 for x in (ncu_csv, sass_dump, inductor_cache, ptxas_log) if x is not None)
    ncu_rep = ncu_csv if isinstance(ncu_csv, dict) else (parse_ncu_csv(ncu_csv) if ncu_csv is not None else None)
    sass_rep = (
        sass_dump
        if isinstance(sass_dump, dict)
        else (parse_sass_dump(sass_dump, device=dev_obj) if sass_dump is not None else None)
    )
    cache_rep = (
        inductor_cache
        if isinstance(inductor_cache, dict)
        else (inspect_inductor_cache(inductor_cache, device=dev_obj) if inductor_cache is not None else None)
    )
    if isinstance(ptxas_log, dict):
        ptxas_rep = ptxas_log
    elif ptxas_log is not None:
        from proofline.evidence.ptx_perf import parse_ptxas_log

        ptxas_rep = parse_ptxas_log(ptxas_log, device=dev_obj)
    else:
        ptxas_rep = None

    # Validate pre-parsed / parsed artifacts deeply BEFORE any selection or tier reporting (Gate E + P2-10!)
    rejection_warnings: list[str] = list(arch_conflict_warnings)
    ncu_valid, ncu_err = _validate_preparsed_ncu(ncu_rep) if ncu_rep is not None else (False, None)
    if ncu_rep is not None and not ncu_valid and ncu_err:
        rejection_warnings.append(f"rejected ncu artifact: {ncu_err}")
    sass_valid, sass_err = _validate_preparsed_sass(sass_rep) if sass_rep is not None else (False, None)
    if sass_rep is not None and not sass_valid and sass_err:
        rejection_warnings.append(f"rejected sass artifact: {sass_err}")
    cache_valid, cache_err = _validate_preparsed_cache(cache_rep) if cache_rep is not None else (False, None)
    if cache_rep is not None and not cache_valid and cache_err:
        rejection_warnings.append(f"rejected inductor_cache artifact: {cache_err}")
    ptxas_valid, ptxas_err = _validate_preparsed_ptxas(ptxas_rep) if ptxas_rep is not None else (False, None)
    if ptxas_rep is not None and not ptxas_valid and ptxas_err:
        rejection_warnings.append(f"rejected ptxas artifact: {ptxas_err}")

    sched_entry, sched_match_status = _resolve_plan_schedule(plan, target_kernel_name)
    ncu_launches, ncu_match_status = _select_ncu_launches(
        ncu_rep,
        ncu_valid,
        target_kernel_name,
        launch_id=launch_id,
        launch_seq=launch_seq,
        report_segment=report_segment,
    )
    sass_k, sass_match_status = _select_sass_kernel(sass_rep, sass_valid, target_kernel_name, expected_arch)

    # UNIFIED CROSS-ARTIFACT IDENTITY BINDING (never fabricates plan target or folds symbol case!)
    plan_target = sched_entry["target"] if sched_entry is not None else None
    if ncu_launches:
        uniq_ncu_names = sorted({str(nk.get("kernel_name") or "") for nk in ncu_launches})
        ncu_kname: str | None = uniq_ncu_names[0] if len(uniq_ncu_names) == 1 else _symbol_stem(uniq_ncu_names[0])
    else:
        ncu_kname = None
    sass_kname = str(sass_k.get("kernel_name") or "") if sass_k is not None else None

    def matches_plan(symbol: str | None) -> bool:
        return (
            not plan_arch_conflict
            and plan_target is not None
            and symbol is not None
            and _symbols_strictly_match(plan_target, symbol)
        )

    plan_to_ncu_bound: bool = matches_plan(ncu_kname)
    plan_to_sass_bound: bool = matches_plan(sass_kname)
    bound_kernel_for_spill: str | None = target_kernel_name or plan_target or ncu_kname or sass_kname
    claims: Predictions = predictions(sched_entry["best"] if sched_entry is not None else None, rejection_warnings)

    checks: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Check 1: Register Spills (variant-bound, tri-state prediction, explicit conflict & cross-artifact arch check!)
    # ------------------------------------------------------------------
    (
        spill_refuted_sources,
        spill_confirmed_sources,
        spill_conflict_sources,
        spill_bind_note,
        spill_observed_arches,
    ) = _select_compiler_spill_variant(
        ptxas_rep,
        ptxas_valid,
        cache_rep,
        cache_valid,
        bound_kernel_for_spill,
        expected_arch,
        ptxas_err=ptxas_err,
        cache_err=cache_err,
    )
    # Cross-artifact architecture conflict check ONLY across artifacts matching `bound_kernel_for_spill`
    observed_compiled_arches: list[tuple[str, str]] = list(spill_observed_arches)
    sass_symbol_matches_spill = bool(
        sass_k is not None
        and (
            bound_kernel_for_spill is None
            or (sass_kname is not None and _symbols_strictly_match(bound_kernel_for_spill, sass_kname))
        )
    )
    if sass_symbol_matches_spill and sass_k is not None:
        sass_has_per_k = bool(
            sass_valid
            and isinstance(sass_rep, dict)
            and any(
                isinstance(ok.get("arch"), str) and ok.get("arch").strip()
                for ok in (sass_rep.get("kernels") or [])
                if isinstance(ok, dict)
            )
        )
        sass_eff_arch = (
            sass_k["arch"].strip()
            if (isinstance(sass_k.get("arch"), str) and sass_k["arch"].strip())
            else (
                _resolve_sass_artifact_arch(sass_rep)[0]
                if (sass_valid and isinstance(sass_rep, dict) and not sass_has_per_k)
                else None
            )
        )
        if sass_eff_arch:
            observed_compiled_arches.append(("sass", sass_eff_arch))
    elif sass_match_status.startswith("sass_arch_conflict") and sass_valid and isinstance(sass_rep, dict):
        sass_ks_raw = [k for k in (sass_rep.get("kernels") or []) if isinstance(k, dict)]
        if bound_kernel_for_spill is not None:
            m_ac, _ = _match_by_target(sass_ks_raw, lambda k: k.get("kernel_name"), bound_kernel_for_spill)
            sass_ks_ac = m_ac or sass_ks_raw
        else:
            sass_ks_ac = sass_ks_raw
        for k_ac in sass_ks_ac:
            if isinstance(k_ac.get("arch"), str) and k_ac["arch"].strip():
                observed_compiled_arches.append(("sass", k_ac["arch"].strip()))
            if isinstance(k_ac.get("architectures_observed"), list):
                for a_obs in k_ac["architectures_observed"]:
                    if isinstance(a_obs, str) and a_obs.strip():
                        observed_compiled_arches.append(("sass", a_obs.strip()))
    distinct_art_arches = {_norm_arch_exact(a) for _, a in observed_compiled_arches}
    matched_variant_arch_conflict = bool(
        sass_match_status.startswith("sass_arch_conflict")
        or (sass_k is not None and sass_k.get("arch_conflict") is True)
        or (
            cache_valid
            and isinstance(cache_rep, dict)
            and bound_kernel_for_spill is not None
            and any(
                isinstance(vk_ac, dict)
                and vk_ac.get("kernel_name")
                and _symbols_strictly_match(bound_kernel_for_spill, str(vk_ac["kernel_name"]))
                and isinstance(vk_ac.get("sass_audit"), dict)
                and vk_ac["sass_audit"].get("arch_conflict") is True
                for vk_ac in (cache_rep.get("kernels") or [])
            )
        )
    )
    cross_artifact_arch_conflict = len(distinct_art_arches) > 1 or matched_variant_arch_conflict
    if cross_artifact_arch_conflict:
        art_arch_desc = ", ".join(sorted({f"{src}={a!r}" for src, a in observed_compiled_arches}))
        if matched_variant_arch_conflict and len(distinct_art_arches) <= 1:
            rejection_warnings.append(
                "Matched SASS / Inductor cache variant reports `arch_conflict=True`; blocking cross-artifact binding."
            )
        else:
            rejection_warnings.append(
                f"Cross-artifact architecture conflict ({art_arch_desc}) without matching expected_arch; "
                "pass `device` or `plan['arch']` to select one architecture. Blocking cross-architecture binding."
            )
        plan_to_sass_bound = False

    spill_identity_bound = bool(
        (not plan_arch_conflict)
        and (not cross_artifact_arch_conflict)
        and bound_kernel_for_spill is not None
        and plan_target is not None
        and _symbols_strictly_match(plan_target, bound_kernel_for_spill)
    )
    can_judge_spill = bool(claims.zero_spills is not None and spill_identity_bound)
    spill_pred_label = (
        "0 register spills"
        if (can_judge_spill and claims.zero_spills is True)
        else ("register spills expected" if (can_judge_spill and claims.zero_spills is False) else None)
    )
    local_mem_notes: list[str] = []
    # Attach SASS local-mem observations ONLY when `sass_k` actually binds to `bound_kernel_for_spill`!
    sass_matches_spill_target = bool(
        (not cross_artifact_arch_conflict)
        and sass_k is not None
        and (
            bound_kernel_for_spill is None
            or (sass_kname is not None and _symbols_strictly_match(bound_kernel_for_spill, sass_kname))
        )
    )
    if sass_matches_spill_target and sass_k is not None:
        cnts_s_sp = sass_k.get("counts") or {}
        stl_n = int(cnts_s_sp.get("stl_local_stores", 0))
        ldl_n = int(cnts_s_sp.get("ldl_local_loads", 0))
        if stl_n > 0 or ldl_n > 0:
            local_mem_notes.append(
                f"SASS[{sass_kname}] observed {_fmt_int_safe(stl_n)} STL / {_fmt_int_safe(ldl_n)} LDL local-mem ops (confirm spill vs local array in ptxas)."
            )

    if cross_artifact_arch_conflict:
        checks.append(
            {
                "check": "register_spills",
                "status": "WARN",
                "conflict_detected": True,
                "evidence_tier": "COMPILED",
                "matched_kernel": bound_kernel_for_spill,
                "predicted": spill_pred_label,
                "observed": "CROSS-ARTIFACT ARCHITECTURE CONFLICT: "
                + ", ".join(sorted({f"{src}={a!r}" for src, a in observed_compiled_arches})),
                "action": "Compiled artifacts disagree on target architecture; pass explicit `device` or `plan['arch']` before attributing spill verdicts.",
            }
        )
    elif spill_conflict_sources or (spill_refuted_sources and spill_confirmed_sources):
        checks.append(
            {
                "check": "register_spills",
                "status": "WARN",
                "conflict_detected": True,
                "evidence_tier": "COMPILED",
                "matched_kernel": bound_kernel_for_spill,
                "predicted": spill_pred_label,
                "observed": "CONFLICTING COMPILER EVIDENCE: "
                + "; ".join(
                    spill_conflict_sources
                    + spill_refuted_sources
                    + spill_confirmed_sources
                    + local_mem_notes
                    + ([spill_bind_note] if spill_bind_note else [])
                ),
                "action": "Matched compiler artifacts disagree or contain unverified spill variants; verify build hash and artifact provenance before concluding.",
            }
        )
    elif spill_refuted_sources:
        if can_judge_spill and claims.zero_spills is True:
            sp_status = "REFUTED"
        elif can_judge_spill and claims.zero_spills is False:
            sp_status = "CONFIRMED"
        else:
            sp_status = "WARN"
        checks.append(
            {
                "check": "register_spills",
                "status": sp_status,
                "evidence_tier": "COMPILED",
                "matched_kernel": bound_kernel_for_spill,
                "predicted": spill_pred_label,
                "observed": "; ".join(
                    spill_refuted_sources + local_mem_notes + ([spill_bind_note] if spill_bind_note else [])
                ),
                "action": "Reduce tile/accumulator footprint or `num_stages` to eliminate local-memory register spilling.",
            }
        )
    elif spill_confirmed_sources and not spill_bind_note:
        if can_judge_spill and claims.zero_spills is True:
            sp_status = "CONFIRMED"
        elif can_judge_spill and claims.zero_spills is False:
            sp_status = "WARN"
        else:
            sp_status = "OBSERVATION_ONLY"
        checks.append(
            {
                "check": "register_spills",
                "status": sp_status,
                "evidence_tier": "COMPILED",
                "matched_kernel": bound_kernel_for_spill,
                "predicted": spill_pred_label,
                "observed": "; ".join(spill_confirmed_sources + local_mem_notes),
                "action": "Matched compiler artifacts report zero register spills.",
            }
        )
    elif spill_confirmed_sources and spill_bind_note:
        checks.append(
            {
                "check": "register_spills",
                "status": "WARN" if (can_judge_spill and claims.zero_spills is False) else "UNVERIFIED",
                "evidence_tier": "COMPILED",
                "matched_kernel": bound_kernel_for_spill,
                "predicted": spill_pred_label,
                "observed": "; ".join(spill_confirmed_sources + [spill_bind_note] + local_mem_notes),
                "action": "Zero-spill evidence is accompanied by unverified/ambiguous variants or an incomplete cache scan; resolve missing variants before confirming zero spills.",
            }
        )
    else:
        obs_sp = "; ".join(local_mem_notes + ([spill_bind_note] if spill_bind_note else [])) or None
        checks.append(
            {
                "check": "register_spills",
                "status": "WARN" if local_mem_notes else "UNVERIFIED",
                "evidence_tier": "COMPILED" if local_mem_notes else "UNAVAILABLE",
                "matched_kernel": bound_kernel_for_spill,
                "predicted": spill_pred_label,
                "observed": obs_sp,
                "action": "Provide matched `ptxas --verbose` log or Triton compiler metadata JSON for this kernel variant.",
            }
        )

    group: LaunchGroup = LaunchGroup(ncu_launches, ncu_kname, ncu_match_status, plan_to_ncu_bound)
    thresholds: Thresholds = active_thresholds()
    checks.extend(
        check_resources(
            group=group,
            plan_target=plan_target,
            pred_occ_pct=claims.occ_pct,
            pred_regs=claims.regs,
            thresholds=thresholds,
        )
    )
    checks.extend(
        check_loads(
            sass_k=sass_k,
            sass_kname=sass_kname,
            plan_to_sass_bound=plan_to_sass_bound,
            pred_async_gmem_loads=claims.async_gmem_loads,
            pred_tma_loads=claims.tma_loads,
            pred_vec_128=claims.vec_128,
            sass_match_status=sass_match_status,
            sass_rep=sass_rep,
            thresholds=thresholds,
        )
    )
    checks.extend(
        check_coalescing(
            group=group,
            pred_gmem_coalesced=claims.gmem_coalesced,
            thresholds=thresholds,
        )
    )
    checks.extend(
        check_shared_memory(
            group=group,
            pred_smem_cf_kernel=claims.smem_cf_kernel,
            pred_smem_swizzle_only=claims.smem_swizzle_only,
            sass_k=sass_k,
            sass_kname=sass_kname,
        )
    )
    checks.extend(
        check_binding(
            group=group,
            pred_binding=claims.binding,
        )
    )
    checks.extend(
        check_cache_reuse(
            group=group,
            thresholds=thresholds,
        )
    )

    summary = {
        "confirmed": sum(1 for c in checks if c["status"] == "CONFIRMED"),
        "refuted": sum(1 for c in checks if c["status"] == "REFUTED"),
        "warn": sum(1 for c in checks if c["status"] == "WARN"),
        "observation_only": sum(1 for c in checks if c["status"] == "OBSERVATION_ONLY"),
        "unverified": sum(1 for c in checks if c["status"] == "UNVERIFIED"),
    }

    # Rejected pre-parsed dicts NEVER retain self-declared MEASURED/COMPILED or ok status!
    def _effective_tier(rep: Any, is_valid: bool, valid_default: str) -> str:
        if rep is None:
            return "UNAVAILABLE"
        if is_valid and isinstance(rep, dict):
            return str(rep.get("evidence") or valid_default)
        return "UNPARSED"

    def _effective_status(rep: Any, is_valid: bool) -> str | None:
        if rep is None:
            return None
        if is_valid and isinstance(rep, dict):
            return str(rep.get("status") or "ok")
        if isinstance(rep, dict) and rep.get("status") == "empty":
            return "empty"
        return "parse_error"

    evidence_tiers = {
        "ncu_hardware_counters": _effective_tier(ncu_rep, ncu_valid, "MEASURED"),
        "sass_disassembly": _effective_tier(sass_rep, sass_valid, "COMPILED"),
        "inductor_cache_artifacts": _effective_tier(cache_rep, cache_valid, "COMPILED"),
        "ptxas_log": _effective_tier(ptxas_rep, ptxas_valid, "COMPILED"),
    }

    artifact_statuses = [
        st
        for st in (
            _effective_status(ncu_rep, ncu_valid),
            _effective_status(sass_rep, sass_valid),
            _effective_status(cache_rep, cache_valid),
            _effective_status(ptxas_rep, ptxas_valid),
        )
        if st is not None
    ]
    if supplied_count == 0:
        top_status = "empty"
    elif all(s in ("parse_error", "empty") for s in artifact_statuses):
        top_status = "parse_error"
    elif any(s in ("parse_error", "partial", "empty") for s in artifact_statuses):
        top_status = "partial"
    else:
        top_status = "ok"

    all_warnings: list[str] = list(rejection_warnings)
    for r in (ncu_rep, sass_rep, cache_rep, ptxas_rep):
        if isinstance(r, dict):
            w_list = r.get("warnings")
            if isinstance(w_list, list):
                for w in w_list:
                    all_warnings.append(w if isinstance(w, str) else _fmt_val_safe(w))
            pe_list = r.get("parse_errors")
            if isinstance(pe_list, list):
                for pe in pe_list:
                    pe_s = pe if isinstance(pe, str) else _fmt_val_safe(pe)
                    all_warnings.append(f"parse_error: {pe_s}")

    matched_seqs = sorted(
        (nk.get("launch_seq") for nk in ncu_launches if nk.get("launch_seq") is not None),
        key=_seq_sort_key,
    )

    return _sanitize_json(
        {
            "status": top_status,
            "device": device_name_label,
            "expected_arch": expected_arch,
            "identity_binding": {
                "target_kernel_name": target_kernel_name,
                "launch_id": launch_id,
                "launch_seq": launch_seq,
                "report_segment": report_segment,
                "plan_arch_conflict": plan_arch_conflict,
                "cross_artifact_arch_conflict": cross_artifact_arch_conflict,
                "plan_schedule_match": sched_match_status,
                "matched_plan_target": plan_target,
                "ncu_match": ncu_match_status,
                "matched_ncu_kernel": ncu_kname,
                "matched_ncu_launch_seq": matched_seqs[0] if len(matched_seqs) == 1 else None,
                "matched_ncu_launch_seqs": matched_seqs,
                "sass_match": sass_match_status,
                "matched_sass_kernel": sass_kname,
                "plan_to_ncu_bound": plan_to_ncu_bound,
                "plan_to_sass_bound": plan_to_sass_bound,
            },
            "summary": summary,
            "reconciliation_checks": checks,
            "evidence_tiers": evidence_tiers,
            "warnings": list(dict.fromkeys(all_warnings)),
            "artifacts": {
                "ncu": ncu_rep,
                "sass": sass_rep,
                "inductor_cache": cache_rep,
                "ptxas": ptxas_rep,
            },
        }
    )


def format_reconciliation_report(rep: dict[str, Any]) -> str:
    """Format a `reconcile_hardware_evidence` dict into a concise human-readable text block."""
    s = rep.get("summary") or {}
    ib = rep.get("identity_binding") or {}
    lines = [
        f"[Hardware Evidence Reconciliation] status={rep.get('status')} device={rep.get('device')} (arch={rep.get('expected_arch')}) | "
        f"confirmed={s.get('confirmed', 0)} refuted={s.get('refuted', 0)} warn={s.get('warn', 0)} "
        f"obs={s.get('observation_only', 0)} unverified={s.get('unverified', 0)}",
        f"  Identity: plan={ib.get('matched_plan_target')} ({ib.get('plan_schedule_match')}) | "
        f"ncu={ib.get('matched_ncu_kernel')}#seq{_fmt_val_safe(ib.get('matched_ncu_launch_seq'))} ({ib.get('ncu_match')}, bound={ib.get('plan_to_ncu_bound')}) | "
        f"sass={ib.get('matched_sass_kernel')} ({ib.get('sass_match')}, bound={ib.get('plan_to_sass_bound')})",
    ]
    for chk in rep.get("reconciliation_checks") or []:
        pred_s = chk.get("predicted") if chk.get("predicted") is not None else "n/a"
        obs_s = chk.get("observed") if chk.get("observed") is not None else "n/a"
        lines.append(
            f"  [{chk['status']:16s} | {chk['evidence_tier']:11s}] {chk['check']}: pred={pred_s} | obs={obs_s}"
        )
        if chk.get("action"):
            lines.append(f"    -> {chk['action']}")
    for w in (rep.get("warnings") or [])[:5]:
        lines.append(f"  Warning: {w}")
    return "\n".join(lines)
