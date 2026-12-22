"""Bind launches, disassembly and compiler variants to the requested kernel."""

from __future__ import annotations

from typing import Any, NamedTuple

from .assembly_validation import (
    _resolve_sass_artifact_arch,
)
from .cache_validation import (
    _derive_cache_variant_spill_status,
    _resolve_cache_variant_arch,
)
from .counter_validation import (
    _canonical_launch_id_key,
    _ncu_kernel_has_any_counter,
)
from .symbols import (
    _match_by_target,
    _symbol_stem,
    _symbols_strictly_match,
)
from .triton_metadata import (
    _normalize_ptxas_kernel_entry,
)
from .values import (
    _fmt_val_safe,
    _norm_arch_exact,
    _strict_nonneg_int,
    _valid_regs_domain,
)


def _launch_id_equals(k: dict[str, Any], target_lid: str | int) -> bool:
    """Strictly match profiler `id` namespace using the EXACT same canonical key as duplicate-ID validation."""
    raw_key = _canonical_launch_id_key(k.get("id"))
    tgt_key = _canonical_launch_id_key(target_lid)
    return raw_key is not None and tgt_key is not None and raw_key == tgt_key


def _select_ncu_launches(
    ncu_rep: dict[str, Any] | None,
    ncu_valid: bool,
    target_kernel_name: str | None,
    *,
    launch_id: str | int | None = None,
    launch_seq: int | None = None,
    report_segment: int | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Return ALL matched NCU launches in canonical sorted order for permutation-invariant per-launch evaluation."""
    if not ncu_valid or not isinstance(ncu_rep, dict):
        return [], "unavailable_or_invalid_evidence"
    ks = [k for k in (ncu_rep.get("kernels") or []) if isinstance(k, dict)]
    if not ks:
        return [], "no_kernels"

    if report_segment is not None:
        ks = [k for k in ks if (0 if k.get("report_segment") is None else k.get("report_segment")) == report_segment]
        if not ks:
            return [], f"no_ncu_launch_matching_segment({_fmt_val_safe(report_segment)})"
    if launch_id is not None:
        ks = [k for k in ks if _launch_id_equals(k, launch_id)]
        if not ks:
            return [], f"no_ncu_launch_matching_id({_fmt_val_safe(launch_id)})"
    if launch_seq is not None:
        ks = [k for k in ks if not isinstance(k.get("launch_seq"), bool) and k.get("launch_seq") == launch_seq]
        if not ks:
            return [], f"no_ncu_launch_matching_seq({_fmt_val_safe(launch_seq)})"

    if target_kernel_name is not None:
        matched, mode = _match_by_target(ks, lambda k: k.get("kernel_name"), target_kernel_name)
        if not matched:
            return [], f"no_ncu_kernel_matching({target_kernel_name!r})"
        names = {_symbol_stem(str(k.get("kernel_name") or "")) for k in matched}
        if len(names) > 1:
            return [], f"ambiguous_ncu_match({len(names)} distinct kernels match {target_kernel_name!r})"
    else:
        unique_names = {_symbol_stem(str(k.get("kernel_name") or "")) for k in ks}
        if len(unique_names) != 1:
            return [], f"multi_kernel_ncu_unmatched({len(unique_names)} distinct kernels; pass target_kernel_name)"
        matched = ks
        mode = "single_symbol"

    # Reject if ANY matched launch has missing/duplicate-ID ambiguity (segment-scoped when available + unscoped artifact-level protection; kills R9 P1-08 & P1-10!)
    amb_k_names = {
        str(x).strip()
        for x in (ncu_rep.get("identity_ambiguous_kernels") or [])
        if isinstance(x, str) and x.strip()
    }
    amb_seg_raw = ncu_rep.get("identity_ambiguous_segments")
    amb_seg_pairs: set[tuple[int, str]] | None = None
    if isinstance(amb_seg_raw, list):
        amb_seg_pairs = {
            (int(it["report_segment"]), str(it["kernel_name"]).strip())
            for it in amb_seg_raw
            if isinstance(it, dict)
            and _strict_nonneg_int(it.get("report_segment")) is not None
            and isinstance(it.get("kernel_name"), str)
            and it["kernel_name"].strip()
        }
    if any(k.get("identity_ambiguous") is True for k in matched) or (
        ncu_rep.get("format") == "details_long" and any(_canonical_launch_id_key(k.get("id")) is None for k in matched)
    ):
        return [], "ambiguous_ncu_missing_launch_id"
    if amb_seg_pairs:
        if any(
            (int(k.get("report_segment") or 0), str(k.get("kernel_name") or "").strip()) in amb_seg_pairs
            or any(
                int(k.get("report_segment") or 0) == seg_a and _symbols_strictly_match(str(k.get("kernel_name") or ""), kn_a)
                for seg_a, kn_a in amb_seg_pairs
            )
            for k in matched
        ):
            return [], "ambiguous_ncu_missing_launch_id"
    elif amb_k_names and any(
        str(k.get("kernel_name") or "").strip() in amb_k_names
        or any(_symbols_strictly_match(str(k.get("kernel_name") or ""), ak) for ak in amb_k_names)
        for k in matched
    ):
        return [], "ambiguous_ncu_missing_launch_id"
    if ncu_rep.get("identity_ambiguous") is True and not amb_k_names and not (amb_seg_pairs or set()):
        # Unscoped artifact-level identity_ambiguous=True CANNOT be overridden by matched launches claiming False unless another launch carries the ambiguity!
        other_flagged = any(
            isinstance(ok, dict) and ok.get("identity_ambiguous") is True and ok not in matched
            for ok in (ncu_rep.get("kernels") or [])
        )
        if not other_flagged:
            return [], "ambiguous_ncu_missing_launch_id"

    # Reject if ANY matched launch failed to parse counters
    unparsed_n = sum(
        1
        for k in matched
        if k.get("parsed") is False or (k.get("n_parsed_metrics") == 0) or (not _ncu_kernel_has_any_counter(k))
    )
    if unparsed_n > 0:
        return [], f"incomplete_ncu_launches_unparsed({unparsed_n}/{len(matched)} unparsed)"

    # Canonical deterministic ordering for 100% permutation invariance
    matched = sorted(
        matched,
        key=lambda k: (
            str(k.get("kernel_name") or ""),
            (k.get("report_segment") is None, k.get("report_segment") if k.get("report_segment") is not None else 0),
            _seq_sort_key(k.get("launch_seq")),
            _seq_sort_key(k.get("id") if k.get("id") is not None else ""),
        ),
    )

    # Require identical launch configuration across multi-launch groups
    if len(matched) > 1:
        cfg_fields = ("host_name", "grid_size", "block_size", "process_id", "device_id", "context_id", "stream_id")
        ref_cfg = tuple(matched[0].get(cf) for cf in cfg_fields)
        if any(tuple(k.get(cf) for cf in cfg_fields) != ref_cfg for k in matched[1:]):
            return [], f"ambiguous_multi_launch_config_differs({len(matched)} launches; pass launch_id/launch_seq/report_segment)"
        # Also detect repeated profiler IDs across distinct segments (handles mixed None & int safely — kills P1-01!)
        segs = {k.get("report_segment", 0) for k in matched}
        if len(segs) > 1 and launch_id is not None and report_segment is None and launch_seq is None:
            segs_sorted = sorted(segs, key=lambda x: (x is None, x if x is not None else 0))
            segs_disp = "[" + ", ".join(_fmt_val_safe(s) for s in segs_sorted) + "]"
            return [], f"ambiguous_repeated_id_across_segments(id={_fmt_val_safe(launch_id)} in segments={segs_disp}; pass report_segment or launch_seq)"
        return matched, f"matched_multi_launch_{mode}({len(matched)})"

    return matched, f"matched_single_launch_{mode}"


def _select_sass_kernel(
    sass_rep: dict[str, Any] | None,
    sass_valid: bool,
    target_kernel_name: str | None,
    expected_arch: str | None,
) -> tuple[dict[str, Any] | None, str]:
    if not sass_valid or not isinstance(sass_rep, dict):
        return None, "unavailable_or_invalid_evidence"
    ks = [k for k in (sass_rep.get("kernels") or []) if isinstance(k, dict)]
    if not ks:
        return None, "no_kernels"
    unique_art_arch, _, _ = _resolve_sass_artifact_arch(sass_rep)
    has_per_kernel_arch = any(isinstance(ok.get("arch"), str) and ok.get("arch").strip() for ok in ks)
    if expected_arch:
        norm_exp = _norm_arch_exact(expected_arch)
        def _eff_k_arch(k: dict[str, Any]) -> str | None:
            ka = k.get("arch")
            if isinstance(ka, str) and ka.strip():
                return ka.strip()
            return unique_art_arch if not has_per_kernel_arch else None
        scope_ks = ks
        if target_kernel_name is not None:
            m_t, _ = _match_by_target(ks, lambda k: k.get("kernel_name"), target_kernel_name)
            if m_t:
                scope_ks = m_t
        arches_present = [_norm_arch_exact(str(_eff_k_arch(k))) for k in scope_ks if _eff_k_arch(k)]
        if arches_present:
            exact_arch_ks = [k for k in scope_ks if _eff_k_arch(k) and _norm_arch_exact(str(_eff_k_arch(k))) == norm_exp]
            if not exact_arch_ks:
                return None, f"sass_arch_mismatch(expected={expected_arch}, observed={sorted(set(arches_present))})"
            # Retain arch-less (`_eff_k_arch is None`) variants alongside exact-arch matches so unparsed/ambiguous
            # same-name variants without arch tags are NEVER silently dropped
            ks = [k for k in scope_ks if (not _eff_k_arch(k)) or _norm_arch_exact(str(_eff_k_arch(k))) == norm_exp]
    if target_kernel_name is not None:
        matched, mode = _match_by_target(ks, lambda k: k.get("kernel_name"), target_kernel_name)
        if any(k.get("arch_conflict") is True for k in matched):
            return None, f"sass_arch_conflict(conflicting architecture headers for {target_kernel_name!r})"
        if any(k.get("parsed") is False for k in matched):
            return None, f"incomplete_sass_variants_unparsed({len(matched)} matches for {target_kernel_name!r})"
        if len(matched) == 1:
            if sass_rep.get("architecture_conflict") is True:
                mk_arch = matched[0].get("arch")
                if not isinstance(mk_arch, str) or not mk_arch.strip():
                    return None, f"sass_arch_conflict(conflicting artifact architecture headers without independent arch on {target_kernel_name!r})"
            return matched[0], f"matched_single_kernel_{mode}"
        return None, f"sass_match_ambiguous_or_missing({len(matched)} matches for {target_kernel_name!r})"
    if sass_rep.get("architecture_conflict") is True or any(k.get("arch_conflict") is True for k in ks):
        return None, f"sass_arch_conflict(conflicting architecture headers across {len(ks)} kernels)"
    if any(k.get("parsed") is False for k in ks):
        return None, f"incomplete_sass_variants_unparsed({len(ks)} kernels)"
    if len(ks) == 1:
        return ks[0], "single_kernel"
    return None, f"multi_kernel_sass_unmatched({len(ks)} kernels; pass target_kernel_name)"


def _extract_cache_variant_hashes(vk: dict[str, Any]) -> set[str]:
    hashes: set[str] = set()
    if isinstance(vk.get("compilation_hash"), str) and vk["compilation_hash"].strip():
        hashes.add(vk["compilation_hash"].strip())
    for nkey in ("triton_metadata", "ptxas_entry", "sass_audit", "ptx_audit"):
        nv = vk.get(nkey)
        if isinstance(nv, dict):
            for hk in ("compilation_hash", "hash"):
                hv = nv.get(hk)
                if isinstance(hv, str) and hv.strip():
                    hashes.add(hv.strip())
    return hashes


class _SpillVariant(NamedTuple):
    arch: str | None
    hashes: set[str]
    registers: int | None
    status: str | None


def _select_compiler_spill_variant(
    ptxas_rep: dict[str, Any] | None,
    ptxas_valid: bool,
    cache_rep: dict[str, Any] | None,
    cache_valid: bool,
    bound_kernel_name: str | None,
    expected_arch: str | None,
    *,
    ptxas_err: str | None = None,
    cache_err: str | None = None,
) -> tuple[list[str], list[str], list[str], str, list[tuple[str, str]]]:
    """Extract spill verdicts strictly bound to `bound_kernel_name` (requires positive completeness proof & records observed arches!)."""
    refuted_srcs: list[str] = []
    confirmed_srcs: list[str] = []
    conflict_srcs: list[str] = []
    notes: list[str] = []
    observed_arches: list[tuple[str, str]] = []
    observed_ptxas_hashes: set[str] = set()
    observed_cache_hashes: set[str] = set()
    observed_ptxas_regs: set[int] = set()
    observed_cache_regs: set[int] = set()
    ptxas_variants_info: list[_SpillVariant] = []
    cache_variants_info: list[_SpillVariant] = []
    matched_p: list[dict[str, Any]] = []
    matched_c: list[dict[str, Any]] = []
    norm_exp = _norm_arch_exact(expected_arch) if expected_arch else None

    if ptxas_rep is not None and not ptxas_valid:
        matched_rej_p = False
        if isinstance(ptxas_rep, dict):
            if ptxas_rep.get("any_spill") is True:
                matched_rej_p = True
                conflict_srcs.append(
                    f"rejected ptxas summary (any_spill=True; {ptxas_err or 'failed artifact validation'})"
                )
            raw_ks = ptxas_rep.get("kernels")
            if isinstance(raw_ks, list):
                for raw_pk in raw_ks:
                    if not isinstance(raw_pk, dict):
                        continue
                    npk, nerr = _normalize_ptxas_kernel_entry(raw_pk)
                    k_cand = (
                        npk["kernel_name"]
                        if npk is not None
                        else (
                            raw_pk.get("kernel_name").strip()
                            if isinstance(raw_pk.get("kernel_name"), str) and raw_pk.get("kernel_name").strip()
                            else (
                                raw_pk.get("kernel").strip()
                                if isinstance(raw_pk.get("kernel"), str) and raw_pk.get("kernel").strip()
                                else None
                            )
                        )
                    )
                    if bound_kernel_name is not None and k_cand is not None:
                        m_cand, _ = _match_by_target([k_cand], lambda s: s, bound_kernel_name)
                        if not m_cand:
                            continue
                    matched_rej_p = True
                    st_raw = raw_pk.get("spill_store_bytes", raw_pk.get("spill_stores_bytes"))
                    ld_raw = raw_pk.get("spill_load_bytes", raw_pk.get("spill_loads_bytes"))
                    pos_sp = (
                        (isinstance(st_raw, int) and not isinstance(st_raw, bool) and st_raw > 0)
                        or (isinstance(ld_raw, int) and not isinstance(ld_raw, bool) and ld_raw > 0)
                        or (raw_pk.get("has_register_spill") is True)
                        or (npk is not None and npk.get("has_register_spill") is True)
                    )
                    if pos_sp or nerr:
                        conflict_srcs.append(
                            f"rejected ptxas[{k_cand or bound_kernel_name or 'entry'}] ({nerr or ptxas_err or 'spilled/contradictory'})"
                        )
                    else:
                        notes.append(
                            f"rejected_ptxas_variant({k_cand or bound_kernel_name or 'entry'}: {ptxas_err or 'rejected ptxas artifact'})"
                        )
        if not matched_rej_p:
            notes.append(f"rejected_ptxas_artifact({ptxas_err or 'invalid ptxas_log'})")

    if cache_rep is not None and not cache_valid:
        matched_rej_c = False
        if isinstance(cache_rep, dict):
            if cache_rep.get("any_compiled_spill") is True:
                matched_rej_c = True
                conflict_srcs.append(
                    f"rejected cache summary (any_compiled_spill=True; {cache_err or 'failed artifact validation'})"
                )
            raw_cks = cache_rep.get("kernels")
            if isinstance(raw_cks, list):
                for raw_vk in raw_cks:
                    if not isinstance(raw_vk, dict):
                        continue
                    k_cand = raw_vk.get("kernel_name") if isinstance(raw_vk.get("kernel_name"), str) else None
                    if bound_kernel_name is not None and k_cand is not None:
                        m_cand, _ = _match_by_target([k_cand], lambda s: s, bound_kernel_name)
                        if not m_cand:
                            continue
                    matched_rej_c = True
                    sp_v, sp_e = _derive_cache_variant_spill_status(raw_vk)
                    if sp_v in ("SPILL_DETECTED", "CONFLICTING") or sp_e is not None:
                        conflict_srcs.append(
                            f"rejected cache[{k_cand or bound_kernel_name or 'variant'}] ({sp_e or cache_err or sp_v})"
                        )
                    else:
                        notes.append(
                            f"rejected_cache_variant({k_cand or bound_kernel_name or 'variant'}: {cache_err or 'rejected cache artifact'})"
                        )
        if not matched_rej_c:
            notes.append(f"rejected_cache_artifact({cache_err or 'invalid inductor_cache'})")

    if ptxas_valid and isinstance(ptxas_rep, dict):
        ptxas_incomplete = bool(
            ptxas_rep.get("status") == "partial"
            or ptxas_rep.get("evidence") == "PARTIAL"
            or bool(ptxas_rep.get("parse_errors"))
        )
        norm_p_ks: list[dict[str, Any]] = []
        for raw_pk in (ptxas_rep.get("kernels") or []):
            npk, err = _normalize_ptxas_kernel_entry(raw_pk)
            if err is None and npk is not None:
                norm_p_ks.append(npk)
        if bound_kernel_name is not None and norm_p_ks:
            matched_p, _ = _match_by_target(norm_p_ks, lambda k: k["kernel_name"], bound_kernel_name)
            if norm_exp and any(k.get("arch") for k in matched_p):
                # Drop ONLY variants with a DIFFERENT explicit arch; retain arch-less variants to preserve ambiguity
                matched_p = [k for k in matched_p if (not k.get("arch")) or _norm_arch_exact(str(k.get("arch"))) == norm_exp]
            for pk_o in matched_p:
                pk_a = str(pk_o["arch"]) if pk_o.get("arch") else None
                if pk_a:
                    observed_arches.append(("ptxas", pk_a))
                pk_hs: set[str] = {str(pk_o["compilation_hash"])} if pk_o.get("compilation_hash") else set()
                observed_ptxas_hashes.update(pk_hs)
                pk_r = _valid_regs_domain(pk_o.get("registers"))
                if pk_r is not None:
                    observed_ptxas_regs.add(pk_r)
                st_b_o = pk_o.get("spill_store_bytes")
                ld_b_o = pk_o.get("spill_load_bytes")
                if (st_b_o is not None and st_b_o > 0) or (ld_b_o is not None and ld_b_o > 0) or pk_o.get("has_register_spill") is True:
                    pk_sp_st = "SPILL_DETECTED"
                elif st_b_o == 0 and ld_b_o == 0:
                    pk_sp_st = "OBSERVED_ZERO_SPILL" if ptxas_incomplete else "CONFIRMED_ZERO_SPILL"
                else:
                    pk_sp_st = "OTHER"
                ptxas_variants_info.append(
                    _SpillVariant(_norm_arch_exact(pk_a) if pk_a else None, pk_hs, pk_r, pk_sp_st)
                )
            if len(matched_p) == 1:
                pk = matched_p[0]
                st_b = pk.get("spill_store_bytes")
                ld_b = pk.get("spill_load_bytes")
                if (st_b is not None and st_b > 0) or (ld_b is not None and ld_b > 0):
                    refuted_srcs.append(
                        f"ptxas[{pk['kernel_name']}] (spill stores={_fmt_val_safe(st_b)}B, loads={_fmt_val_safe(ld_b)}B)"
                    )
                elif st_b == 0 and ld_b == 0:
                    if ptxas_incomplete:
                        # Partial ptxas with parse errors CANNOT confirm zero spills
                        notes.append(f"partial_ptxas_cannot_confirm_zero_spill(ptxas[{pk['kernel_name']}])")
                    else:
                        confirmed_srcs.append(f"ptxas[{pk['kernel_name']}] (0 spill store/load bytes)")
                elif pk.get("has_register_spill") is True:
                    # Explicit `has_register_spill=True` without byte counts MUST block zero-spill confirmation
                    conflict_srcs.append(
                        f"ptxas[{pk['kernel_name']}] (explicit has_register_spill=True without spill byte counts)"
                    )
                else:
                    # Single matched ptxas entry lacking spill proof MUST block other sources from confirming zero spills (symmetric with cache & multi-entry ptxas; kills R13 P0-07!)
                    notes.append(f"unverified_ptxas_variant(ptxas[{pk['kernel_name']}])")
            elif len(matched_p) > 1:
                verdicts = {pk["has_register_spill"] for pk in matched_p}
                if verdicts == {True}:
                    if all(
                        (pk.get("spill_store_bytes") is not None and pk["spill_store_bytes"] > 0)
                        or (pk.get("spill_load_bytes") is not None and pk["spill_load_bytes"] > 0)
                        for pk in matched_p
                    ):
                        refuted_srcs.append(f"ptxas[{bound_kernel_name}] (all {len(matched_p)} entries spilled)")
                    else:
                        conflict_srcs.append(
                            f"ptxas[{bound_kernel_name}] ({len(matched_p)} entries report register spill without complete byte counts)"
                        )
                elif verdicts == {False}:
                    if ptxas_incomplete:
                        notes.append(f"partial_ptxas_cannot_confirm_zero_spill(ptxas[{bound_kernel_name}])")
                    else:
                        confirmed_srcs.append(f"ptxas[{bound_kernel_name}] (all {len(matched_p)} entries 0 spills)")
                elif True in verdicts:
                    # Preserves observed positive spill even when sibling variant is unverified (`{True, None}` — kills P1-11!)
                    conflict_srcs.append(
                        f"ptxas[{bound_kernel_name}] ({len(matched_p)} entries include observed register spill alongside disagreeing/unverified variants)"
                    )
                else:
                    notes.append(f"ambiguous_ptxas_variants({len(matched_p)} entries partially verified on spills)")
        elif bound_kernel_name is None and not norm_p_ks:
            sp_flag = ptxas_rep.get("any_spill")
            if sp_flag is True:
                refuted_srcs.append("ptxas log summary (any_spill=True)")
            elif sp_flag is False:
                if ptxas_incomplete:
                    notes.append("partial_ptxas_cannot_confirm_zero_spill(summary)")
                else:
                    confirmed_srcs.append("ptxas log summary (any_spill=False)")
        # Unresolved positive `any_spill=True` summary (not explained by any kernel entry reporting spill) MUST block cross-artifact zero-spill confirmation!
        if ptxas_rep.get("any_spill") is True and not any(e.get("has_register_spill") is True for e in norm_p_ks) and not refuted_srcs:
            conflict_srcs.append("ptxas log summary (any_spill=True unresolved across kernel entries)")

    if cache_valid and isinstance(cache_rep, dict) and cache_rep.get("evidence") == "COMPILED":
        raw_telemetry: object = cache_rep.get("scan_telemetry")
        tel: dict[str, object] = raw_telemetry if isinstance(raw_telemetry, dict) else {}
        cache_status = cache_rep.get("status")
        cache_parse_errs = list(cache_rep.get("parse_errors") or [])
        c_ks = [k for k in (cache_rep.get("kernels") or []) if isinstance(k, dict) and k.get("kernel_name")]
        all_cache_variants_spill_clean = bool(
            c_ks
            and all(
                _derive_cache_variant_spill_status(vk)[0] in ("CONFIRMED_ZERO_SPILL", "SPILL_DETECTED")
                and vk.get("attachment_ambiguous") is not True
                and vk.get("compiler_metadata_conflict") is not True
                and not (
                    isinstance(vk.get("sass_audit"), dict)
                    and (
                        vk["sass_audit"].get("parsed") is False
                        or vk["sass_audit"].get("instruction_coverage_truncated") is True
                        or vk["sass_audit"].get("arch_conflict") is True
                        or (
                            isinstance(vk["sass_audit"].get("counts"), dict)
                            and (
                                (_strict_nonneg_int(vk["sass_audit"]["counts"].get("unknown_opcode_count")) or 0) > 0
                                or (_strict_nonneg_int(vk["sass_audit"]["counts"].get("rejected_statements")) or 0) > 0
                            )
                        )
                    )
                )
                for vk in c_ks
            )
        )
        # Unresolved positive `any_compiled_spill=True` not explained by any variant MUST block cross-artifact zero-spill confirmation!
        if (
            cache_rep.get("any_compiled_spill") is True
            and not any(_derive_cache_variant_spill_status(vk)[0] == "SPILL_DETECTED" for vk in c_ks)
        ):
            conflict_srcs.append("inductor_cache summary (any_compiled_spill=True unresolved across kernel variants)")
        files_failed_n = _strict_nonneg_int(tel.get("files_failed"))
        files_skipped_n = _strict_nonneg_int(tel.get("files_skipped"))
        dirs_skipped_n = _strict_nonneg_int(tel.get("dirs_skipped"))
        src_fail_n = _strict_nonneg_int(tel.get("source_parse_failures"))
        emb_fail_n = _strict_nonneg_int(tel.get("embedded_source_parse_failures"))
        walk_err_n = _strict_nonneg_int(tel.get("walk_errors"))
        uninsp_cubins_n = _strict_nonneg_int(tel.get("uninspected_cubin_count"))
        inc_reasons_raw = tel.get("incomplete_reasons")
        inc_reasons = set(inc_reasons_raw) if isinstance(inc_reasons_raw, list) else None

        files_discovered_n = _strict_nonneg_int(tel.get("files_discovered"))
        files_examined_n = _strict_nonneg_int(tel.get("files_examined"))
        n_linked_decl = _strict_nonneg_int(cache_rep.get("n_linked_kernels")) if "n_linked_kernels" in cache_rep else None
        inv_conserved = bool(
            (n_linked_decl is None or n_linked_decl == len(c_ks))
            and (files_discovered_n is None or files_examined_n is None or (files_examined_n <= files_discovered_n and (files_examined_n + (files_skipped_n or 0)) >= files_discovered_n))
            and (files_examined_n is None or files_failed_n is None or files_failed_n <= files_examined_n)
        )

        # Positive completeness proof REQUIRED with FULL telemetry check, explicit sass_inspection_complete veto, zero raw parse_errors, & ALL variants having clean spill evidence
        base_scan_complete = bool(
            tel
            and inv_conserved
            and len(cache_parse_errs) == 0
            and all_cache_variants_spill_clean
            and tel.get("scan_truncated") is False
            and tel.get("any_truncated") is not True
            and tel.get("scan_complete") is True
            and tel.get("source_inspection_complete") is not False
            and tel.get("sass_inspection_complete") is True
            and tel.get("variant_linking_complete") is True
            and files_failed_n == 0
            and (files_skipped_n is None or files_skipped_n == 0)
            and (dirs_skipped_n is None or dirs_skipped_n == 0)
            and (src_fail_n is None or src_fail_n == 0)
            and (walk_err_n is None or walk_err_n == 0)
            and (emb_fail_n is None or emb_fail_n == 0)
            and tel.get("cubin_disassembly_incomplete") is not True
        )
        full_complete_branch = bool(
            base_scan_complete
            and cache_status == "ok"
            and (uninsp_cubins_n is None or uninsp_cubins_n == 0)
            and tel.get("spill_evidence_complete") is True
            and tel.get("coverage_complete") is not False
            and (inc_reasons is None or len(inc_reasons) == 0)
        )
        only_uninspected_cubins = bool(
            base_scan_complete
            and cache_status in ("ok", "partial")
            and emb_fail_n == 0
            and tel.get("cubin_disassembly_incomplete") is False
            and tel.get("disassemble_cubin_requested") is False
            and (uninsp_cubins_n is not None and uninsp_cubins_n > 0)
            and inc_reasons is not None
            and inc_reasons == {"uninspected_cubins_not_requested"}
        )
        variant_spill_coverage_ok = bool(full_complete_branch or only_uninspected_cubins)
        cache_scan_incomplete = not variant_spill_coverage_ok

        if bound_kernel_name is not None and c_ks:
            matched_c, _ = _match_by_target(c_ks, lambda k: k.get("kernel_name"), bound_kernel_name)
            # Resolve arch across outer + nested triton_metadata/ptxas_entry so outer-arch-less variants cannot bypass arch filter
            if norm_exp and any(_resolve_cache_variant_arch(k) for k in matched_c):
                matched_c = [
                    k for k in matched_c
                    if (not _resolve_cache_variant_arch(k)) or _norm_arch_exact(str(_resolve_cache_variant_arch(k))) == norm_exp
                ]
            for vk_o in matched_c:
                resolved_a = _resolve_cache_variant_arch(vk_o)
                if resolved_a:
                    observed_arches.append(("inductor_cache", resolved_a))
                vk_hs = _extract_cache_variant_hashes(vk_o)
                observed_cache_hashes.update(vk_hs)
                vk_r = _valid_regs_domain(vk_o.get("compiled_regs"))
                if vk_r is None and isinstance(vk_o.get("ptxas_entry"), dict):
                    vk_r = _valid_regs_domain(vk_o["ptxas_entry"].get("registers", vk_o["ptxas_entry"].get("registers_used")))
                if vk_r is None and isinstance(vk_o.get("triton_metadata"), dict):
                    vk_r = _valid_regs_domain(vk_o["triton_metadata"].get("compiled_regs", vk_o["triton_metadata"].get("n_regs")))
                if vk_r is not None:
                    observed_cache_regs.add(vk_r)
                cache_variants_info.append(
                    _SpillVariant(
                        _norm_arch_exact(str(resolved_a)) if resolved_a else None,
                        vk_hs, vk_r, _derive_cache_variant_spill_status(vk_o)[0],
                    )
                )
            if len(matched_c) == 1:
                vk = matched_c[0]
                vid_s = _fmt_val_safe(vk.get("variant_id"))
                sa_arch_c = isinstance(vk.get("sass_audit"), dict) and vk["sass_audit"].get("arch_conflict") is True
                if vk.get("compiler_metadata_conflict") is True or vk.get("attachment_ambiguous") is True or sa_arch_c:
                    conflict_srcs.append(
                        f"cache[{vid_s}] (compiler metadata conflict, sass arch_conflict, or ambiguous variant attachment)"
                    )
                else:
                    sp_st, _ = _derive_cache_variant_spill_status(vk)
                    if sp_st == "CONFLICTING":
                        conflict_srcs.append(f"cache[{vid_s}] (internal triton/ptxas spill conflict)")
                    elif sp_st == "SPILL_DETECTED":
                        refuted_srcs.append(f"cache[{vid_s}] (spill detected)")
                    elif sp_st == "CONFIRMED_ZERO_SPILL":
                        if cache_scan_incomplete:
                            notes.append(
                                f"incomplete_cache_scan_cannot_confirm_zero_spill(cache[{vid_s}]; scan telemetry missing or incomplete)"
                            )
                        else:
                            confirmed_srcs.append(f"cache[{vid_s}] (0 compiled spills)")
                    elif sp_st == "UNVERIFIED":
                        notes.append(f"unverified_cache_variant(cache[{vid_s}])")
            elif len(matched_c) > 1:
                if any(
                    vk.get("compiler_metadata_conflict") is True
                    or vk.get("attachment_ambiguous") is True
                    or (isinstance(vk.get("sass_audit"), dict) and vk["sass_audit"].get("arch_conflict") is True)
                    for vk in matched_c
                ):
                    conflict_srcs.append(
                        f"cache[{bound_kernel_name}] (one or more variants flagged metadata/arch conflict or ambiguous attachment)"
                    )
                else:
                    statuses = {_derive_cache_variant_spill_status(vk)[0] for vk in matched_c}
                    if statuses == {"SPILL_DETECTED"}:
                        refuted_srcs.append(f"cache[{bound_kernel_name}] (all {len(matched_c)} variants spilled)")
                    elif statuses == {"CONFIRMED_ZERO_SPILL"}:
                        if cache_scan_incomplete:
                            notes.append(
                                f"incomplete_cache_scan_cannot_confirm_zero_spill(cache[{bound_kernel_name}]; scan telemetry missing or incomplete)"
                            )
                        else:
                            confirmed_srcs.append(f"cache[{bound_kernel_name}] (all {len(matched_c)} variants confirmed 0 spills)")
                    elif "CONFLICTING" in statuses or "SPILL_DETECTED" in statuses:
                        conflict_srcs.append(
                            f"cache[{bound_kernel_name}] ({len(matched_c)} variants include spill/conflict alongside disagreeing or unverified variants)"
                        )
                    else:
                        notes.append(f"ambiguous_cache_variants({len(matched_c)} variants of {bound_kernel_name!r} partially verified)")
        elif bound_kernel_name is None:
            sp_c = cache_rep.get("any_compiled_spill")
            if sp_c is True:
                refuted_srcs.append("cache-level observation (any_compiled_spill=True)")
            elif sp_c is False and full_complete_branch:
                confirmed_srcs.append("cache-level observation (complete spill coverage, 0 spills)")

    if observed_ptxas_hashes and observed_cache_hashes and len(observed_ptxas_hashes | observed_cache_hashes) > 1:
        conflict_srcs.append(
            f"cross-artifact compilation_hash mismatch (ptxas={sorted(observed_ptxas_hashes)!r} vs cache={sorted(observed_cache_hashes)!r})"
        )
    shared_hashes = observed_ptxas_hashes & observed_cache_hashes
    def unlinked(variants: list[_SpillVariant], other_hashes: set[str]) -> bool:
        return any(
            not variant.hashes or (other_hashes and variant.hashes.isdisjoint(other_hashes))
            for variant in variants
        )

    has_unlinked_c_var: bool = unlinked(cache_variants_info, observed_ptxas_hashes)
    has_unlinked_p_var: bool = unlinked(ptxas_variants_info, observed_cache_hashes)
    reg_mismatch_msgs: list[str] = []
    if observed_ptxas_regs and observed_cache_regs:
        if (len(matched_p) == 1 and len(matched_c) == 1 and observed_ptxas_regs != observed_cache_regs) or (
            not (observed_ptxas_regs & observed_cache_regs)
        ):
            reg_mismatch_msgs.append(
                f"ptxas={sorted(observed_ptxas_regs)!r} vs cache={sorted(observed_cache_regs)!r}"
            )
        elif shared_hashes:
            for p_a, p_hs, p_r, _ in ptxas_variants_info:
                if p_r is None or not p_hs:
                    continue
                for c_a, c_hs, c_r, _ in cache_variants_info:
                    if c_r is not None and (p_hs & c_hs) and (p_a is None or c_a is None or p_a == c_a) and p_r != c_r:
                        reg_mismatch_msgs.append(f"hash={sorted(p_hs & c_hs)!r}: ptxas={p_r} vs cache={c_r}")
    if shared_hashes:
        _p_zero_sts = ("CONFIRMED_ZERO_SPILL", "OBSERVED_ZERO_SPILL")
        for _, p_hs, _, p_sp_v in ptxas_variants_info:
            if p_sp_v not in ("CONFIRMED_ZERO_SPILL", "OBSERVED_ZERO_SPILL", "SPILL_DETECTED") or not p_hs:
                continue
            for _, c_hs, _, c_sp_v in cache_variants_info:
                if c_sp_v in ("CONFIRMED_ZERO_SPILL", "SPILL_DETECTED") and (p_hs & c_hs):
                    if (p_sp_v in _p_zero_sts and c_sp_v == "SPILL_DETECTED") or (p_sp_v == "SPILL_DETECTED" and c_sp_v == "CONFIRMED_ZERO_SPILL"):
                        conflict_srcs.append(
                            f"cross-artifact spill contradiction on matching compilation_hash={sorted(p_hs & c_hs)!r} (ptxas={p_sp_v} vs cache={c_sp_v})"
                        )
    if reg_mismatch_msgs:
        conflict_srcs.append(f"cross-artifact compiled register count mismatch ({'; '.join(reg_mismatch_msgs)})")
    if refuted_srcs and notes and ((not shared_hashes) or has_unlinked_c_var or has_unlinked_p_var):
        conflict_srcs.append(
            f"positive spill accompanied by unverified/ambiguous variant without matching compilation_hash ({'; '.join(notes)})"
        )

    return refuted_srcs, confirmed_srcs, conflict_srcs, "; ".join(notes), observed_arches


def _seq_sort_key(x: Any) -> tuple[int, Any]:
    if isinstance(x, int) and not isinstance(x, bool):
        return (0, x)
    return (1, _fmt_val_safe(x))
