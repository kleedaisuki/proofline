"""Reconcile nested identities and spill evidence in a pre-parsed cache."""

from __future__ import annotations

from typing import Any

from .assembly_validation import (
    _SASS_ALL_ACCOUNTED_REJECTED_FIELDS,
    _validate_sass_kernel_dict,
)
from .symbols import (
    _symbols_strictly_match,
)
from .triton_metadata import (
    _extract_nested_arch_values,
    _normalize_ptxas_kernel_entry,
    _resolve_nonneg_int_aliases,
)
from .values import (
    _fmt_int_safe,
    _fmt_val_safe,
    _norm_arch_exact,
    _strict_nonneg_int,
    _valid_regs_domain,
)


def _resolve_cache_variant_arch(vk: dict[str, Any]) -> str | None:
    """Resolve effective canonical arch across outer variant, nested triton_metadata, ptxas_entry, sass_audit, and ptx_audit."""
    if isinstance(vk.get("arch"), str) and vk["arch"].strip():
        return vk["arch"].strip()
    for nkey in ("triton_metadata", "ptxas_entry", "sass_audit", "ptx_audit"):
        nv = vk.get(nkey)
        if isinstance(nv, dict):
            arches, err = _extract_nested_arch_values(nv, nkey)
            if err is None and arches:
                return arches[0]
    return None


def _derive_cache_variant_spill_status(vk: dict[str, Any]) -> tuple[str | None, str | None]:
    """Validate flat AND nested (`ptxas_entry`/`triton_metadata`) 3-way identity + merged spill evidence."""
    ts = vk.get("triton_n_spills")
    ps_st = vk.get("ptxas_spill_store_bytes")
    ps_ld = vk.get("ptxas_spill_load_bytes")
    for fname, raw_v in (("triton_n_spills", ts), ("ptxas_spill_store_bytes", ps_st), ("ptxas_spill_load_bytes", ps_ld)):
        if raw_v is not None and _strict_nonneg_int(raw_v) is None:
            return None, f"invalid {fname}={_fmt_val_safe(raw_v)}"
    sp_st = vk.get("spill_evidence_status")
    if sp_st is not None and (not isinstance(sp_st, str) or sp_st not in ("SPILL_DETECTED", "CONFIRMED_ZERO_SPILL", "UNVERIFIED", "CONFLICTING")):
        return None, f"invalid spill_evidence_status={_fmt_val_safe(sp_st)}"

    # Validate outer identity & register fields strictly (never silently cast invalid compilation_hash/regs to None; kills R9 P1-02 & P1-03!)
    raw_name: object = vk.get("kernel_name")
    out_kn: str | None = raw_name if isinstance(raw_name, str) and raw_name.strip() else None
    out_arch: str | None = None
    if "arch" in vk and vk["arch"] is not None:
        if not isinstance(vk["arch"], str) or not vk["arch"].strip():
            return None, f"invalid outer arch={_fmt_val_safe(vk['arch'])}"
        out_arch = vk["arch"].strip()
    out_hash: str | None = None
    if "compilation_hash" in vk and vk["compilation_hash"] is not None:
        if not isinstance(vk["compilation_hash"], str) or not vk["compilation_hash"].strip():
            return None, f"invalid outer compilation_hash={_fmt_val_safe(vk['compilation_hash'])}"
        out_hash = vk["compilation_hash"].strip()
    out_regs: int | None = None
    if "compiled_regs" in vk and vk["compiled_regs"] is not None:
        r_v = _valid_regs_domain(vk["compiled_regs"])
        if r_v is None:
            return None, f"invalid outer compiled_regs={_fmt_val_safe(vk['compiled_regs'])}"
        out_regs = r_v
    out_shared: int | None = None
    if "compiled_shared_bytes" in vk and vk["compiled_shared_bytes"] is not None:
        out_shared = _strict_nonneg_int(vk["compiled_shared_bytes"])
        if out_shared is None:
            return None, f"invalid outer compiled_shared_bytes={_fmt_val_safe(vk['compiled_shared_bytes'])}"

    # Unified 3-way identity accumulators across outer, triton_metadata, and ptxas_entry!
    all_arches: list[str] = [out_arch] if out_arch else []
    all_hashes: list[str] = [out_hash] if out_hash else []
    all_regs: list[int] = [out_regs] if out_regs is not None else []

    def _collect_nested_identity(nested: dict[str, Any], src_label: str) -> str | None:
        # Check kernel_name / kernel / name
        n_names: list[str] = []
        for nk_key in ("kernel_name", "kernel", "name"):
            if nk_key in nested and nested[nk_key] is not None:
                nv = nested[nk_key]
                if not isinstance(nv, str) or not nv.strip():
                    return f"invalid nested {src_label}.{nk_key}={_fmt_val_safe(nv)}"
                n_names.append(nv.strip())
        if len(set(n_names)) > 1:
            return f"contradictory nested {src_label} kernel names ({n_names!r})"
        if n_names and out_kn and not _symbols_strictly_match(out_kn, n_names[0]):
            return f"nested {src_label} kernel_name={n_names[0]!r} mismatches outer variant {out_kn!r}"
        # Check arch / target_arch / native target.arch
        n_arches, a_err = _extract_nested_arch_values(nested, src_label)
        if a_err:
            return a_err
        all_arches.extend(n_arches)
        # Check compilation_hash / hash
        n_hashes: list[str] = []
        for nh_key in ("compilation_hash", "hash"):
            if nh_key in nested and nested[nh_key] is not None:
                hv = nested[nh_key]
                if not isinstance(hv, str) or not hv.strip():
                    return f"invalid nested {src_label}.{nh_key}={_fmt_val_safe(hv)}"
                n_hashes.append(hv.strip())
        if len(set(n_hashes)) > 1:
            return f"contradictory nested {src_label} compilation_hash ({n_hashes!r})"
        all_hashes.extend(n_hashes)
        return None

    # Cross-check nested `triton_metadata` identity, regs & aliases against flat `triton_n_spills`
    eff_ts = ts
    raw_tm = vk.get("triton_metadata")
    if raw_tm is not None:
        if not isinstance(raw_tm, dict):
            return None, "invalid nested triton_metadata (must be dict)"
        id_err_tm = _collect_nested_identity(raw_tm, "triton_metadata")
        if id_err_tm:
            return None, id_err_tm
        tm_regs, tm_r_err = _resolve_nonneg_int_aliases(raw_tm, "compiled_regs", "n_regs", "nested triton_metadata registers")
        if tm_r_err:
            return None, tm_r_err
        if tm_regs is not None:
            if _valid_regs_domain(tm_regs) is None:
                return None, f"invalid nested triton_metadata registers={_fmt_int_safe(tm_regs)}"
            all_regs.append(tm_regs)
        tm_shared, tm_sh_err = _resolve_nonneg_int_aliases(raw_tm, "compiled_shared_bytes", "shared", "nested triton_metadata shared bytes")
        if tm_sh_err:
            return None, tm_sh_err
        if tm_shared is not None and out_shared is not None and tm_shared != out_shared:
            return None, f"contradictory flat compiled_shared_bytes={_fmt_int_safe(out_shared)} vs nested triton_metadata={_fmt_int_safe(tm_shared)}"
        tm_sp, tm_err = _resolve_nonneg_int_aliases(raw_tm, "triton_n_spills", "n_spills", "nested triton_metadata spill count")
        if tm_err:
            return None, tm_err
        if tm_sp is not None:
            if eff_ts is not None and eff_ts != tm_sp:
                return None, f"contradictory flat triton_n_spills={_fmt_int_safe(eff_ts)} vs nested triton_metadata={_fmt_int_safe(tm_sp)}"
            if eff_ts is None:
                eff_ts = tm_sp

    # Cross-check nested `ptxas_entry` identity, regs & raw explicit boolean against merged flat+nested spill bytes!
    eff_ps_st = ps_st
    eff_ps_ld = ps_ld
    raw_pe_explicit_hrs: bool | None = None
    raw_pe = vk.get("ptxas_entry")
    if raw_pe is not None:
        if not isinstance(raw_pe, dict):
            return None, "invalid nested ptxas_entry (must be dict)"
        id_err_pe = _collect_nested_identity(raw_pe, "ptxas_entry")
        if id_err_pe:
            return None, id_err_pe
        if "kernel_name" in raw_pe or "kernel" in raw_pe:
            norm_pe, pe_err = _normalize_ptxas_kernel_entry(raw_pe)
            if pe_err:
                return None, f"invalid nested ptxas_entry: {pe_err}"
            if norm_pe is None:
                return None, "invalid nested ptxas_entry: missing or empty kernel_name"
            pe_st = norm_pe.get("spill_store_bytes")
            pe_ld = norm_pe.get("spill_load_bytes")
            pe_regs = norm_pe.get("registers")
            raw_pe_explicit_hrs = norm_pe.get("explicit_has_register_spill")
        else:
            pe_regs, pr_err = _resolve_nonneg_int_aliases(raw_pe, "registers", "registers_used", "nested ptxas_entry registers")
            if pr_err:
                return None, pr_err
            if pe_regs is not None and _valid_regs_domain(pe_regs) is None:
                return None, f"invalid nested ptxas_entry registers={_fmt_int_safe(pe_regs)}"
            pe_st, st_err = _resolve_nonneg_int_aliases(raw_pe, "spill_store_bytes", "spill_stores_bytes", "nested ptxas_entry")
            if st_err:
                return None, st_err
            pe_ld, ld_err = _resolve_nonneg_int_aliases(raw_pe, "spill_load_bytes", "spill_loads_bytes", "nested ptxas_entry")
            if ld_err:
                return None, ld_err
            raw_hrs = raw_pe.get("has_register_spill")
            if raw_hrs is not None and not isinstance(raw_hrs, bool):
                return None, f"invalid nested ptxas_entry has_register_spill={_fmt_val_safe(raw_hrs)}"
            raw_exp_hrs = raw_pe.get("explicit_has_register_spill")
            if raw_exp_hrs is not None and not isinstance(raw_exp_hrs, bool):
                return None, f"invalid nested ptxas_entry explicit_has_register_spill={_fmt_val_safe(raw_exp_hrs)}"
            if raw_hrs is not None and raw_exp_hrs is not None and raw_hrs != raw_exp_hrs:
                return None, f"contradictory nested ptxas_entry has_register_spill={raw_hrs} vs explicit_has_register_spill={raw_exp_hrs}"
            eff_hrs = raw_hrs if raw_hrs is not None else raw_exp_hrs
            pe_any_pos = (pe_st is not None and pe_st > 0) or (pe_ld is not None and pe_ld > 0)
            pe_both_zero = (pe_st == 0 and pe_ld == 0)
            if eff_hrs is False and pe_any_pos:
                return None, "contradictory nested ptxas_entry has_register_spill=False with positive spill bytes"
            if eff_hrs is True and pe_both_zero:
                return None, "contradictory nested ptxas_entry has_register_spill=True with 0 spill bytes"
            raw_pe_explicit_hrs = eff_hrs
        if pe_regs is not None:
            all_regs.append(pe_regs)
        if pe_st is not None and eff_ps_st is not None and pe_st != eff_ps_st:
            return None, f"contradictory flat ptxas_spill_store_bytes={_fmt_int_safe(eff_ps_st)} vs nested ptxas_entry={_fmt_int_safe(pe_st)}"
        if pe_ld is not None and eff_ps_ld is not None and pe_ld != eff_ps_ld:
            return None, f"contradictory flat ptxas_spill_load_bytes={_fmt_int_safe(eff_ps_ld)} vs nested ptxas_entry={_fmt_int_safe(pe_ld)}"
        if eff_ps_st is None:
            eff_ps_st = pe_st
        if eff_ps_ld is None:
            eff_ps_ld = pe_ld

    # Cross-check nested `sass_audit` AND `ptx_audit` identity (`kernel_name`/`arch`/`target_arch`) into unified accumulators
    raw_sa = vk.get("sass_audit")
    if raw_sa is not None:
        if not isinstance(raw_sa, dict):
            return None, "invalid nested sass_audit (must be dict)"
        id_err_sa = _collect_nested_identity(raw_sa, "sass_audit")
        if id_err_sa:
            return None, id_err_sa
    raw_pa = vk.get("ptx_audit")
    if raw_pa is not None:
        if not isinstance(raw_pa, dict):
            return None, "invalid nested ptx_audit (must be dict)"
        id_err_pa = _collect_nested_identity(raw_pa, "ptx_audit")
        if id_err_pa:
            return None, id_err_pa

    # Enforce 5-way identity agreement across outer, triton_metadata, ptxas_entry, sass_audit, and ptx_audit
    if len({_norm_arch_exact(a) for a in all_arches}) > 1:
        return None, f"contradictory arch across outer/triton_metadata/ptxas_entry/sass_audit/ptx_audit ({all_arches!r})"
    if len(set(all_hashes)) > 1:
        return None, f"contradictory compilation_hash across outer/triton_metadata/ptxas_entry ({all_hashes!r})"
    regs_conflict = len(set(all_regs)) > 1
    if regs_conflict and not (vk.get("compiler_metadata_conflict") is True and sp_st == "CONFLICTING"):
        return None, f"contradictory compiled registers across outer/triton_metadata/ptxas_entry ({all_regs!r})"

    # Re-validate explicit `has_register_spill` against MERGED flat + nested spill bytes
    merged_ptxas_pos_bytes = (eff_ps_st is not None and eff_ps_st > 0) or (eff_ps_ld is not None and eff_ps_ld > 0)
    merged_ptxas_both_zero = (eff_ps_st is not None and eff_ps_ld is not None and eff_ps_st == 0 and eff_ps_ld == 0)
    if raw_pe_explicit_hrs is False and merged_ptxas_pos_bytes:
        return None, "contradictory nested ptxas_entry has_register_spill=False with positive merged spill bytes"
    if raw_pe_explicit_hrs is True and merged_ptxas_both_zero:
        return None, "contradictory nested ptxas_entry has_register_spill=True with 0 merged spill bytes"

    # Unify with standalone ptxas rule: `has_register_spill=True` without positive byte counts blocks definitive REFUTED -> CONFLICTING!
    ptxas_unbacked_pos_flag = bool(raw_pe_explicit_hrs is True and not merged_ptxas_pos_bytes)
    ptxas_present_without_spill_proof = bool(
        (raw_pe is not None or eff_ps_st is not None or eff_ps_ld is not None)
        and not merged_ptxas_pos_bytes
        and not merged_ptxas_both_zero
    )
    triton_pos = eff_ts is not None and eff_ts > 0
    triton_zero = eff_ts is not None and eff_ts == 0
    ptxas_pos = merged_ptxas_pos_bytes
    ptxas_zero = bool(merged_ptxas_both_zero and raw_pe_explicit_hrs is not True)

    if (
        vk.get("compiler_metadata_conflict") is True
        or ptxas_unbacked_pos_flag
        or (triton_pos and ptxas_zero)
        or (triton_zero and ptxas_pos)
    ):
        derived = "CONFLICTING"
    elif triton_pos or ptxas_pos:
        derived = "SPILL_DETECTED"
    elif ptxas_zero:
        derived = "CONFIRMED_ZERO_SPILL"
    elif triton_zero and not ptxas_present_without_spill_proof:
        derived = "CONFIRMED_ZERO_SPILL"
    else:
        derived = "UNVERIFIED"

    # Explicit CONFLICTING ALWAYS retains highest priority (never silently downgraded to CONFIRMED_ZERO_SPILL! Kills P0-06)
    if sp_st == "CONFLICTING":
        return "CONFLICTING", None
    # Reject pre-parsed summary that contradicts raw/nested evidence
    if sp_st == "CONFIRMED_ZERO_SPILL" and derived != "CONFIRMED_ZERO_SPILL":
        return None, f"spill_evidence_status='CONFIRMED_ZERO_SPILL' contradicted by raw/nested counts (derived={derived})"
    if sp_st == "SPILL_DETECTED" and derived not in ("SPILL_DETECTED", "CONFLICTING"):
        return None, f"spill_evidence_status='SPILL_DETECTED' contradicted by raw/nested counts (derived={derived})"
    if sp_st == "UNVERIFIED":
        if derived == "CONFLICTING":
            return "CONFLICTING", None
        if derived == "SPILL_DETECTED":
            return None, "spill_evidence_status='UNVERIFIED' contradicted by positive raw/nested spill counts"
        # Explicit UNVERIFIED MUST NEVER be silently promoted to CONFIRMED_ZERO_SPILL!
        return "UNVERIFIED", None
    return derived, None


_CACHE_TELEMETRY_BOOL_KEYS = (
    "scan_truncated",
    "any_truncated",
    "scan_complete",
    "source_inspection_complete",
    "sass_inspection_complete",
    "variant_linking_complete",
    "spill_evidence_complete",
    "coverage_complete",
    "cubin_disassembly_incomplete",
    "disassemble_cubin_requested",
)
_CACHE_TELEMETRY_INT_KEYS = (
    "files_discovered",
    "files_examined",
    "files_parsed",
    "files_skipped",
    "dirs_skipped",
    "files_failed",
    "source_parse_failures",
    "embedded_source_parse_failures",
    "walk_errors",
    "uninspected_cubin_count",
)


def _validate_preparsed_cache(rep: Any) -> tuple[bool, str | None]:
    if not isinstance(rep, dict):
        return False, "inductor_cache artifact is not a dict"
    if rep.get("status") not in ("ok", "partial"):
        return False, f"inductor_cache status invalid: {_fmt_val_safe(rep.get('status'))}"
    if rep.get("evidence") not in ("COMPILED", "STATIC"):
        return False, f"inductor_cache evidence invalid: {_fmt_val_safe(rep.get('evidence'))}"
    any_sp = rep.get("any_compiled_spill")
    if any_sp is not None and not isinstance(any_sp, bool):
        return False, f"inductor_cache any_compiled_spill must be bool or None, got {_fmt_val_safe(any_sp)}"
    ks = rep.get("kernels")
    if not isinstance(ks, list) or len(ks) == 0:
        return False, "inductor_cache kernels must be a non-empty list"
    if "n_linked_kernels" in rep and rep["n_linked_kernels"] is not None:
        nlk = _strict_nonneg_int(rep["n_linked_kernels"])
        if nlk is None or nlk != len(ks):
            return False, f"inductor_cache n_linked_kernels={_fmt_val_safe(rep['n_linked_kernels'])} != len(kernels)={len(ks)}"
    for w_key in ("warnings", "parse_errors"):
        wv = rep.get(w_key)
        if wv is not None:
            if not isinstance(wv, list):
                return False, f"inductor_cache {w_key} must be a list"
            if w_key == "parse_errors" and any((not isinstance(e, str)) or (not e.strip()) for e in wv):
                # Reject falsy/empty/non-string parse_errors entries instead of filtering them out
                return False, "inductor_cache parse_errors entries must be non-empty strings"
    cache_parse_errs = list(rep.get("parse_errors") or [])
    st_tel = rep.get("scan_telemetry")
    if st_tel is not None:
        if not isinstance(st_tel, dict):
            return False, "inductor_cache scan_telemetry must be a dict"
        for tbk in _CACHE_TELEMETRY_BOOL_KEYS:
            if tbk in st_tel and st_tel[tbk] is not None and not isinstance(st_tel[tbk], bool):
                return False, f"inductor_cache scan_telemetry.{tbk} must be bool, got {_fmt_val_safe(st_tel[tbk])}"
        for tik in _CACHE_TELEMETRY_INT_KEYS:
            if tik in st_tel and st_tel[tik] is not None and _strict_nonneg_int(st_tel[tik]) is None:
                return False, f"inductor_cache scan_telemetry.{tik} must be non-negative int, got {_fmt_val_safe(st_tel[tik])}"
        if "incomplete_reasons" in st_tel and st_tel["incomplete_reasons"] is not None:
            ir = st_tel["incomplete_reasons"]
            if not isinstance(ir, list) or any(not isinstance(x, str) for x in ir):
                return False, "inductor_cache scan_telemetry.incomplete_reasons must be list[str]"
        # Enforce internal telemetry consistency so contradictory summary booleans NEVER override raw failure counters or parse_errors
        t_wk = _strict_nonneg_int(st_tel.get("walk_errors")) or 0
        t_fdisc = _strict_nonneg_int(st_tel.get("files_discovered"))
        t_fexam = _strict_nonneg_int(st_tel.get("files_examined"))
        t_fskip = _strict_nonneg_int(st_tel.get("files_skipped")) or 0
        t_dskip = _strict_nonneg_int(st_tel.get("dirs_skipped")) or 0
        t_ffail = _strict_nonneg_int(st_tel.get("files_failed")) or 0
        t_sfail = _strict_nonneg_int(st_tel.get("source_parse_failures")) or 0
        t_efail = _strict_nonneg_int(st_tel.get("embedded_source_parse_failures")) or 0
        t_ucub = _strict_nonneg_int(st_tel.get("uninspected_cubin_count")) or 0
        t_walk_trunc = bool(st_tel.get("scan_truncated") is True)
        t_any_trunc = bool(t_walk_trunc or st_tel.get("any_truncated") is True)
        t_inv_bad = bool(
            (t_fdisc is not None and t_fexam is not None and (t_fexam > t_fdisc or (t_fexam + t_fskip) < t_fdisc))
            or (t_fexam is not None and t_ffail > t_fexam)
        )
        if t_inv_bad:
            return False, "inductor_cache scan_telemetry file inventory counts violate conservation"
        # Directory-walk `scan_complete` is distinct from per-artifact audit caps (`any_truncated`; kills R8 P1-13!)
        if st_tel.get("scan_complete") is True and (t_wk > 0 or t_walk_trunc or t_fskip > 0 or t_dskip > 0):
            return False, "inductor_cache scan_telemetry.scan_complete=True contradicted by walk_errors/scan_truncated/skipped entries"
        if st_tel.get("source_inspection_complete") is True and (t_walk_trunc or t_wk > 0 or t_dskip > 0 or t_sfail > 0 or t_efail > 0):
            return False, "inductor_cache scan_telemetry.source_inspection_complete=True contradicted by walk/parse failures or truncated walk"
        if st_tel.get("disassemble_cubin_requested") is True and t_ucub > 0 and st_tel.get("cubin_disassembly_incomplete") is False:
            return False, "inductor_cache scan_telemetry.cubin_disassembly_incomplete=False contradicted by uninspected_cubin_count>0 with disassemble_cubin_requested=True"
        if st_tel.get("spill_evidence_complete") is True and (
            st_tel.get("scan_complete") is False
            or t_any_trunc
            or st_tel.get("cubin_disassembly_incomplete") is True
            or t_ucub > 0
            or t_ffail > 0
            or t_efail > 0
            or st_tel.get("sass_inspection_complete") is False
            or len(cache_parse_errs) > 0
            or rep.get("status") != "ok"
            or st_tel.get("variant_linking_complete") is False
        ):
            return False, "inductor_cache scan_telemetry.spill_evidence_complete=True contradicted by failed/truncated/uninspected telemetry, incomplete SASS, partial status, or parse_errors"
        if st_tel.get("coverage_complete") is True and (
            st_tel.get("spill_evidence_complete") is False
            or st_tel.get("source_inspection_complete") is False
            or st_tel.get("sass_inspection_complete") is False
            or len(cache_parse_errs) > 0
            or rep.get("status") != "ok"
        ):
            return False, "inductor_cache scan_telemetry.coverage_complete=True contradicted by spill/source/sass completeness=False, partial status, or parse_errors"
    any_compiled_field = False
    variant_spill_statuses: list[str] = []
    for idx, vk in enumerate(ks):
        if not isinstance(vk, dict):
            return False, f"inductor_cache kernels[{idx}] is not a dict"
        kn = vk.get("kernel_name")
        if not isinstance(kn, str) or not kn.strip():
            return False, f"inductor_cache kernels[{idx}].kernel_name invalid"
        arch_v = vk.get("arch")
        if arch_v is not None and not isinstance(arch_v, str):
            return False, f"inductor_cache kernels[{idx}].arch invalid"
        for bkey in ("attachment_ambiguous", "compiler_metadata_conflict"):
            bv = vk.get(bkey)
            if bv is not None and not isinstance(bv, bool):
                return False, f"inductor_cache kernels[{idx}].{bkey} must be bool, got {_fmt_val_safe(bv)}"
        v_sp_st, sp_err = _derive_cache_variant_spill_status(vk)
        if sp_err or v_sp_st is None:
            return False, f"inductor_cache kernels[{idx}]: {sp_err or 'invalid spill status'}"
        variant_spill_statuses.append(v_sp_st)
        # Validate nested `sass_audit` with the EXACT same single-kernel SASS conservation validator as standalone SASS
        if vk.get("sass_local_mem_ops") is not None and _strict_nonneg_int(vk.get("sass_local_mem_ops")) is None:
            return False, f"inductor_cache kernels[{idx}].sass_local_mem_ops invalid"
        sa_v = vk.get("sass_audit")
        valid_sass_audit = False
        if sa_v is not None:
            ok_sa, parsed_sa, err_sa = _validate_sass_kernel_dict(sa_v, f"inductor_cache kernels[{idx}].sass_audit")
            if not ok_sa:
                return False, err_sa
            valid_sass_audit = parsed_sa
            sa_cnts = sa_v.get("counts") if isinstance(sa_v.get("counts"), dict) else {}
            sa_rej_sub = sum(
                int(sa_cnts[f])
                for f in _SASS_ALL_ACCOUNTED_REJECTED_FIELDS
                if f in sa_cnts and _strict_nonneg_int(sa_cnts[f]) is not None
            )
            sa_rej_tot = _strict_nonneg_int(sa_cnts.get("rejected_statements"))
            sa_cand = _strict_nonneg_int(sa_cnts.get("candidate_statements"))
            sa_tot_inst = _strict_nonneg_int(sa_cnts.get("total_instructions"))
            sa_unk_cnt = _strict_nonneg_int(sa_cnts.get("unknown_opcode_count"))
            sa_unaccounted_cand = bool(
                sa_cand is not None
                and (
                    sa_tot_inst is None
                    or sa_unk_cnt is None
                    or sa_rej_tot is None
                    or (sa_tot_inst + sa_unk_cnt + sa_rej_tot) != sa_cand
                )
            )
            sa_has_unrec = (
                (sa_unk_cnt or 0) > 0
                or (sa_rej_tot or 0) > 0
                or sa_rej_sub > 0
                or sa_unaccounted_cand
            )
            # Unparsed (`parsed=False`), truncated, arch-conflicting, or incomplete-opcode nested `sass_audit` MUST veto complete telemetry & cubin exemption
            if isinstance(st_tel, dict) and (sa_v.get("instruction_coverage_truncated") is True or not parsed_sa or sa_v.get("arch_conflict") is True or sa_has_unrec):
                ir_st = st_tel.get("incomplete_reasons")
                cubin_only_exempt = (
                    st_tel.get("sass_inspection_complete") is not False
                    and st_tel.get("disassemble_cubin_requested") is False
                    and isinstance(ir_st, list)
                    and set(ir_st) == {"uninspected_cubins_not_requested"}
                )
                if (
                    st_tel.get("sass_inspection_complete") is True
                    or st_tel.get("coverage_complete") is True
                    or st_tel.get("spill_evidence_complete") is True
                    or cubin_only_exempt
                ):
                    return False, f"inductor_cache kernels[{idx}].sass_audit truncated/unparsed/arch_conflict contradicts complete telemetry"
            # Cross-check `sass_local_mem_ops == ldl + stl` against nested `sass_audit.counts` with big-int-safe formatting
            if vk.get("sass_local_mem_ops") is not None and isinstance(sa_v.get("counts"), dict):
                s_cnts_c = sa_v["counts"]
                ldl_c = s_cnts_c.get("ldl_local_loads")
                stl_c = s_cnts_c.get("stl_local_stores")
                ops_c = int(vk["sass_local_mem_ops"])
                if ops_c == 0 and sa_v.get("has_local_mem_access") is None:
                    return False, f"inductor_cache kernels[{idx}].sass_local_mem_ops=0 contradicts incomplete sass_audit.has_local_mem_access=None"
                if ldl_c is not None and stl_c is not None:
                    if ops_c != (int(ldl_c) + int(stl_c)):
                        return False, (
                            f"inductor_cache kernels[{idx}].sass_local_mem_ops={_fmt_int_safe(ops_c)} "
                            f"contradicts sass_audit LDL+STL={_fmt_int_safe(int(ldl_c) + int(stl_c))}"
                        )
                elif ldl_c is not None or stl_c is not None:
                    if ops_c < (int(ldl_c or 0) + int(stl_c or 0)):
                        return False, (
                            f"inductor_cache kernels[{idx}].sass_local_mem_ops={_fmt_int_safe(ops_c)} "
                            "below sass_audit LDL/STL count"
                        )
        has_valid_pe = isinstance(vk.get("ptxas_entry"), dict) and any(
            vk["ptxas_entry"].get(pk_f) is not None
            for pk_f in ("registers", "registers_used", "spill_store_bytes", "spill_stores_bytes", "spill_load_bytes", "spill_loads_bytes", "has_register_spill")
        )
        has_valid_tm = isinstance(vk.get("triton_metadata"), dict) and any(
            vk["triton_metadata"].get(tm_f) is not None
            for tm_f in ("compiled_regs", "n_regs", "compiled_shared_bytes", "shared", "triton_n_spills", "n_spills")
        )
        if (
            _valid_regs_domain(vk.get("compiled_regs")) is not None
            or _strict_nonneg_int(vk.get("compiled_shared_bytes")) is not None
            or _strict_nonneg_int(vk.get("triton_n_spills")) is not None
            or _strict_nonneg_int(vk.get("ptxas_spill_store_bytes")) is not None
            or _strict_nonneg_int(vk.get("ptxas_spill_load_bytes")) is not None
            or has_valid_pe
            or has_valid_tm
            or valid_sass_audit
        ):
            any_compiled_field = True
    if rep.get("evidence") == "COMPILED" and not any_compiled_field and any_sp is None:
        return False, "inductor_cache declares evidence='COMPILED' yet contains 0 compiled kernel fields"
    if rep.get("evidence") != "COMPILED" and (any_compiled_field or any_sp is not None):
        return False, f"inductor_cache declares evidence={rep.get('evidence')!r} yet contains compiled spill/telemetry fields"
    # Recompute global spill completeness from ALL actual variant statuses & conflict/ambiguity flags
    all_variants_have_clean_spill_ev = bool(
        variant_spill_statuses
        and all(st in ("CONFIRMED_ZERO_SPILL", "SPILL_DETECTED") for st in variant_spill_statuses)
        and not any(
            vk.get("attachment_ambiguous") is True
            or vk.get("compiler_metadata_conflict") is True
            or (
                isinstance(vk.get("sass_audit"), dict)
                and (
                    vk["sass_audit"].get("arch_conflict") is True
                    or vk["sass_audit"].get("parsed") is False
                    or vk["sass_audit"].get("instruction_coverage_truncated") is True
                    or (
                        isinstance(vk["sass_audit"].get("counts"), dict)
                        and (
                            (_strict_nonneg_int(vk["sass_audit"]["counts"].get("unknown_opcode_count")) or 0) > 0
                            or (_strict_nonneg_int(vk["sass_audit"]["counts"].get("rejected_statements")) or 0) > 0
                        )
                    )
                )
            )
            for vk in ks
        )
    )
    if isinstance(st_tel, dict) and st_tel.get("spill_evidence_complete") is True and not all_variants_have_clean_spill_ev:
        return False, "inductor_cache scan_telemetry.spill_evidence_complete=True contradicted by unverified, conflicting, or ambiguous variant"
    # Cross-check cache-level `any_compiled_spill` against variant spill verdicts
    if any_sp is False:
        if any(st in ("SPILL_DETECTED", "CONFLICTING", "UNVERIFIED") for st in variant_spill_statuses):
            return False, "inductor_cache any_compiled_spill=False contradicted by spilled, conflicting, or unverified variant"
        if not isinstance(st_tel, dict) or st_tel.get("spill_evidence_complete") is not True:
            return False, "inductor_cache any_compiled_spill=False requires scan_telemetry.spill_evidence_complete=True"
    elif any_sp is True:
        # In a complete cache (no uninspected/truncated/failed artifacts), `any_compiled_spill=True` cannot coexist with ALL variants CONFIRMED_ZERO_SPILL
        all_zero = bool(variant_spill_statuses) and all(st == "CONFIRMED_ZERO_SPILL" for st in variant_spill_statuses)
        tel_claims_complete = bool(
            isinstance(st_tel, dict)
            and st_tel.get("spill_evidence_complete") is True
            and st_tel.get("scan_complete") is not False
            and st_tel.get("scan_truncated") is not True
            and st_tel.get("any_truncated") is not True
            and (_strict_nonneg_int(st_tel.get("files_failed")) or 0) == 0
        )
        if all_zero and (tel_claims_complete or st_tel is None):
            return False, "inductor_cache any_compiled_spill=True contradicted by all variants confirming 0 spills"
    return True, None
