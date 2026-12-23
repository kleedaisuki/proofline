"""Cross-check counts, coverage and architecture of pre-parsed compiler artifacts."""

from __future__ import annotations

from typing import Any

from .triton_metadata import (
    _normalize_ptxas_kernel_entry,
)
from .values import (
    _fmt_int_safe,
    _fmt_val_safe,
    _norm_arch_exact,
    _strict_nonneg_int,
)

_SASS_INT_COUNT_FIELDS = (
    "total_instructions",
    "candidate_statements",
    "rejected_statements",
    "rejected_unclassified_statements",
    "rejected_other_known_statements",
    "rejected_ldg_statements",
    "rejected_stg_statements",
    "rejected_ldgsts_statements",
    "rejected_stgsts_statements",
    "rejected_tma_load_statements",
    "rejected_local_mem_statements",
    "unknown_opcode_count",
    "ldg_total",
    "ldg_256b",
    "ldg_128b",
    "ldg_64b",
    "ldg_32b_or_smaller",
    "ldg_unknown_width",
    "stg_total",
    "stg_256b",
    "stg_128b",
    "stg_64b",
    "stg_32b_or_smaller",
    "stg_unknown_width",
    "ldgsts_async",
    "ldgsts_128b",
    "ldgsts_64b",
    "ldgsts_32b",
    "ldgsts_unknown_width",
    "stgsts_async",
    "tma_loads",
    "tma_stores",
    "tma_copies",
    "tma_data_ops",
    "tma_control_ops",
    "ldl_local_loads",
    "stl_local_stores",
    "lds_shared",
    "sts_shared",
    "ldsm_stsm",
    "tensor_core_mma",
    "sfu_mufu",
    "cta_barriers",
    "cluster_or_async_syncs",
    "warp_syncs",
    "branch_reconverge_syncs",
    "dep_barriers",
    "mem_fences",
    "warp_shuffles",
    "warp_redux",
    "memory_atomics_and_reds",
)

_SASS_MUTUALLY_EXCLUSIVE_NON_TMA_FIELDS = (
    "ldg_total",
    "stg_total",
    "ldgsts_async",
    "stgsts_async",
    "tma_control_ops",
    "ldl_local_loads",
    "stl_local_stores",
    "ldsm_stsm",
    "lds_shared",
    "sts_shared",
    "tensor_core_mma",
    "sfu_mufu",
    "cta_barriers",
    "cluster_or_async_syncs",
    "warp_syncs",
    "branch_reconverge_syncs",
    "dep_barriers",
    "mem_fences",
    "warp_shuffles",
    "warp_redux",
    "memory_atomics_and_reds",
)
_SASS_TYPED_REJECTED_FIELDS = (
    "rejected_unclassified_statements",
    "rejected_ldg_statements",
    "rejected_stg_statements",
    "rejected_ldgsts_statements",
    "rejected_stgsts_statements",
    "rejected_tma_load_statements",
    "rejected_local_mem_statements",
)
_SASS_ALL_ACCOUNTED_REJECTED_FIELDS = _SASS_TYPED_REJECTED_FIELDS + ("rejected_other_known_statements",)

_LDG_SUB_FIELDS = ("ldg_256b", "ldg_128b", "ldg_64b", "ldg_32b_or_smaller", "ldg_unknown_width")
_STG_SUB_FIELDS = ("stg_256b", "stg_128b", "stg_64b", "stg_32b_or_smaller", "stg_unknown_width")
_LDGSTS_SUB_FIELDS = ("ldgsts_128b", "ldgsts_64b", "ldgsts_32b", "ldgsts_unknown_width")


def _validate_sass_kernel_dict(k: Any, label: str) -> tuple[bool, bool, str | None]:
    """Shared single-kernel SASS validator used by BOTH standalone SASS AND nested cache `sass_audit`.

    Returns `(is_valid, is_parsed_compiled_kernel, error_message)`.
    """
    if not isinstance(k, dict):
        return False, False, f"{label} is not a dict"
    kn = k.get("kernel_name")
    if not isinstance(kn, str) or not kn.strip():
        return False, False, f"{label}.kernel_name invalid"
    arch_v = k.get("arch")
    if arch_v is not None and not isinstance(arch_v, str):
        return False, False, f"{label}.arch invalid"
    for bkey in ("parsed", "instruction_coverage_truncated", "arch_conflict", "has_local_mem_access", "has_async_global_loads", "has_async_copy_or_tma", "has_tensor_core_mma"):
        bv = k.get(bkey)
        if bv is not None and not isinstance(bv, bool):
            return False, False, f"{label}.{bkey} must be bool"
    if k.get("arch_conflict") is True and isinstance(arch_v, str) and arch_v.strip():
        return False, False, f"{label}.arch_conflict=True contradicts concrete arch={arch_v!r}"
    cnts = k.get("counts")
    if not isinstance(cnts, dict):
        return False, False, f"{label}.counts must be dict"
    for ck, cv in cnts.items():
        if ck in _SASS_INT_COUNT_FIELDS or cv is not None:
            if _strict_nonneg_int(cv) is None:
                return False, False, f"{label}.counts[{ck!r}] must be non-negative int, got {_fmt_val_safe(cv)}"
    cand_v = cnts.get("candidate_statements")
    tot_inst_v = cnts.get("total_instructions")
    unk_v = cnts.get("unknown_opcode_count")
    rej_v = cnts.get("rejected_statements")
    rej_sub_sum = sum(int(cnts[f]) for f in _SASS_ALL_ACCOUNTED_REJECTED_FIELDS if f in cnts)
    tma_ld_v = cnts.get("tma_loads")
    tma_st_v = cnts.get("tma_stores")
    tma_cp_v = cnts.get("tma_copies")
    tma_data_v = cnts.get("tma_data_ops")
    tma_parts_sum = sum(int(v) for v in (tma_ld_v, tma_st_v, tma_cp_v) if v is not None)
    tma_excl = max(int(tma_data_v) if tma_data_v is not None else 0, tma_parts_sum)
    non_tma_excl = sum(int(cnts[f]) for f in _SASS_MUTUALLY_EXCLUSIVE_NON_TMA_FIELDS if f in cnts)
    excl_total = non_tma_excl + tma_excl

    is_parsed_compiled = False
    if k.get("parsed") is not False:
        if not any(ck in _SASS_INT_COUNT_FIELDS for ck in cnts):
            return False, False, f"{label}.counts is empty (no compiled instruction counts)"
        if tot_inst_v is not None and int(tot_inst_v) == 0:
            return False, False, f"{label} declares parsed kernel with total_instructions=0"
        if tot_inst_v is None and excl_total == 0:
            return False, False, f"{label} declares parsed kernel with 0 positive instruction counts"
        is_parsed_compiled = True

    if rej_v is not None and rej_sub_sum > int(rej_v):
        return False, False, (
            f"{label} typed rejected counts ({_fmt_int_safe(rej_sub_sum)}) "
            f"exceed rejected_statements ({_fmt_int_safe(int(rej_v))})"
        )
    if rej_v is not None and all(f in cnts for f in _SASS_ALL_ACCOUNTED_REJECTED_FIELDS) and rej_sub_sum != int(rej_v):
        return False, False, (
            f"{label} complete accounted rejected counts ({_fmt_int_safe(rej_sub_sum)}) "
            f"!= rejected_statements ({_fmt_int_safe(int(rej_v))})"
        )
    if tot_inst_v is not None and excl_total > int(tot_inst_v):
        return False, False, (
            f"{label} mutually exclusive opcode counts ({_fmt_int_safe(excl_total)}) "
            f"exceed total_instructions ({_fmt_int_safe(int(tot_inst_v))})"
        )
    if cand_v is not None:
        accepted_lower = max(int(tot_inst_v) if tot_inst_v is not None else 0, excl_total)
        rejected_lower = max(int(rej_v) if rej_v is not None else 0, rej_sub_sum)
        unk_lower = int(unk_v) if unk_v is not None else 0
        if (accepted_lower + unk_lower + rejected_lower) > int(cand_v):
            return False, False, f"{label} accepted/unknown/rejected statement lower bound exceeds candidate_statements"
        if tot_inst_v is not None and unk_v is not None and rej_v is not None:
            if (int(tot_inst_v) + int(unk_v) + int(rej_v)) != int(cand_v):
                return False, False, (
                    f"{label} candidate_statements ({_fmt_int_safe(int(cand_v))}) != "
                    f"total_instructions + unknown_opcode_count + rejected_statements"
                )
    for tot_key, sub_fields in (
        ("ldg_total", _LDG_SUB_FIELDS),
        ("stg_total", _STG_SUB_FIELDS),
        ("ldgsts_async", _LDGSTS_SUB_FIELDS),
    ):
        tot_v = cnts.get(tot_key)
        has_any_sub = any(f in cnts for f in sub_fields)
        if tot_v is None:
            if has_any_sub:
                return False, False, f"{label} provides {tot_key} sub-counts without {tot_key}"
        else:
            sub_sum = sum(int(cnts.get(f, 0)) for f in sub_fields)
            if sub_sum > int(tot_v):
                return False, False, (
                    f"{label} {tot_key} sub-counts ({_fmt_int_safe(sub_sum)}) "
                    f"exceed {tot_key} ({_fmt_int_safe(int(tot_v))})"
                )
            if all(f in cnts for f in sub_fields) and sub_sum != int(tot_v):
                return False, False, (
                    f"{label} complete {tot_key} sub-counts ({_fmt_int_safe(sub_sum)}) "
                    f"!= {tot_key} ({_fmt_int_safe(int(tot_v))})"
                )
    if tma_data_v is not None:
        present_tma = [int(v) for v in (tma_ld_v, tma_st_v, tma_cp_v) if v is not None]
        if sum(present_tma) > int(tma_data_v):
            return False, False, f"{label} tma sub-counts exceed tma_data_ops"
        if tma_ld_v is not None and tma_st_v is not None and tma_cp_v is not None:
            if (int(tma_ld_v) + int(tma_st_v) + int(tma_cp_v)) != int(tma_data_v):
                return False, False, f"{label} tma_data_ops contradicts tma_loads+tma_stores+tma_copies"
    ldl_v = cnts.get("ldl_local_loads")
    stl_v = cnts.get("stl_local_stores")
    l_ops = int(ldl_v or 0) + int(stl_v or 0)
    # Require BOTH LDL and STL present and 0 before contradicting has_local_mem_access=True
    if k.get("has_local_mem_access") is True and l_ops == 0 and ("ldl_local_loads" in cnts and "stl_local_stores" in cnts):
        return False, False, f"{label} has_local_mem_access=True contradicts 0 LDL/STL counts"
    if k.get("has_local_mem_access") is False and l_ops > 0:
        return False, False, f"{label} has_local_mem_access=False contradicts {_fmt_int_safe(l_ops)} LDL/STL counts"

    ls_v = cnts.get("ldgsts_async")
    ss_v = cnts.get("stgsts_async")
    h_async_ld = k.get("has_async_global_loads")
    h_async_any = k.get("has_async_copy_or_tma")
    if h_async_ld is True and h_async_any is False:
        return False, False, f"{label} has_async_global_loads=True contradicts has_async_copy_or_tma=False"
    if h_async_ld is False and ((ls_v is not None and ls_v > 0) or (tma_ld_v is not None and tma_ld_v > 0)):
        return False, False, f"{label} has_async_global_loads=False contradicts positive LDGSTS/UTMALDG counts"
    if h_async_ld is True and ls_v is not None and tma_ld_v is not None and (int(ls_v) + int(tma_ld_v)) == 0:
        return False, False, f"{label} has_async_global_loads=True contradicts 0 LDGSTS and 0 UTMALDG counts"
    if h_async_any is False and any((v is not None and v > 0) for v in (ls_v, ss_v, tma_ld_v, tma_st_v, tma_cp_v, tma_data_v)):
        return False, False, f"{label} has_async_copy_or_tma=False contradicts positive async/TMA counts"
    if h_async_any is True:
        ss_zero_or_absent = (ss_v is None) or (int(ss_v) == 0)
        if ls_v is not None and tma_data_v is not None and ss_zero_or_absent and (int(ls_v) + int(tma_data_v)) == 0:
            if "stgsts_async" in cnts or ss_v == 0:
                return False, False, f"{label} has_async_copy_or_tma=True contradicts 0 LDGSTS/STGSTS and 0 tma_data_ops"
        if (
            ls_v is not None
            and tma_ld_v is not None
            and tma_st_v is not None
            and tma_cp_v is not None
            and ss_zero_or_absent
            and (int(ls_v) + int(tma_ld_v) + int(tma_st_v) + int(tma_cp_v)) == 0
        ):
            if "stgsts_async" in cnts or ss_v == 0:
                return False, False, f"{label} has_async_copy_or_tma=True contradicts 0 async/TMA counts"
    mma_v = cnts.get("tensor_core_mma")
    if mma_v is not None:
        if k.get("has_tensor_core_mma") is True and mma_v == 0:
            return False, False, f"{label} has_tensor_core_mma=True contradicts 0 tensor_core_mma count"
        if k.get("has_tensor_core_mma") is False and mma_v > 0:
            return False, False, f"{label} has_tensor_core_mma=False contradicts positive tensor_core_mma count"
    return True, is_parsed_compiled, None


def _resolve_sass_artifact_arch(rep: dict[str, Any]) -> tuple[str | None, list[str], str | None]:
    """Validate artifact-level `detected_arch`/`detected_arches` vs kernel `arch`es and derive unique artifact arch."""
    det_a = rep.get("detected_arch")
    if det_a is not None and (not isinstance(det_a, str) or not det_a.strip()):
        return None, [], f"sass detected_arch invalid: {_fmt_val_safe(det_a)}"
    det_a_s = det_a.strip() if isinstance(det_a, str) else None
    det_list_raw = rep.get("detected_arches")
    det_list: list[str] = []
    if det_list_raw is not None:
        if not isinstance(det_list_raw, list) or any(not isinstance(a, str) or not a.strip() for a in det_list_raw):
            return None, [], "sass detected_arches must be list[non-empty str]"
        det_list = [a.strip() for a in det_list_raw]
    norm_det_list = {_norm_arch_exact(a) for a in det_list}
    if det_a_s is not None and det_list:
        if len(norm_det_list) > 1:
            return None, [], f"sass detected_arch={det_a_s!r} contradicts multi-arch detected_arches={det_list!r}"
        if len(norm_det_list) == 1 and _norm_arch_exact(det_a_s) not in norm_det_list:
            return None, [], f"sass detected_arch={det_a_s!r} contradicts detected_arches={det_list!r}"
    raw_kernels: object = rep.get("kernels")
    ks: list[object] = raw_kernels if isinstance(raw_kernels, list) else []
    k_arches = [
        k["arch"].strip()
        for k in ks
        if isinstance(k, dict) and isinstance(k.get("arch"), str) and k["arch"].strip()
    ]
    if det_list:
        for ka in k_arches:
            n_ka = _norm_arch_exact(ka)
            if not any(n_ka == nda or (n_ka.startswith(nda) and n_ka[len(nda) :].isalpha()) for nda in norm_det_list):
                return None, [], f"sass kernel arch {ka!r} contradicts artifact detected_arches={det_list!r}"
    elif det_a_s is not None:
        for ka in k_arches:
            if _norm_arch_exact(ka) != _norm_arch_exact(det_a_s):
                return None, [], f"sass kernel arch {ka!r} contradicts artifact detected_arch={det_a_s!r}"
    if len(norm_det_list) == 1 and rep.get("architecture_conflict") is not True:
        unique_arch: str | None = det_list[0]
        eff_arches = det_list
    elif len(norm_det_list) > 1 or rep.get("architecture_conflict") is True:
        unique_arch = None
        eff_arches = det_list
    elif det_a_s is not None:
        unique_arch = det_a_s
        eff_arches = [det_a_s]
    else:
        unique_arch = None
        eff_arches = []
    return unique_arch, eff_arches, None


def _validate_preparsed_sass(rep: Any) -> tuple[bool, str | None]:
    if not isinstance(rep, dict):
        return False, "sass artifact is not a dict"
    if rep.get("status") != "ok" or rep.get("evidence") != "COMPILED":
        return False, f"sass status/evidence not COMPILED ok ({_fmt_val_safe(rep.get('status'))}, {_fmt_val_safe(rep.get('evidence'))})"
    for bk_s in ("instruction_coverage_truncated", "architecture_conflict"):
        if bk_s in rep and rep[bk_s] is not None and not isinstance(rep[bk_s], bool):
            return False, f"sass {bk_s} must be bool"
    ks = rep.get("kernels")
    if not isinstance(ks, list) or len(ks) == 0:
        return False, "sass kernels field is missing, empty, or not a list"
    for w_key in ("warnings", "parse_errors"):
        wv = rep.get(w_key)
        if wv is not None:
            if not isinstance(wv, list):
                return False, f"sass {w_key} must be a list"
            if w_key == "parse_errors":
                if any((not isinstance(e, str)) or (not e.strip()) for e in wv):
                    return False, "sass parse_errors entries must be non-empty strings"
                if len(wv) > 0:
                    return False, "sass status='ok' contradicted by non-empty parse_errors"
    any_parsed_kernel = False
    for idx, k in enumerate(ks):
        ok_k, parsed_k, err_k = _validate_sass_kernel_dict(k, f"sass kernels[{idx}]")
        if not ok_k:
            return False, err_k
        if parsed_k:
            any_parsed_kernel = True
    if not any_parsed_kernel:
        return False, "sass artifact contains 0 parsed compiled kernels"
    _, _, arch_err = _resolve_sass_artifact_arch(rep)
    if arch_err:
        return False, arch_err
    return True, None


def _validate_preparsed_ptxas(rep: Any) -> tuple[bool, str | None]:
    if not isinstance(rep, dict):
        return False, "ptxas artifact is not a dict"
    if rep.get("status") not in ("ok", "partial"):
        return False, f"ptxas status must be 'ok' or 'partial', got {_fmt_val_safe(rep.get('status'))}"
    if rep.get("evidence") not in ("COMPILED", "PARTIAL"):
        return False, f"ptxas evidence must be 'COMPILED' or 'PARTIAL', got {_fmt_val_safe(rep.get('evidence'))}"
    for w_key in ("warnings", "parse_errors"):
        wv = rep.get(w_key)
        if wv is not None and not isinstance(wv, list):
            return False, f"ptxas {w_key} must be a list"
    raw_pe_errs = rep.get("parse_errors")
    if isinstance(raw_pe_errs, list):
        for idx_e, pe_item in enumerate(raw_pe_errs):
            if not isinstance(pe_item, str):
                return False, f"ptxas parse_errors[{idx_e}] must be str, got {_fmt_val_safe(pe_item)}"
    has_parse_errs = isinstance(raw_pe_errs, list) and len(raw_pe_errs) > 0
    if (rep.get("evidence") == "PARTIAL" or has_parse_errs) and rep.get("status") != "partial":
        return False, "ptxas status='ok' contradicted by evidence='PARTIAL' or non-empty parse_errors"
    ks = rep.get("kernels")
    if ks is not None and not isinstance(ks, list):
        return False, "ptxas kernels must be a list"
    any_sp = rep.get("any_spill")
    if any_sp is not None and not isinstance(any_sp, bool):
        return False, f"ptxas any_spill must be bool or None, got {_fmt_val_safe(any_sp)}"
    norm_entries: list[dict[str, Any]] = []
    if isinstance(ks, list):
        for idx, pk in enumerate(ks):
            npk, err = _normalize_ptxas_kernel_entry(pk)
            if err:
                return False, f"ptxas kernels[{idx}]: {err}"
            if npk is not None:
                norm_entries.append(npk)
    has_compiled_kernel = any(
        (
            e.get("registers") is not None
            or e.get("spill_store_bytes") is not None
            or e.get("spill_load_bytes") is not None
            or isinstance(e.get("has_register_spill"), bool)
        )
        for e in norm_entries
    )
    if not has_compiled_kernel and any_sp is None:
        return False, "ptxas artifact contains neither compiled kernel metrics nor explicit boolean any_spill summary"
    if not norm_entries and any_sp is False:
        return False, "ptxas any_spill=False contradicted by 0 parsed kernel entries"
    ptxas_incomplete = bool(rep.get("status") == "partial" or rep.get("evidence") == "PARTIAL" or has_parse_errs)
    if any_sp is False and ptxas_incomplete:
        return False, "ptxas any_spill=False contradicted by partial status, PARTIAL evidence, or parse_errors"
    if norm_entries and any_sp is False and any(e.get("has_register_spill") is not False for e in norm_entries):
        return False, "ptxas any_spill=False contradicted by kernel entry with positive or unverified spill status"
    if norm_entries and any_sp is True and all(e.get("has_register_spill") is False for e in norm_entries):
        return False, "ptxas any_spill=True contradicted by all kernel entries reporting 0 spill bytes"
    return True, None
