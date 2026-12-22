"""Disassemble SASS into per-kernel counts and coverage."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from proofline.hardware.arch_specs import get_arch_capability
from proofline.hardware.devices import GPU, parse_device_spec

from .policy import (
    Thresholds,
    active_thresholds,
)
from .sass_grammar import (
    _KNOWN_SASS_ROOTS,
    _MMA_ROOTS,
    _SASS_ADDR_PREFIX_RE,
    _SASS_ARCH_RE,
    _SASS_FUNC_HDR_RE,
    _SASS_HEADERFLAGS_SM_RE,
    _SASS_INST_RE,
    _SASS_PRED_REG_RE,
    _SASS_REG_RE,
    _SASS_SYNTAX_EVIDENCE_RE,
    _SASS_UREG_RE,
    _TMA_CTRL_ROOTS,
    _is_plausible_sass_operands,
    _iter_sass_statements,
    _sass_declared_width_bytes_for_bounds,
    _sass_ldgsts_width_bytes,
    _sass_ldsm_reg_multiplicity,
    _sass_vec_width_bytes,
    _split_sass_operands,
    _strip_sass_multiline_comments,
)
from .values import (
    _load_text_source,
    _norm_arch_exact,
    _sanitize_json,
)


def parse_sass_dump(
    sass_source: str | Path,
    *,
    device: GPU | str | None = None,
) -> dict[str, Any]:
    """Parse `cuobjdump --dump-sass` / `nvdisasm` output into COMPILED instruction & local-memory facts."""
    thresholds: Thresholds = active_thresholds()
    text, src_path = _load_text_source(sass_source, "SASS dump")
    if isinstance(device, str):
        dev_obj, _ = parse_device_spec(device)
    else:
        dev_obj = device

    kernels: list[dict[str, Any]] = []
    cur_name: str | None = None
    enclosing_arch: str | None = None
    enclosing_arch_conflict = False
    cur_fn_arch: str | None = None
    cur_fn_arch_conflict = False
    cur_has_header = False
    cur_hdr_kind: str | None = None
    in_unnamed_section = False
    empty_hdr_quarantined_statements = 0
    anon_preamble_quarantined_statements = 0
    anon_rejected_statements = 0
    anon_rejected_ldg_statements = 0
    anon_rejected_unclassified_statements = 0
    anon_unknown_opcode_count = 0
    anon_accepted_no_ctx_statements = 0
    cur_lines: list[str] = []
    detected_arches: list[str] = []
    parse_warnings: list[str] = []

    def _note_arch(a_str: str) -> None:
        nonlocal enclosing_arch, enclosing_arch_conflict, cur_fn_arch, cur_fn_arch_conflict
        a_low = a_str.lower()
        enclosing_arch = a_low
        enclosing_arch_conflict = False
        cur_fn_arch = a_low
        cur_fn_arch_conflict = False
        if a_low not in detected_arches:
            detected_arches.append(a_low)

    def _flush(*, truncated_by_unclosed_comment: bool = False) -> None:
        nonlocal anon_preamble_quarantined_statements, anon_rejected_statements, anon_rejected_ldg_statements, anon_rejected_unclassified_statements, anon_unknown_opcode_count, anon_accepted_no_ctx_statements
        if cur_name is None and not cur_lines:
            return
        name = cur_name or "<anonymous_sass>"
        counts: dict[str, int] = {
            "total_instructions": 0,
            "candidate_statements": 0,
            "rejected_statements": 0,
            "rejected_unclassified_statements": 0,
            "rejected_other_known_statements": 0,
            "rejected_ldg_statements": 0,
            "rejected_stg_statements": 0,
            "rejected_ldgsts_statements": 0,
            "rejected_stgsts_statements": 0,
            "rejected_tma_load_statements": 0,
            "rejected_local_mem_statements": 0,
            "unknown_opcode_count": 0,
            "ldg_total": 0,
            "ldg_256b": 0,
            "ldg_128b": 0,
            "ldg_64b": 0,
            "ldg_32b_or_smaller": 0,
            "ldg_unknown_width": 0,
            "stg_total": 0,
            "stg_256b": 0,
            "stg_128b": 0,
            "stg_64b": 0,
            "stg_32b_or_smaller": 0,
            "stg_unknown_width": 0,
            "ldgsts_async": 0,
            "ldgsts_128b": 0,
            "ldgsts_64b": 0,
            "ldgsts_32b": 0,
            "ldgsts_unknown_width": 0,
            "stgsts_async": 0,
            "tma_loads": 0,
            "tma_stores": 0,
            "tma_copies": 0,
            "tma_data_ops": 0,
            "tma_control_ops": 0,
            "ldl_local_loads": 0,
            "stl_local_stores": 0,
            "lds_shared": 0,
            "sts_shared": 0,
            "ldsm_stsm": 0,
            "tensor_core_mma": 0,
            "sfu_mufu": 0,
            "cta_barriers": 0,
            "cluster_or_async_syncs": 0,
            "warp_syncs": 0,
            "branch_reconverge_syncs": 0,
            "dep_barriers": 0,
            "mem_fences": 0,
            "warp_shuffles": 0,
            "warp_redux": 0,
            "memory_atomics_and_reds": 0,
        }
        max_r = -1
        max_ur = -1
        mma_families: set[str] = set()
        unknown_roots: set[str] = set()
        saw_disasm_evidence = bool(cur_has_header)

        def _is_unterminated_sass_candidate(raw_ln: str) -> str | None:
            rem = re.sub(r"//.*$", "", raw_ln).strip()
            rem = _SASS_ADDR_PREFIX_RE.sub("", rem).strip()
            rem = rem.lstrip("{").rstrip("}").strip()
            if (
                not rem
                or rem.startswith(".")
                or rem.endswith(":")
                or re.match(r"^[-=.*]+$", rem)
                or re.match(r"^[a-z][a-z0-9_ ]*\s*=", rem)
            ):
                return None
            return rem

        for ln in cur_lines:
            stmts_ln = _iter_sass_statements(ln)
            if not stmts_ln:
                rem_ln = _is_unterminated_sass_candidate(ln)
                if rem_ln is not None:
                    m_tr = _SASS_INST_RE.match(rem_ln)
                    tr_root = m_tr.group(1).upper().split(".", 1)[0] if m_tr else ""
                    # Count unterminated instruction lines in BOTH named functions AND anonymous dumps when line matches a known SASS root!
                    if cur_has_header or (tr_root in _KNOWN_SASS_ROOTS):
                        counts["candidate_statements"] += 1
                        counts["rejected_statements"] += 1
                        if tr_root == "LDG":
                            counts["rejected_ldg_statements"] += 1
                        elif tr_root == "STG":
                            counts["rejected_stg_statements"] += 1
                        elif tr_root == "LDGSTS":
                            counts["rejected_ldgsts_statements"] += 1
                        elif tr_root == "STGSTS":
                            counts["rejected_stgsts_statements"] += 1
                        elif tr_root == "UTMALDG":
                            counts["rejected_tma_load_statements"] += 1
                        elif tr_root in ("LDL", "STL"):
                            counts["rejected_local_mem_statements"] += 1
                        elif tr_root in _KNOWN_SASS_ROOTS:
                            counts["rejected_other_known_statements"] += 1
                        else:
                            counts["rejected_unclassified_statements"] += 1
                continue
            for stmt, has_addr, terminated in stmts_ln:
                counts["candidate_statements"] += 1
                if not terminated:
                    counts["rejected_statements"] += 1
                    m_ut = _SASS_INST_RE.match(stmt)
                    ut_root = m_ut.group(1).upper().split(".", 1)[0] if m_ut else ""
                    if ut_root == "LDG":
                        counts["rejected_ldg_statements"] += 1
                    elif ut_root == "STG":
                        counts["rejected_stg_statements"] += 1
                    elif ut_root == "LDGSTS":
                        counts["rejected_ldgsts_statements"] += 1
                    elif ut_root == "STGSTS":
                        counts["rejected_stgsts_statements"] += 1
                    elif ut_root == "UTMALDG":
                        counts["rejected_tma_load_statements"] += 1
                    elif ut_root in ("LDL", "STL"):
                        counts["rejected_local_mem_statements"] += 1
                    elif ut_root in _KNOWN_SASS_ROOTS:
                        counts["rejected_other_known_statements"] += 1
                    else:
                        counts["rejected_unclassified_statements"] += 1
                    continue
                m = _SASS_INST_RE.match(stmt)
                if not m:
                    counts["rejected_statements"] += 1
                    counts["rejected_unclassified_statements"] += 1
                    continue
                opcode = m.group(1).upper()
                operands = m.group(2) or ""
                root = opcode.split(".", 1)[0]
                if root not in _KNOWN_SASS_ROOTS:
                    if has_addr or cur_has_header:
                        counts["unknown_opcode_count"] += 1
                        unknown_roots.add(root)
                    else:
                        counts["rejected_statements"] += 1
                        counts["rejected_unclassified_statements"] += 1
                    continue
                if not _is_plausible_sass_operands(root, opcode, operands, has_addr):
                    counts["rejected_statements"] += 1
                    if root == "LDG":
                        counts["rejected_ldg_statements"] += 1
                    elif root == "STG":
                        counts["rejected_stg_statements"] += 1
                    elif root == "LDGSTS":
                        counts["rejected_ldgsts_statements"] += 1
                    elif root == "STGSTS":
                        counts["rejected_stgsts_statements"] += 1
                    elif root == "UTMALDG":
                        counts["rejected_tma_load_statements"] += 1
                    elif root in ("LDL", "STL"):
                        counts["rejected_local_mem_statements"] += 1
                    else:
                        counts["rejected_other_known_statements"] += 1
                    continue
                if has_addr or _SASS_SYNTAX_EVIDENCE_RE.search(operands):
                    saw_disasm_evidence = True

                counts["total_instructions"] += 1

                # Operand-position-aware register span extraction (includes LD/ST/LDCU/ULDC & UR .64 pairs!)
                op_list = _split_sass_operands(operands)
                is_matrix_mem = root in ("LDSM", "STSM", "LDMATRIX", "STMATRIX")
                is_vec_load = root in ("LDG", "LDS", "LDL", "LD", "LDC", "LDCU", "ULDC", "LDSU", "LDSM", "LDMATRIX")
                is_vec_store = root in ("STG", "STS", "STL", "ST", "STASYNC", "STSM", "STMATRIX")
                vec_regs = 1
                if is_matrix_mem:
                    vec_regs = max(1, _sass_ldsm_reg_multiplicity(opcode))
                elif is_vec_load or is_vec_store:
                    wb_d = _sass_declared_width_bytes_for_bounds(opcode)
                    if wb_d is not None and wb_d > 4:
                        vec_regs = wb_d // 4

                first_non_bracket_idx = next(
                    (idx_o for idx_o, ot in enumerate(op_list) if "[" not in ot and not _SASS_PRED_REG_RE.match(ot.strip())),
                    None,
                )
                first_store_data_idx = next((idx_o for idx_o, ot in enumerate(op_list) if idx_o >= 1 and "[" not in ot), None)
                for op_idx, op_tok in enumerate(op_list):
                    is_bracketed = "[" in op_tok
                    is_vec_data_op = (not is_bracketed) and (
                        (is_vec_load and op_idx == first_non_bracket_idx)
                        or (is_vec_store and op_idx == first_store_data_idx)
                    )
                    for rm in _SASS_REG_RE.finditer(op_tok):
                        idx_r = int(rm.group(1))
                        has_64_suffix = "64" in (rm.group(2) or "").split(".")
                        if idx_r < 255:
                            if is_vec_data_op:
                                hi_r = min(254, idx_r + vec_regs - 1)
                            elif is_bracketed and has_64_suffix:
                                hi_r = min(254, idx_r + 1)
                            else:
                                hi_r = idx_r
                            if hi_r > max_r:
                                max_r = hi_r
                    for um in _SASS_UREG_RE.finditer(op_tok):
                        idx_ur = int(um.group(1))
                        has_ur_64 = "64" in (um.group(2) or "").split(".")
                        if idx_ur < 63:
                            if is_vec_data_op:
                                hi_ur = min(62, idx_ur + vec_regs - 1)
                            elif is_bracketed and has_ur_64:
                                hi_ur = min(62, idx_ur + 1)
                            else:
                                hi_ur = idx_ur
                            if hi_ur > max_ur:
                                max_ur = hi_ur

                if root == "LDG":
                    counts["ldg_total"] += 1
                    wb, _wk = _sass_vec_width_bytes(opcode)
                    if wb == 32:
                        counts["ldg_256b"] += 1
                    elif wb == 16:
                        counts["ldg_128b"] += 1
                    elif wb == 8:
                        counts["ldg_64b"] += 1
                    elif wb is not None:
                        counts["ldg_32b_or_smaller"] += 1
                    else:
                        counts["ldg_unknown_width"] += 1
                elif root == "STG":
                    counts["stg_total"] += 1
                    wb, _wk = _sass_vec_width_bytes(opcode)
                    if wb == 32:
                        counts["stg_256b"] += 1
                    elif wb == 16:
                        counts["stg_128b"] += 1
                    elif wb == 8:
                        counts["stg_64b"] += 1
                    elif wb is not None:
                        counts["stg_32b_or_smaller"] += 1
                    else:
                        counts["stg_unknown_width"] += 1
                elif root == "LDGSTS":
                    counts["ldgsts_async"] += 1
                    wb_a, _wka = _sass_ldgsts_width_bytes(opcode)
                    if wb_a == 16:
                        counts["ldgsts_128b"] += 1
                    elif wb_a == 8:
                        counts["ldgsts_64b"] += 1
                    elif wb_a == 4:
                        counts["ldgsts_32b"] += 1
                    else:
                        counts["ldgsts_unknown_width"] += 1
                elif root == "STGSTS":
                    counts["stgsts_async"] += 1
                elif root == "UTMALDG":
                    counts["tma_loads"] += 1
                    counts["tma_data_ops"] += 1
                elif root == "UTMASTG":
                    counts["tma_stores"] += 1
                    counts["tma_data_ops"] += 1
                elif root == "UTMACP":
                    counts["tma_copies"] += 1
                    counts["tma_data_ops"] += 1
                elif root in _TMA_CTRL_ROOTS:
                    counts["tma_control_ops"] += 1
                elif root == "LDL":
                    counts["ldl_local_loads"] += 1
                elif root == "STL":
                    counts["stl_local_stores"] += 1
                elif root in ("LD", "ST"):
                    counts["generic_mem_ops"] = counts.get("generic_mem_ops", 0) + 1
                elif root in ("LDSM", "STSM", "LDMATRIX", "STMATRIX"):
                    counts["ldsm_stsm"] += 1
                elif root in ("LDS", "LDSU"):
                    counts["lds_shared"] += 1
                elif root == "STS":
                    counts["sts_shared"] += 1
                elif root in _MMA_ROOTS:
                    counts["tensor_core_mma"] += 1
                    mma_families.add(root)
                elif root == "MUFU":
                    counts["sfu_mufu"] += 1
                elif root == "BAR":
                    counts["cta_barriers"] += 1
                elif root in ("SYNCS", "LDSYNC", "ARRIVES"):
                    counts["cluster_or_async_syncs"] += 1
                elif root == "WARPSYNC":
                    counts["warp_syncs"] += 1
                elif root in ("BSYNC", "BSSY"):
                    counts["branch_reconverge_syncs"] += 1
                elif root in ("DEPBAR", "LDGDEPBAR"):
                    counts["dep_barriers"] += 1
                elif root in ("MEMBAR", "FENCE", "ERRBAR", "CGAERRBAR"):
                    counts["mem_fences"] += 1
                elif root == "SHFL":
                    counts["warp_shuffles"] += 1
                elif root == "REDUX":
                    counts["warp_redux"] += 1
                elif root in ("ATOM", "ATOMG", "ATOMS", "RED", "REDG", "REDS", "REDAS", "SUATOM"):
                    counts["memory_atomics_and_reds"] += 1

        if truncated_by_unclosed_comment:
            counts["candidate_statements"] += 1
            counts["rejected_statements"] += 1
            counts["rejected_unclassified_statements"] += 1

        kernel_parsed_ok = bool(counts["total_instructions"] > 0 and saw_disasm_evidence)
        if not kernel_parsed_ok:
            # Preserve EVERY named Function header block (including non-EOF empty headers and EOF comment-only headers!)
            # Consecutive duplicate metadata headers for the exact same name were already collapsed in the scan loop.
            if cur_has_header:
                tot_seen_unp = counts["unknown_opcode_count"] + counts["rejected_statements"]
                parse_warnings.append(
                    f"SASS function {name!r} yielded 0 valid instructions ({counts['rejected_statements']} rejected, "
                    f"{counts['unknown_opcode_count']} unknown opcodes); preserved as parsed=False variant."
                )
                kernels.append(
                    {
                        "kernel_name": name,
                        "arch": cur_fn_arch,
                        "arch_conflict": bool(cur_fn_arch_conflict),
                        "parsed": False,
                        "instruction_coverage_truncated": bool(truncated_by_unclosed_comment),
                        "counts": counts,
                        "total_instructions_including_unknown": tot_seen_unp,
                        "instruction_recognition_pct": 0.0,
                        "unknown_opcodes_sample": sorted(unknown_roots)[:12],
                        "unknown_opcodes_total_distinct": len(unknown_roots),
                        "has_local_mem_access": None,
                        "register_spill_status": "UNKNOWN_FROM_SASS_ALONE",
                        "ldg_vector_128_plus_pct": None,
                        "ldg_vector_128_plus_pct_raw": None,
                        "ldg_vector_128_plus_pct_min": None,
                        "ldg_vector_128_plus_pct_min_raw": None,
                        "ldg_vector_128_plus_pct_max": None,
                        "ldg_vector_128_plus_pct_max_raw": None,
                        "stg_vector_128_plus_pct": None,
                        "stg_vector_128_plus_pct_min": None,
                        "stg_vector_128_plus_pct_max": None,
                        "ldgsts_vector_128_pct_min": None,
                        "ldgsts_vector_128_pct_max": None,
                        "has_async_global_loads": None,
                        "has_async_copy_or_tma": None,
                        "has_tensor_core_mma": None,
                        "mma_families": [],
                        "static_mufu_to_mma_ratio": None,
                        "min_registers_from_operands": None,
                        "min_uniform_regs_from_operands": None,
                        "register_count_note": "Unparsed SASS function block (0 valid instructions).",
                        "findings": [],
                    }
                )
            elif counts["candidate_statements"] > 0 or counts["rejected_statements"] > 0 or counts["unknown_opcode_count"] > 0 or counts["total_instructions"] > 0:
                # Preserve rejected, unknown, and no-context zero-op statements from unparsed anonymous regions into separate preamble quarantine & aggregate counts
                q_anon = max(counts["candidate_statements"], counts["total_instructions"] + counts["rejected_statements"] + counts["unknown_opcode_count"])
                anon_preamble_quarantined_statements += q_anon
                anon_rejected_statements += counts["rejected_statements"]
                anon_rejected_ldg_statements += counts["rejected_ldg_statements"]
                anon_rejected_unclassified_statements += counts["rejected_unclassified_statements"]
                anon_unknown_opcode_count += counts["unknown_opcode_count"]
                anon_accepted_no_ctx_statements += counts["total_instructions"]
            return

        # Include unclassified rejected statements AND unknown opcodes in conservative intervals consistently across kernel, aggregate, & reconciliation!
        rej_unclass = counts["rejected_unclassified_statements"]
        unk_op = counts["unknown_opcode_count"]
        ldg_tot = counts["ldg_total"]
        ldg_unk = counts["ldg_unknown_width"]
        rej_ldg = counts["rejected_ldg_statements"]
        ldg_vec = counts["ldg_128b"] + counts["ldg_256b"]
        ldg_known = ldg_tot - ldg_unk
        ldg_tot_eff = ldg_tot + rej_ldg + rej_unclass + unk_op
        ldg_unk_eff = ldg_unk + rej_ldg + rej_unclass + unk_op
        ldg_vec_raw = (100.0 * ldg_vec / float(ldg_known)) if ldg_known > 0 else None
        if truncated_by_unclosed_comment:
            # Unclosed `/*` block comment can swallow arbitrarily many subsequent instructions -> denominator is unbounded [0%, 100%]
            ldg_vec_min_raw: float | None = 0.0
            ldg_vec_max_raw: float | None = 100.0
        else:
            ldg_vec_min_raw = (100.0 * ldg_vec / float(ldg_tot_eff)) if ldg_tot_eff > 0 else None
            ldg_vec_max_raw = (100.0 * (ldg_vec + ldg_unk_eff) / float(ldg_tot_eff)) if ldg_tot_eff > 0 else None
        ldg_vec_pct = round(ldg_vec_raw, 2) if ldg_vec_raw is not None else None
        ldg_vec_min_pct = round(ldg_vec_min_raw, 2) if ldg_vec_min_raw is not None else None
        ldg_vec_max_pct = round(ldg_vec_max_raw, 2) if ldg_vec_max_raw is not None else None

        stg_tot = counts["stg_total"]
        stg_unk = counts["stg_unknown_width"]
        rej_stg = counts["rejected_stg_statements"]
        stg_vec = counts["stg_128b"] + counts["stg_256b"]
        stg_known = stg_tot - stg_unk
        stg_tot_eff = stg_tot + rej_stg + rej_unclass + unk_op
        stg_unk_eff = stg_unk + rej_stg + rej_unclass + unk_op
        stg_vec_raw = (100.0 * stg_vec / float(stg_known)) if stg_known > 0 else None
        stg_vec_min_pct = 0.0 if truncated_by_unclosed_comment else (round(100.0 * stg_vec / float(stg_tot_eff), 2) if stg_tot_eff > 0 else None)
        stg_vec_max_pct = 100.0 if truncated_by_unclosed_comment else (round(100.0 * (stg_vec + stg_unk_eff) / float(stg_tot_eff), 2) if stg_tot_eff > 0 else None)
        stg_vec_pct = round(stg_vec_raw, 2) if stg_vec_raw is not None else None

        async_tot = counts["ldgsts_async"]
        rej_async = counts["rejected_ldgsts_statements"]
        async_tot_eff = async_tot + rej_async + rej_unclass + unk_op
        async_unk_eff = counts["ldgsts_unknown_width"] + rej_async + rej_unclass + unk_op
        async_vec_min_pct = 0.0 if truncated_by_unclosed_comment else (round(100.0 * counts["ldgsts_128b"] / float(async_tot_eff), 2) if async_tot_eff > 0 else None)
        async_vec_max_pct = (
            100.0
            if truncated_by_unclosed_comment
            else (
                round(100.0 * (counts["ldgsts_128b"] + async_unk_eff) / float(async_tot_eff), 2)
                if async_tot_eff > 0
                else None
            )
        )

        # Preserve tri-state uncertainty when rejected local-mem / async / unclassified statements OR unbounded truncation exist
        has_local_mem: bool | None = (
            True
            if (counts["ldl_local_loads"] > 0 or counts["stl_local_stores"] > 0)
            else (
                None
                if (truncated_by_unclosed_comment or counts["rejected_local_mem_statements"] > 0 or counts["rejected_unclassified_statements"] > 0 or counts["unknown_opcode_count"] > 0 or counts.get("generic_mem_ops", 0) > 0)
                else False
            )
        )
        has_async_global_loads: bool | None = (
            True
            if (counts["ldgsts_async"] > 0 or counts["tma_loads"] > 0)
            else (
                None
                if (
                    truncated_by_unclosed_comment
                    or counts["rejected_ldgsts_statements"] > 0
                    or counts["rejected_tma_load_statements"] > 0
                    or counts["rejected_unclassified_statements"] > 0
                    or counts["unknown_opcode_count"] > 0
                )
                else False
            )
        )
        has_async_data: bool | None = (
            True
            if (has_async_global_loads is True or counts["stgsts_async"] > 0 or counts["tma_stores"] > 0 or counts["tma_copies"] > 0)
            else (
                None
                if (truncated_by_unclosed_comment or has_async_global_loads is None or counts["rejected_stgsts_statements"] > 0 or counts["rejected_statements"] > 0 or counts["unknown_opcode_count"] > 0)
                else False
            )
        )
        tot_seen_insts = counts["total_instructions"] + counts["unknown_opcode_count"] + counts["rejected_statements"]
        recog_pct = round(100.0 * counts["total_instructions"] / float(max(1, tot_seen_insts)), 2)

        static_sfu_ratio = (
            round(counts["sfu_mufu"] / float(counts["tensor_core_mma"]), 3)
            if counts["tensor_core_mma"] > 0
            else None
        )

        k_findings: list[dict[str, Any]] = []
        if has_local_mem:
            k_findings.append(
                {
                    "severity": "medium",
                    "code": "SASS_LOCAL_MEM_ACCESS",
                    "kernel": name,
                    "message": (
                        f"Compiled SASS contains {counts['stl_local_stores']} STL and {counts['ldl_local_loads']} LDL "
                        f"local-memory instructions (may reflect register spills or non-registerized local arrays; "
                        f"confirm spill bytes via matched `ptxas --verbose`)."
                    ),
                    "fix": "Inspect `ptxas --verbose` spill bytes; reduce tile/accumulator footprint or avoid dynamic-indexed local arrays.",
                }
            )
        if (
            ldg_tot_eff >= thresholds.min_global_loads
            and ldg_vec_max_raw is not None
            and not truncated_by_unclosed_comment
            and not thresholds.vectorized(ldg_vec + ldg_unk_eff, ldg_tot_eff)
            and counts["ldgsts_128b"] == 0
            and counts["tma_loads"] == 0
        ):
            k_findings.append(
                {
                    "severity": "medium",
                    "code": "SASS_SUB_128B_GMEM_LOADS",
                    "kernel": name,
                    "message": (
                        f"At most {ldg_vec_max_raw:.1f}% of {ldg_tot_eff} global LDG statement(s) are >=128b vectorized "
                        f"(>=128b={ldg_vec}, 64b={counts['ldg_64b']}, <=32b={counts['ldg_32b_or_smaller']}, unknown/rejected={ldg_unk_eff})."
                    ),
                    "fix": "Verify 16B pointer alignment, contiguous inner dimension, and `tl.multiple_of` / `float4` vectorization.",
                }
            )

        sorted_unknown_roots = sorted(unknown_roots)
        kernels.append(
            {
                "kernel_name": name,
                "arch": cur_fn_arch,
                "arch_conflict": bool(cur_fn_arch_conflict),
                "parsed": True,
                "instruction_coverage_truncated": bool(truncated_by_unclosed_comment),
                "counts": counts,
                "total_instructions_including_unknown": tot_seen_insts,
                "instruction_recognition_pct": recog_pct,
                "unknown_opcodes_sample": sorted_unknown_roots[:12],
                "unknown_opcodes_total_distinct": len(sorted_unknown_roots),
                "has_local_mem_access": has_local_mem,
                "register_spill_status": "UNKNOWN_FROM_SASS_ALONE",
                "ldg_vector_128_plus_pct": ldg_vec_pct,
                "ldg_vector_128_plus_pct_raw": ldg_vec_raw,
                "ldg_vector_128_plus_pct_min": ldg_vec_min_pct,
                "ldg_vector_128_plus_pct_min_raw": ldg_vec_min_raw,
                "ldg_vector_128_plus_pct_max": ldg_vec_max_pct,
                "ldg_vector_128_plus_pct_max_raw": ldg_vec_max_raw,
                "stg_vector_128_plus_pct": stg_vec_pct,
                "stg_vector_128_plus_pct_min": stg_vec_min_pct,
                "stg_vector_128_plus_pct_max": stg_vec_max_pct,
                "ldgsts_vector_128_pct_min": async_vec_min_pct,
                "ldgsts_vector_128_pct_max": async_vec_max_pct,
                "has_async_global_loads": has_async_global_loads,
                "has_async_copy_or_tma": has_async_data,
                "has_tensor_core_mma": (
                    True
                    if counts["tensor_core_mma"] > 0
                    else (None if (counts["unknown_opcode_count"] > 0 or counts["rejected_statements"] > 0) else False)
                ),
                "mma_families": sorted(mma_families),
                "static_mufu_to_mma_ratio": static_sfu_ratio,
                "min_registers_from_operands": (max_r + 1) if max_r >= 0 else None,
                "min_uniform_regs_from_operands": (max_ur + 1) if max_ur >= 0 else None,
                "register_count_note": "Lower bound from recognized SASS register operand roles (loads/stores/LDSM/STSM/explicit .64 pairs; ABI, predication, and unrecognized opcodes may allocate more).",
                "findings": k_findings,
            }
        )

    # Strip multiline `/* ... */` comments FIRST while preserving `/*hex*/` prefixes & detecting unclosed EOF comments
    stripped_lines, unclosed_block_comment = _strip_sass_multiline_comments(text)
    if unclosed_block_comment:
        parse_warnings.append("SASS dump ended inside an unclosed /* block comment (possible truncated disassembly); absence claims withheld.")
    in_non_text_section = False
    for line in stripped_lines:
        # Ignore comment-only lines for architecture header detection (e.g. `// comparison: code for sm_80`)
        no_line_cmt = re.sub(r"//.*$", "", line).strip()
        am = _SASS_ARCH_RE.match(no_line_cmt) if no_line_cmt else None
        if am:
            # Real `cuobjdump --dump-sass` emits `.headerflags @"EF_CUDA_SM..."` as a per-function prologue
            # IMMEDIATELY AFTER `Function : <name>` and BEFORE `/*0000*/`. Keep the active function open when
            # `.headerflags` arrives before any function body lines!
            is_fn_prologue_hdrflags = bool(
                am.group(1)
                and cur_has_header
                and not any(re.sub(r"//.*$", "", ln).strip() for ln in cur_lines)
            )
            if not is_fn_prologue_hdrflags:
                _flush()
                cur_name = None
                cur_has_header = False
                cur_hdr_kind = None
                in_unnamed_section = False
                in_non_text_section = False
                cur_lines = []
                if am.group(1):
                    hf_phys_txt = re.sub(r"EF_CUDA_VIRTUAL_SM\s*\([^)]*\)", "", no_line_cmt, flags=re.IGNORECASE)
                    hf_top_raw = [f"sm_{m.lower()}" for m in _SASS_HEADERFLAGS_SM_RE.findall(hf_phys_txt)]
                    if not hf_top_raw:
                        hf_top_raw = [f"sm_{m.lower()}" for m in _SASS_HEADERFLAGS_SM_RE.findall(no_line_cmt)]
                    hf_top = list(dict.fromkeys(hf_top_raw)) or [f"sm_{am.group(1).lower()}"]
                    if len(hf_top) > 1:
                        parse_warnings.append(
                            f"Conflicting multi-arch SASS headerflags {hf_top!r}; architecture marked conflicting."
                        )
                        for _ha in hf_top:
                            if _ha not in detected_arches:
                                detected_arches.append(_ha)
                        enclosing_arch = None
                        enclosing_arch_conflict = True
                        cur_fn_arch = None
                        cur_fn_arch_conflict = True
                    else:
                        _note_arch(hf_top[0])
                elif am.group(2):
                    _note_arch(am.group(2))
                elif am.group(3):
                    _note_arch(am.group(3))
            else:
                # Ignore EF_CUDA_VIRTUAL_SM(EF_CUDA_SMxx) when physical EF_CUDA_SMxx exists (real CUDA cuobjdump emits both).
                hf_phys_txt = re.sub(r"EF_CUDA_VIRTUAL_SM\s*\([^)]*\)", "", no_line_cmt, flags=re.IGNORECASE)
                hf_arches_raw = [f"sm_{m.lower()}" for m in _SASS_HEADERFLAGS_SM_RE.findall(hf_phys_txt)]
                if not hf_arches_raw:
                    hf_arches_raw = [f"sm_{m.lower()}" for m in _SASS_HEADERFLAGS_SM_RE.findall(no_line_cmt)]
                hf_arches = list(dict.fromkeys(hf_arches_raw)) or [f"sm_{am.group(1).lower()}"]
                if len(hf_arches) > 1:
                    parse_warnings.append(
                        f"Conflicting multi-arch SASS prologue headerflags {hf_arches!r} on {cur_name!r}; function arch marked conflicting."
                    )
                    for _ha in hf_arches:
                        if _ha not in detected_arches:
                            detected_arches.append(_ha)
                    cur_fn_arch = None
                    cur_fn_arch_conflict = True
                    continue
                hf_arch = hf_arches[0]
                if cur_fn_arch_conflict:
                    if hf_arch not in detected_arches:
                        detected_arches.append(hf_arch)
                elif cur_fn_arch is None:
                    cur_fn_arch = hf_arch
                    if hf_arch not in detected_arches:
                        detected_arches.append(hf_arch)
                elif cur_fn_arch == hf_arch:
                    pass
                elif cur_fn_arch.startswith(hf_arch) and cur_fn_arch[len(hf_arch) :].isalpha():
                    pass
                elif hf_arch.startswith(cur_fn_arch) and hf_arch[len(cur_fn_arch) :].isalpha():
                    prev_arch = cur_fn_arch
                    cur_fn_arch = hf_arch
                    if (
                        enclosing_arch is None
                        and not any(k.get("arch") == prev_arch for k in kernels)
                        and prev_arch in detected_arches
                    ):
                        detected_arches = list(dict.fromkeys(hf_arch if a == prev_arch else a for a in detected_arches))
                    elif enclosing_arch is None and hf_arch not in detected_arches:
                        detected_arches.append(hf_arch)
                else:
                    parse_warnings.append(
                        f"Conflicting SASS prologue headerflags arch {hf_arch!r} vs enclosing arch {cur_fn_arch!r} on {cur_name!r}; function arch marked conflicting."
                    )
                    if hf_arch not in detected_arches:
                        detected_arches.append(hf_arch)
                    cur_fn_arch = None
                    cur_fn_arch_conflict = True
            continue
        # Match `Function : ...` / `.section .text....` on comment-stripped text so `Function : K // cmt` strips comments
        # Keep `//--- .text.foo` comment headers matching raw `line`.
        hm = _SASS_FUNC_HDR_RE.match(no_line_cmt) if no_line_cmt else None
        if hm is None and line.lstrip().startswith("//"):
            hm = _SASS_FUNC_HDR_RE.match(line)
        if hm:
            matched_nm = next((g.strip() for g in hm.groups() if g and g.strip()), None)
            new_hdr_kind = "function" if hm.group(1) is not None else "section_meta"
            # Collapse duplicate metadata header ONLY when a `.section`/`//---` preamble precedes `Function : name` (never two distinct `Function : A` headers! Kills R8 P2-06!)
            if (
                cur_has_header
                and cur_hdr_kind == "section_meta"
                and matched_nm
                and matched_nm == cur_name
                and not any(re.sub(r"//.*$", "", ln).strip() for ln in cur_lines)
            ):
                cur_hdr_kind = new_hdr_kind
                continue
            # Always flush the preceding function BEFORE validating the new header so unnamed regions NEVER leak backward!
            _flush()
            cur_name = None
            cur_fn_arch = enclosing_arch
            cur_fn_arch_conflict = enclosing_arch_conflict
            cur_has_header = False
            cur_hdr_kind = None
            cur_lines = []
            in_non_text_section = False
            if not matched_nm:
                in_unnamed_section = True
                parse_warnings.append("Encountered empty SASS Function header; preceding kernel flushed and unnamed region quarantined.")
                continue
            in_unnamed_section = False
            cur_name = matched_nm
            cur_has_header = True
            cur_hdr_kind = new_hdr_kind
        elif no_line_cmt and re.match(r"^\.section\b", no_line_cmt, re.IGNORECASE):
            # Any non-`.text` `.section` directive (e.g. `.section .data.constants`) MUST terminate the active function
            _flush()
            cur_name = None
            cur_fn_arch = enclosing_arch
            cur_fn_arch_conflict = enclosing_arch_conflict
            cur_has_header = False
            cur_hdr_kind = None
            cur_lines = []
            in_unnamed_section = False
            in_non_text_section = True
        else:
            if in_non_text_section:
                continue
            if in_unnamed_section:
                q_stmts = _iter_sass_statements(line)
                if q_stmts:
                    empty_hdr_quarantined_statements += len(q_stmts)
                else:
                    # Also count unterminated address-less SASS lines in quarantined unnamed regions
                    rem_q = re.sub(r"//.*$", "", line).strip().lstrip("{").rstrip("}").strip()
                    if rem_q and not rem_q.startswith(".") and not rem_q.endswith(":") and not re.match(r"^[-=.*]+$", rem_q) and not re.match(r"^[a-z][a-z0-9_ ]*\s*=", rem_q):
                        empty_hdr_quarantined_statements += 1
            else:
                cur_lines.append(line)
    if unclosed_block_comment and cur_name is None and not cur_lines:
        empty_hdr_quarantined_statements += 1
    _flush(truncated_by_unclosed_comment=unclosed_block_comment)

    quarantined_unnamed_statements = empty_hdr_quarantined_statements + anon_preamble_quarantined_statements
    def _arch_refined_from(sub_a: str, base_a: str) -> bool:
        sa, ba = sub_a.strip().lower(), base_a.strip().lower()
        return sa == ba or (sa.startswith(ba) and sa[len(ba) :].isalpha())

    for _k_arch_chk in kernels:
        _ka_val = _k_arch_chk.get("arch")
        if isinstance(_ka_val, str) and _ka_val and not any(_arch_refined_from(_ka_val, da) for da in detected_arches):
            detected_arches.append(_ka_val)
    if kernels and anon_unknown_opcode_count == 0 and anon_preamble_quarantined_statements == 0:
        _used_k_arches: list[str] = [a for k in kernels if isinstance(a := k.get("arch"), str) and a]
        _used_k_arch_set = set(_used_k_arches)
        _next_da: list[str] = []
        for da in detected_arches:
            if da not in _used_k_arch_set:
                _ref_subs = list(dict.fromkeys(ka for ka in _used_k_arches if _arch_refined_from(ka, da) and ka != da))
                if _ref_subs:
                    for rs in _ref_subs:
                        if rs not in _next_da:
                            _next_da.append(rs)
                    continue
            if da not in _next_da:
                _next_da.append(da)
        detected_arches = _next_da
    if empty_hdr_quarantined_statements > 0:
        parse_warnings.append(
            f"Quarantined {empty_hdr_quarantined_statements} SASS statement(s) following an empty Function header."
        )
    if anon_preamble_quarantined_statements > 0:
        parse_warnings.append(
            f"Quarantined {anon_preamble_quarantined_statements} SASS statement(s) in an anonymous preamble/unparsed unnamed region."
        )

    tot_inst_all = sum(k["counts"]["total_instructions"] for k in kernels)
    tot_unk_all = sum(k["counts"]["unknown_opcode_count"] for k in kernels) + anon_unknown_opcode_count
    tot_rej_all = sum(k["counts"]["rejected_statements"] for k in kernels) + anon_rejected_statements
    tot_rej_unclass_all = sum(k["counts"].get("rejected_unclassified_statements", 0) for k in kernels) + anon_rejected_unclassified_statements
    # Include empty-Function quarantined statements AND no-context anonymous accepted statements ONCE in recognition denominator without double-counting
    tot_seen_all = tot_inst_all + tot_unk_all + tot_rej_all + empty_hdr_quarantined_statements + anon_accepted_no_ctx_statements
    agg_recog_pct = round(100.0 * tot_inst_all / float(tot_seen_all), 2) if tot_seen_all > 0 else 0.0
    distinct_base_arches = {re.sub(r"[a-z]+$", "", a.strip().lower()) for a in detected_arches}
    any_sass_arch_conflict = any(k.get("arch_conflict") is True for k in kernels)

    parsed_kernels = [k for k in kernels if k.get("parsed", True)]
    if not parsed_kernels:
        # Preserve discovered unparsed named blocks & aggregate recognition denominators!
        return _sanitize_json(
            {
                "status": "parse_error",
                "evidence": "UNPARSED",
                "source_path": src_path,
                "detected_arch": (detected_arches[0] if (len(detected_arches) == 1 and not any_sass_arch_conflict) else None),
                "detected_arches": detected_arches,
                "architecture_conflict": any_sass_arch_conflict,
                "multi_arch_fatbin": len(distinct_base_arches) > 1 or any_sass_arch_conflict,
                "n_kernels": len(kernels),
                "n_kernels_discovered": len(kernels),
                "n_kernels_parsed": 0,
                "n_unparsed_kernels": len(kernels),
                "quarantined_unnamed_statements": quarantined_unnamed_statements,
                "instruction_coverage_truncated": bool(unclosed_block_comment),
                "aggregate_total_instructions": tot_inst_all,
                "aggregate_unknown_opcode_count": tot_unk_all,
                "aggregate_rejected_statements": tot_rej_all,
                "aggregate_rejected_unclassified_statements": tot_rej_unclass_all,
                "aggregate_instruction_recognition_pct": agg_recog_pct,
                "any_local_mem_access": None,
                "register_spill_status": "UNKNOWN_FROM_SASS_ALONE",
                "total_stl_local_stores": 0,
                "total_ldl_local_loads": 0,
                "aggregate_ldg_vector_128_plus_pct": None,
                "aggregate_ldg_vector_128_plus_pct_min": None,
                "aggregate_ldg_vector_128_plus_pct_max": None,
                "any_tensor_core_mma": None,
                "any_async_global_loads": None,
                "any_async_copy_or_tma": None,
                "kernels": kernels,
                "findings": [],
                "high_severity_count": 0,
                "warnings": parse_warnings + ["No valid NVIDIA SASS instructions found (expected cuobjdump --dump-sass or nvdisasm output)."],
            }
        )

    all_findings = [f for k in kernels for f in k["findings"]]
    has_unparsed_k = len(parsed_kernels) < len(kernels)

    def _agg_tri_bool(field: str) -> bool | None:
        if any(k.get(field) is True for k in kernels):
            return True
        if has_unparsed_k or quarantined_unnamed_statements > 0 or unclosed_block_comment or any(k.get(field) is None for k in kernels):
            return None
        return False

    tot_ldg_all = sum(k["counts"]["ldg_total"] for k in kernels)
    tot_ldg_rej = sum(k["counts"].get("rejected_ldg_statements", 0) for k in kernels) + anon_rejected_ldg_statements
    tot_ldg_known = sum(k["counts"]["ldg_total"] - k["counts"]["ldg_unknown_width"] for k in kernels)
    tot_ldg_unk = sum(k["counts"]["ldg_unknown_width"] for k in kernels)
    tot_ldg_vec = sum(k["counts"]["ldg_128b"] + k["counts"]["ldg_256b"] for k in kernels)
    quar_extra = empty_hdr_quarantined_statements + max(
        0,
        anon_preamble_quarantined_statements
        - (anon_rejected_ldg_statements + anon_rejected_unclassified_statements + anon_unknown_opcode_count),
    )
    tot_ldg_eff = tot_ldg_all + tot_ldg_rej + tot_rej_unclass_all + tot_unk_all + quar_extra
    tot_ldg_unk_eff = tot_ldg_unk + tot_ldg_rej + tot_rej_unclass_all + tot_unk_all + quar_extra
    warnings: list[str] = list(parse_warnings)
    if len(distinct_base_arches) > 1:
        warnings.append(f"Multi-architecture fatbin detected ({', '.join(detected_arches)}); per-kernel `arch` tags preserve variant identity.")
    if dev_obj is not None and detected_arches:
        cap = get_arch_capability(dev_obj)
        norm_dev = _norm_arch_exact(cap.arch)
        if not any(_norm_arch_exact(a) == norm_dev for a in detected_arches):
            warnings.append(f"SASS target arch(es) {detected_arches} differ from device model {cap.arch}.")

    return _sanitize_json(
        {
            "status": "ok",
            "evidence": "COMPILED",
            "source_path": src_path,
            "detected_arch": (detected_arches[0] if (len(detected_arches) == 1 and not any_sass_arch_conflict) else None),
            "detected_arches": detected_arches,
            "architecture_conflict": any_sass_arch_conflict,
            "multi_arch_fatbin": len(distinct_base_arches) > 1 or any_sass_arch_conflict,
            "n_kernels": len(kernels),
            "n_kernels_discovered": len(kernels),
            "n_kernels_parsed": len(parsed_kernels),
            "n_unparsed_kernels": len(kernels) - len(parsed_kernels),
            "quarantined_unnamed_statements": quarantined_unnamed_statements,
            "instruction_coverage_truncated": bool(unclosed_block_comment),
            "aggregate_total_instructions": tot_inst_all,
            "aggregate_unknown_opcode_count": tot_unk_all,
            "aggregate_rejected_statements": tot_rej_all,
            "aggregate_rejected_unclassified_statements": tot_rej_unclass_all,
            "aggregate_instruction_recognition_pct": agg_recog_pct,
            "any_local_mem_access": _agg_tri_bool("has_local_mem_access"),
            "register_spill_status": "UNKNOWN_FROM_SASS_ALONE",
            "total_stl_local_stores": sum(k["counts"]["stl_local_stores"] for k in kernels),
            "total_ldl_local_loads": sum(k["counts"]["ldl_local_loads"] for k in kernels),
            "aggregate_ldg_vector_128_plus_pct": round(100.0 * tot_ldg_vec / tot_ldg_known, 2) if tot_ldg_known > 0 else None,
            "aggregate_ldg_vector_128_plus_pct_min": 0.0 if unclosed_block_comment else (round(100.0 * tot_ldg_vec / tot_ldg_eff, 2) if tot_ldg_eff > 0 else None),
            "aggregate_ldg_vector_128_plus_pct_max": 100.0 if unclosed_block_comment else (round(100.0 * (tot_ldg_vec + tot_ldg_unk_eff) / tot_ldg_eff, 2) if tot_ldg_eff > 0 else None),
            "any_tensor_core_mma": _agg_tri_bool("has_tensor_core_mma"),
            "any_async_global_loads": _agg_tri_bool("has_async_global_loads"),
            "any_async_copy_or_tma": _agg_tri_bool("has_async_copy_or_tma"),
            "kernels": kernels,
            "findings": all_findings,
            "high_severity_count": sum(1 for f in all_findings if f["severity"] == "high"),
            "warnings": warnings,
        }
    )
