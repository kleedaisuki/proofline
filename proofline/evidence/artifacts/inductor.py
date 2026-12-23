"""Group TorchInductor and Triton artifacts by kernel and compilation identity."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from proofline.evidence.inductor.extraction import Definitions, collect_definitions
from proofline.evidence.inductor.inspection import inspect_definitions
from proofline.hardware.devices import GPU, parse_device_spec

from .cache_validation import (
    _derive_cache_variant_spill_status,
)
from .policy import ScanBudget, scan_budget
from .sass import (
    parse_sass_dump,
)
from .source_map import source_records
from .triton_metadata import (
    _artifact_stem,
    _is_within_root,
    _normalize_ptxas_kernel_entry,
    _parse_triton_meta_json,
)
from .values import (
    _fmt_val_safe,
    _sanitize_json,
)
from .variants import VariantIndex


def inspect_inductor_cache(
    cache_dir: str | Path,
    *,
    device: GPU | str | None = None,
    max_ptx_audits: int | None = None,
    max_cubin_disassemblies: int | None = None,
    disassemble_cubin: bool = False,
) -> dict[str, Any]:
    """Scan a TorchInductor debug dir / `.triton/cache` tree with strict compilation-identity & provenance isolation."""
    budget: ScanBudget = scan_budget()
    if max_ptx_audits is None:
        max_ptx_audits = budget.max_ptx_audits
    if max_cubin_disassemblies is None:
        max_cubin_disassemblies = budget.max_cubin_disassemblies
    if isinstance(max_ptx_audits, bool) or not isinstance(max_ptx_audits, int) or max_ptx_audits < 0:
        raise ValueError(f"max_ptx_audits must be an integer >= 0, got {max_ptx_audits!r}")
    if isinstance(max_cubin_disassemblies, bool) or not isinstance(max_cubin_disassemblies, int) or max_cubin_disassemblies < 0:
        raise ValueError(f"max_cubin_disassemblies must be an integer >= 0, got {max_cubin_disassemblies!r}")
    if not isinstance(disassemble_cubin, bool):
        raise ValueError(f"disassemble_cubin must be a bool, got {disassemble_cubin!r}")
    root = Path(cache_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Inductor / Triton cache directory not found: {root}")
    root_resolved = root.resolve()

    if isinstance(device, str):
        dev_obj, _ = parse_device_spec(device)
    else:
        dev_obj = device

    from proofline.evidence.ptx_perf import (
        audit_ptx_performance,
        parse_ptxas_log,
    )

    output_code_files: list[Path] = []
    triton_jsons: list[dict[str, Any]] = []
    ptx_files: list[Path] = []
    sass_files: list[Path] = []
    cubin_files: list[Path] = []
    ptxas_files: list[Path] = []

    warnings: list[str] = []
    parse_errors: list[str] = []
    walk_errors = 0
    files_discovered = 0
    files_examined = 0
    files_skipped = 0
    dirs_skipped = 0
    files_failed = 0
    files_parsed = 0
    source_parse_failures = 0
    embedded_source_parse_failures = 0
    source_size_truncated = False
    scan_truncated = False
    max_scan: int = budget.max_files
    max_py_scan_bytes: int = budget.max_source_bytes

    # Allow parenthesized decorators AND inline `# comments\n` across line breaks (`@(triton\n # cmt\n .jit)`) so regex pre-filter never drops AST-supported Triton entrypoints
    _ws_cmt = r"(?:\s+|#[^\n]*\n)*"
    _ws_rp_cmt = r"(?:[\s)]+|#[^\n]*\n)*"
    _ws_lp_cmt = r"(?:[\s(]+|#[^\n]*\n)*"
    _PY_TRITON_MARKER_RE = re.compile(
        rf"(?:\basync_compile{_ws_rp_cmt}\.{_ws_cmt}triton\b|"
        rf"@{_ws_lp_cmt}(?:(?:triton{_ws_rp_cmt}(?:\.{_ws_cmt}runtime{_ws_rp_cmt}(?:\.{_ws_cmt}(?:jit|autotuner))?)?|tl|triton_heuristics|inductor_heuristics|"
        rf"torch{_ws_rp_cmt}\.{_ws_cmt}_inductor(?:{_ws_rp_cmt}\.{_ws_cmt}runtime)?{_ws_rp_cmt}\.{_ws_cmt}triton_heuristics){_ws_rp_cmt}\.{_ws_cmt})?"
        r"(?:jit|autotune|heuristics|pointwise|reduction|persistent_reduction|cooperative_reduction|"
        r"template|foreach|grid|user_autotune|split_scan)\b|"
        r"\btriton_helpers\b)"
    )

    def _on_walk_error(exc: OSError) -> None:
        nonlocal walk_errors
        walk_errors += 1
        parse_errors.append(f"directory unreadable: {exc}")

    for dirpath, dirnames, filenames in os.walk(root_resolved, followlinks=False, onerror=_on_walk_error):
        dirnames.sort()
        non_sym_dirs = []
        for d in dirnames:
            if (Path(dirpath) / d).is_symlink():
                dirs_skipped += 1
            else:
                non_sym_dirs.append(d)
        dirnames[:] = non_sym_dirs
        for fn in sorted(filenames):
            if files_discovered >= max_scan:
                scan_truncated = True
                break
            files_discovered += 1
            fp = Path(dirpath) / fn
            if not _is_within_root(fp, root_resolved):
                files_skipped += 1
                continue
            files_examined += 1
            low = fn.lower()
            if low == "output_code.py" or (low.endswith(".py") and low not in ("fx_graph_transformed.py", "fx_graph_readable.py")):
                try:
                    fsize = fp.stat().st_size
                    if fsize > max_py_scan_bytes:
                        source_size_truncated = True
                        files_skipped += 1
                        warnings.append(f"Python file {fp.name} exceeds {max_py_scan_bytes} bytes scan cap; source inspection incomplete.")
                        continue
                    py_probe = fp.read_text(encoding="utf-8", errors="replace")
                except OSError as exc:
                    files_failed += 1
                    source_parse_failures += 1
                    parse_errors.append(f"read failed {fp.name}: {exc}")
                    continue
                if low == "output_code.py" or _PY_TRITON_MARKER_RE.search(re.sub(r"\\\r?\n[ \t]*", "", py_probe)):
                    output_code_files.append(fp)
            elif low.endswith(".json"):
                meta, err = _parse_triton_meta_json(fp)
                if err:
                    files_failed += 1
                    parse_errors.append(err)
                elif meta is not None:
                    triton_jsons.append(meta)
                    files_parsed += 1
            elif low.endswith(".ptx"):
                ptx_files.append(fp)
            elif low.endswith((".sass", ".asm")):
                sass_files.append(fp)
            elif low.endswith(".cubin"):
                cubin_files.append(fp)
            elif "ptxas" in low and low.endswith((".log", ".txt")):
                ptxas_files.append(fp)
        if scan_truncated:
            break

    index: VariantIndex = VariantIndex(warnings)
    any_metadata_conflict: bool = False

    def _rel_dir(p: Path) -> str:
        try:
            r = p.parent.resolve().relative_to(root_resolved)
            return str(r) if str(r) != "." else ""
        except Exception:
            return str(p.parent)

    # 1. Inductor output_code.py AST + per-(file, def) PyTorch source provenance (ZERO cross-file merging in same dir!)
    source_defs_by_symbol: dict[str, list[dict[str, Any]]] = {}
    output_code_truncated = len(output_code_files) > budget.max_source_files
    if output_code_truncated:
        files_skipped += len(output_code_files) - budget.max_source_files
    for pyf in output_code_files[:budget.max_source_files]:
        try:
            py_txt = pyf.read_text(encoding="utf-8", errors="replace")
            definitions: Definitions = collect_definitions(py_txt)
            smap_records: list[dict[str, Any]] = source_records(definitions)
            ast_rep: dict[str, Any] = inspect_definitions(
                definitions, device=dev_obj, src_label="<inline>", files_found=[], has_content=bool(py_txt.strip()),
            )
            if ast_rep.get("parse_error"):
                files_failed += 1
                source_parse_failures += 1
                parse_errors.append(f"{pyf.name}: {ast_rep['parse_error']}")
                continue
            all_emb_errs = list(dict.fromkeys(definitions.embedded_parse_errors))
            if all_emb_errs:
                files_failed += 1
                embedded_source_parse_failures += len(all_emb_errs)
                for ee in all_emb_errs:
                    parse_errors.append(f"{pyf.name}: {ee}")
            else:
                files_parsed += 1

            rdir = _rel_dir(pyf)
            py_stem = _artifact_stem(pyf)
            # Index source notes STRICTLY for this single file (never merging with sibling `.py` files!)
            file_notes_by_name: dict[str, list[dict[str, Any]]] = {}
            for srec in smap_records:
                for kn in srec["kernel_names"]:
                    entry = {
                        "file": str(pyf),
                        "rdir": rdir,
                        "origin": srec["origin"],
                        "notes": list(srec["notes"]),
                        "truncated": bool(srec["notes_truncated"]),
                    }
                    file_notes_by_name.setdefault(kn, []).append(entry)
                    source_defs_by_symbol.setdefault(kn, []).append(entry)

            seen_in_file: set[tuple[str, str]] = set()
            for kd in ast_rep.get("kernels") or []:
                kname = str(kd.get("kernel") or kd.get("name") or "").strip()
                if not kname:
                    continue
                kd_orig = str(kd.get("origin") or "")
                seen_in_file.add((kname, kd_orig))
                # Always isolate distinct `.py` definitions (force_new when another file already registered this name)
                existing_ast_for_name: bool = index.has_ast(rdir, kname)
                v = index.claim(
                    rdir,
                    None,
                    kname,
                    "inductor_ast",
                    artifact_stem=py_stem,
                    artifact_path=str(pyf),
                    force_new=existing_ast_for_name,
                )
                v["inductor_ast"] = {**kd, "output_code_path": str(pyf)}
                # Match notes strictly from THIS file by EXACT definition origin; record terminal mismatch state so
                # later same-dir/tree provenance fallback NEVER re-attaches mismatched notes!
                f_defs = file_notes_by_name.get(kname, [])
                chosen_def = next((d for d in f_defs if d["origin"] == kd_orig), None)
                if chosen_def is None and not kd_orig and len(f_defs) == 1:
                    chosen_def = f_defs[0]
                if chosen_def is not None:
                    if chosen_def["notes"]:
                        v["pytorch_source_lines"] = list(chosen_def["notes"])
                        v["source_notes_truncated"] = bool(chosen_def["truncated"])
                        v["source_provenance_file"] = chosen_def["file"]
                        v["source_provenance_scope"] = "same_file_definition"
                    else:
                        v["source_provenance_file"] = chosen_def["file"]
                        v["source_provenance_scope"] = "same_file_definition_no_notes"
                elif kd_orig and f_defs:
                    v["source_provenance_file"] = str(pyf)
                    v["source_provenance_scope"] = "origin_mismatch_unmatched"
                elif len(f_defs) > 1:
                    v["source_provenance_file"] = str(pyf)
                    v["source_provenance_scope"] = "ambiguous_multiple_definitions_same_file"

            for srec in smap_records:
                srec_orig = str(srec.get("origin") or "")
                for kn in srec["kernel_names"]:
                    if (kn, srec_orig) not in seen_in_file and srec["notes"]:
                        seen_in_file.add((kn, srec_orig))
                        v = index.claim(
                            rdir,
                            None,
                            kn,
                            "inductor_ast",
                            artifact_stem=py_stem,
                            artifact_path=str(pyf),
                            force_new=True,
                        )
                        v["pytorch_source_lines"] = list(srec["notes"])
                        v["source_notes_truncated"] = bool(srec["notes_truncated"])
                        v["source_provenance_file"] = str(pyf)
                        v["source_provenance_scope"] = "same_file_definition"
        except Exception as exc:
            files_failed += 1
            source_parse_failures += 1
            parse_errors.append(f"output_code parse failed {pyf.name}: {exc}")

    # 2. Triton metadata JSONs (each JSON carries compilation hash / file stem; NEVER cross-spliced!)
    for m in triton_jsons:
        jp = Path(m["json_path"])
        rdir = _rel_dir(jp)
        v = index.claim(
            rdir,
            m.get("arch"),
            m["kernel_name"],
            "triton_metadata",
            comp_hash=m.get("compilation_hash"),
            artifact_stem=_artifact_stem(jp),
            artifact_path=str(jp),
            regs_hint=m.get("compiled_regs"),
        )
        v["triton_metadata"] = m
        v["compiled_regs"] = m.get("compiled_regs")
        v["compiled_shared_bytes"] = m.get("compiled_shared_bytes")
        v["triton_n_spills"] = m.get("triton_n_spills")

    # 3. PTX files (bounded; per-kernel finding filtering + stem-aware linking)
    # Track non-Python artifact audit caps separately from Python source/dir-walk completeness
    dir_walk_and_source_files_skipped = files_skipped
    ptx_truncated = len(ptx_files) > max_ptx_audits
    if ptx_truncated:
        files_skipped += len(ptx_files) - max_ptx_audits
    for pf in ptx_files[:max_ptx_audits]:
        try:
            ptx_rep = audit_ptx_performance(pf, device=dev_obj)
        except Exception as exc:
            files_failed += 1
            parse_errors.append(f"PTX audit failed {pf.name}: {exc}")
            continue
        valid_ks = [str(k.get("kernel") or k.get("name")) for k in (ptx_rep.get("kernels") or []) if k.get("kernel") or k.get("name")]
        if not valid_ks or ptx_rep.get("status") == "parse_error":
            files_failed += 1
            parse_errors.append(f"PTX contained 0 valid entry kernels: {pf.name}")
            continue
        ptx_perrs = [str(e) for e in (ptx_rep.get("parse_errors") or []) if str(e).strip()]
        if ptx_perrs or ptx_rep.get("status") == "partial":
            files_failed += 1
            if ptx_perrs:
                for pe in ptx_perrs[:4]:
                    parse_errors.append(f"PTX partial parse in {pf.name}: {pe}")
            else:
                parse_errors.append(f"PTX partial parse in {pf.name}")
        else:
            files_parsed += 1
        rdir = _rel_dir(pf)
        all_ptx_findings = ptx_rep.get("findings") or []
        t_arch = ptx_rep.get("module_ptx_target") or ptx_rep.get("target_arch")
        if t_arch == "UNKNOWN":
            t_arch = None
        for nm in valid_ks:
            k_find = [f for f in all_ptx_findings if (not isinstance(f, dict)) or f.get("kernel") in (nm, None, "<file>")]
            v = index.claim(
                rdir,
                t_arch,
                nm,
                "ptx_audit",
                artifact_stem=_artifact_stem(pf),
                artifact_path=str(pf),
            )
            v["ptx_audit"] = {
                "scope": "kernel" if len(valid_ks) == 1 else "file_filtered_by_kernel",
                "ptx_path": str(pf),
                "target_arch": t_arch,
                "module_ptx_target": ptx_rep.get("module_ptx_target"),
                "n_findings": len(k_find),
                "high_severity_count": sum(1 for f in k_find if isinstance(f, dict) and f.get("severity") == "high"),
                "findings": k_find[:6],
            }

    # 4. SASS files (preserves multi-arch fatbin variants via `sk["arch"]` + stem-aware linking!)
    sass_truncated = len(sass_files) > budget.max_sass_files
    # Exceeding the SASS audit file cap MUST mark `sass_inspection_incomplete=True`
    sass_inspection_incomplete = bool(sass_truncated)
    if sass_truncated:
        files_skipped += len(sass_files) - budget.max_sass_files
    for sf in sass_files[:budget.max_sass_files]:
        try:
            s_rep = parse_sass_dump(sf, device=dev_obj)
        except Exception as exc:
            files_failed += 1
            sass_inspection_incomplete = True
            parse_errors.append(f"SASS parse failed {sf.name}: {exc}")
            continue
        if s_rep.get("status") != "ok":
            files_failed += 1
            sass_inspection_incomplete = True
            parse_errors.append(f"SASS unparsed: {sf.name}")
            continue
        # Propagate SASS-level truncation, quarantined unnamed statements, & warnings into cache completeness
        sf_trunc = bool(s_rep.get("instruction_coverage_truncated") is True)
        sf_quar = int(s_rep.get("quarantined_unnamed_statements") or 0)
        if sf_trunc or sf_quar > 0:
            sass_inspection_incomplete = True
        for sw in (s_rep.get("warnings") or []):
            if isinstance(sw, str) and sw.strip():
                warnings.append(f"{sf.name}: {sw.strip()}")
        rdir = _rel_dir(sf)
        sf_had_unparsed_block = False
        for sk in s_rep.get("kernels") or []:
            v = index.claim(
                rdir,
                sk.get("arch"),
                sk["kernel_name"],
                "sass_audit",
                artifact_stem=_artifact_stem(sf),
                artifact_path=str(sf),
            )
            v["sass_audit"] = {**sk, "sass_path": str(sf)}
            if sk.get("arch_conflict") is True:
                v["compiler_metadata_conflict"] = True
                any_metadata_conflict = True
                sass_inspection_incomplete = True
            if sk.get("instruction_coverage_truncated") is True:
                sass_inspection_incomplete = True
            sk_cnts = sk.get("counts") or {}
            if int(sk_cnts.get("unknown_opcode_count") or 0) > 0 or int(sk_cnts.get("rejected_statements") or 0) > 0:
                sass_inspection_incomplete = True
            if sk.get("parsed") is False:
                v["attachment_ambiguous"] = True
                index.ambiguous = True
                sass_inspection_incomplete = True
                sf_had_unparsed_block = True
            else:
                v["sass_local_mem_ops"] = (
                    None
                    if sk.get("has_local_mem_access") is None
                    else int(sk["counts"]["ldl_local_loads"] + sk["counts"]["stl_local_stores"])
                )
        if sf_had_unparsed_block:
            # Record file-level failure ONCE per `.sass` file (not per kernel! Kills R6 P2-09)
            files_failed += 1
        else:
            files_parsed += 1

    # 5. Optional cubin disassembly (strict completeness tracking!)
    cubin_truncated = False
    cubin_disassembly_incomplete = False
    cubins_parsed_ok = 0
    if disassemble_cubin and cubin_files:
        cuobj = shutil.which("cuobjdump")
        if cuobj is None:
            cubin_disassembly_incomplete = True
            sass_inspection_incomplete = True
            files_skipped += len(cubin_files)
            warnings.append("disassemble_cubin=True requested, but `cuobjdump` was not found on PATH.")
        elif max_cubin_disassemblies == 0:
            cubin_truncated = True
            cubin_disassembly_incomplete = True
            sass_inspection_incomplete = True
            files_skipped += len(cubin_files)
            warnings.append("disassemble_cubin=True with max_cubin_disassemblies=0 skipped all cubin files.")
        else:
            cubin_truncated = len(cubin_files) > max_cubin_disassemblies
            if cubin_truncated:
                cubin_disassembly_incomplete = True
                sass_inspection_incomplete = True
                files_skipped += len(cubin_files) - max_cubin_disassemblies
            for cf in cubin_files[:max_cubin_disassemblies]:
                try:
                    proc = subprocess.run(
                        [cuobj, "--dump-sass", str(cf)],
                        capture_output=True,
                        text=True,
                        timeout=budget.cuobjdump_timeout_s,
                        check=False,
                    )
                    if proc.returncode == 0 and proc.stdout.strip():
                        s_rep = parse_sass_dump(proc.stdout, device=dev_obj)
                        if s_rep.get("status") == "ok":
                            cf_sass_trunc = bool(
                                s_rep.get("instruction_coverage_truncated") is True
                                or int(s_rep.get("quarantined_unnamed_statements") or 0) > 0
                            )
                            if cf_sass_trunc:
                                sass_inspection_incomplete = True
                            for sw in (s_rep.get("warnings") or []):
                                if isinstance(sw, str) and sw.strip():
                                    warnings.append(f"{cf.name}: {sw.strip()}")
                            rdir = _rel_dir(cf)
                            cf_had_unparsed_block = False
                            for sk in s_rep.get("kernels") or []:
                                v = index.claim(
                                    rdir,
                                    sk.get("arch"),
                                    sk["kernel_name"],
                                    "sass_audit",
                                    artifact_stem=_artifact_stem(cf),
                                    artifact_path=str(cf),
                                )
                                v["sass_audit"] = {**sk, "cubin_path": str(cf)}
                                if sk.get("arch_conflict") is True:
                                    v["compiler_metadata_conflict"] = True
                                    any_metadata_conflict = True
                                    sass_inspection_incomplete = True
                                sk_cnts_cb = sk.get("counts") or {}
                                if int(sk_cnts_cb.get("unknown_opcode_count") or 0) > 0 or int(sk_cnts_cb.get("rejected_statements") or 0) > 0:
                                    sass_inspection_incomplete = True
                                    cubin_disassembly_incomplete = True
                                if sk.get("instruction_coverage_truncated") is True:
                                    sass_inspection_incomplete = True
                                    cf_sass_trunc = True
                                if sk.get("parsed") is False:
                                    v["attachment_ambiguous"] = True
                                    index.ambiguous = True
                                    cubin_disassembly_incomplete = True
                                    sass_inspection_incomplete = True
                                    cf_had_unparsed_block = True
                                else:
                                    v["sass_local_mem_ops"] = (
                                        None
                                        if sk.get("has_local_mem_access") is None
                                        else int(sk["counts"]["ldl_local_loads"] + sk["counts"]["stl_local_stores"])
                                    )
                            if cf_had_unparsed_block or cf_sass_trunc:
                                cubin_disassembly_incomplete = True
                                files_failed += 1
                            else:
                                files_parsed += 1
                                cubins_parsed_ok += 1
                        else:
                            files_failed += 1
                            cubin_disassembly_incomplete = True
                            sass_inspection_incomplete = True
                            parse_errors.append(f"cuobjdump SASS parse failed on {cf.name}")
                    else:
                        files_failed += 1
                        cubin_disassembly_incomplete = True
                        sass_inspection_incomplete = True
                        parse_errors.append(f"cuobjdump failed ({proc.returncode}) on {cf.name}")
                except Exception as exc:
                    files_failed += 1
                    cubin_disassembly_incomplete = True
                    sass_inspection_incomplete = True
                    parse_errors.append(f"cuobjdump error on {cf.name}: {exc}")

    # 6. ptxas logs (supports canonical `parse_ptxas_log` keys + aliases; stem-verified + contradiction-checked!)
    ptxas_truncated = len(ptxas_files) > budget.max_ptxas_files
    if ptxas_truncated:
        files_skipped += len(ptxas_files) - budget.max_ptxas_files
    for plf in ptxas_files[:budget.max_ptxas_files]:
        try:
            pl_rep = parse_ptxas_log(plf, device=dev_obj)
        except Exception as exc:
            files_failed += 1
            parse_errors.append(f"ptxas log parse failed {plf.name}: {exc}")
            continue
        raw_pks = pl_rep.get("kernels") or []
        norm_pks: list[dict[str, Any]] = []
        had_ptxas_entry_error = False
        # Do NOT filter falsy `parse_errors` elements — match standalone & preparsed ptxas validation
        raw_pl_errs = pl_rep.get("parse_errors")
        has_pl_errs = False
        if raw_pl_errs is not None:
            if not isinstance(raw_pl_errs, list):
                had_ptxas_entry_error = True
                has_pl_errs = True
                parse_errors.append(f"{plf.name}: invalid non-list parse_errors")
            elif len(raw_pl_errs) > 0:
                had_ptxas_entry_error = True
                has_pl_errs = True
                for pe_raw in raw_pl_errs:
                    pe_m = pe_raw.strip() if isinstance(pe_raw, str) and pe_raw.strip() else f"malformed parse_errors entry {_fmt_val_safe(pe_raw)}"
                    parse_errors.append(f"{plf.name}: {pe_m}")
        if pl_rep.get("status") == "partial" or pl_rep.get("evidence") == "PARTIAL":
            had_ptxas_entry_error = True
            if not has_pl_errs:
                parse_errors.append(f"ptxas log partially parsed: {plf.name}")
        for raw_pk in raw_pks:
            npk, nerr = _normalize_ptxas_kernel_entry(raw_pk)
            if nerr:
                had_ptxas_entry_error = True
                parse_errors.append(f"{plf.name}: {nerr}")
            elif npk is not None:
                norm_pks.append(npk)
        if pl_rep.get("status") in ("parse_error", "unparsed", "unavailable") or not norm_pks:
            files_failed += 1
            parse_errors.append(f"ptxas log contained 0 valid kernels: {plf.name}")
            continue
        if had_ptxas_entry_error:
            files_failed += 1
        else:
            files_parsed += 1
        rdir = _rel_dir(plf)
        p_stem = _artifact_stem(plf)
        for pk in norm_pks:
            kn = pk["kernel_name"]
            p_arch = pk.get("arch")
            p_regs = pk.get("registers")
            v = index.claim(
                rdir,
                p_arch,
                kn,
                "ptxas_entry",
                comp_hash=pk.get("compilation_hash"),
                artifact_stem=p_stem,
                artifact_path=str(plf),
                regs_hint=p_regs,
            )
            v["ptxas_entry"] = {**pk, "ptxas_path": str(plf)}
            if p_regs is not None:
                if v["compiled_regs"] is None:
                    v["compiled_regs"] = int(p_regs)
                elif int(v["compiled_regs"]) != int(p_regs):
                    v["compiler_metadata_conflict"] = True
                    any_metadata_conflict = True
                    warnings.append(
                        f"Register count contradiction on {v['variant_id']}: metadata={v['compiled_regs']} vs ptxas={p_regs}."
                    )
            if pk.get("spill_store_bytes") is not None:
                v["ptxas_spill_store_bytes"] = int(pk["spill_store_bytes"])
            if pk.get("spill_load_bytes") is not None:
                v["ptxas_spill_load_bytes"] = int(pk["spill_load_bytes"])

    # Compute source scan completeness separately from non-Python PTX/SASS/cubin/ptxas audit caps
    dir_walk_complete = bool(walk_errors == 0 and not scan_truncated and dir_walk_and_source_files_skipped == 0 and dirs_skipped == 0)
    scan_complete = bool(dir_walk_complete and files_skipped == 0)
    source_inspection_complete = bool(
        dir_walk_complete
        and not output_code_truncated
        and not source_size_truncated
        and source_parse_failures == 0
        and embedded_source_parse_failures == 0
    )

    # Attach source lines to compiled-only variants ONLY when strictly 1 unique `(file, origin)` definition exists!
    any_compiled_evidence = False
    linked_kernels: list[dict[str, Any]] = []
    any_spill_true = False
    all_confirmed_zero_spill = True

    for v in index.ordered():
        kn = v["kernel_name"]
        if not v["pytorch_source_lines"] and v["source_provenance_scope"] is None:
            all_defs = source_defs_by_symbol.get(kn, [])
            same_dir_defs = [d for d in all_defs if d["rdir"] == v["cache_subdir"]]
            if len(same_dir_defs) == 1:
                if same_dir_defs[0]["notes"]:
                    if source_inspection_complete:
                        v["pytorch_source_lines"] = list(same_dir_defs[0]["notes"])
                        v["source_notes_truncated"] = bool(same_dir_defs[0]["truncated"])
                        v["source_provenance_file"] = same_dir_defs[0]["file"]
                        v["source_provenance_scope"] = "unique_same_dir_definition"
                    else:
                        v["source_provenance_scope"] = "unique_among_inspected_definitions"
            elif len(same_dir_defs) > 1:
                v["source_provenance_scope"] = "ambiguous_multiple_definitions_same_dir"
            elif len(all_defs) == 1:
                if all_defs[0]["notes"]:
                    if source_inspection_complete:
                        v["pytorch_source_lines"] = list(all_defs[0]["notes"])
                        v["source_notes_truncated"] = bool(all_defs[0]["truncated"])
                        v["source_provenance_file"] = all_defs[0]["file"]
                        v["source_provenance_scope"] = "unique_tree_definition"
                    else:
                        v["source_provenance_scope"] = "unique_among_inspected_definitions"
            elif len(all_defs) > 1:
                v["source_provenance_scope"] = "ambiguous_multiple_definitions_tree"

        has_valid_pe = isinstance(v["ptxas_entry"], dict) and any(
            v["ptxas_entry"].get(pk_f) is not None
            for pk_f in ("registers", "registers_used", "spill_store_bytes", "spill_stores_bytes", "spill_load_bytes", "spill_loads_bytes", "has_register_spill")
        )
        valid_sass_audit = isinstance(v["sass_audit"], dict) and v["sass_audit"].get("parsed") is not False
        has_compiled = any(
            x is not None
            for x in (
                v["compiled_regs"],
                v["compiled_shared_bytes"],
                v["triton_n_spills"],
                v["ptxas_spill_store_bytes"],
                v["ptxas_spill_load_bytes"],
            )
        ) or has_valid_pe or valid_sass_audit
        if has_compiled:
            any_compiled_evidence = True

        # Share ONE canonical spill status derivation across raw cache inspection & pre-parsed validation
        derived_sp, derived_err = _derive_cache_variant_spill_status(v)
        if derived_err is not None or derived_sp == "CONFLICTING":
            warnings.append(
                f"Spill contradiction on {v['variant_id']}: "
                + (derived_err if derived_err is not None else f"triton_n_spills={v['triton_n_spills']} vs ptxas=({v['ptxas_spill_store_bytes']}B st, {v['ptxas_spill_load_bytes']}B ld).")
            )
            v["compiler_metadata_conflict"] = True
            any_metadata_conflict = True
            v["spill_evidence_status"] = "CONFLICTING"
            all_confirmed_zero_spill = False
        elif derived_sp == "SPILL_DETECTED":
            v["spill_evidence_status"] = "SPILL_DETECTED"
            any_spill_true = True
            all_confirmed_zero_spill = False
        elif derived_sp == "CONFIRMED_ZERO_SPILL":
            v["spill_evidence_status"] = "CONFIRMED_ZERO_SPILL"
        else:
            v["spill_evidence_status"] = "UNVERIFIED"
            all_confirmed_zero_spill = False

        linked_kernels.append(v)

    any_truncated = bool(
        scan_truncated
        or output_code_truncated
        or ptx_truncated
        or sass_truncated
        or cubin_truncated
        or ptxas_truncated
        or source_size_truncated
    )
    uninspected_cubin_count = len(cubin_files) if not disassemble_cubin else max(0, len(cubin_files) - cubins_parsed_ok)
    variant_linking_complete = bool(not index.ambiguous and not any_metadata_conflict)
    all_variants_have_spill_evidence = bool(
        linked_kernels
        and all(v["spill_evidence_status"] in ("CONFIRMED_ZERO_SPILL", "SPILL_DETECTED") for v in linked_kernels)
    )
    # Explicit set of incompleteness reasons so exemption ONLY applies when the sole reason is unrequested cubins
    incomplete_reasons: list[str] = []
    if not scan_complete:
        incomplete_reasons.append("scan_incomplete")
    if any_truncated:
        incomplete_reasons.append("scan_truncated")
    if cubin_disassembly_incomplete:
        incomplete_reasons.append("cubin_disassembly_failed_or_missing_tool")
    elif uninspected_cubin_count > 0 and not disassemble_cubin:
        incomplete_reasons.append("uninspected_cubins_not_requested")
    if files_failed > 0:
        incomplete_reasons.append("files_failed")
    if source_parse_failures > 0:
        incomplete_reasons.append("source_parse_failures")
    if embedded_source_parse_failures > 0:
        incomplete_reasons.append("embedded_source_parse_failures")
    if sass_inspection_incomplete:
        incomplete_reasons.append("sass_inspection_incomplete")
    if not variant_linking_complete:
        incomplete_reasons.append("variant_linking_incomplete")
    if linked_kernels and not all_variants_have_spill_evidence:
        incomplete_reasons.append("variants_missing_spill_evidence")

    sass_inspection_complete = not sass_inspection_incomplete
    # Align producer & validator completeness semantics: incomplete SASS blocks `spill_evidence_complete` so partial caches remain valid and preserve positive spill refutation!
    spill_evidence_complete = bool(
        scan_complete
        and not any_truncated
        and not cubin_disassembly_incomplete
        and uninspected_cubin_count == 0
        and files_failed == 0
        and embedded_source_parse_failures == 0
        and sass_inspection_complete
        and variant_linking_complete
        and all_variants_have_spill_evidence
    )
    coverage_complete = bool(spill_evidence_complete and source_inspection_complete and sass_inspection_complete)

    if any_spill_true:
        any_compiled_spill: bool | None = True
    elif spill_evidence_complete and all_confirmed_zero_spill:
        any_compiled_spill = False
    else:
        any_compiled_spill = None

    if not linked_kernels:
        evidence = "UNPARSED"
        status = "parse_error" if (files_failed > 0 or walk_errors > 0 or embedded_source_parse_failures > 0) else "empty"
    elif any_compiled_evidence:
        evidence = "COMPILED"
        status = "partial" if not coverage_complete else "ok"
    else:
        evidence = "STATIC"
        status = "partial" if not coverage_complete else "ok"

    return _sanitize_json(
        {
            "status": status,
            "evidence": evidence,
            "cache_dir": str(root),
            "device": dev_obj.name if dev_obj is not None else None,
            "scan_telemetry": {
                "files_discovered": files_discovered,
                "files_examined": files_examined,
                "files_parsed": files_parsed,
                "files_skipped": files_skipped,
                "dirs_skipped": dirs_skipped,
                "files_failed": files_failed,
                "source_parse_failures": source_parse_failures,
                "embedded_source_parse_failures": embedded_source_parse_failures,
                "walk_errors": walk_errors,
                "disassemble_cubin_requested": bool(disassemble_cubin),
                "uninspected_cubin_count": uninspected_cubin_count,
                "cubin_disassembly_incomplete": cubin_disassembly_incomplete,
                "scan_truncated": scan_truncated,
                "any_truncated": any_truncated,
                "scan_complete": scan_complete,
                "source_inspection_complete": source_inspection_complete,
                "sass_inspection_complete": sass_inspection_complete,
                "variant_linking_complete": variant_linking_complete,
                "spill_evidence_complete": spill_evidence_complete,
                "coverage_complete": coverage_complete,
                "incomplete_reasons": incomplete_reasons,
            },
            "n_output_code_files": len(output_code_files),
            "n_triton_meta_jsons": len(triton_jsons),
            "n_ptx_files": len(ptx_files),
            "n_sass_files": len(sass_files),
            "n_cubin_files": len(cubin_files),
            "n_ptxas_logs": len(ptxas_files),
            "n_linked_kernels": len(linked_kernels),
            "any_compiled_spill": any_compiled_spill,
            "kernels": linked_kernels,
            "parse_errors": parse_errors[:20],
            "warnings": list(dict.fromkeys(warnings)),
        }
    )
