from __future__ import annotations

from pathlib import Path
from typing import Any

from proofline.evidence.ptx.control_flow import _build_cfg_and_loops, expand_dominance
from proofline.evidence.ptx.instructions import _inline_func_calls, _tokenize_entry_body
from proofline.evidence.ptx.reader import (
    _read_ptx_source,
    _scan_module_toplevel,
    _strip_ptx_comments_keep_lines,
)


def parse_ptx_kernels(ptx_source: str | Path) -> dict[str, Any]:
    """Parse PTX source (raw text or `.ptx` file path) into kernels, functions, CFG, and loops."""
    program: dict[str, Any] = parse_program(ptx_source)
    for kernel in program["kernels"]:
        expand_dominance(kernel["cfg"])
    return program


def parse_program(ptx_source: str | Path) -> dict[str, Any]:
    """Parse with compact dominator trees for internal audit consumers."""
    raw_text, source_path = _read_ptx_source(ptx_source)
    cleaned, lex_errors = _strip_ptx_comments_keep_lines(raw_text)
    mod = _scan_module_toplevel(cleaned)
    all_parse_errors = list(lex_errors) + list(mod["parse_errors"])

    # Pre-tokenize `.func` definitions so direct calls can be inlined cleanly
    func_map: dict[str, dict[str, Any]] = {}
    parsed_funcs: list[dict[str, Any]] = []
    for frec in mod["functions"]:
        if frec["body"] is None:
            f_entry = {
                "name": frec["name"],
                "line": frec["line"],
                "params": frec["params"],
                "is_declaration": True,
                "insns": None,
                "local_shared": [],
                "branchtargets": {},
            }
        else:
            f_insns, f_sh, f_regs, f_bt, f_lex = _tokenize_entry_body(frec["body"], frec["body_start_line"])
            for fe in f_lex:
                all_parse_errors.append({**fe, "kernel": frec["name"]})
            f_entry = {
                "name": frec["name"],
                "line": frec["line"],
                "params": frec["params"],
                "is_declaration": False,
                "insns": f_insns,
                "local_shared": f_sh,
                "regs": f_regs,
                "branchtargets": f_bt,
            }
        func_map[frec["name"]] = f_entry
        parsed_funcs.append({
            "name": frec["name"],
            "line": frec["line"],
            "params": frec["params"],
            "is_declaration": frec["is_declaration"],
            "n_instructions": len(f_entry["insns"]) if f_entry["insns"] is not None else 0,
        })

    kernels: list[dict[str, Any]] = []
    for erec in mod["entries"]:
        insns, local_sh, regs, bt, k_lex = _tokenize_entry_body(erec["body"], erec["body_start_line"])
        for ke in k_lex:
            all_parse_errors.append({**ke, "kernel": erec["name"]})

        # Inline intra-module `.func` calls
        insns, local_sh, bt, opaque_calls = _inline_func_calls(insns, local_sh, bt, func_map)
        cfg = _build_cfg_and_loops(insns, bt)

        kernels.append({
            "name": erec["name"],
            "line": erec["line"],
            "params": erec["params"],
            "maxntid": erec["maxntid"],
            "launch_dims": erec.get("launch_dims"),
            "reqntid": erec.get("reqntid"),
            "req_dims": erec.get("req_dims"),
            "local_shared": local_sh,
            "regs": regs,
            "branchtargets": bt,
            "instructions": insns,
            "opaque_calls": opaque_calls,
            "n_instructions": len(insns),
            "n_blocks": len(cfg["blocks"]),
            "n_loops": len(cfg["loops"]),
            "cfg": cfg,
        })

    return {
        "source_path": source_path,
        "version": mod["version"],
        "target": mod["target"],
        "address_size": mod["address_size"],
        "shared_globals": mod["shared_globals"],
        "functions": parsed_funcs,
        "n_kernels": len(kernels),
        "kernels": kernels,
        "parse_errors": all_parse_errors,
    }
