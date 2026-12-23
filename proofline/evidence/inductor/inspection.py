"""Report static operation counts, launch candidates and kernel performance hints."""
from __future__ import annotations

import ast
import os
from pathlib import Path
from typing import Any

from proofline.config import settings
from proofline.evidence.inductor.decorators import (
    _ALLOWED_TRITON_HEURISTICS_PREFIXES,
    _BLOCK_PARAM_NAMES,
    _LANE_INDEX_NAMES,
    _ast_dotted_name,
    _const_pos_int,
    _extract_decorator_configs,
    _is_allowed_triton_decorator_name,
)
from proofline.evidence.inductor.extraction import (
    Definitions,
    collect_definitions,
)
from proofline.evidence.inductor.reachability import (
    _ast_import_bound_names,
    _ast_scope_range_flags,
    _ast_scope_shadowed_eager,
    _iter_reachable_expr_nodes,
)
from proofline.evidence.inductor.visitor import (
    _iter_kernel_body_nodes,
)
from proofline.evidence.ptx_policy import PTX_AUDIT
from proofline.hardware.devices import GPU, parse_device_spec


def inspect_inductor_kernels(
    source_or_path: str | Path,
    *,
    device: GPU | None = None,
) -> dict[str, Any]:
    """Statically inspect `@triton.jit` definitions in TorchInductor `output_code.py` source.

    Strictly validates Triton decorators or explicit `async_compile.triton` entrypoints via Python AST,
    counts Triton ops via AST traversal (ignoring comments/docstrings and nested defs), preserves
    multiple autotune configs without overwriting, surfaces nested embedded `SyntaxError`s, and tags
    evidence honestly as `STATIC` / `PARTIAL` / `UNPARSED` / `UNAVAILABLE`.
    """
    files_found: list[str] = []
    is_path = isinstance(source_or_path, Path)
    if not is_path and isinstance(source_or_path, str) and "\n" not in source_or_path and "\r" not in source_or_path and "\x00" not in source_or_path:
        try:
            is_path = os.path.exists(source_or_path)
        except OSError:
            is_path = False
    if is_path:
        p = Path(source_or_path)
        if p.is_dir():
            cands = sorted(p.rglob("output_code.py"))
            if not cands:
                raise FileNotFoundError(f"no output_code.py found under {p}")
            files_found = [str(c) for c in cands]
            p = cands[0]
        else:
            files_found = [str(p)]
        text = p.read_text(encoding="utf-8", errors="replace")
        src_label = str(p)
    else:
        text = str(source_or_path)
        src_label = "<inline>"

    return inspect_definitions(
        collect_definitions(text), device=device, src_label=src_label,
        files_found=files_found, has_content=bool(text.strip()),
    )


def inspect_definitions(
    definitions: Definitions,
    *,
    device: GPU | None,
    src_label: str,
    files_found: list[str],
    has_content: bool,
) -> dict[str, Any]:
    """Project launch and instruction facts from already-resolved kernel definitions."""
    dev: GPU = device or parse_device_spec(settings("analysis")["gpu"])[0]
    kernels: list[dict[str, Any]] = []
    parse_error: str | None = definitions.parse_error
    embedded_parse_errors: list[str] = definitions.embedded_parse_errors

    for kernel in definitions.kernels:
        func_node: ast.FunctionDef = kernel.function
        kname: str = func_node.name
        origin_label: str = kernel.origin
        # 1. Extract decorator / autotune configurations cleanly via AST (zero overwrite or silent drop across configs!)
        dec_configs = _extract_decorator_configs(func_node.decorator_list)
        any_unparsed_cfg = any(bool(c.get("unparsed_or_dynamic")) for c in dec_configs)
        warps_cands = sorted({int(c["num_warps"]) for c in dec_configs if c.get("num_warps") is not None})
        stages_cands = sorted({int(c["num_stages"]) for c in dec_configs if c.get("num_stages") is not None})
        all_cfgs_have_warps = bool(dec_configs) and all(c.get("num_warps") is not None for c in dec_configs)
        all_cfgs_have_stages = bool(dec_configs) and all(c.get("num_stages") is not None for c in dec_configs)
        config_ambiguous = bool(len(dec_configs) > 1 or len(warps_cands) > 1 or len(stages_cands) > 1 or any_unparsed_cfg)
        scalar_warps = warps_cands[0] if (len(warps_cands) == 1 and all_cfgs_have_warps and not any_unparsed_cfg) else None
        scalar_stages = stages_cands[0] if (len(stages_cands) == 1 and all_cfgs_have_stages and not any_unparsed_cfg) else None

        # 2. Extract block sizes from function signature defaults, body constant assigns, and unambiguous single config
        blocks: dict[str, int] = {}
        block_candidates: dict[str, set[int]] = {}
        static_block_defaults: set[str] = set()
        for cfg in dec_configs:
            for bk, bv in (cfg.get("blocks") or {}).items():
                block_candidates.setdefault(bk, set()).add(int(bv))
        # Positional + kwonly parameter defaults
        pos_args = list(func_node.args.posonlyargs) + list(func_node.args.args)
        defaults = list(func_node.args.defaults)
        if defaults:
            for arg_n, def_v in zip(pos_args[-len(defaults) :], defaults):
                if arg_n.arg in _BLOCK_PARAM_NAMES:
                    iv = _const_pos_int(def_v)
                    if iv is not None:
                        block_candidates.setdefault(arg_n.arg, set()).add(iv)
                        static_block_defaults.add(arg_n.arg)
        for arg_n, def_v in zip(func_node.args.kwonlyargs, func_node.args.kw_defaults):
            if arg_n.arg in _BLOCK_PARAM_NAMES and def_v is not None:
                iv = _const_pos_int(def_v)
                if iv is not None:
                    block_candidates.setdefault(arg_n.arg, set()).add(iv)
                    static_block_defaults.add(arg_n.arg)

        _mod_allow_rng, _mod_allow_tl_rng = kernel.source.range_flags
        _mod_shadowed_eager = kernel.source.shadowed
        _fn_p_names = {
            a.arg
            for a in (
                list(func_node.args.posonlyargs)
                + list(func_node.args.args)
                + list(func_node.args.kwonlyargs)
                + ([func_node.args.vararg] if func_node.args.vararg else [])
                + ([func_node.args.kwarg] if func_node.args.kwarg else [])
            )
        }
        _fn_rng_ok, _fn_tl_ok = _ast_scope_range_flags(func_node.body, extra_bound_names=_fn_p_names)
        k_allow_rng = bool(_mod_allow_rng and _fn_rng_ok)
        k_allow_tl = bool(_mod_allow_tl_rng and _fn_tl_ok)
        k_shadowed_eager = _mod_shadowed_eager | _ast_scope_shadowed_eager(func_node.body, extra_bound_names=_fn_p_names)
        body_nodes = _iter_kernel_body_nodes(
            func_node,
            allow_builtin_range_in_mod=_mod_allow_rng,
            allow_tl_range_in_mod=_mod_allow_tl_rng,
            shadowed_eager_in_mod=_mod_shadowed_eager,
        )
        dynamic_block_vars: set[str] = set()
        n_loads = 0
        n_stores = 0
        n_atomics = 0
        has_tl_dot = False
        has_rloop = False
        has_strided_lane_idx = False

        def _assigned_target_names(node_t: ast.AST | None) -> set[str]:
            if node_t is None:
                return set()
            if isinstance(node_t, ast.Name):
                return {node_t.id}
            if isinstance(node_t, (ast.Tuple, ast.List)):
                out_n: set[str] = set()
                for el in node_t.elts:
                    out_n |= _assigned_target_names(el)
                return out_n
            if isinstance(node_t, ast.Starred):
                return _assigned_target_names(node_t.value)
            return set()

        for bn, in_cf in body_nodes:
            if isinstance(bn, ast.Assign):
                iv = _const_pos_int(bn.value)
                for tgt in bn.targets:
                    if isinstance(tgt, ast.Name) and tgt.id in _BLOCK_PARAM_NAMES:
                        if iv is not None:
                            block_candidates.setdefault(tgt.id, set()).add(iv)
                            # Conditional assignment preserves candidate but cannot claim deterministic scalar block size (kills R8 P2-12!)
                            if in_cf:
                                dynamic_block_vars.add(tgt.id)
                            else:
                                static_block_defaults.add(tgt.id)
                        else:
                            dynamic_block_vars.add(tgt.id)
                    else:
                        for nm_b in _assigned_target_names(tgt) & _BLOCK_PARAM_NAMES:
                            dynamic_block_vars.add(nm_b)
            elif isinstance(bn, ast.AnnAssign):
                if isinstance(bn.target, ast.Name) and bn.target.id in _BLOCK_PARAM_NAMES:
                    iv = _const_pos_int(bn.value)
                    if iv is not None:
                        block_candidates.setdefault(bn.target.id, set()).add(iv)
                        if in_cf:
                            dynamic_block_vars.add(bn.target.id)
                        else:
                            static_block_defaults.add(bn.target.id)
                    elif bn.value is not None:
                        dynamic_block_vars.add(bn.target.id)
                else:
                    for nm_b in _assigned_target_names(bn.target) & _BLOCK_PARAM_NAMES:
                        dynamic_block_vars.add(nm_b)
            elif isinstance(bn, ast.AugAssign):
                for nm_b in _assigned_target_names(bn.target) & _BLOCK_PARAM_NAMES:
                    dynamic_block_vars.add(nm_b)
            elif isinstance(bn, ast.NamedExpr):
                for nm_b in _assigned_target_names(bn.target) & _BLOCK_PARAM_NAMES:
                    dynamic_block_vars.add(nm_b)
            elif isinstance(bn, (ast.With, ast.AsyncWith)):
                for w_item in bn.items:
                    for nm_b in _assigned_target_names(w_item.optional_vars) & _BLOCK_PARAM_NAMES:
                        dynamic_block_vars.add(nm_b)
            elif isinstance(bn, ast.Delete):
                for d_tgt in bn.targets:
                    for nm_b in _assigned_target_names(d_tgt) & _BLOCK_PARAM_NAMES:
                        dynamic_block_vars.add(nm_b)
            elif isinstance(bn, ast.ExceptHandler):
                if isinstance(bn.name, str) and bn.name in _BLOCK_PARAM_NAMES:
                    dynamic_block_vars.add(bn.name)
            elif hasattr(ast, "MatchAs") and isinstance(bn, ast.MatchAs):
                if isinstance(bn.name, str) and bn.name in _BLOCK_PARAM_NAMES:
                    dynamic_block_vars.add(bn.name)
            elif hasattr(ast, "MatchStar") and isinstance(bn, ast.MatchStar):
                if isinstance(bn.name, str) and bn.name in _BLOCK_PARAM_NAMES:
                    dynamic_block_vars.add(bn.name)
            elif hasattr(ast, "MatchMapping") and isinstance(bn, ast.MatchMapping):
                if isinstance(bn.rest, str) and bn.rest in _BLOCK_PARAM_NAMES:
                    dynamic_block_vars.add(bn.rest)
            elif isinstance(bn, ast.Call):
                cname = _ast_dotted_name(bn.func)
                if cname in ("tl.load", "triton.language.load"):
                    n_loads += 1
                elif cname in ("tl.store", "triton.language.store"):
                    n_stores += 1
                elif cname.startswith("tl.atomic_") or cname.startswith("triton.language.atomic_"):
                    n_atomics += 1
                elif cname in ("tl.dot", "triton.language.dot"):
                    has_tl_dot = True
            elif isinstance(bn, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if bn.name in _BLOCK_PARAM_NAMES:
                    dynamic_block_vars.add(bn.name)
                    static_block_defaults.discard(bn.name)
            elif isinstance(bn, (ast.Import, ast.ImportFrom)):
                imp_names, is_star = _ast_import_bound_names(bn)
                if is_star:
                    dynamic_block_vars.update(_BLOCK_PARAM_NAMES)
                    static_block_defaults.clear()
                else:
                    for nm_b in imp_names & _BLOCK_PARAM_NAMES:
                        dynamic_block_vars.add(nm_b)
                        static_block_defaults.discard(nm_b)
            elif isinstance(bn, (ast.For, ast.AsyncFor)):
                for nm_b in _assigned_target_names(bn.target) & _BLOCK_PARAM_NAMES:
                    dynamic_block_vars.add(nm_b)
                # Only count actual loop-bound target variables (NOT subscript indices like `for arr[roffset] in range(8)`; kills R12 P2-07!)
                tgt_names = _assigned_target_names(bn.target)
                iter_names = {n.id for n in _iter_reachable_expr_nodes(bn.iter, allow_builtin_range=k_allow_rng, allow_tl_range=k_allow_tl, shadowed_eager=k_shadowed_eager) if isinstance(n, ast.Name)}
                # Direct iterator call ONLY (includes `tl.static_range`; respects scope range/tl shadowing! Kills R20 P1-07!)
                direct_iter_name = _ast_dotted_name(bn.iter.func) if isinstance(bn.iter, ast.Call) else ""
                has_range_call = (
                    (direct_iter_name == "range" and k_allow_rng)
                    or (
                        direct_iter_name in ("tl.range", "triton.language.range", "tl.static_range", "triton.language.static_range")
                        and k_allow_tl
                    )
                )
                if has_range_call and ("roffset" in tgt_names or "r_offset" in tgt_names or "rnumel" in iter_names):
                    has_rloop = True
            elif isinstance(bn, ast.BinOp) and isinstance(bn.op, ast.Mult):
                left, right = bn.left, bn.right
                for a_op, b_op in ((left, right), (right, left)):
                    if isinstance(a_op, ast.Name) and a_op.id in _LANE_INDEX_NAMES:
                        # Recognize signed integer constants including `-1` / `+1` as unit stride (kills R9 P2-14!)
                        signed_iv: int | None = None
                        if isinstance(b_op, ast.Constant) and isinstance(b_op.value, int) and not isinstance(b_op.value, bool):
                            signed_iv = int(b_op.value)
                        elif (
                            isinstance(b_op, ast.UnaryOp)
                            and isinstance(b_op.op, (ast.UAdd, ast.USub))
                            and isinstance(b_op.operand, ast.Constant)
                            and isinstance(b_op.operand.value, int)
                            and not isinstance(b_op.operand.value, bool)
                        ):
                            signed_iv = -int(b_op.operand.value) if isinstance(b_op.op, ast.USub) else int(b_op.operand.value)
                        if signed_iv is not None:
                            if abs(signed_iv) >= 2:
                                has_strided_lane_idx = True
                        else:
                            has_strided_lane_idx = True

        for bk, vals in sorted(block_candidates.items()):
            if len(vals) == 1 and not any_unparsed_cfg and bk not in dynamic_block_vars:
                if len(dec_configs) <= 1 or (bk in static_block_defaults) or all(bk in (c.get("blocks") or {}) for c in dec_configs):
                    blocks[bk] = next(iter(vals))

        # Classify kernel kind using validated Triton heuristics decorators as well as symbol naming & tl.dot (kills R8 P2-13!)
        dec_heur_kinds: set[str] = set()
        for dec in func_node.decorator_list:
            dec_t = dec.func if isinstance(dec, ast.Call) else dec
            d_full = _ast_dotted_name(dec_t)
            if _is_allowed_triton_decorator_name(d_full):
                for pref in _ALLOWED_TRITON_HEURISTICS_PREFIXES:
                    if d_full.startswith(pref):
                        dec_heur_kinds.add(d_full[len(pref) :])
        dec_is_persistent_red = "persistent_reduction" in dec_heur_kinds
        dec_is_red = bool(dec_heur_kinds & {"reduction", "cooperative_reduction"})
        dec_is_template = "template" in dec_heur_kinds

        # Bare `@triton_heuristics.reduction` without explicit persistent decorator/name does NOT prove persistent reduction (kills R9 P2-15!)
        is_persistent_red = bool(dec_is_persistent_red or "_per_fused_" in kname)
        kind = "pointwise"
        if dec_is_persistent_red or "_per_fused_" in kname:
            kind = "persistent_reduction"
        elif dec_is_red or "_red_fused_" in kname:
            kind = "looped_reduction" if has_rloop else "reduction"
        elif dec_is_template or "_tem_" in kname or has_tl_dot:
            kind = "template_matmul"

        issues: list[str] = []
        if kind == "looped_reduction" and blocks.get("RBLOCK", 0) and blocks["RBLOCK"] < PTX_AUDIT["default"].reduction_block:
            issues.append(f"Looped reduction with RBLOCK={blocks['RBLOCK']}; inspect whether a persistent reduction fits registers/SMEM.")
        if n_atomics > 0:
            issues.append(f"Contains {n_atomics} global atomic op(s); inspect whether deterministic 2-stage reduction is preferable.")
        if has_strided_lane_idx:
            issues.append("Heuristic: lane/index variable multiplied by non-unit stride; check warp sector coalescing.")

        kernels.append(
            {
                "kernel": kname,
                "origin": origin_label,
                "kind": kind,
                "persistent_reduction": is_persistent_red,
                "source_blocks": blocks,
                "source_block_candidates": {k: sorted(v) for k, v in sorted(block_candidates.items())},
                "source_num_warps": scalar_warps,
                "source_num_stages": scalar_stages,
                "source_num_warps_candidates": warps_cands,
                "source_num_stages_candidates": stages_cands,
                "source_autotune_configs": dec_configs,
                "config_ambiguous": config_ambiguous,
                "config_evidence": "STATIC_SOURCE_HINT",
                "tl_loads": n_loads,
                "tl_stores": n_stores,
                "tl_atomics": n_atomics,
                "has_tl_dot": has_tl_dot,
                "reduction_loop_heuristic": has_rloop,
                "heuristic_strided_lane_index": has_strided_lane_idx,
                "issues": issues,
            }
        )

    file_parse_complete = bool(parse_error is None and not embedded_parse_errors)
    dir_inspection_complete = bool(not files_found or len(files_found) <= 1)
    parse_complete = bool(file_parse_complete and dir_inspection_complete)
    if parse_error is not None:
        ev = "UNPARSED"
    elif embedded_parse_errors:
        ev = "PARTIAL" if kernels else "UNPARSED"
    elif not dir_inspection_complete:
        ev = "PARTIAL" if kernels else "UNAVAILABLE"
    elif kernels:
        ev = "STATIC"
    else:
        ev = "UNAVAILABLE"

    return {
        "source": src_label,
        "device": dev.name,
        "n_files_found": len(files_found) if files_found else 1,
        "files_inspected": 1 if (files_found or has_content) else 0,
        "n_inspected_triton_kernels": len(kernels),
        "kernels": kernels,
        "parse_error": parse_error,
        "embedded_parse_errors": embedded_parse_errors,
        "file_parse_complete": file_parse_complete,
        "directory_inspection_complete": dir_inspection_complete,
        "parse_complete": parse_complete,
        "evidence": ev,
    }
