from __future__ import annotations

import ast
from typing import Any

from proofline.evidence.ptx.triton_lowering import (
    _ast_call_name,
    _ast_const_int,
    _ast_is_int32_dtype_arg,
    _ast_is_int64_dtype_arg,
    _ast_is_neginf_literal,
    _ast_names_in,
    _is_valid_neginf_where_cond,
)
from proofline.evidence.ptx.witnesses import (
    _INT32_MAX,
    _try_import_z3,
    _z3_check_int32_affine_offset,
    _z3_check_int32_offset,
    _z3_check_loop_nonterm_s32,
    _z3_check_unaligned_tile_overwrite,
)


def _audit_triton_ast_symbolic(
    fn_def: ast.FunctionDef | None,
    kernel_name: str,
    *,
    meta: dict[str, int] | None = None,
    max_dim: int,
    use_z3: bool = True,
    grid: int | tuple[int, ...] | None = None,
) -> tuple[list[dict[str, Any]], str, dict[str, Any]]:
    """Sequential program-order SSA symbolic audit of a Triton kernel AST (MATH-07/11/12/14/15)."""
    if fn_def is None:
        return [], "not_run", {"ast_available": False}

    meta_map = dict(meta or {})
    grid_axes: tuple[int, ...] | None = None
    if isinstance(grid, int) and grid > 0:
        grid_axes = (int(grid),)
    elif isinstance(grid, (tuple, list)) and grid:
        grid_axes = tuple(max(1, int(g)) for g in grid if isinstance(g, int) and not isinstance(g, bool))

    findings: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int, str]] = set()
    solver_used = "z3" if (use_z3 and _try_import_z3() is not None) else "static_fallback"
    stats: dict[str, Any] = {
        "ast_available": True,
        "has_dot": False,
        "has_exp": False,
        "has_max": False,
        "has_reduce": False,
        "has_rsqrt": False,
        "has_div": False,
        "has_atomic": False,
        "has_unknown_math": False,
        "has_loop": False,
        "store_exprs": [],
        "store_records": [],
        "ssa_defs": {},
        "var_ast_env": {},
    }

    def _add(
        code: str,
        category: str,
        severity: str,
        line: int,
        message: str,
        *,
        detail_key: str = "",
        counterexample: dict[str, Any] | None = None,
        reference: str = "arXiv:2612.05654",
    ) -> None:
        k = (code, line, detail_key)
        if k in seen_keys:
            return
        seen_keys.add(k)
        findings.append({
            "code": code,
            "category": category,
            "severity": severity,
            "kernel": kernel_name,
            "line": int(line),
            "message": message,
            "counterexample": counterexample,
            "reference": reference,
        })

    env: dict[str, dict[str, Any]] = {}
    var_ast_env: dict[str, ast.AST] = {}
    ssa_defs: dict[int, dict[str, Any]] = {}
    cur_ssa: dict[str, int] = {}
    ssa_seq = 0

    def _new_ssa(
        var_name: str,
        expr_nd: ast.AST | None,
        bind_snap: dict[str, int],
        *,
        ambiguous: bool = False,
        extra_exprs: list[ast.AST] | None = None,
        vec_width: int | None = None,
    ) -> int:
        nonlocal ssa_seq
        ssa_seq += 1
        ssa_defs[ssa_seq] = {
            "name": var_name,
            "expr": expr_nd,
            "bindings": bind_snap,
            "ambiguous": ambiguous,
            "extra_exprs": list(extra_exprs or []),
            "vec_width": vec_width,
        }
        return ssa_seq

    def _assigned_names_in(stmts: list[ast.stmt]) -> set[str]:
        out_n: set[str] = set()
        for st_n in stmts:
            for sub in ast.walk(st_n):
                if isinstance(sub, ast.Assign):
                    for t in sub.targets:
                        if isinstance(t, ast.Name):
                            out_n.add(t.id)
                elif isinstance(sub, (ast.AnnAssign, ast.AugAssign)):
                    if isinstance(sub.target, ast.Name):
                        out_n.add(sub.target.id)
                elif isinstance(sub, ast.For) and isinstance(sub.target, ast.Name):
                    out_n.add(sub.target.id)
        return out_n

    all_args = list(fn_def.args.args)
    defaults = list(fn_def.args.defaults)
    if defaults:
        for arg, dval in zip(all_args[-len(defaults):], defaults):
            ci = _ast_const_int(dval, {}, meta_map)
            if ci is not None:
                meta_map.setdefault(arg.arg, ci)

    def _default_props() -> dict[str, Any]:
        return {
            "is_pid": False,
            "axis": None,
            "pid_lin": None,       # dict[axis, coeff] when exact affine combination of program_ids; {} = constant
            "pid_const": 0,
            "exact_range": False,  # True when `[min_bound, max_bound)` is known dense & reachable (e.g. `pid % C`)
            "is_i64": False,
            "min_bound": 0,
            "max_bound": None,
            "const_int": None,
            "const_bool": None,
            "is_neginf": False,
            "is_max_neginf": False,
            "is_neginf_diff": False,
            "neginf_diff_names": set(),
            "is_vec": False,
            "vec_width": None,
        }

    def _axis_limit(ax: int) -> int:
        if grid_axes is not None:
            return grid_axes[ax] if ax < len(grid_axes) else 1
        return max_dim

    def _bounds_from_pid_lin(pid_lin: dict[int, int], pid_const: int) -> tuple[int, int]:
        lo = int(pid_const)
        hi_incl = int(pid_const)
        for ax, coeff in pid_lin.items():
            ax_max = max(0, _axis_limit(ax) - 1)
            if coeff > 0:
                hi_incl += coeff * ax_max
            elif coeff < 0:
                lo += coeff * ax_max
        return lo, hi_incl + 1

    def _apply_pid_lin(prop: dict[str, Any], pid_lin: dict[int, int], pid_const: int) -> dict[str, Any]:
        cleaned = {int(ax): int(c) for ax, c in pid_lin.items() if int(c) != 0}
        prop["pid_lin"] = cleaned
        prop["pid_const"] = int(pid_const)
        if not cleaned:
            prop["is_pid"] = False
            prop["axis"] = None
            prop["const_int"] = int(pid_const)
            prop["min_bound"] = int(pid_const)
            prop["max_bound"] = int(pid_const) + 1
            prop["exact_range"] = True
        else:
            prop["is_pid"] = True
            prop["axis"] = next(iter(cleaned)) if len(cleaned) == 1 else None
            prop["const_int"] = None
            lo_b, hi_b = _bounds_from_pid_lin(cleaned, int(pid_const))
            prop["min_bound"] = lo_b
            prop["max_bound"] = hi_b
            prop["exact_range"] = True
        return prop

    def _merge_vec_width(lp: dict[str, Any], rp: dict[str, Any]) -> int | None:
        if lp["is_vec"] and rp["is_vec"]:
            lw, rw = lp.get("vec_width"), rp.get("vec_width")
            if isinstance(lw, int) and isinstance(rw, int):
                return max(lw, rw)
            return None
        if lp["is_vec"]:
            return lp.get("vec_width")
        if rp["is_vec"]:
            return rp.get("vec_width")
        return None

    def _check_pid_mult(lp: dict[str, Any], rp: dict[str, Any], node: ast.AST) -> None:
        nonlocal solver_used
        if not (lp["is_pid"] or rp["is_pid"]) or (lp["is_i64"] or rp["is_i64"]):
            return
        pid_p = lp if lp["is_pid"] else rp
        oth_p = rp if lp["is_pid"] else lp
        c_stride = oth_p["const_int"]
        if c_stride == 0:
            # `p * 0` is identically 0 -> NEVER fires int32 overflow! (MATH-14)
            return

        # Exact affine PID representation (`p + p`, `p - p`, `32768 - p`, `p0 + p1`) — solves directly over real grid axes! (#83 #8)
        p_lin = pid_p.get("pid_lin")
        if isinstance(p_lin, dict):
            if not p_lin:
                return
            stride_lim = max(abs(c_stride), max_dim) if c_stride is not None else min(_INT32_MAX, max_dim * max_dim)
            ax_lims = {ax: _axis_limit(ax) for ax in p_lin}
            witness, s_back = _z3_check_int32_affine_offset(
                p_lin,
                int(pid_p.get("pid_const", 0)),
                ax_lims,
                const_stride=c_stride,
                max_stride=stride_lim,
                use_z3=use_z3,
            )
            if s_back == "z3_unknown":
                _add(
                    "Z3-SOLVER-UNKNOWN", "z3_solver", "medium", getattr(node, "lineno", 1),
                    "Z3 returned 'unknown' while checking Triton affine int32 offset multiplication.",
                    detail_key="z3_unk_off",
                )
            elif witness is not None:
                solver_used = s_back
                _add(
                    "Z3-INT32-OFFSET", "z3_int32_overflow", "high", getattr(node, "lineno", 1),
                    f"Triton `tl.program_id(...) * stride` computes a 32-bit signed product without widening to `tl.int64` "
                    f"(witness pids={witness['pids']}, idx={witness['idx']}, stride={witness['stride']} -> wrapped {witness['wrapped_i32']} vs exact {witness['exact_offset_int']}).",
                    detail_key=f"mul:{getattr(node, 'col_offset', 0)}",
                    counterexample=witness,
                    reference="Liger #1570/#1659/#1692",
                )
            return

        idx_lo = int(pid_p.get("min_bound", 0))
        idx_lim = pid_p["max_bound"] if pid_p["max_bound"] is not None else max_dim
        stride_lim = max(abs(c_stride), max_dim) if c_stride is not None else min(_INT32_MAX, max_dim * max_dim)

        if not pid_p.get("exact_range", False):
            # Non-affine/unmodeled PID relation: never publish an unverified impossible witness; report inconclusive if coarse range could wrap (#83 #8)!
            w_probe, s_back = _z3_check_int32_offset(
                max_dim,
                const_stride=c_stride,
                use_z3=use_z3,
                min_idx=idx_lo,
                max_idx=idx_lim,
                max_stride=stride_lim,
            )
            if w_probe is not None or s_back == "z3_unknown":
                _add(
                    "Z3-INT32-INCONCLUSIVE", "z3_int32_overflow", "medium", getattr(node, "lineno", 1),
                    "Non-affine `tl.program_id(...)` expression could not be verified exactly for signed 32-bit overflow; widen to `tl.int64`.",
                    detail_key=f"mul_inconc:{getattr(node, 'col_offset', 0)}",
                    counterexample=None,
                    reference="Liger #1570/#1659/#1692",
                )
            return

        # Dense reachable non-affine range (e.g. `pid % C` or `pid & mask`)
        witness, s_back = _z3_check_int32_offset(
            max_dim,
            const_stride=c_stride,
            use_z3=use_z3,
            min_idx=idx_lo,
            max_idx=idx_lim,
            max_stride=stride_lim,
        )
        if s_back == "z3_unknown":
            _add(
                "Z3-SOLVER-UNKNOWN", "z3_solver", "medium", getattr(node, "lineno", 1),
                "Z3 returned 'unknown' while checking Triton int32 offset multiplication.",
                detail_key="z3_unk_off",
            )
        elif witness is not None:
            solver_used = s_back
            _add(
                "Z3-INT32-OFFSET", "z3_int32_overflow", "high", getattr(node, "lineno", 1),
                f"Triton `tl.program_id(...) * stride` computes a 32-bit signed product without widening to `tl.int64` "
                f"(witness idx={witness['idx']}, stride={witness['stride']} -> wrapped {witness['wrapped_i32']} vs exact {witness['exact_offset_int']}).",
                detail_key=f"mul:{getattr(node, 'col_offset', 0)}",
                counterexample=witness,
                reference="Liger #1570/#1659/#1692",
            )

    def _eval_expr(node: ast.AST, where_stack: list[ast.Call]) -> dict[str, Any]:
        nonlocal solver_used

        if isinstance(node, ast.Constant):
            p = _default_props()
            if isinstance(node.value, bool):
                p["const_bool"] = bool(node.value)
            elif isinstance(node.value, int):
                _apply_pid_lin(p, {}, int(node.value))
            return p

        if isinstance(node, ast.Name):
            if node.id in env:
                d = dict(env[node.id])
                d["neginf_diff_names"] = set(d.get("neginf_diff_names", set()))
                if isinstance(d.get("pid_lin"), dict):
                    d["pid_lin"] = dict(d["pid_lin"])
                return d
            p = _default_props()
            if node.id in meta_map:
                _apply_pid_lin(p, {}, int(meta_map[node.id]))
            return p

        if isinstance(node, ast.UnaryOp):
            inner = _eval_expr(node.operand, where_stack)
            if _ast_is_neginf_literal(node):
                p = _default_props()
                p["is_neginf"] = True
                return p
            if isinstance(node.op, ast.USub):
                if isinstance(inner.get("pid_lin"), dict):
                    _apply_pid_lin(
                        inner,
                        {ax: -c for ax, c in inner["pid_lin"].items()},
                        -int(inner.get("pid_const", 0)),
                    )
                elif inner["const_int"] is not None:
                    v_neg = -inner["const_int"]
                    inner["const_int"] = v_neg
                    inner["min_bound"] = v_neg
                    inner["max_bound"] = v_neg + 1
                elif inner["is_pid"]:
                    old_lo = int(inner.get("min_bound", 0))
                    old_hi = int(inner["max_bound"]) if inner["max_bound"] is not None else max_dim
                    inner["min_bound"] = -(old_hi - 1)
                    inner["max_bound"] = -old_lo + 1
            return inner

        if isinstance(node, ast.BinOp):
            lp = _eval_expr(node.left, where_stack)
            rp = _eval_expr(node.right, where_stack)
            out = _default_props()
            out["is_vec"] = bool(lp["is_vec"] or rp["is_vec"])
            out["vec_width"] = _merge_vec_width(lp, rp)
            out["is_i64"] = bool(lp["is_i64"] or rp["is_i64"])

            if isinstance(node.op, ast.Div):
                stats["has_div"] = True

            if isinstance(node.op, ast.Mod):
                c_mod = rp["const_int"]
                out["is_pid"] = lp["is_pid"]
                out["axis"] = lp["axis"]
                out["min_bound"] = 0
                out["pid_lin"] = None
                if c_mod is not None and c_mod > 0:
                    out["max_bound"] = c_mod
                    if lp["max_bound"] is not None:
                        out["max_bound"] = min(lp["max_bound"], c_mod)
                    out["exact_range"] = bool(isinstance(lp.get("pid_lin"), dict) and len(lp["pid_lin"]) == 1 and next(iter(lp["pid_lin"].values())) == 1 and lp.get("pid_const", 0) == 0)
                else:
                    out["max_bound"] = lp["max_bound"]
                return out

            if isinstance(node.op, ast.BitAnd):
                c_mask = rp["const_int"] if rp["const_int"] is not None else lp["const_int"]
                src_p = lp if rp["const_int"] is not None else rp
                out["is_pid"] = bool(lp["is_pid"] or rp["is_pid"])
                out["min_bound"] = 0
                out["pid_lin"] = None
                if c_mask is not None and c_mask >= 0:
                    out["max_bound"] = c_mask + 1
                    is_pow2_mask = (c_mask & (c_mask + 1)) == 0
                    if is_pow2_mask and isinstance(src_p.get("pid_lin"), dict) and len(src_p["pid_lin"]) == 1 and next(iter(src_p["pid_lin"].values())) == 1 and src_p.get("pid_const", 0) == 0:
                        out["max_bound"] = min(src_p["max_bound"] or (c_mask + 1), c_mask + 1)
                        out["exact_range"] = True
                return out

            if isinstance(node.op, ast.Mult):
                _check_pid_mult(lp, rp, node)
                if isinstance(lp.get("pid_lin"), dict) and rp["const_int"] is not None:
                    c_m = int(rp["const_int"])
                    _apply_pid_lin(out, {ax: c * c_m for ax, c in lp["pid_lin"].items()}, int(lp.get("pid_const", 0)) * c_m)
                elif isinstance(rp.get("pid_lin"), dict) and lp["const_int"] is not None:
                    c_m = int(lp["const_int"])
                    _apply_pid_lin(out, {ax: c * c_m for ax, c in rp["pid_lin"].items()}, int(rp.get("pid_const", 0)) * c_m)
                else:
                    if lp["const_int"] is not None and rp["const_int"] is not None:
                        _apply_pid_lin(out, {}, lp["const_int"] * rp["const_int"])
                    else:
                        out["is_pid"] = bool(lp["is_pid"] or rp["is_pid"])
                        out["pid_lin"] = None
                        out["exact_range"] = False
                return out

            if isinstance(node.op, (ast.Add, ast.Sub)):
                if isinstance(node.op, ast.Sub) and (lp["is_neginf"] or lp["is_max_neginf"]) and (rp["is_neginf"] or rp["is_max_neginf"]):
                    # Track `-inf - (-inf)` risk through local variables like `t = m - n`! (MATH-15)
                    out["is_neginf_diff"] = True
                    out["neginf_diff_names"] = _ast_names_in(node.left) | _ast_names_in(node.right)
                # Exact affine combination of PIDs & constants: handles `p + p`, `p - p` (= 0!), `32768 - p`, `p0 + p1` (#83 #8)!
                if isinstance(lp.get("pid_lin"), dict) and isinstance(rp.get("pid_lin"), dict):
                    sgn = 1 if isinstance(node.op, ast.Add) else -1
                    merged_lin: dict[int, int] = dict(lp["pid_lin"])
                    for ax, c in rp["pid_lin"].items():
                        merged_lin[ax] = merged_lin.get(ax, 0) + sgn * c
                    merged_c = int(lp.get("pid_const", 0)) + sgn * int(rp.get("pid_const", 0))
                    _apply_pid_lin(out, merged_lin, merged_c)
                    return out
                if lp["const_int"] is not None and rp["const_int"] is not None:
                    cv = (lp["const_int"] + rp["const_int"]) if isinstance(node.op, ast.Add) else (lp["const_int"] - rp["const_int"])
                    _apply_pid_lin(out, {}, cv)
                    return out
                out["is_pid"] = bool(lp["is_pid"] or rp["is_pid"])
                out["pid_lin"] = None
                out["exact_range"] = False
                if lp["is_pid"] and rp["const_int"] is not None:
                    delta = rp["const_int"] if isinstance(node.op, ast.Add) else -rp["const_int"]
                    out["min_bound"] = int(lp.get("min_bound", 0)) + delta
                    out["max_bound"] = (int(lp["max_bound"]) + delta) if lp["max_bound"] is not None else None
                    out["exact_range"] = bool(lp.get("exact_range", False))
                elif rp["is_pid"] and lp["const_int"] is not None:
                    c_left = int(lp["const_int"])
                    r_lo = int(rp.get("min_bound", 0))
                    r_hi = int(rp["max_bound"]) if rp["max_bound"] is not None else max_dim
                    if isinstance(node.op, ast.Add):
                        out["min_bound"] = r_lo + c_left
                        out["max_bound"] = (int(rp["max_bound"]) + c_left) if rp["max_bound"] is not None else None
                    else:
                        out["min_bound"] = c_left - (r_hi - 1)
                        out["max_bound"] = c_left - r_lo + 1
                    out["exact_range"] = bool(rp.get("exact_range", False))
                else:
                    out["min_bound"] = lp.get("min_bound", 0) if lp["is_pid"] else rp.get("min_bound", 0)
                    out["max_bound"] = lp["max_bound"] if lp["is_pid"] else rp["max_bound"]
                return out

            return out

        if isinstance(node, ast.Call):
            cname = _ast_call_name(node)

            if cname == "where":
                new_ws = where_stack + [node]
                arg_props = [_eval_expr(a, new_ws) for a in node.args]
                for kw in node.keywords:
                    _eval_expr(kw.value, new_ws)
                out = _default_props()
                out["is_vec"] = any(p["is_vec"] for p in arg_props)
                widths = [p["vec_width"] for p in arg_props if p["is_vec"] and isinstance(p.get("vec_width"), int)]
                if widths and all(isinstance(p.get("vec_width"), int) for p in arg_props if p["is_vec"]):
                    out["vec_width"] = max(widths)
                return out

            # Casts: evaluate inner operand FIRST, then update `is_i64` (including narrowing back to int32! MATH-14)
            if cname == "to" and isinstance(node.func, ast.Attribute):
                inner_p = _eval_expr(node.func.value, where_stack)
                for a in node.args:
                    _eval_expr(a, where_stack)
                for kw in node.keywords:
                    _eval_expr(kw.value, where_stack)
                if any(_ast_is_int64_dtype_arg(a) for a in node.args) or any(
                    kw.arg == "dtype" and _ast_is_int64_dtype_arg(kw.value) for kw in node.keywords
                ):
                    inner_p["is_i64"] = True
                elif any(_ast_is_int32_dtype_arg(a) for a in node.args) or any(
                    kw.arg == "dtype" and _ast_is_int32_dtype_arg(kw.value) for kw in node.keywords
                ):
                    inner_p["is_i64"] = False
                return inner_p

            if cname == "cast" and len(node.args) >= 2:
                inner_p = _eval_expr(node.args[0], where_stack)
                if _ast_is_int64_dtype_arg(node.args[1]):
                    inner_p["is_i64"] = True
                elif _ast_is_int32_dtype_arg(node.args[1]):
                    inner_p["is_i64"] = False
                return inner_p

            if cname == "program_id":
                axis = _ast_const_int(node.args[0], env, meta_map) if node.args else 0
                axis = axis if (axis is not None and axis >= 0) else 0
                p = _default_props()
                _apply_pid_lin(p, {axis: 1}, 0)
                return p

            if cname == "arange":
                for a in node.args:
                    _eval_expr(a, where_stack)
                p = _default_props()
                p["is_vec"] = True
                if len(node.args) >= 2:
                    lo_a = _ast_const_int(node.args[0], env, meta_map)
                    hi_a = _ast_const_int(node.args[1], env, meta_map)
                    if lo_a is not None and hi_a is not None and hi_a >= lo_a:
                        p["vec_width"] = int(hi_a - lo_a)
                return p

            if cname == "full":
                p = _default_props()
                p["is_vec"] = True
                for a in node.args:
                    ap = _eval_expr(a, where_stack)
                    if ap["is_neginf"] or _ast_is_neginf_literal(a):
                        p["is_neginf"] = True
                for kw in node.keywords:
                    kp = _eval_expr(kw.value, where_stack)
                    if kw.arg == "value" and (kp["is_neginf"] or _ast_is_neginf_literal(kw.value)):
                        p["is_neginf"] = True
                return p

            if cname == "load":
                p = _default_props()
                for a in node.args:
                    ap = _eval_expr(a, where_stack)
                    p["is_vec"] = p["is_vec"] or ap["is_vec"]
                    if ap["is_vec"] and isinstance(ap.get("vec_width"), int):
                        p["vec_width"] = ap["vec_width"]
                for kw in node.keywords:
                    kp = _eval_expr(kw.value, where_stack)
                    if kw.arg == "other" and (kp["is_neginf"] or _ast_is_neginf_literal(kw.value)):
                        p["is_neginf"] = True
                return p

            if cname in ("maximum", "max"):
                stats["has_max"] = True
                if cname == "max":
                    stats["has_reduce"] = True
                arg_ps = [_eval_expr(a, where_stack) for a in node.args]
                for kw in node.keywords:
                    _eval_expr(kw.value, where_stack)
                p = _default_props()
                p["is_vec"] = any(ap["is_vec"] for ap in arg_ps)
                if any(ap["is_neginf"] or ap["is_max_neginf"] for ap in arg_ps):
                    p["is_neginf"] = True
                    p["is_max_neginf"] = True
                return p

            if cname in ("exp", "exp2"):
                stats["has_exp"] = True
                if node.args:
                    arg0 = node.args[0]
                    ap0 = _eval_expr(arg0, where_stack)
                    if ap0["is_neginf_diff"]:
                        # Keep `-inf` operands SEPARATE from the NaN-bearing difference `t`! (#73 #7)
                        op_names = set(ap0["neginf_diff_names"])
                        diff_names = {arg0.id} if isinstance(arg0, ast.Name) else set()
                        guarded = any(
                            _is_valid_neginf_where_cond(wc, node, op_names, diff_names)
                            for wc in where_stack
                        )
                        if not guarded:
                            _add(
                                "TRITON-NAN-NEGINF", "fp_nan_hazard", "high", getattr(node, "lineno", 1),
                                f"`tl.{cname}(...)` can evaluate `-inf - (-inf) = NaN` on all-masked tiles without a valid `-inf`/`NaN` `tl.where` guard.",
                                detail_key=f"exp:{getattr(node, 'col_offset', 0)}",
                                reference="Liger Bug 2 #1660",
                            )
                return _default_props()

            if cname == "store":
                # Bind `pointer`, `value`, `mask` across BOTH positional and keyword args; NEVER drop keyword stores! (#83 #6, #84 #2)
                unresolved_store = False
                unresolved_reason: str | None = None
                ptr_node: ast.AST | None = None
                val_node: ast.AST | None = None
                mask_node: ast.AST | None = None
                if any(isinstance(a, ast.Starred) for a in node.args) or any(kw.arg is None for kw in node.keywords):
                    unresolved_store = True
                    unresolved_reason = "starred/kwargs unpacking in tl.store"
                else:
                    kw_by_name: dict[str, ast.AST] = {}
                    for kw in node.keywords:
                        if kw.arg is not None:
                            kw_by_name[kw.arg] = kw.value
                    ptr_node = node.args[0] if len(node.args) >= 1 else (kw_by_name.get("pointer") or kw_by_name.get("ptr"))
                    val_node = node.args[1] if len(node.args) >= 2 else (kw_by_name.get("value") or kw_by_name.get("val"))
                    mask_node = node.args[2] if len(node.args) >= 3 else kw_by_name.get("mask")
                    if len(node.args) >= 1 and ("pointer" in kw_by_name or "ptr" in kw_by_name):
                        unresolved_store = True
                        unresolved_reason = "duplicate pointer argument in tl.store"
                    elif len(node.args) >= 2 and ("value" in kw_by_name or "val" in kw_by_name):
                        unresolved_store = True
                        unresolved_reason = "duplicate value argument in tl.store"
                    elif ptr_node is None or val_node is None:
                        unresolved_store = True
                        unresolved_reason = "could not bind pointer/value arguments in tl.store"

                # Evaluate every argument expression exactly once while capturing `ptr_p` and `mask_p`
                ptr_p = _default_props()
                mask_p: dict[str, Any] | None = None
                for a in node.args:
                    ap = _eval_expr(a, where_stack)
                    if a is ptr_node:
                        ptr_p = ap
                    if a is mask_node:
                        mask_p = ap
                for kw in node.keywords:
                    kp = _eval_expr(kw.value, where_stack)
                    if kw.value is ptr_node:
                        ptr_p = kp
                    if kw.value is mask_node:
                        mask_p = kp

                if val_node is not None:
                    stats["store_exprs"].append(val_node)
                # Always emit one store obligation per `tl.store` call, even when argument binding failed! (#83 #6, #84 #2)
                stats["store_records"].append({
                    "ptr_expr": ptr_node,
                    "expr": val_node,
                    "bindings": dict(cur_ssa),
                    "line": getattr(node, "lineno", 1),
                    "unresolved": unresolved_store,
                    "unresolved_reason": unresolved_reason,
                })

                # Catch BOTH literal `mask=True` AND constant-True variable `m = True; tl.store(..., mask=m)`! (MATH-12)
                # Respect actual `tl.arange(lo, hi)` lane width when known so 1-lane stores don't report 127 overwritten rows! (#73 P1)
                if ptr_p["is_vec"]:
                    is_vacuous_mask = (
                        mask_node is None
                        or (isinstance(mask_node, ast.Constant) and (mask_node.value is None or bool(mask_node.value)))
                        or (mask_p is not None and mask_p.get("const_bool") is True)
                    )
                    if is_vacuous_mask:
                        if isinstance(ptr_p.get("vec_width"), int):
                            bm_guess = int(ptr_p["vec_width"])
                        else:
                            from proofline.evidence.triton_lint import default_block_m

                            for key in ("BLOCK_M", "BLOCK_SIZE_M", "BLOCK_SIZE"):
                                if key in meta_map:
                                    bm_guess = int(meta_map[key])
                                    break
                            else:
                                bm_guess = default_block_m()
                        if bm_guess >= 2:
                            witness, s_back = _z3_check_unaligned_tile_overwrite(bm_guess, max_dim, use_z3=use_z3)
                            if s_back == "z3_unknown":
                                _add(
                                    "Z3-SOLVER-UNKNOWN", "z3_solver", "medium", getattr(node, "lineno", 1),
                                    "Z3 returned 'unknown' while checking unmasked Triton tile store.",
                                    detail_key="z3_unk_store",
                                )
                            elif witness is not None:
                                solver_used = s_back
                                _add(
                                    "TRITON-UNALIGNED-STORE", "z3_tma_overwrite", "high", getattr(node, "lineno", 1),
                                    f"Vector `tl.store` lacks a non-vacuous boundary `mask=`; unaligned M={witness['M']} with BLOCK_M={witness['BLOCK_M']} overwrites {witness['overwritten_rows']} row(s).",
                                    detail_key=f"store:{getattr(node, 'col_offset', 0)}",
                                    counterexample=witness,
                                    reference="DeepGEMM Bug 1",
                                )
                return _default_props()

            if cname == "dot":
                stats["has_dot"] = True
            elif cname in ("sum", "min", "argmax", "argmin"):
                stats["has_reduce"] = True
            elif cname in ("rsqrt", "sqrt"):
                stats["has_rsqrt"] = True
            elif cname in ("div", "fdiv"):
                stats["has_div"] = True
            elif cname.startswith("atomic_"):
                stats["has_atomic"] = True
            elif cname in ("sin", "cos", "log", "log2", "erf", "tanh", "sigmoid", "cdiv"):
                if cname != "cdiv":
                    stats["has_unknown_math"] = True

            if isinstance(node.func, ast.Attribute):
                _eval_expr(node.func.value, where_stack)
            for a in node.args:
                _eval_expr(a, where_stack)
            for kw in node.keywords:
                _eval_expr(kw.value, where_stack)
            return _default_props()

        p = _default_props()
        for child in ast.iter_child_nodes(node):
            cp = _eval_expr(child, where_stack)
            p["is_vec"] = p["is_vec"] or cp["is_vec"]
        return p

    def _walk_stmts(stmts: list[ast.stmt]) -> None:
        nonlocal solver_used, cur_ssa
        for stmt in stmts:
            if isinstance(stmt, ast.Assign):
                rhs_p = _eval_expr(stmt.value, [])
                snap = dict(cur_ssa)
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        env[tgt.id] = dict(rhs_p)
                        var_ast_env[tgt.id] = stmt.value
                        cur_ssa[tgt.id] = _new_ssa(tgt.id, stmt.value, snap, vec_width=rhs_p.get("vec_width"))
            elif isinstance(stmt, ast.AnnAssign):
                if stmt.value is not None:
                    rhs_p = _eval_expr(stmt.value, [])
                    snap = dict(cur_ssa)
                    if isinstance(stmt.target, ast.Name):
                        env[stmt.target.id] = dict(rhs_p)
                        var_ast_env[stmt.target.id] = stmt.value
                        cur_ssa[stmt.target.id] = _new_ssa(stmt.target.id, stmt.value, snap, vec_width=rhs_p.get("vec_width"))
            elif isinstance(stmt, ast.AugAssign):
                rhs_p = _eval_expr(stmt.value, [])
                snap = dict(cur_ssa)
                if isinstance(stmt.target, ast.Name):
                    old_p = dict(env.get(stmt.target.id, _default_props()))
                    if isinstance(old_p.get("pid_lin"), dict):
                        old_p["pid_lin"] = dict(old_p["pid_lin"])
                    # Lower `p *= 65536` through the exact same binary-mult overflow check! (MATH-14)
                    if isinstance(stmt.op, ast.Mult):
                        _check_pid_mult(old_p, rhs_p, stmt)
                        if isinstance(old_p.get("pid_lin"), dict) and rhs_p["const_int"] is not None:
                            c_m = int(rhs_p["const_int"])
                            _apply_pid_lin(old_p, {ax: c * c_m for ax, c in old_p["pid_lin"].items()}, int(old_p.get("pid_const", 0)) * c_m)
                        else:
                            old_p["pid_lin"] = None
                            old_p["exact_range"] = False
                            old_p["const_int"] = None
                    elif isinstance(stmt.op, (ast.Add, ast.Sub)):
                        if isinstance(old_p.get("pid_lin"), dict) and isinstance(rhs_p.get("pid_lin"), dict):
                            sgn = 1 if isinstance(stmt.op, ast.Add) else -1
                            m_lin = dict(old_p["pid_lin"])
                            for ax, c in rhs_p["pid_lin"].items():
                                m_lin[ax] = m_lin.get(ax, 0) + sgn * c
                            _apply_pid_lin(old_p, m_lin, int(old_p.get("pid_const", 0)) + sgn * int(rhs_p.get("pid_const", 0)))
                        elif old_p["is_pid"] and rhs_p["const_int"] is not None:
                            delta = rhs_p["const_int"] if isinstance(stmt.op, ast.Add) else -rhs_p["const_int"]
                            old_p["min_bound"] = int(old_p.get("min_bound", 0)) + delta
                            old_p["max_bound"] = (int(old_p["max_bound"]) + delta) if old_p["max_bound"] is not None else None
                            old_p["const_int"] = None
                        else:
                            old_p["pid_lin"] = None
                            old_p["exact_range"] = False
                            old_p["const_int"] = None
                    else:
                        old_p["pid_lin"] = None
                        old_p["exact_range"] = False
                        old_p["const_int"] = None
                    old_p["is_vec"] = bool(old_p["is_vec"] or rhs_p["is_vec"])
                    old_p["vec_width"] = _merge_vec_width(old_p, rhs_p)
                    env[stmt.target.id] = old_p
                    synth_expr = ast.BinOp(
                        left=ast.Name(id=stmt.target.id, ctx=ast.Load()),
                        op=stmt.op,
                        right=stmt.value,
                    )
                    cur_ssa[stmt.target.id] = _new_ssa(stmt.target.id, synth_expr, snap, vec_width=old_p.get("vec_width"))
            elif isinstance(stmt, ast.Expr):
                _eval_expr(stmt.value, [])
            elif isinstance(stmt, ast.For):
                stats["has_loop"] = True
                if isinstance(stmt.iter, ast.Call) and _ast_call_name(stmt.iter) in ("range",):
                    r_args = stmt.iter.args
                    init_c = 0
                    bnd_c: int | None = None
                    step_c: int | None = 1
                    if len(r_args) == 1:
                        bnd_c = _ast_const_int(r_args[0], env, meta_map)
                        step_c = 1
                    elif len(r_args) == 2:
                        init_c = _ast_const_int(r_args[0], env, meta_map) or 0
                        bnd_c = _ast_const_int(r_args[1], env, meta_map)
                        step_c = 1
                    elif len(r_args) >= 3:
                        init_c = _ast_const_int(r_args[0], env, meta_map) or 0
                        bnd_c = _ast_const_int(r_args[1], env, meta_map)
                        step_c = _ast_const_int(r_args[2], env, meta_map)
                    if len(r_args) >= 3 and (step_c is None or step_c >= 2):
                        witness, s_back = _z3_check_loop_nonterm_s32(
                            step_c, bnd_c, init_const=init_c, inclusive=False, use_z3=use_z3
                        )
                        if s_back == "z3_unknown":
                            _add(
                                "Z3-SOLVER-UNKNOWN", "z3_solver", "medium", getattr(stmt, "lineno", 1),
                                "Z3 returned 'unknown' while checking Triton 32-bit range loop termination.",
                                detail_key="z3_unk_for",
                            )
                        elif witness is not None:
                            solver_used = s_back
                            _add(
                                "Z3-LOOP-NONTERM", "z3_loop_nonterm", "high", getattr(stmt, "lineno", 1),
                                f"Triton stepped loop `range({init_c}, ..., step={witness['step']})` can wrap signed int32 at i={witness['i']} -> {witness['next_i32']}; use `range(0, tl.cdiv(N, BLOCK))`.",
                                detail_key="for_range",
                                counterexample=witness,
                                reference="Liger #1573/#1731",
                            )
                loop_mod = _assigned_names_in(stmt.body + stmt.orelse)
                if isinstance(stmt.target, ast.Name):
                    loop_mod.add(stmt.target.id)
                pre_loop_ssa = dict(cur_ssa)
                # Collect loop-body RHS expressions per modified var so template matching sees connected loop ops!
                loop_rhs_by_var: dict[str, list[ast.AST]] = {vn: [] for vn in loop_mod}
                for sub_s in ast.walk(stmt):
                    if isinstance(sub_s, ast.Assign):
                        for t in sub_s.targets:
                            if isinstance(t, ast.Name) and t.id in loop_rhs_by_var:
                                loop_rhs_by_var[t.id].append(sub_s.value)
                    elif isinstance(sub_s, (ast.AnnAssign, ast.AugAssign)) and sub_s.value is not None:
                        if isinstance(sub_s.target, ast.Name) and sub_s.target.id in loop_rhs_by_var:
                            loop_rhs_by_var[sub_s.target.id].append(sub_s.value)
                for vn in sorted(loop_mod):
                    cur_ssa[vn] = _new_ssa(vn, None, pre_loop_ssa, ambiguous=True, extra_exprs=loop_rhs_by_var[vn])
                _walk_stmts(stmt.body)
                _walk_stmts(stmt.orelse)
                post_snap = dict(cur_ssa)
                for vn in sorted(loop_mod):
                    cur_ssa[vn] = _new_ssa(vn, None, post_snap, ambiguous=True, extra_exprs=loop_rhs_by_var[vn])
            elif isinstance(stmt, ast.If):
                _eval_expr(stmt.test, [])
                pre_if = dict(cur_ssa)
                cur_ssa = dict(pre_if)
                _walk_stmts(stmt.body)
                body_ssa = dict(cur_ssa)
                cur_ssa = dict(pre_if)
                _walk_stmts(stmt.orelse)
                else_ssa = dict(cur_ssa)
                merged_ssa = dict(pre_if)
                for vn in sorted(set(body_ssa) | set(else_ssa)):
                    bv = body_ssa.get(vn)
                    ev = else_ssa.get(vn)
                    if bv == ev and bv is not None:
                        merged_ssa[vn] = bv
                    else:
                        extras: list[ast.AST] = []
                        if bv is not None and ssa_defs.get(bv, {}).get("expr") is not None:
                            extras.append(ssa_defs[bv]["expr"])
                        if ev is not None and ssa_defs.get(ev, {}).get("expr") is not None:
                            extras.append(ssa_defs[ev]["expr"])
                        merged_ssa[vn] = _new_ssa(vn, None, pre_if, ambiguous=True, extra_exprs=extras)
                cur_ssa = merged_ssa
            elif isinstance(stmt, ast.While):
                stats["has_loop"] = True
                _eval_expr(stmt.test, [])
                loop_mod = _assigned_names_in(stmt.body + stmt.orelse)
                pre_w = dict(cur_ssa)
                for vn in sorted(loop_mod):
                    cur_ssa[vn] = _new_ssa(vn, None, pre_w, ambiguous=True)
                _walk_stmts(stmt.body)
                _walk_stmts(stmt.orelse)
                post_w = dict(cur_ssa)
                for vn in sorted(loop_mod):
                    cur_ssa[vn] = _new_ssa(vn, None, post_w, ambiguous=True)
            elif isinstance(stmt, ast.With):
                _walk_stmts(stmt.body)
            elif isinstance(stmt, ast.Return) and stmt.value is not None:
                _eval_expr(stmt.value, [])

    _walk_stmts(fn_def.body)
    stats["var_ast_env"] = var_ast_env
    stats["ssa_defs"] = ssa_defs
    return findings, solver_used, stats
