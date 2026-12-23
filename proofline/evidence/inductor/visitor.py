"""Walk reachable statements within a single kernel."""
from __future__ import annotations

import ast

from proofline.evidence.inductor.reachability import (
    _EAGER_GENERATOR_CONSUMERS,
    TryNode,
    _ast_body_may_break,
    _ast_iter_is_definitely_empty,
    _ast_iter_is_definitely_nonempty,
    _ast_match_pattern_is_irrefutable,
    _ast_scope_range_flags,
    _ast_scope_shadowed_eager,
    _ast_static_truth,
    _ast_stmts_exit_info,
    _comp_reachable_children,
    _iter_reachable_children,
    _with_body_returns_cleanly,
)


def _iter_kernel_body_nodes(
    func_node: ast.FunctionDef,
    *,
    allow_builtin_range_in_mod: bool = True,
    allow_tl_range_in_mod: bool = True,
    shadowed_eager_in_mod: frozenset[str] = frozenset(),
) -> list[tuple[ast.AST, bool]]:
    """Walk reachable statements/expressions inside `func_node.body`, respecting termination, short-circuits, & nested scopes."""
    nodes: list[tuple[ast.AST, bool]] = []
    fn_param_names = {
        a.arg
        for a in (
            list(func_node.args.posonlyargs)
            + list(func_node.args.args)
            + list(func_node.args.kwonlyargs)
            + ([func_node.args.vararg] if func_node.args.vararg else [])
            + ([func_node.args.kwarg] if func_node.args.kwarg else [])
        )
    }
    fn_allow_range, fn_allow_tl = _ast_scope_range_flags(func_node.body, extra_bound_names=fn_param_names)
    allow_rng = bool(allow_builtin_range_in_mod and fn_allow_range)
    allow_tl_rng = bool(allow_tl_range_in_mod and fn_allow_tl)
    shadowed_eager = shadowed_eager_in_mod | _ast_scope_shadowed_eager(func_node.body, extra_bound_names=fn_param_names)

    def _walk_expr(expr: ast.AST | None, in_cf: bool) -> None:
        if expr is None:
            return
        stack: list[tuple[ast.AST, bool, bool, frozenset[str]]] = [(expr, allow_rng, allow_tl_rng, shadowed_eager)]
        while stack:
            cur, c_rng, c_tl, c_se = stack.pop()
            if isinstance(cur, ast.Lambda):
                for d_n in reversed(list(cur.args.defaults) + [kw for kw in cur.args.kw_defaults if kw is not None]):
                    stack.append((d_n, c_rng, c_tl, c_se))
                continue
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            nodes.append((cur, in_cf))
            if isinstance(cur, ast.Call) and isinstance(cur.func, ast.Lambda):
                lam_p = {
                    a.arg
                    for a in (
                        list(cur.func.args.posonlyargs)
                        + list(cur.func.args.args)
                        + list(cur.func.args.kwonlyargs)
                        + ([cur.func.args.vararg] if cur.func.args.vararg else [])
                        + ([cur.func.args.kwarg] if cur.func.args.kwarg else [])
                    )
                }
                lam_rng = bool(c_rng and ("range" not in lam_p))
                lam_tl = bool(c_tl and ("tl" not in lam_p) and ("triton" not in lam_p))
                lam_se = c_se | frozenset(p for p in lam_p if p in _EAGER_GENERATOR_CONSUMERS)
                stack.append((cur.func.body, lam_rng, lam_tl, lam_se))
                for kw_c in reversed(list(cur.keywords)):
                    stack.append((kw_c, c_rng, c_tl, c_se))
                for arg_c in reversed(list(cur.args)):
                    stack.append((arg_c, c_rng, c_tl, c_se))
                for d_n in reversed(list(cur.func.args.defaults) + [kw for kw in cur.func.args.kw_defaults if kw is not None]):
                    stack.append((d_n, c_rng, c_tl, c_se))
                continue
            for ch in reversed(_iter_reachable_children(cur, allow_builtin_range=c_rng, allow_tl_range=c_tl, shadowed_eager=c_se)):
                stack.append((ch, c_rng, c_tl, c_se))

    def _walk_stmts(stmts: list[ast.stmt], in_cf: bool) -> bool:
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                # Record binding node so nested `def/class BLOCK_M` invalidates static block defaults, without walking body! (Kills R15 P2-10!)
                nodes.append((st, in_cf))
                for dec in getattr(st, "decorator_list", ()):
                    _walk_expr(dec, in_cf)
                if isinstance(st, ast.ClassDef):
                    for base_e in st.bases:
                        _walk_expr(base_e, in_cf)
                    for kw_e in st.keywords:
                        _walk_expr(kw_e, in_cf)
                else:
                    _walk_expr(st.args, in_cf)
                    if st.returns is not None:
                        _walk_expr(st.returns, in_cf)
                continue
            if isinstance(st, (ast.For, ast.AsyncFor)) and _ast_iter_is_definitely_empty(st.iter, allow_builtin_range=allow_rng, allow_tl_range=allow_tl_rng):
                _walk_expr(st.iter, in_cf)
                if st.orelse and not _walk_stmts(st.orelse, in_cf):
                    return False
                continue
            nodes.append((st, in_cf))
            if isinstance(st, (ast.Break, ast.Continue)):
                return False
            if isinstance(st, ast.Return):
                _walk_expr(st.value, in_cf)
                return False
            if isinstance(st, ast.Raise):
                _walk_expr(st.exc, in_cf)
                _walk_expr(st.cause, in_cf)
                return False
            if isinstance(st, ast.Assert):
                _walk_expr(st.test, in_cf)
                tv_a = _ast_static_truth(st.test)
                if tv_a is not True:
                    _walk_expr(st.msg, in_cf)
                if tv_a is False:
                    return False
                continue
            if isinstance(st, ast.If):
                _walk_expr(st.test, in_cf)
                tv = _ast_static_truth(st.test)
                if tv is True:
                    if not _walk_stmts(st.body, in_cf):
                        return False
                elif tv is False:
                    if st.orelse and not _walk_stmts(st.orelse, in_cf):
                        return False
                else:
                    ft_b = _walk_stmts(st.body, True)
                    ft_e = _walk_stmts(st.orelse, True) if st.orelse else True
                    if not (ft_b or ft_e):
                        return False
            elif isinstance(st, ast.While):
                _walk_expr(st.test, in_cf)
                tv = _ast_static_truth(st.test)
                if tv is False:
                    if st.orelse and not _walk_stmts(st.orelse, in_cf):
                        return False
                else:
                    _walk_stmts(st.body, True)
                    may_brk = _ast_body_may_break(st.body, allow_builtin_range=allow_rng, allow_tl_range=allow_tl_rng)
                    ft_e = True
                    if st.orelse and tv is not True:
                        ft_e = _walk_stmts(st.orelse, True)
                    if (tv is True or not ft_e) and not may_brk:
                        return False
            elif isinstance(st, (ast.For, ast.AsyncFor)):
                if isinstance(st.iter, ast.GeneratorExp):
                    nodes.append((st.iter, in_cf))
                    for ch_g in _comp_reachable_children(st.iter, allow_builtin_range=allow_rng, allow_tl_range=allow_tl_rng, shadowed_eager=shadowed_eager):
                        _walk_expr(ch_g, in_cf)
                else:
                    _walk_expr(st.iter, in_cf)
                if _ast_iter_is_definitely_empty(st.iter, allow_builtin_range=allow_rng, allow_tl_range=allow_tl_rng):
                    if st.orelse and not _walk_stmts(st.orelse, in_cf):
                        return False
                    continue
                _walk_expr(st.target, True)
                ft_b = _walk_stmts(st.body, True)
                may_brk, may_cont_b, _ = _ast_stmts_exit_info(
                    st.body, allow_builtin_range=allow_rng, allow_tl_range=allow_tl_rng, treat_with_suppress=False
                )
                body_advances = ft_b or may_cont_b
                if _ast_iter_is_definitely_nonempty(st.iter, allow_builtin_range=allow_rng, allow_tl_range=allow_tl_rng) and not body_advances:
                    if not may_brk:
                        return False
                    continue
                if st.orelse:
                    ft_e = _walk_stmts(st.orelse, True)
                    if not may_brk and not ft_e:
                        return False
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                for item in st.items:
                    _walk_expr(item.context_expr, True)
                    _walk_expr(item.optional_vars, True)
                ft_w_b = _walk_stmts(st.body, True)
                if (not ft_w_b) and _with_body_returns_cleanly(st.body):
                    return False
            elif isinstance(st, TryNode):
                ft_try = _walk_stmts(st.body, True)
                any_h_ft = False
                for h in st.handlers:
                    nodes.append((h, True))
                    _walk_expr(getattr(h, "type", None), True)
                    if _walk_stmts(h.body, True):
                        any_h_ft = True
                if st.orelse and ft_try:
                    ft_try = _walk_stmts(st.orelse, True)
                ft_all = ft_try or any_h_ft
                if st.finalbody:
                    if not _walk_stmts(st.finalbody, True):
                        return False
                if not ft_all:
                    return False
            elif hasattr(ast, "Match") and isinstance(st, ast.Match):
                _walk_expr(st.subject, in_cf)
                any_c_ft = False
                has_irref = False
                for mc in st.cases:
                    _walk_expr(mc.pattern, True)
                    guard_node = getattr(mc, "guard", None)
                    _walk_expr(guard_node, True)
                    gtv = _ast_static_truth(guard_node)
                    if gtv is not False:
                        if _walk_stmts(mc.body, True):
                            any_c_ft = True
                    if _ast_match_pattern_is_irrefutable(mc.pattern) and (guard_node is None or gtv is True):
                        has_irref = True
                        break
                if st.cases and has_irref and not any_c_ft:
                    return False
            else:
                for ch in ast.iter_child_nodes(st):
                    _walk_expr(ch, in_cf)
        return True

    _walk_stmts(func_node.body, False)
    return nodes
