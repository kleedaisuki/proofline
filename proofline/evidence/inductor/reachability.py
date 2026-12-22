"""Shared AST reachability, shadowing and control-flow semantics for generated programs."""
from __future__ import annotations

import ast
import sys
from typing import TypeAlias

from proofline.evidence.inductor.decorators import (
    _ast_dotted_name,
)

# Python 3.11 added exception groups. Both nodes expose the same suite
# fields for this analysis, so each walker handles the same syntax.
if sys.version_info >= (3, 11):
    TryNode: TypeAlias = ast.Try | ast.TryStar
else:
    TryNode: TypeAlias = ast.Try


def _ast_static_truth(expr: ast.AST | None) -> bool | None:
    """Evaluate statically constant boolean truthiness (shared across ptx_perf & hw_evidence; kills R13 P2-10/11 & R14 P2-07!)."""
    if isinstance(expr, ast.Constant):
        return bool(expr.value)
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
        iv = _ast_static_truth(expr.operand)
        return (not iv) if iv is not None else None
    if isinstance(expr, ast.IfExp):
        tv = _ast_static_truth(expr.test)
        if tv is True:
            return _ast_static_truth(expr.body)
        if tv is False:
            return _ast_static_truth(expr.orelse)
        return None
    if isinstance(expr, ast.BoolOp):
        vals = [_ast_static_truth(v) for v in expr.values]
        if isinstance(expr.op, ast.And):
            if any(v is False for v in vals):
                return False
            if all(v is True for v in vals):
                return True
            return None
        if isinstance(expr.op, ast.Or):
            if any(v is True for v in vals):
                return True
            if all(v is False for v in vals):
                return False
            return None
    return None


def _ast_iter_is_definitely_empty(
    expr: ast.AST | None,
    *,
    allow_builtin_range: bool = True,
    allow_tl_range: bool = True,
) -> bool:
    """Return True iff iterable expression is a statically empty literal Tuple/List/Set/Dict/str/bytes or 0-len range (kills R16 P2-05 & R18 P1-08!)."""
    if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
        return len(expr.elts) == 0
    if isinstance(expr, ast.Dict):
        return len(expr.keys) == 0
    if isinstance(expr, ast.Constant) and isinstance(expr.value, (str, bytes)):
        return len(expr.value) == 0
    rlen = _ast_static_range_len(expr, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range)
    return rlen == 0 if rlen is not None else False


def _ast_static_const_int(expr: ast.AST | None) -> int | None:
    if isinstance(expr, ast.Constant) and isinstance(expr.value, int) and not isinstance(expr.value, bool):
        return int(expr.value)
    if (
        isinstance(expr, ast.UnaryOp)
        and isinstance(expr.op, (ast.UAdd, ast.USub))
        and isinstance(expr.operand, ast.Constant)
        and isinstance(expr.operand.value, int)
        and not isinstance(expr.operand.value, bool)
    ):
        v = int(expr.operand.value)
        return -v if isinstance(expr.op, ast.USub) else v
    return None


def _ast_static_range_len(
    expr: ast.AST | None,
    *,
    allow_builtin_range: bool = True,
    allow_tl_range: bool = True,
) -> int | None:
    if not isinstance(expr, ast.Call) or expr.keywords:
        return None
    fn_nm = _ast_dotted_name(expr.func)
    if fn_nm == "range":
        if not allow_builtin_range:
            return None
    elif fn_nm in ("tl.range", "triton.language.range", "tl.static_range", "triton.language.static_range"):
        if not allow_tl_range:
            return None
    else:
        return None
    if not (1 <= len(expr.args) <= 3):
        return None
    c_args: list[int] = []
    for a in expr.args:
        iv = _ast_static_const_int(a)
        if iv is None:
            return None
        c_args.append(iv)
    start, stop, step = (
        (0, c_args[0], 1)
        if len(c_args) == 1
        else (c_args[0], c_args[1], 1 if len(c_args) == 2 else c_args[2])
    )
    if step == 0:
        return None
    if (step > 0 and stop <= start) or (step < 0 and stop >= start):
        return 0
    return (abs(stop - start) + abs(step) - 1) // abs(step)


def _ast_iter_is_definitely_nonempty(
    expr: ast.AST | None,
    *,
    allow_builtin_range: bool = True,
    allow_tl_range: bool = True,
) -> bool:
    """Return True iff iterable expression statically yields at least 1 element without dynamic calls (kills R17 P1-05 & R18 P1-08!)."""
    if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
        return len(expr.elts) > 0 and not any(isinstance(el, ast.Starred) for el in expr.elts)
    if isinstance(expr, ast.Dict):
        return any(k is not None for k in expr.keys)
    if isinstance(expr, ast.Constant) and isinstance(expr.value, (str, bytes)):
        return len(expr.value) > 0
    rlen = _ast_static_range_len(expr, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range)
    return (rlen is not None and rlen > 0)


def _ast_scope_range_flags(
    stmts: list[ast.stmt],
    extra_bound_names: set[str] | None = None,
    *,
    _srf_memo: dict[tuple[int, frozenset[str] | None], tuple[bool, bool]] | None = None,
    _cgk_memo: dict[tuple[int, bool, bool], tuple[set[str], set[str]]] | None = None,
) -> tuple[bool, bool]:
    """Return `(allow_builtin_range, allow_tl_range)` checking lexical bindings/shadowing without descending into nested def/class/lambda bodies."""
    srf_m = _srf_memo if _srf_memo is not None else {}
    cgk_m = _cgk_memo if _cgk_memo is not None else {}
    eb_key = frozenset(extra_bound_names) if extra_bound_names else None
    mkey = (id(stmts), eb_key)
    cached_srf = srf_m.get(mkey)
    if cached_srf is not None:
        return cached_srf
    range_shadowed = bool(extra_bound_names and "range" in extra_bound_names)
    tl_range_shadowed = bool(extra_bound_names and ("tl" in extra_bound_names or "triton" in extra_bound_names))
    stack: list[ast.AST] = list(stmts)
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if cur.name == "range":
                range_shadowed = True
            elif cur.name in ("tl", "triton"):
                tl_range_shadowed = True
            if isinstance(cur, ast.ClassDef):
                cgk_def, cgk_may = _ast_class_global_killed_split(cur, _srf_memo=srf_m, _cgk_memo=cgk_m)
                cgk = cgk_def | cgk_may
                if "range" in cgk:
                    range_shadowed = True
                if "tl" in cgk or "triton" in cgk:
                    tl_range_shadowed = True
                for b_n in list(cur.decorator_list) + list(cur.bases) + list(cur.keywords):
                    stack.append(b_n)
            else:
                for d_n in list(cur.decorator_list) + list(cur.args.defaults) + [k for k in cur.args.kw_defaults if k is not None]:
                    stack.append(d_n)
                if cur.returns is not None:
                    stack.append(cur.returns)
            continue
        if isinstance(cur, ast.Lambda):
            for d_n in list(cur.args.defaults) + [k for k in cur.args.kw_defaults if k is not None]:
                stack.append(d_n)
            continue
        if isinstance(cur, (ast.Import, ast.ImportFrom)):
            imp_names, is_star = _ast_import_bound_names(cur)
            if is_star or "range" in imp_names:
                range_shadowed = True
            if isinstance(cur, ast.Import):
                for al in cur.names:
                    b_id = al.asname if al.asname else (al.name.split(".", 1)[0] if al.name else "")
                    if b_id == "triton" and not (al.name == "triton" or al.name.startswith("triton.")):
                        tl_range_shadowed = True
                    elif b_id == "tl" and al.name != "triton.language":
                        tl_range_shadowed = True
            else:
                if is_star:
                    if cur.module not in ("triton", "triton.language"):
                        tl_range_shadowed = True
                else:
                    for al in cur.names:
                        b_id = al.asname or al.name
                        if b_id == "triton" and cur.module != "triton":
                            tl_range_shadowed = True
                        elif b_id == "tl" and not (cur.module == "triton" and al.name == "language"):
                            tl_range_shadowed = True
            continue
        if isinstance(cur, ast.Name) and isinstance(cur.ctx, (ast.Store, ast.Del)):
            if cur.id == "range":
                range_shadowed = True
            elif cur.id in ("tl", "triton"):
                tl_range_shadowed = True
        elif isinstance(cur, ast.Attribute) and isinstance(cur.ctx, (ast.Store, ast.Del)):
            dn = _ast_dotted_name(cur)
            if dn in ("tl.range", "triton.language.range", "tl.static_range", "triton.language.static_range"):
                tl_range_shadowed = True
        elif isinstance(cur, ast.ExceptHandler):
            if cur.name == "range":
                range_shadowed = True
            elif cur.name in ("tl", "triton"):
                tl_range_shadowed = True
        elif hasattr(ast, "MatchAs") and isinstance(cur, (ast.MatchAs, ast.MatchStar)):
            nm_m = getattr(cur, "name", None)
            if nm_m == "range":
                range_shadowed = True
            elif nm_m in ("tl", "triton"):
                tl_range_shadowed = True
        elif hasattr(ast, "MatchMapping") and isinstance(cur, ast.MatchMapping):
            rest_m = getattr(cur, "rest", None)
            if rest_m == "range":
                range_shadowed = True
            elif rest_m in ("tl", "triton"):
                tl_range_shadowed = True
        elif isinstance(cur, ast.Assign):
            for tgt in cur.targets:
                if isinstance(tgt, ast.Name) and tgt.id in ("tl", "triton"):
                    tl_range_shadowed = True
        stack.extend(ast.iter_child_nodes(cur))
    res_srf = ((not range_shadowed), (not tl_range_shadowed))
    srf_m[mkey] = res_srf
    return res_srf


def _ast_scope_shadowed_eager(
    stmts: list[ast.stmt],
    extra_bound_names: set[str] | None = None,
) -> frozenset[str]:
    """Collect any eager-generator-consumer built-in names shadowed in the given lexical scope."""
    shadowed: set[str] = {nm for nm in (extra_bound_names or ()) if nm in _EAGER_GENERATOR_CONSUMERS}
    stack: list[ast.AST] = list(stmts)
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if cur.name in _EAGER_GENERATOR_CONSUMERS:
                shadowed.add(cur.name)
            if isinstance(cur, ast.ClassDef):
                for b_n in list(cur.decorator_list) + list(cur.bases) + list(cur.keywords):
                    stack.append(b_n)
            else:
                for d_n in list(cur.decorator_list) + list(cur.args.defaults) + [k for k in cur.args.kw_defaults if k is not None]:
                    stack.append(d_n)
                if cur.returns is not None:
                    stack.append(cur.returns)
            continue
        if isinstance(cur, ast.Lambda):
            for d_n in list(cur.args.defaults) + [k for k in cur.args.kw_defaults if k is not None]:
                stack.append(d_n)
            continue
        if isinstance(cur, (ast.Import, ast.ImportFrom)):
            imp_names, is_star = _ast_import_bound_names(cur)
            if is_star:
                shadowed.update(_EAGER_GENERATOR_CONSUMERS)
                break
            shadowed.update(nm for nm in imp_names if nm in _EAGER_GENERATOR_CONSUMERS)
            continue
        if isinstance(cur, ast.Name) and isinstance(cur.ctx, (ast.Store, ast.Del)) and cur.id in _EAGER_GENERATOR_CONSUMERS:
            shadowed.add(cur.id)
        elif isinstance(cur, ast.ExceptHandler) and cur.name in _EAGER_GENERATOR_CONSUMERS:
            shadowed.add(cur.name)
        elif hasattr(ast, "MatchAs") and isinstance(cur, (ast.MatchAs, ast.MatchStar)):
            nm_m = getattr(cur, "name", None)
            if nm_m in _EAGER_GENERATOR_CONSUMERS:
                shadowed.add(nm_m)
        elif hasattr(ast, "MatchMapping") and isinstance(cur, ast.MatchMapping):
            rest_m = getattr(cur, "rest", None)
            if rest_m in _EAGER_GENERATOR_CONSUMERS:
                shadowed.add(rest_m)
        stack.extend(ast.iter_child_nodes(cur))
    return frozenset(shadowed)


def _collect_class_lexical_globals(stmts: list[ast.stmt]) -> set[str]:
    """Lexically collect all `global` names in a ClassDef block regardless of static reachability (kills R22 P1-03!)."""
    globs: set[str] = set()
    stack: list[ast.AST] = list(stmts)
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(cur, ast.Global):
            globs.update(cur.names)
        else:
            for ch in ast.iter_child_nodes(cur):
                stack.append(ch)
    return globs


def _ast_class_global_killed_split(
    class_node: ast.ClassDef,
    *,
    allow_builtin_range: bool = True,
    allow_tl_range: bool = True,
    _srf_memo: dict[tuple[int, frozenset[str] | None], tuple[bool, bool]] | None = None,
    _cgk_memo: dict[tuple[int, bool, bool], tuple[set[str], set[str]]] | None = None,
) -> tuple[set[str], set[str]]:
    """Collect `(definitely_killed, maybe_killed)` module globals written under `global` inside an immediately executed ClassDef body."""
    srf_m = _srf_memo if _srf_memo is not None else {}
    cgk_m = _cgk_memo if _cgk_memo is not None else {}
    mkey = (id(class_node), bool(allow_builtin_range), bool(allow_tl_range))
    cached_ck = cgk_m.get(mkey)
    if cached_ck is not None:
        return set(cached_ck[0]), set(cached_ck[1])

    declared_globals: set[str] = _collect_class_lexical_globals(class_node.body)
    def_written: set[str] = set()
    may_written: set[str] = set()
    nested_def: set[str] = set()
    nested_may: set[str] = set()
    cls_rng_s, cls_tl_s = _ast_scope_range_flags(class_node.body, _srf_memo=srf_m, _cgk_memo=cgk_m)
    eff_rng = bool(allow_builtin_range and cls_rng_s)
    eff_tl = bool(allow_tl_range and cls_tl_s)
    cls_shadowed_eager = _ast_scope_shadowed_eager(class_node.body)

    def _rec_expr(e_n: ast.AST | None, is_def: bool, *, expand_gen: bool = False) -> None:
        if e_n is None:
            return
        dw, mw = _ast_expr_walrus_split(
            e_n,
            allow_builtin_range=eff_rng,
            allow_tl_range=eff_tl,
            expand_top_genexp=expand_gen,
            shadowed_eager=cls_shadowed_eager,
        )
        if is_def:
            def_written.update(dw)
            may_written.update(mw)
        else:
            may_written.update(dw | mw)

    def _mark_names(nms: set[str], is_def: bool) -> None:
        if is_def:
            def_written.update(nms)
        else:
            may_written.update(nms)

    def _walk_class_stmts(stmts: list[ast.stmt], is_def: bool) -> bool:
        for st in stmts:
            if isinstance(st, ast.Global):
                declared_globals.update(st.names)
            elif isinstance(st, (ast.Break, ast.Continue, ast.Return)):
                if isinstance(st, ast.Return):
                    _rec_expr(st.value, is_def)
                return False
            elif isinstance(st, ast.Expr):
                _rec_expr(st.value, is_def)
            elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _mark_names({st.name}, is_def)
                for dec in st.decorator_list:
                    _rec_expr(dec, is_def)
                _rec_expr(st.args, is_def)
                _rec_expr(st.returns, is_def)
            elif isinstance(st, ast.ClassDef):
                _mark_names({st.name}, is_def)
                for dec in st.decorator_list:
                    _rec_expr(dec, is_def)
                for b in st.bases:
                    _rec_expr(b, is_def)
                for kw in st.keywords:
                    _rec_expr(kw, is_def)
                nd_k, nm_k = _ast_class_global_killed_split(
                    st, allow_builtin_range=eff_rng, allow_tl_range=eff_tl, _srf_memo=srf_m, _cgk_memo=cgk_m
                )
                if is_def:
                    nested_def.update(nd_k)
                    nested_may.update(nm_k)
                else:
                    nested_may.update(nd_k | nm_k)
            elif isinstance(st, ast.Assign):
                _rec_expr(st.value, is_def)
                for tgt in st.targets:
                    _rec_expr(tgt, is_def)
                    _mark_names(_ast_assigned_name_ids(tgt), is_def)
            elif isinstance(st, ast.AnnAssign):
                _rec_expr(st.annotation, is_def)
                if st.value is not None:
                    _rec_expr(st.target, is_def)
                    _rec_expr(st.value, is_def)
                    _mark_names(_ast_assigned_name_ids(st.target), is_def)
            elif isinstance(st, ast.AugAssign):
                _rec_expr(st.value, is_def)
                _mark_names(_ast_assigned_name_ids(st.target), is_def)
            elif isinstance(st, ast.Delete):
                for dt in st.targets:
                    _mark_names(_ast_assigned_name_ids(dt), is_def)
            elif isinstance(st, (ast.Import, ast.ImportFrom)):
                imp_names, is_star = _ast_import_bound_names(st)
                _mark_names(declared_globals if is_star else imp_names, is_def)
            elif isinstance(st, ast.Raise):
                _rec_expr(st.exc, is_def)
                _rec_expr(st.cause, is_def)
                return False
            elif isinstance(st, ast.Assert):
                _rec_expr(st.test, is_def)
                tv_a = _ast_static_truth(st.test)
                if st.msg is not None and tv_a is not True:
                    _rec_expr(st.msg, False)
                if tv_a is False:
                    return False
            elif isinstance(st, (ast.For, ast.AsyncFor)):
                _rec_expr(st.iter, is_def, expand_gen=True)
                if not _ast_iter_is_definitely_empty(st.iter, allow_builtin_range=eff_rng, allow_tl_range=eff_tl):
                    iter_ne = _ast_iter_is_definitely_nonempty(st.iter, allow_builtin_range=eff_rng, allow_tl_range=eff_tl)
                    in_def = bool(is_def and iter_ne)
                    _mark_names(_ast_assigned_name_ids(st.target), in_def)
                    _walk_class_stmts(st.body, in_def)
                if st.orelse and not _walk_class_stmts(st.orelse, False):
                    if _ast_iter_is_definitely_empty(st.iter, allow_builtin_range=eff_rng, allow_tl_range=eff_tl):
                        return False
            elif isinstance(st, ast.If):
                _rec_expr(st.test, is_def)
                tv = _ast_static_truth(st.test)
                if tv is True:
                    if not _walk_class_stmts(st.body, is_def):
                        return False
                elif tv is False:
                    if not _walk_class_stmts(st.orelse, is_def):
                        return False
                else:
                    ft_b = _walk_class_stmts(st.body, False)
                    ft_e = _walk_class_stmts(st.orelse, False) if st.orelse else True
                    if not ft_b and not ft_e:
                        return False
            elif isinstance(st, ast.While):
                _rec_expr(st.test, is_def)
                tv = _ast_static_truth(st.test)
                if tv is not False:
                    _walk_class_stmts(st.body, bool(is_def and tv is True))
                if tv is not True and st.orelse:
                    ft_we = _walk_class_stmts(st.orelse, False)
                    if tv is False and not ft_we:
                        return False
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                for item in st.items:
                    _rec_expr(item.context_expr, is_def)
                    if item.optional_vars is not None:
                        _mark_names(_ast_assigned_name_ids(item.optional_vars), is_def)
                ft_wc = _walk_class_stmts(st.body, is_def)
                if not ft_wc and _with_body_returns_cleanly(st.body):
                    return False
            elif isinstance(st, TryNode):
                def _stmt_cannot_raise_cls(sub_s: ast.stmt) -> bool:
                    if isinstance(sub_s, (ast.Global, ast.Pass)):
                        return True
                    if isinstance(sub_s, ast.Expr):
                        return _expr_cannot_raise_simple(sub_s.value)
                    if isinstance(sub_s, ast.Assign):
                        return all(isinstance(t, ast.Name) for t in sub_s.targets) and _expr_cannot_raise_simple(sub_s.value)
                    return False

                first_raises = bool(st.body and isinstance(st.body[0], ast.Raise))
                has_try_redirect = bool(st.handlers or st.finalbody)
                try_cur_def = is_def
                ft_tc = True
                for b_st in st.body:
                    if has_try_redirect and not _stmt_cannot_raise_cls(b_st):
                        try_cur_def = False
                    if not _walk_class_stmts([b_st], try_cur_def):
                        ft_tc = False
                        break
                ft_hs = False
                for h_idx, h in enumerate(st.handlers):
                    h_type_def = bool(is_def and first_raises and h_idx == 0)
                    _rec_expr(getattr(h, "type", None), h_type_def)
                    if isinstance(h.name, str):
                        _mark_names({h.name}, False)
                    if _walk_class_stmts(h.body, False):
                        ft_hs = True
                ft_el = _walk_class_stmts(st.orelse, False) if (st.orelse and ft_tc) else ft_tc
                ft_fn = _walk_class_stmts(st.finalbody, is_def) if st.finalbody else True
                if not ft_fn or (not ft_el and not ft_hs):
                    return False
            elif hasattr(ast, "Match") and isinstance(st, ast.Match):
                _rec_expr(st.subject, is_def)
                for mc in st.cases:
                    _mark_names(_ast_match_pattern_names(mc.pattern), False)
                    _rec_expr(getattr(mc, "guard", None), False)
                    _walk_class_stmts(mc.body, False)

        return True

    _walk_class_stmts(class_node.body, True)
    def_out = (declared_globals & def_written) | nested_def
    may_out = ((declared_globals & may_written) | nested_may) - def_out
    cgk_m[mkey] = (set(def_out), set(may_out))
    return def_out, may_out


def _ast_class_global_killed_names(
    class_node: ast.ClassDef,
    *,
    allow_builtin_range: bool = True,
    allow_tl_range: bool = True,
) -> set[str]:
    """Return module-global names definitely written under explicit `global` declarations inside an immediately executed ClassDef body."""
    return _ast_class_global_killed_split(
        class_node, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range
    )[0]


_EAGER_GENERATOR_CONSUMERS = frozenset(
    {"list", "tuple", "set", "frozenset", "dict", "sum", "any", "all", "min", "max", "sorted", "next"}
)


def _ast_const_cmp_pair_truth(left_n: ast.AST, op: ast.cmpop, right_n: ast.AST) -> bool | None:
    if not (isinstance(left_n, ast.Constant) and isinstance(right_n, ast.Constant)):
        return None
    lv, rv = left_n.value, right_n.value
    try:
        if isinstance(op, ast.Eq):
            return bool(lv == rv)
        if isinstance(op, ast.NotEq):
            return bool(lv != rv)
        if isinstance(op, ast.Is):
            return bool(lv is rv)
        if isinstance(op, ast.IsNot):
            return bool(lv is not rv)
        if isinstance(lv, (int, float, bool)) and isinstance(rv, (int, float, bool)):
            if isinstance(op, ast.Lt):
                return bool(lv < rv)
            if isinstance(op, ast.LtE):
                return bool(lv <= rv)
            if isinstance(op, ast.Gt):
                return bool(lv > rv)
            if isinstance(op, ast.GtE):
                return bool(lv >= rv)
        elif isinstance(lv, str) and isinstance(rv, str):
            if isinstance(op, ast.Lt):
                return bool(lv < rv)
            if isinstance(op, ast.LtE):
                return bool(lv <= rv)
            if isinstance(op, ast.Gt):
                return bool(lv > rv)
            if isinstance(op, ast.GtE):
                return bool(lv >= rv)
    except Exception:
        return None
    return None


Comprehension: TypeAlias = ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp


def _comprehension_payload(node: Comprehension) -> tuple[ast.expr, ...]:
    """Expressions evaluated for each surviving iteration, in source order."""
    if isinstance(node, ast.DictComp):
        # CPython 3.15 stores {**mapping for ...} in key, with value=None.
        return (node.key,) if node.value is None else (node.key, node.value)
    return (node.elt,)


def _comp_reachable_children(
    comp_node: Comprehension,
    *,
    allow_builtin_range: bool = True,
    allow_tl_range: bool = True,
    shadowed_eager: frozenset[str] = frozenset(),
) -> list[ast.AST]:
    children: list[ast.AST] = []
    for comp in comp_node.generators:
        if isinstance(comp.iter, ast.GeneratorExp):
            children.extend(
                _comp_reachable_children(
                    comp.iter,
                    allow_builtin_range=allow_builtin_range,
                    allow_tl_range=allow_tl_range,
                    shadowed_eager=shadowed_eager,
                )
            )
        else:
            children.append(comp.iter)
        if _ast_iter_is_definitely_empty(comp.iter, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range):
            return children
        children.append(comp.target)
        for if_e in comp.ifs:
            children.append(if_e)
            if _ast_static_truth(if_e) is False:
                return children
    children.extend(_comprehension_payload(comp_node))
    return children


def _iter_reachable_children(
    cur: ast.AST,
    *,
    enter_called_lambdas: bool = True,
    allow_builtin_range: bool = True,
    allow_tl_range: bool = True,
    shadowed_eager: frozenset[str] = frozenset(),
) -> list[ast.AST]:
    """Return statically reachable child AST nodes in evaluation order (handles If/While/IfExp/BoolOp/Compare, Comp empty iters, direct-called Lambda, & eager GeneratorExp)."""
    if isinstance(cur, ast.If):
        tv = _ast_static_truth(cur.test)
        if tv is True:
            return [cur.test] + list(cur.body)
        if tv is False:
            return [cur.test] + list(cur.orelse)
    elif isinstance(cur, ast.While):
        tv = _ast_static_truth(cur.test)
        if tv is False:
            return [cur.test] + list(cur.orelse)
    elif isinstance(cur, ast.IfExp):
        tv = _ast_static_truth(cur.test)
        if tv is True:
            return [cur.test, cur.body]
        if tv is False:
            return [cur.test, cur.orelse]
    elif isinstance(cur, ast.BoolOp):
        vals: list[ast.AST] = []
        stop_v = False if isinstance(cur.op, ast.And) else True
        for v in cur.values:
            vals.append(v)
            if _ast_static_truth(v) is stop_v:
                break
        return vals
    elif isinstance(cur, ast.Compare):
        ch_cmp: list[ast.AST] = [cur.left]
        prev_n = cur.left
        for op_c, cmp_e in zip(cur.ops, cur.comparators):
            ch_cmp.append(cmp_e)
            if _ast_const_cmp_pair_truth(prev_n, op_c, cmp_e) is False:
                break
            prev_n = cmp_e
        return ch_cmp
    elif isinstance(cur, ast.Call):
        ch_call: list[ast.AST] = []
        is_eager_gen = (
            (isinstance(cur.func, ast.Name) and cur.func.id in _EAGER_GENERATOR_CONSUMERS and cur.func.id not in shadowed_eager)
            or (
                isinstance(cur.func, ast.Attribute)
                and cur.func.attr == "join"
                and isinstance(cur.func.value, ast.Constant)
                and isinstance(cur.func.value.value, str)
            )
            or (
                isinstance(cur.func, ast.Attribute)
                and cur.func.attr == "fromkeys"
                and isinstance(cur.func.value, ast.Name)
                and cur.func.value.id == "dict"
                and "dict" not in shadowed_eager
            )
            or (
                isinstance(cur.func, ast.Attribute)
                and cur.func.attr == "from_iterable"
                and (
                    (isinstance(cur.func.value, ast.Name) and cur.func.value.id == "chain" and "chain" not in shadowed_eager)
                    or (
                        isinstance(cur.func.value, ast.Attribute)
                        and cur.func.value.attr == "chain"
                        and isinstance(cur.func.value.value, ast.Name)
                        and cur.func.value.value.id == "itertools"
                        and "itertools" not in shadowed_eager
                    )
                )
            )
        )
        if isinstance(cur.func, ast.Lambda):
            ch_call.extend(cur.func.args.defaults)
            ch_call.extend(kw for kw in cur.func.args.kw_defaults if kw is not None)
            ch_call.extend(cur.args)
            ch_call.extend(cur.keywords)
            if enter_called_lambdas:
                ch_call.append(cur.func.body)
            return ch_call
        ch_call.append(cur.func)
        for a in cur.args:
            if is_eager_gen and isinstance(a, ast.GeneratorExp):
                ch_call.extend(
                    _comp_reachable_children(
                        a,
                        allow_builtin_range=allow_builtin_range,
                        allow_tl_range=allow_tl_range,
                        shadowed_eager=shadowed_eager,
                    )
                )
            else:
                ch_call.append(a)
        for kw in cur.keywords:
            if is_eager_gen and isinstance(kw.value, ast.GeneratorExp):
                ch_call.extend(
                    _comp_reachable_children(
                        kw.value,
                        allow_builtin_range=allow_builtin_range,
                        allow_tl_range=allow_tl_range,
                        shadowed_eager=shadowed_eager,
                    )
                )
            else:
                ch_call.append(kw)
        return ch_call
    elif isinstance(cur, ast.Starred) and isinstance(cur.value, ast.GeneratorExp):
        return _comp_reachable_children(
            cur.value,
            allow_builtin_range=allow_builtin_range,
            allow_tl_range=allow_tl_range,
            shadowed_eager=shadowed_eager,
        )
    elif isinstance(cur, (ast.ListComp, ast.SetComp, ast.DictComp)):
        return _comp_reachable_children(
            cur,
            allow_builtin_range=allow_builtin_range,
            allow_tl_range=allow_tl_range,
            shadowed_eager=shadowed_eager,
        )
    elif isinstance(cur, ast.Lambda):
        return list(cur.args.defaults) + [kw for kw in cur.args.kw_defaults if kw is not None]
    elif isinstance(cur, ast.GeneratorExp):
        return [cur.generators[0].iter] if cur.generators else []
    elif isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return []
    return list(ast.iter_child_nodes(cur))


def _iter_reachable_expr_nodes(
    node: ast.AST | None,
    *,
    enter_called_lambdas: bool = True,
    allow_builtin_range: bool = True,
    allow_tl_range: bool = True,
    shadowed_eager: frozenset[str] = frozenset(),
) -> list[ast.AST]:
    """Collect reachable expression nodes within current scope (skips def/class & lazy lambda body while inspecting lambda defaults)."""
    if node is None:
        return []
    out: list[ast.AST] = []
    stack: list[tuple[ast.AST, frozenset[str]]] = [(node, shadowed_eager)]
    while stack:
        cur, c_se = stack.pop()
        if isinstance(cur, ast.Lambda):
            for d_n in reversed(list(cur.args.defaults) + [kw for kw in cur.args.kw_defaults if kw is not None]):
                stack.append((d_n, c_se))
            continue
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        out.append(cur)
        if enter_called_lambdas and isinstance(cur, ast.Call) and isinstance(cur.func, ast.Lambda):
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
            lam_se = c_se | frozenset(p for p in lam_p if p in _EAGER_GENERATOR_CONSUMERS)
            for d_n in reversed(list(cur.func.args.defaults) + [kw for kw in cur.func.args.kw_defaults if kw is not None]):
                stack.append((d_n, c_se))
            for arg_c in reversed(list(cur.args)):
                stack.append((arg_c, c_se))
            for kw_c in reversed(list(cur.keywords)):
                stack.append((kw_c, c_se))
            stack.append((cur.func.body, lam_se))
            continue
        children = _iter_reachable_children(
            cur,
            enter_called_lambdas=enter_called_lambdas,
            allow_builtin_range=allow_builtin_range,
            allow_tl_range=allow_tl_range,
            shadowed_eager=c_se,
        )
        for ch in reversed(children):
            stack.append((ch, c_se))
    return out


def _ast_assigned_name_ids(target_n: ast.AST | None) -> set[str]:
    if target_n is None:
        return set()
    if isinstance(target_n, ast.Name):
        return {target_n.id}
    if isinstance(target_n, (ast.Tuple, ast.List)):
        out_ids: set[str] = set()
        for el in target_n.elts:
            out_ids |= _ast_assigned_name_ids(el)
        return out_ids
    if isinstance(target_n, ast.Starred):
        return _ast_assigned_name_ids(target_n.value)
    return set()


def _ast_import_bound_names(stmt: ast.Import | ast.ImportFrom) -> tuple[set[str], bool]:
    """Return `(bound_names, is_wildcard_import)` for Import / ImportFrom statements (kills R13 P1-14!)."""
    names: set[str] = set()
    if isinstance(stmt, ast.Import):
        for al in stmt.names:
            if al.asname:
                names.add(al.asname)
            elif al.name:
                names.add(al.name.split(".", 1)[0])
        return names, False
    for al in stmt.names:
        if al.name == "*":
            return names, True
        names.add(al.asname or al.name)
    return names, False


def _ast_expr_walrus_split(
    node: ast.AST | None,
    *,
    allow_builtin_range: bool = True,
    allow_tl_range: bool = True,
    expand_top_genexp: bool = False,
    shadowed_eager: frozenset[str] = frozenset(),
) -> tuple[set[str], set[str]]:
    """Return `(definitely_executed_walrus_names, possibly_executed_walrus_names)` isolating short-circuit/conditional targets (kills R20 P1-08!)."""
    if node is None:
        return set(), set()
    def_out: set[str] = set()
    may_out: set[str] = set()
    stack: list[tuple[ast.AST | None, bool, bool, bool, bool, frozenset[str]]] = [
        (node, True, allow_builtin_range, allow_tl_range, expand_top_genexp, shadowed_eager)
    ]
    while stack:
        cur, c_def, c_rng, c_tl, exp_gen, c_se = stack.pop()
        if cur is None:
            continue
        if isinstance(cur, ast.NamedExpr):
            tgts = _ast_assigned_name_ids(cur.target)
            if c_def:
                def_out.update(tgts)
            else:
                may_out.update(tgts)
            stack.append((cur.value, c_def, c_rng, c_tl, False, c_se))
        elif isinstance(cur, ast.BoolOp):
            stop_v = False if isinstance(cur.op, ast.And) else True
            still_def = c_def
            items_b: list[tuple[ast.AST, bool, bool, bool, bool, frozenset[str]]] = []
            for v in cur.values:
                items_b.append((v, still_def, c_rng, c_tl, False, c_se))
                tv_v = _ast_static_truth(v)
                if tv_v is stop_v:
                    break
                if tv_v is None:
                    still_def = False
            stack.extend(reversed(items_b))
        elif isinstance(cur, ast.Compare):
            items_cmp: list[tuple[ast.AST, bool, bool, bool, bool, frozenset[str]]] = [(cur.left, c_def, c_rng, c_tl, False, c_se)]
            still_def_c = c_def
            prev_cn = cur.left
            for op_c, cmp_e in zip(cur.ops, cur.comparators):
                items_cmp.append((cmp_e, still_def_c, c_rng, c_tl, False, c_se))
                t_pair = _ast_const_cmp_pair_truth(prev_cn, op_c, cmp_e)
                if t_pair is False:
                    break
                if t_pair is None:
                    still_def_c = False
                prev_cn = cmp_e
            stack.extend(reversed(items_cmp))
        elif isinstance(cur, ast.IfExp):
            stack.append((cur.test, c_def, c_rng, c_tl, False, c_se))
            tv_i = _ast_static_truth(cur.test)
            if tv_i is True:
                stack.append((cur.body, c_def, c_rng, c_tl, False, c_se))
            elif tv_i is False:
                stack.append((cur.orelse, c_def, c_rng, c_tl, False, c_se))
            else:
                stack.append((cur.orelse, False, c_rng, c_tl, False, c_se))
                stack.append((cur.body, False, c_rng, c_tl, False, c_se))
        elif isinstance(cur, ast.Call):
            is_eager_gen = (
                (isinstance(cur.func, ast.Name) and cur.func.id in _EAGER_GENERATOR_CONSUMERS and cur.func.id not in c_se)
                or (
                    isinstance(cur.func, ast.Attribute)
                    and cur.func.attr == "join"
                    and isinstance(cur.func.value, ast.Constant)
                    and isinstance(cur.func.value.value, str)
                )
                or (
                    isinstance(cur.func, ast.Attribute)
                    and cur.func.attr == "fromkeys"
                    and isinstance(cur.func.value, ast.Name)
                    and cur.func.value.id == "dict"
                    and "dict" not in c_se
                )
                or (
                    isinstance(cur.func, ast.Attribute)
                    and cur.func.attr == "from_iterable"
                    and (
                        (isinstance(cur.func.value, ast.Name) and cur.func.value.id == "chain" and "chain" not in c_se)
                        or (
                            isinstance(cur.func.value, ast.Attribute)
                            and cur.func.value.attr == "chain"
                            and isinstance(cur.func.value.value, ast.Name)
                            and cur.func.value.value.id == "itertools"
                            and "itertools" not in c_se
                        )
                    )
                )
            )
            if isinstance(cur.func, ast.Lambda):
                for kw in reversed(list(cur.keywords)):
                    stack.append((kw, c_def, c_rng, c_tl, False, c_se))
                for a in reversed(list(cur.args)):
                    stack.append((a, c_def, c_rng, c_tl, False, c_se))
                for kw_d in reversed(list(cur.func.args.kw_defaults)):
                    if kw_d is not None:
                        stack.append((kw_d, c_def, c_rng, c_tl, False, c_se))
                for d_n in reversed(list(cur.func.args.defaults)):
                    stack.append((d_n, c_def, c_rng, c_tl, False, c_se))
            else:
                for kw in reversed(list(cur.keywords)):
                    if is_eager_gen and isinstance(kw.value, ast.GeneratorExp):
                        stack.append((kw.value, c_def, c_rng, c_tl, True, c_se))
                    else:
                        stack.append((kw, c_def, c_rng, c_tl, False, c_se))
                for a in reversed(list(cur.args)):
                    if is_eager_gen and isinstance(a, ast.GeneratorExp):
                        stack.append((a, c_def, c_rng, c_tl, True, c_se))
                    else:
                        stack.append((a, c_def, c_rng, c_tl, False, c_se))
                stack.append((cur.func, c_def, c_rng, c_tl, False, c_se))
        elif isinstance(cur, ast.Starred) and isinstance(cur.value, ast.GeneratorExp):
            stack.append((cur.value, c_def, c_rng, c_tl, True, c_se))
        elif isinstance(cur, ast.GeneratorExp) and not exp_gen:
            if cur.generators:
                stack.append((cur.generators[0].iter, c_def, c_rng, c_tl, False, c_se))
        elif isinstance(cur, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            comp_items: list[tuple[ast.AST, bool, bool, bool, bool, frozenset[str]]] = []
            stopped_empty = False
            for idx_g, comp in enumerate(cur.generators):
                is_sub_gen = isinstance(comp.iter, ast.GeneratorExp)
                comp_items.append((comp.iter, c_def and (idx_g == 0), c_rng, c_tl, is_sub_gen, c_se))
                if _ast_iter_is_definitely_empty(comp.iter, allow_builtin_range=c_rng, allow_tl_range=c_tl):
                    stopped_empty = True
                    break
                comp_items.append((comp.target, False, c_rng, c_tl, False, c_se))
                for if_e in comp.ifs:
                    comp_items.append((if_e, False, c_rng, c_tl, False, c_se))
                    if _ast_static_truth(if_e) is False:
                        stopped_empty = True
                        break
                if stopped_empty:
                    break
            if not stopped_empty:
                g0 = cur.generators[0] if len(cur.generators) == 1 else None
                elt_def = bool(
                    c_def
                    and g0 is not None
                    and not g0.ifs
                    and _ast_iter_is_definitely_nonempty(g0.iter, allow_builtin_range=c_rng, allow_tl_range=c_tl)
                )
                for payload in _comprehension_payload(cur):
                    comp_items.append((payload, elt_def, c_rng, c_tl, False, c_se))
            stack.extend(reversed(comp_items))
        elif isinstance(cur, ast.Lambda):
            for kw_d in reversed(list(cur.args.kw_defaults)):
                if kw_d is not None:
                    stack.append((kw_d, c_def, c_rng, c_tl, False, c_se))
            for d_n in reversed(list(cur.args.defaults)):
                stack.append((d_n, c_def, c_rng, c_tl, False, c_se))
        elif isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        else:
            for ch in reversed(list(ast.iter_child_nodes(cur))):
                stack.append((ch, c_def, c_rng, c_tl, False, c_se))

    may_out -= def_out
    return def_out, may_out


def _ast_expr_walrus_names(
    node: ast.AST | None,
    *,
    allow_builtin_range: bool = True,
    allow_tl_range: bool = True,
    expand_top_genexp: bool = False,
    shadowed_eager: frozenset[str] = frozenset(),
) -> set[str]:
    """Collect all `NamedExpr` (`:=`) targets reachable in the enclosing scope (stops at nested def/class/lambda & dead short-circuits; kills R13 P1-14, R14 P2-07 & R18 P1-03!)."""
    def_w, may_w = _ast_expr_walrus_split(
        node,
        allow_builtin_range=allow_builtin_range,
        allow_tl_range=allow_tl_range,
        expand_top_genexp=expand_top_genexp,
        shadowed_eager=shadowed_eager,
    )
    return def_w | may_w


def _ast_match_pattern_names(pattern: ast.AST | None) -> set[str]:
    if pattern is None:
        return set()
    out: set[str] = set()
    for n in ast.walk(pattern):
        if hasattr(ast, "MatchAs") and isinstance(n, ast.MatchAs) and isinstance(n.name, str):
            out.add(n.name)
        elif hasattr(ast, "MatchStar") and isinstance(n, ast.MatchStar) and isinstance(n.name, str):
            out.add(n.name)
        elif hasattr(ast, "MatchMapping") and isinstance(n, ast.MatchMapping) and isinstance(n.rest, str):
            out.add(n.rest)
    return out


def _ast_match_pattern_is_irrefutable(pattern: ast.AST | None) -> bool:
    """Return True iff match `pattern` is irrefutable without a guard (recursive MatchAs or MatchOr containing one; kills R16 P2-01!)."""
    if pattern is None:
        return False
    if hasattr(ast, "MatchAs") and isinstance(pattern, ast.MatchAs):
        return True if pattern.pattern is None else _ast_match_pattern_is_irrefutable(pattern.pattern)
    if hasattr(ast, "MatchOr") and isinstance(pattern, ast.MatchOr):
        return any(_ast_match_pattern_is_irrefutable(p) for p in pattern.patterns)
    return False


def _expr_cannot_raise_simple(expr: ast.AST | None) -> bool:
    """Return True only when `expr` is strictly side-effect/exception-free (constants & nested tuples/lists/constant-keyed dicts/sets; kills R21 P1-02 & R22 P1-01!)."""
    if expr is None:
        return True
    stack_e: list[ast.AST] = [expr]
    while stack_e:
        cur = stack_e.pop()
        if isinstance(cur, ast.Constant):
            continue
        if isinstance(cur, (ast.Tuple, ast.List)):
            stack_e.extend(cur.elts)
            continue
        if isinstance(cur, ast.Set):
            for el in cur.elts:
                if not isinstance(el, ast.Constant):
                    return False
                try:
                    hash(el.value)
                except Exception:
                    return False
            continue
        if isinstance(cur, ast.Dict):
            for dk, dv in zip(cur.keys, cur.values):
                if not isinstance(dk, ast.Constant):
                    return False
                try:
                    hash(dk.value)
                except Exception:
                    return False
                stack_e.append(dv)
            continue
        return False
    return True


def _with_body_returns_cleanly(b_stmts: list[ast.stmt]) -> bool:
    for bs in b_stmts:
        if isinstance(bs, ast.Return):
            return _expr_cannot_raise_simple(bs.value)
        if isinstance(bs, ast.If):
            if not _expr_cannot_raise_simple(bs.test):
                return False
            tv_i = _ast_static_truth(bs.test)
            if tv_i is True:
                return _with_body_returns_cleanly(bs.body)
            if tv_i is False:
                return _with_body_returns_cleanly(bs.orelse)
            if _with_body_returns_cleanly(bs.body) and _with_body_returns_cleanly(bs.orelse):
                return True
        break
    return False


def _ast_stmts_exit_info(
    stmts: list[ast.stmt],
    *,
    allow_builtin_range: bool = True,
    allow_tl_range: bool = True,
    treat_with_suppress: bool = True,
) -> tuple[bool, bool, bool]:
    """Return `(may_break_enclosing_loop, may_continue_enclosing_loop, may_fallthrough)` cleanly isolating inner-loop breaks/continues (kills R19 P1-01/P1-08!)."""
    may_brk = False
    may_cont = False
    for st in stmts:
        if isinstance(st, ast.Break):
            return True, may_cont, False
        if isinstance(st, ast.Continue):
            return may_brk, True, False
        if isinstance(st, (ast.Return, ast.Raise)):
            return may_brk, may_cont, False
        if isinstance(st, ast.Assert):
            if _ast_static_truth(st.test) is False:
                return may_brk, may_cont, False
            continue
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(st, (ast.For, ast.AsyncFor)):
            # `break`/`continue` in inner body target inner loop; `break`/`continue` in inner `orelse` target ENCLOSING loop!
            if _ast_iter_is_definitely_empty(st.iter, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range):
                if st.orelse:
                    ob, oc, oft = _ast_stmts_exit_info(st.orelse, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range, treat_with_suppress=treat_with_suppress)
                    if ob:
                        may_brk = True
                    if oc:
                        may_cont = True
                    if not oft:
                        return may_brk, may_cont, False
                continue
            ib, ic, ift = _ast_stmts_exit_info(st.body, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range, treat_with_suppress=treat_with_suppress)
            body_advances = ift or ic
            if _ast_iter_is_definitely_nonempty(st.iter, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range) and not body_advances:
                if not ib:
                    return may_brk, may_cont, False
                continue
            if st.orelse:
                ob, oc, oft = _ast_stmts_exit_info(st.orelse, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range, treat_with_suppress=treat_with_suppress)
                if ob:
                    may_brk = True
                if oc:
                    may_cont = True
                if not ib and not oft:
                    return may_brk, may_cont, False
            continue
        if isinstance(st, ast.While):
            tv_w = _ast_static_truth(st.test)
            if tv_w is False:
                if st.orelse:
                    ob, oc, oft = _ast_stmts_exit_info(st.orelse, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range, treat_with_suppress=treat_with_suppress)
                    if ob:
                        may_brk = True
                    if oc:
                        may_cont = True
                    if not oft:
                        return may_brk, may_cont, False
                continue
            may_inner_brk = _ast_body_may_break(st.body, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range)
            if st.orelse and tv_w is not True:
                ob, oc, oft = _ast_stmts_exit_info(st.orelse, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range, treat_with_suppress=treat_with_suppress)
                if ob:
                    may_brk = True
                if oc:
                    may_cont = True
                if not may_inner_brk and not oft:
                    return may_brk, may_cont, False
            if tv_w is True and not may_inner_brk:
                return may_brk, may_cont, False
            continue
        if isinstance(st, ast.If):
            tv = _ast_static_truth(st.test)
            if tv is True:
                sb, sc, sft = _ast_stmts_exit_info(st.body, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range, treat_with_suppress=treat_with_suppress)
                if sb:
                    may_brk = True
                if sc:
                    may_cont = True
                if not sft:
                    return may_brk, may_cont, False
            elif tv is False:
                if st.orelse:
                    sb, sc, sft = _ast_stmts_exit_info(st.orelse, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range, treat_with_suppress=treat_with_suppress)
                    if sb:
                        may_brk = True
                    if sc:
                        may_cont = True
                    if not sft:
                        return may_brk, may_cont, False
            else:
                b1, c1, ft1 = _ast_stmts_exit_info(st.body, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range, treat_with_suppress=treat_with_suppress)
                b2, c2, ft2 = _ast_stmts_exit_info(st.orelse, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range, treat_with_suppress=treat_with_suppress) if st.orelse else (False, False, True)
                if b1 or b2:
                    may_brk = True
                if c1 or c2:
                    may_cont = True
                if not (ft1 or ft2):
                    return may_brk, may_cont, False
        elif isinstance(st, (ast.With, ast.AsyncWith)):
            sb, sc, _sft = _ast_stmts_exit_info(st.body, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range, treat_with_suppress=treat_with_suppress)
            if sb:
                may_brk = True
            if sc:
                may_cont = True
            if not _sft and ((not treat_with_suppress) or _with_body_returns_cleanly(st.body)):
                return may_brk, may_cont, False
        elif isinstance(st, TryNode):
            pre_brk = may_brk
            pre_cont = may_cont
            try_brk = False
            try_cont = False
            tb, tc, tft = _ast_stmts_exit_info(st.body, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range)
            if tb:
                try_brk = True
            if tc:
                try_cont = True
            any_h_ft = False
            for h in st.handlers:
                hb, hc, hft = _ast_stmts_exit_info(h.body, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range)
                if hb:
                    try_brk = True
                if hc:
                    try_cont = True
                if hft:
                    any_h_ft = True
            if st.orelse and tft:
                ob, oc, oft = _ast_stmts_exit_info(st.orelse, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range)
                if ob:
                    try_brk = True
                if oc:
                    try_cont = True
            else:
                oft = tft
            ft_try = oft or any_h_ft
            if st.finalbody:
                fb, fc, fft = _ast_stmts_exit_info(st.finalbody, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range)
                if not fft:
                    return bool(pre_brk or fb), bool(pre_cont or fc), False
                may_brk = bool(pre_brk or try_brk or fb)
                may_cont = bool(pre_cont or try_cont or fc)
            else:
                may_brk = bool(pre_brk or try_brk)
                may_cont = bool(pre_cont or try_cont)
            if not ft_try:
                return may_brk, may_cont, False
        elif hasattr(ast, "Match") and isinstance(st, ast.Match):
            any_ft = False
            has_irref = False
            for mc in st.cases:
                guard_node = getattr(mc, "guard", None)
                gtv = _ast_static_truth(guard_node)
                if gtv is not False:
                    cb, cc, cft = _ast_stmts_exit_info(mc.body, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range)
                    if cb:
                        may_brk = True
                    if cc:
                        may_cont = True
                    if cft:
                        any_ft = True
                if _ast_match_pattern_is_irrefutable(mc.pattern) and (guard_node is None or gtv is True):
                    has_irref = True
                    break
            if st.cases and has_irref and not any_ft:
                return may_brk, may_cont, False
    return may_brk, may_cont, True


def _ast_stmts_may_break_and_fallthrough(
    stmts: list[ast.stmt],
    *,
    allow_builtin_range: bool = True,
    allow_tl_range: bool = True,
) -> tuple[bool, bool]:
    """Return `(may_break_enclosing_loop, may_fallthrough)` isolating try-local breaks when finally terminates (kills R13, R14 & R16 P1-13, P2-05!)."""
    mb, _mc, ft = _ast_stmts_exit_info(stmts, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range)
    return mb, ft


def _ast_body_may_break(
    stmts: list[ast.stmt],
    *,
    allow_builtin_range: bool = True,
    allow_tl_range: bool = True,
) -> bool:
    """Return True iff `stmts` contains a statically reachable `break` targeting this enclosing loop (kills R13 P1-16 & R14 P2-08!)."""
    return _ast_stmts_may_break_and_fallthrough(stmts, allow_builtin_range=allow_builtin_range, allow_tl_range=allow_tl_range)[0]


def _iter_reachable_ast_nodes(
    root_node: ast.AST,
    *,
    allow_builtin_range: bool = True,
    allow_tl_range: bool = True,
    shadowed_eager: frozenset[str] = frozenset(),
) -> list[ast.AST]:
    """Traverse AST nodes skipping statically unreachable `If`/`While`/`IfExp` and short-circuited `BoolOp`/`Compare` branches."""
    out: list[ast.AST] = []
    stack: list[tuple[ast.AST, bool, bool, frozenset[str]]] = [(root_node, allow_builtin_range, allow_tl_range, shadowed_eager)]
    while stack:
        cur, c_rng, c_tl, c_se = stack.pop()
        out.append(cur)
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
    return out
