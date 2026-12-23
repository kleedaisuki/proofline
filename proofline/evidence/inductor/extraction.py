"""Collect effective kernel definitions, including embedded async_compile sources."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field, replace
from typing import Any

from proofline.evidence.inductor.decorators import (
    _is_triton_kernel_decorator,
)
from proofline.evidence.inductor.reachability import (
    TryNode,
    _ast_assigned_name_ids,
    _ast_body_may_break,
    _ast_class_global_killed_split,
    _ast_expr_walrus_split,
    _ast_import_bound_names,
    _ast_iter_is_definitely_empty,
    _ast_iter_is_definitely_nonempty,
    _ast_match_pattern_is_irrefutable,
    _ast_match_pattern_names,
    _ast_scope_range_flags,
    _ast_scope_shadowed_eager,
    _ast_static_truth,
    _ast_stmts_exit_info,
    _comp_reachable_children,
    _iter_reachable_ast_nodes,
    _with_body_returns_cleanly,
)


@dataclass(frozen=True)
class Kernel:
    origin: str
    function: ast.FunctionDef
    source: SourceUnit


@dataclass
class Definitions:
    kernels: list[Kernel]
    parse_error: str | None
    embedded_parse_errors: list[str]


@dataclass
class _ExceptionalExit:
    """A name is definite on every exit; any reaching definition may be live."""

    bound: set[str]
    live: dict[str, set[int]] | None


def _copy_live(ld: dict[str, set[int]] | None) -> dict[str, set[int]] | None:
    if ld is None:
        return None
    return {k: set(v) for k, v in ld.items() if v}


def _merge_live(dicts: list[dict[str, set[int]]]) -> dict[str, set[int]]:
    out_ld: dict[str, set[int]] = {}
    for d in dicts:
        for k, idxs in d.items():
            if idxs:
                out_ld.setdefault(k, set()).update(idxs)
    return out_ld


def _merge_into_live(dst: dict[str, set[int]], src: dict[str, set[int]]) -> None:
    for k, idxs in src.items():
        if idxs:
            dst.setdefault(k, set()).update(idxs)


def _exc_acc_new(b_defs: set[str], l_defs: dict[str, set[int]] | None) -> _ExceptionalExit:
    return _ExceptionalExit(set(b_defs), _copy_live(l_defs))


def _exc_acc_fold(dst: _ExceptionalExit | None, src: _ExceptionalExit | None) -> None:
    if dst is not None and src is not None:
        dst.bound.intersection_update(src.bound)
        if dst.live is not None and src.live is not None:
            _merge_into_live(dst.live, src.live)


def _exc_acc_sync(acc: _ExceptionalExit | None, b_defs: set[str], l_defs: dict[str, set[int]] | None) -> None:
    if acc is not None:
        acc.bound.intersection_update(b_defs)
        if acc.live is not None and l_defs is not None:
            _merge_into_live(acc.live, l_defs)


def _kill_bound_and_live(
    b_defs: set[str],
    l_defs: dict[str, set[int]] | None,
    names: Any,
    exc_acc: _ExceptionalExit | None = None,
) -> None:
    if not names:
        return
    if isinstance(names, tuple):
        def_n, may_n = names
        if def_n:
            b_defs.difference_update(def_n)
            if l_defs is not None:
                for _nm in def_n:
                    l_defs.pop(_nm, None)
            if exc_acc is not None:
                exc_acc.bound.difference_update(def_n)
        if may_n:
            b_defs.difference_update(may_n)
            if exc_acc is not None:
                exc_acc.bound.difference_update(may_n)
        return
    b_defs.difference_update(names)
    if l_defs is not None:
        for _nm in names:
            l_defs.pop(_nm, None)
    if exc_acc is not None:
        exc_acc.bound.difference_update(names)


@dataclass(frozen=True)
class CallSite:
    source: SourceUnit
    statement: ast.stmt
    binding: int
    allow_range: bool
    allow_tl_range: bool
    shadowed: frozenset[str]


@dataclass(eq=False)
class SourceUnit:
    """One file or embedded source. The call site links to the enclosing unit."""

    text: str
    origin: str
    explicit_entrypoints: frozenset[str]
    range_flags: tuple[bool, bool]
    shadowed: frozenset[str]
    caller: CallSite | None
    index: dict[ast.FunctionDef, int] = field(default_factory=dict)
    aliases: dict[int, list[str]] = field(default_factory=dict)


def is_compiler_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "triton"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "async_compile"
    )


@dataclass(frozen=True)
class _Flow:
    """Context for one statement sequence.

    A recursive transfer inherits the context. `replace` changes only the
    bindings/exit channels specific to a branch or loop. Bound and live sets
    are deliberately mutable: the caller merges them at the join point.
    """

    source: SourceUnit
    collector: _Collector
    bound_defs: set[str]
    maybe_defs: set[str]
    scope_allow_rng: bool
    scope_allow_tl_rng: bool
    scope_shadowed_eager: frozenset[str]
    is_module_top: bool = True
    collect_findings: bool = True
    live_defs: dict[str, set[int]] | None = None
    exc_acc: _ExceptionalExit | None = None
    break_snaps: list[set[str]] | None = None
    cont_snaps: list[set[str]] | None = None
    break_lives: list[dict[str, set[int]]] | None = None
    cont_lives: list[dict[str, set[int]]] | None = None

    def _walrus(self, n: ast.AST | None, *, expand_gen: bool = False) -> tuple[set[str], set[str]]:
        return _ast_expr_walrus_split(
            n,
            allow_builtin_range=self.scope_allow_rng,
            allow_tl_range=self.scope_allow_tl_rng,
            expand_top_genexp=expand_gen,
            shadowed_eager=self.scope_shadowed_eager,
        )

    def _scan(self, root_node: ast.AST, stmt: ast.stmt) -> None:
        allow_rng: bool = self.scope_allow_rng
        allow_tl_rng: bool = self.scope_allow_tl_rng
        shadowed_eager: frozenset[str] = self.scope_shadowed_eager
        for node in _iter_reachable_ast_nodes(
            root_node,
            allow_builtin_range=allow_rng,
            allow_tl_range=allow_tl_rng,
            shadowed_eager=shadowed_eager,
        ):
            if isinstance(node, ast.Call) and is_compiler_call(node):
                ep_names: set[str] = set()
                has_name_arg = bool(node.args) or any(
                    kw.arg in ("kernel_name", "name") for kw in node.keywords
                )
                has_star_kw = any(kw.arg is None for kw in node.keywords)
                if (
                    node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                    and node.args[0].value.strip()
                ):
                    ep_names.add(node.args[0].value.strip())
                else:
                    for kw in node.keywords:
                        if (
                            kw.arg in ("kernel_name", "name")
                            and isinstance(kw.value, ast.Constant)
                            and isinstance(kw.value.value, str)
                            and kw.value.value.strip()
                        ):
                            ep_names.add(kw.value.value.strip())
                            break
                src_arg = None
                if (
                    len(node.args) >= 2
                    and isinstance(node.args[1], ast.Constant)
                    and isinstance(node.args[1].value, str)
                ):
                    src_arg = node.args[1].value
                else:
                    for kw in node.keywords:
                        if (
                            kw.arg == "source_code"
                            and isinstance(kw.value, ast.Constant)
                            and isinstance(kw.value.value, str)
                        ):
                            src_arg = kw.value.value
                            break
                call_ln = int(getattr(node, "lineno", 0))
                call_col = int(getattr(node, "col_offset", 0))
                ep_tag = sorted(ep_names)[0] if ep_names else "unnamed"
                child_origin = f"{self.source.origin}->async_compile.triton:{ep_tag}@L{call_ln}C{call_col}"
                if (has_name_arg or has_star_kw) and not ep_names:
                    # Dynamic/non-literal kernel entrypoint name makes static entrypoint identification incomplete (kills R10 P1-15!)
                    self.collector.embedded_parse_errors.append(
                        f"dynamic or non-literal entrypoint name in {child_origin}; entrypoint inspection incomplete"
                    )
                if src_arg is not None:
                    try:
                        def_in_child, maybe_in_child = self.collector.collect(
                            src_arg,
                            origin=child_origin,
                            explicit_entrypoints=frozenset(ep_names),
                            caller=CallSite(
                                self.source, stmt, -id(node), allow_rng, allow_tl_rng, shadowed_eager
                            ),
                        )
                        # Verify every explicitly named literal entrypoint is DEFINITELY bound in embedded source (kills R11 P1-12 & R12 P1-10!)
                        for req_ep in sorted(ep_names):
                            if req_ep not in def_in_child:
                                qual = (
                                    "conditionally/ambiguously bound or unbound"
                                    if req_ep in maybe_in_child
                                    else "missing"
                                )
                                self.collector.embedded_parse_errors.append(
                                    f"{qual} explicit entrypoint {req_ep!r} in embedded source at {child_origin}; entrypoint inspection incomplete"
                                )
                    except (SyntaxError, UnicodeEncodeError, ValueError) as exc:
                        emb_msg = (
                            f"{exc.msg} (line {exc.lineno})"
                            if isinstance(exc, SyntaxError)
                            else f"{type(exc).__name__}: {exc}"
                        )
                        self.collector.embedded_parse_errors.append(
                            f"embedded parse error in {child_origin}: {emb_msg}"
                        )
                else:
                    # Non-literal/dynamic source passed to async_compile.triton(...) makes static inspection incomplete (kills R9 P1-05 & R10 P2-11!)
                    self.collector.embedded_parse_errors.append(
                        f"dynamic or non-literal embedded source in {child_origin}; source inspection incomplete"
                    )

    def _nested_scope(self, allow_range: bool, allow_tl_range: bool, shadowed: frozenset[str]) -> _Flow:
        """A child scope shares evidence and possible names, not control-flow exits."""
        return _Flow(
            self.source,
            self.collector,
            set(),
            self.maybe_defs,
            allow_range,
            allow_tl_range,
            shadowed,
            is_module_top=False,
            collect_findings=self.collect_findings,
        )

    def _nested_fn_flags(
        self, fn_st: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> tuple[bool, bool, frozenset[str]]:
        p_nms = {
            a.arg
            for a in (
                list(fn_st.args.posonlyargs)
                + list(fn_st.args.args)
                + list(fn_st.args.kwonlyargs)
                + ([fn_st.args.vararg] if fn_st.args.vararg else [])
                + ([fn_st.args.kwarg] if fn_st.args.kwarg else [])
            )
        }
        fr, ftl = _ast_scope_range_flags(fn_st.body, extra_bound_names=p_nms)
        fse = self.scope_shadowed_eager | _ast_scope_shadowed_eager(fn_st.body, extra_bound_names=p_nms)
        return bool(self.scope_allow_rng and fr), bool(self.scope_allow_tl_rng and ftl), fse

    def visit(self, stmts: list[ast.stmt]) -> bool:
        """Return whether control can reach the statement following this sequence."""
        for stmt in stmts:
            if isinstance(stmt, ast.Break):
                if self.is_module_top and self.break_snaps is not None:
                    self.break_snaps.append(set(self.bound_defs))
                if self.is_module_top and self.break_lives is not None and self.live_defs is not None:
                    self.break_lives.append(_copy_live(self.live_defs) or {})
                return False
            if isinstance(stmt, ast.Continue):
                if self.is_module_top and self.cont_snaps is not None:
                    self.cont_snaps.append(set(self.bound_defs))
                if self.is_module_top and self.cont_lives is not None and self.live_defs is not None:
                    self.cont_lives.append(_copy_live(self.live_defs) or {})
                return False
            if isinstance(stmt, (ast.Return, ast.Raise)):
                if isinstance(stmt, ast.Return):
                    if stmt.value is not None:
                        if self.is_module_top:
                            _kill_bound_and_live(
                                self.bound_defs, self.live_defs, self._walrus(stmt.value), self.exc_acc
                            )
                        if self.collect_findings:
                            self._scan(stmt.value, stmt)
                else:
                    if stmt.exc is not None:
                        if self.is_module_top:
                            _kill_bound_and_live(
                                self.bound_defs, self.live_defs, self._walrus(stmt.exc), self.exc_acc
                            )
                        if self.collect_findings:
                            self._scan(stmt.exc, stmt)
                    if stmt.cause is not None:
                        if self.is_module_top:
                            _kill_bound_and_live(
                                self.bound_defs, self.live_defs, self._walrus(stmt.cause), self.exc_acc
                            )
                        if self.collect_findings:
                            self._scan(stmt.cause, stmt)
                return False
            if isinstance(stmt, ast.Assert):
                tv_a = _ast_static_truth(stmt.test)
                if self.is_module_top:
                    _kill_bound_and_live(
                        self.bound_defs, self.live_defs, self._walrus(stmt.test), self.exc_acc
                    )
                    if stmt.msg is not None and tv_a is not True:
                        w_msg_def, w_msg_may = self._walrus(stmt.msg)
                        w_msg_all = w_msg_def | w_msg_may
                        self.maybe_defs.update(w_msg_all)
                        if self.exc_acc is not None and w_msg_all:
                            self.exc_acc.bound.difference_update(w_msg_all)
                if self.collect_findings:
                    self._scan(stmt.test, stmt)
                    if stmt.msg is not None and tv_a is not True:
                        self._scan(stmt.msg, stmt)
                if tv_a is False:
                    return False
                continue
            if isinstance(stmt, ast.FunctionDef) and self.is_module_top:
                for dec in stmt.decorator_list:
                    _kill_bound_and_live(self.bound_defs, self.live_defs, self._walrus(dec), self.exc_acc)
                    if self.collect_findings:
                        self._scan(dec, stmt)
                _kill_bound_and_live(self.bound_defs, self.live_defs, self._walrus(stmt.args), self.exc_acc)
                if self.collect_findings:
                    self._scan(stmt.args, stmt)
                if stmt.returns is not None:
                    _kill_bound_and_live(
                        self.bound_defs, self.live_defs, self._walrus(stmt.returns), self.exc_acc
                    )
                    if self.collect_findings:
                        self._scan(stmt.returns, stmt)
                has_triton_dec = any(_is_triton_kernel_decorator(d) for d in stmt.decorator_list)
                is_explicit_ep = stmt.name in self.source.explicit_entrypoints
                if has_triton_dec or is_explicit_ep:
                    self.bound_defs.add(stmt.name)
                    self.maybe_defs.add(stmt.name)
                    idx_cur: int = self.source.index.setdefault(stmt, len(self.source.index))
                    if self.live_defs is not None:
                        self.live_defs[stmt.name] = {idx_cur}
                        if self.exc_acc is not None and self.exc_acc.live is not None:
                            self.exc_acc.live.setdefault(stmt.name, set()).add(idx_cur)
                else:
                    # Non-Triton def shadows any prior Triton kernel definition of the same name (kills R15 P2-06!).
                    _kill_bound_and_live(self.bound_defs, self.live_defs, {stmt.name}, self.exc_acc)
                if self.collect_findings and stmt.body:
                    sub_rng, sub_tl, sub_se = self._nested_fn_flags(stmt)
                    self._nested_scope(sub_rng, sub_tl, sub_se).visit(stmt.body)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if self.is_module_top:
                    for dec in stmt.decorator_list:
                        _kill_bound_and_live(self.bound_defs, self.live_defs, self._walrus(dec), self.exc_acc)
                    if isinstance(stmt, ast.ClassDef):
                        for base_e in stmt.bases:
                            _kill_bound_and_live(
                                self.bound_defs, self.live_defs, self._walrus(base_e), self.exc_acc
                            )
                        for kw_e in stmt.keywords:
                            _kill_bound_and_live(
                                self.bound_defs, self.live_defs, self._walrus(kw_e), self.exc_acc
                            )
                    else:
                        _kill_bound_and_live(
                            self.bound_defs, self.live_defs, self._walrus(stmt.args), self.exc_acc
                        )
                        if stmt.returns is not None:
                            _kill_bound_and_live(
                                self.bound_defs, self.live_defs, self._walrus(stmt.returns), self.exc_acc
                            )
                    _kill_bound_and_live(self.bound_defs, self.live_defs, {stmt.name}, self.exc_acc)
                    if isinstance(stmt, ast.ClassDef):
                        _kill_bound_and_live(
                            self.bound_defs,
                            self.live_defs,
                            _ast_class_global_killed_split(
                                stmt,
                                allow_builtin_range=self.scope_allow_rng,
                                allow_tl_range=self.scope_allow_tl_rng,
                            ),
                            self.exc_acc,
                        )
                if self.collect_findings:
                    for dec in stmt.decorator_list:
                        self._scan(dec, stmt)
                    if isinstance(stmt, ast.ClassDef):
                        for base_e in stmt.bases:
                            self._scan(base_e, stmt)
                        for kw_e in stmt.keywords:
                            self._scan(kw_e, stmt)
                    else:
                        self._scan(stmt.args, stmt)
                        if stmt.returns is not None:
                            self._scan(stmt.returns, stmt)
                if stmt.body and (self.collect_findings or isinstance(stmt, ast.ClassDef)):
                    if isinstance(stmt, ast.ClassDef):
                        cr, ctl = _ast_scope_range_flags(stmt.body)
                        sub_rng, sub_tl = (
                            bool(self.scope_allow_rng and cr),
                            bool(self.scope_allow_tl_rng and ctl),
                        )
                        sub_se = self.scope_shadowed_eager | _ast_scope_shadowed_eager(stmt.body)
                    else:
                        sub_rng, sub_tl, sub_se = self._nested_fn_flags(stmt)
                    ft_cls = self._nested_scope(sub_rng, sub_tl, sub_se).visit(stmt.body)
                    if isinstance(stmt, ast.ClassDef) and not ft_cls:
                        return False
            elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
                if self.is_module_top:
                    imp_names, is_star = _ast_import_bound_names(stmt)
                    if is_star:
                        self.bound_defs.clear()
                        if self.exc_acc is not None:
                            self.exc_acc.bound.clear()
                        if self.live_defs is not None:
                            self.live_defs.clear()
                    else:
                        _kill_bound_and_live(self.bound_defs, self.live_defs, imp_names, self.exc_acc)
            elif isinstance(stmt, ast.Delete):
                if self.is_module_top:
                    _kill_bound_and_live(self.bound_defs, self.live_defs, self._walrus(stmt), self.exc_acc)
                    for dt in stmt.targets:
                        _kill_bound_and_live(
                            self.bound_defs, self.live_defs, _ast_assigned_name_ids(dt), self.exc_acc
                        )
                if self.collect_findings:
                    self._scan(stmt, stmt)
            elif isinstance(stmt, ast.Assign):
                if self.is_module_top:
                    _kill_bound_and_live(
                        self.bound_defs, self.live_defs, self._walrus(stmt.value), self.exc_acc
                    )
                    for tgt in stmt.targets:
                        _kill_bound_and_live(self.bound_defs, self.live_defs, self._walrus(tgt), self.exc_acc)
                        _kill_bound_and_live(
                            self.bound_defs, self.live_defs, _ast_assigned_name_ids(tgt), self.exc_acc
                        )
                # A wrapper assignment and an ordinary definition share exactly
                # the same shadowing, join and exception semantics. Negative ids
                # distinguish call sites from nonnegative local kernel indices.
                if self.is_module_top and self.live_defs is not None and is_compiler_call(stmt.value):
                    binding: int = -id(stmt.value)
                    for target in stmt.targets:
                        if isinstance(target, ast.Name):
                            self.live_defs.setdefault(target.id, set()).add(binding)
                            if self.exc_acc is not None and self.exc_acc.live is not None:
                                self.exc_acc.live.setdefault(target.id, set()).add(binding)
                if self.collect_findings:
                    self._scan(stmt, stmt)
            elif isinstance(stmt, ast.AnnAssign):
                if self.is_module_top:
                    _kill_bound_and_live(
                        self.bound_defs, self.live_defs, self._walrus(stmt.annotation), self.exc_acc
                    )
                    if stmt.value is not None:
                        _kill_bound_and_live(
                            self.bound_defs, self.live_defs, self._walrus(stmt.target), self.exc_acc
                        )
                        _kill_bound_and_live(
                            self.bound_defs, self.live_defs, self._walrus(stmt.value), self.exc_acc
                        )
                        _kill_bound_and_live(
                            self.bound_defs, self.live_defs, _ast_assigned_name_ids(stmt.target), self.exc_acc
                        )
                    elif isinstance(stmt.target, ast.Attribute):
                        _kill_bound_and_live(
                            self.bound_defs, self.live_defs, self._walrus(stmt.target.value), self.exc_acc
                        )
                    elif isinstance(stmt.target, ast.Subscript):
                        _kill_bound_and_live(
                            self.bound_defs, self.live_defs, self._walrus(stmt.target.value), self.exc_acc
                        )
                        _kill_bound_and_live(
                            self.bound_defs, self.live_defs, self._walrus(stmt.target.slice), self.exc_acc
                        )
                if self.collect_findings:
                    self._scan(stmt, stmt)
            elif isinstance(stmt, ast.AugAssign):
                if self.is_module_top:
                    _kill_bound_and_live(
                        self.bound_defs, self.live_defs, self._walrus(stmt.target), self.exc_acc
                    )
                    _kill_bound_and_live(
                        self.bound_defs, self.live_defs, self._walrus(stmt.value), self.exc_acc
                    )
                    _kill_bound_and_live(
                        self.bound_defs, self.live_defs, _ast_assigned_name_ids(stmt.target), self.exc_acc
                    )
                if self.collect_findings:
                    self._scan(stmt, stmt)
            elif isinstance(stmt, ast.If):
                if not self._branch(stmt):
                    return False
            elif isinstance(stmt, ast.While):
                if not self._while(stmt):
                    return False
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                if not self._for(stmt):
                    return False
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                if not self._with(stmt):
                    return False
            elif isinstance(stmt, TryNode):
                if not self._try(stmt):
                    return False
            elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):
                if not self._match(stmt):
                    return False
            else:
                if self.is_module_top:
                    _kill_bound_and_live(self.bound_defs, self.live_defs, self._walrus(stmt), self.exc_acc)
                if self.collect_findings:
                    self._scan(stmt, stmt)
        return True

    def _branch(self, stmt: ast.If) -> bool:
        keep_top = bool(self.is_module_top)
        if keep_top:
            _kill_bound_and_live(self.bound_defs, self.live_defs, self._walrus(stmt.test), self.exc_acc)
        if self.collect_findings:
            self._scan(stmt.test, stmt)
        tv = _ast_static_truth(stmt.test)
        if tv is True:
            if not self.visit(stmt.body):
                return False
        elif tv is False:
            if stmt.orelse and not self.visit(stmt.orelse):
                return False
        else:
            bt = set(self.bound_defs)
            be = set(self.bound_defs)
            lt = _copy_live(self.live_defs)
            le = _copy_live(self.live_defs)
            ft_t = replace(self, bound_defs=bt, live_defs=lt).visit(stmt.body)
            ft_e = replace(self, bound_defs=be, live_defs=le).visit(stmt.orelse) if stmt.orelse else True
            ft_exits = ([bt] if ft_t else []) + ([be] if ft_e else [])
            if not ft_exits:
                return False
            if keep_top:
                self.bound_defs.clear()
                self.bound_defs.update(set.intersection(*ft_exits))
                if self.live_defs is not None:
                    merged_l = _merge_live(
                        ([lt] if (ft_t and lt is not None) else [])
                        + ([le] if (ft_e and le is not None) else [])
                    )
                    self.live_defs.clear()
                    self.live_defs.update(merged_l)
        return True

    def _while(self, stmt: ast.While) -> bool:
        keep_top = bool(self.is_module_top)
        test_walrus = self._walrus(stmt.test)
        if keep_top:
            _kill_bound_and_live(self.bound_defs, self.live_defs, test_walrus, self.exc_acc)
        if self.collect_findings:
            self._scan(stmt.test, stmt)
        tv = _ast_static_truth(stmt.test)
        if tv is False:
            if stmt.orelse and not self.visit(stmt.orelse):
                return False
        else:
            if keep_top:
                entry_b = set(self.bound_defs)
                entry_l = _copy_live(self.live_defs) if self.live_defs is not None else None
                hdr_b = set(entry_b)
                hdr_l = _copy_live(entry_l)
                pass_idx = 0
                while True:
                    bl = set(hdr_b)
                    ll = _copy_live(hdr_l)
                    l_brks: list[set[str]] = []
                    l_conts: list[set[str]] = []
                    l_brk_ls: list[dict[str, set[int]]] = []
                    l_cont_ls: list[dict[str, set[int]]] = []
                    pass_exc_acc = self.exc_acc if pass_idx == 0 else None
                    ft_l = replace(
                        self,
                        bound_defs=bl,
                        is_module_top=True,
                        collect_findings=bool(self.collect_findings and pass_idx == 0),
                        live_defs=ll,
                        exc_acc=pass_exc_acc,
                        break_snaps=l_brks,
                        cont_snaps=l_conts,
                        break_lives=l_brk_ls,
                        cont_lives=l_cont_ls,
                    ).visit(stmt.body)
                    back_b_pool = ([bl] if ft_l else []) + l_conts
                    next_hdr_b = set(hdr_b)
                    if back_b_pool:
                        next_hdr_b = hdr_b & set.intersection(*([entry_b] + back_b_pool))
                    next_hdr_b.difference_update(test_walrus[0] | test_walrus[1])
                    next_hdr_l = _copy_live(hdr_l)
                    if next_hdr_l is not None:
                        back_l_pool = ([ll] if (ft_l and ll is not None) else []) + l_cont_ls
                        if back_l_pool:
                            next_hdr_l = _merge_live(
                                ([entry_l] if entry_l is not None else []) + [next_hdr_l] + back_l_pool
                            )
                            for _wn in test_walrus[0]:
                                next_hdr_l.pop(_wn, None)
                    if next_hdr_b == hdr_b and next_hdr_l == hdr_l:
                        break
                    hdr_b = next_hdr_b
                    hdr_l = next_hdr_l
                    pass_idx += 1
                if pass_idx > 0:
                    _exc_acc_sync(self.exc_acc, hdr_b, hdr_l)
                normal_state = set(hdr_b)
                exit_states: list[set[str]] = list(l_brks)
                exit_lives: list[dict[str, set[int]]] = list(l_brk_ls)
                if stmt.orelse and tv is not True:
                    be = set(normal_state)
                    le = _copy_live(hdr_l)
                    ft_e = replace(self, bound_defs=be, is_module_top=True, live_defs=le).visit(stmt.orelse)
                    if ft_e:
                        exit_states.append(be)
                        if le is not None:
                            exit_lives.append(le)
                elif tv is not True:
                    exit_states.append(normal_state)
                    if hdr_l is not None:
                        exit_lives.append(hdr_l)
                if not exit_states:
                    return False
                self.bound_defs.clear()
                self.bound_defs.update(set.intersection(*exit_states))
                if self.live_defs is not None:
                    merged_w = _merge_live(exit_lives)
                    self.live_defs.clear()
                    self.live_defs.update(merged_w)
            else:
                self._nested_scope(
                    self.scope_allow_rng, self.scope_allow_tl_rng, self.scope_shadowed_eager
                ).visit(stmt.body)
                ft_e = True
                if stmt.orelse and tv is not True:
                    ft_e = self._nested_scope(
                        self.scope_allow_rng, self.scope_allow_tl_rng, self.scope_shadowed_eager
                    ).visit(stmt.orelse)
                if (tv is True or not ft_e) and not _ast_body_may_break(
                    stmt.body,
                    allow_builtin_range=self.scope_allow_rng,
                    allow_tl_range=self.scope_allow_tl_rng,
                ):
                    return False
        return True

    def _for(self, stmt: ast.For | ast.AsyncFor) -> bool:
        keep_top = bool(self.is_module_top)
        if keep_top:
            _kill_bound_and_live(
                self.bound_defs, self.live_defs, self._walrus(stmt.iter, expand_gen=True), self.exc_acc
            )
        if self.collect_findings:
            if isinstance(stmt.iter, ast.GeneratorExp):
                for ch_g in _comp_reachable_children(
                    stmt.iter,
                    allow_builtin_range=self.scope_allow_rng,
                    allow_tl_range=self.scope_allow_tl_rng,
                    shadowed_eager=self.scope_shadowed_eager,
                ):
                    self._scan(ch_g, stmt)
            else:
                self._scan(stmt.iter, stmt)
        if _ast_iter_is_definitely_empty(
            stmt.iter, allow_builtin_range=self.scope_allow_rng, allow_tl_range=self.scope_allow_tl_rng
        ):
            if stmt.orelse and not self.visit(stmt.orelse):
                return False
            return True
        if self.collect_findings:
            self._scan(stmt.target, stmt)
        tgt_w_def, tgt_w_may = self._walrus(stmt.target)
        tgt_kill = (_ast_assigned_name_ids(stmt.target) | tgt_w_def, tgt_w_may)
        tgt_kill_all = tgt_kill[0] | tgt_kill[1]
        if keep_top:
            entry_b = set(self.bound_defs)
            entry_l = _copy_live(self.live_defs) if self.live_defs is not None else None
            iter_nonempty = _ast_iter_is_definitely_nonempty(
                stmt.iter, allow_builtin_range=self.scope_allow_rng, allow_tl_range=self.scope_allow_tl_rng
            )
            if iter_nonempty:
                b0 = set(entry_b)
                l0 = _copy_live(entry_l)
                _kill_bound_and_live(b0, l0, tgt_kill, self.exc_acc)
                b0_start = set(b0)
                l0_start = _copy_live(l0)
                l_brks: list[set[str]] = []
                l_conts: list[set[str]] = []
                l_brk_ls: list[dict[str, set[int]]] = []
                l_cont_ls: list[dict[str, set[int]]] = []
                ft0 = replace(
                    self,
                    bound_defs=b0,
                    is_module_top=True,
                    live_defs=l0,
                    break_snaps=l_brks,
                    cont_snaps=l_conts,
                    break_lives=l_brk_ls,
                    cont_lives=l_cont_ls,
                ).visit(stmt.body)
                b_step_pool = ([b0] if ft0 else []) + l_conts
                l_step_pool = ([l0] if (ft0 and l0 is not None) else []) + l_cont_ls
                normal_reached = bool(b_step_pool)
                if b_step_pool:
                    seed_b = set.intersection(*b_step_pool)
                    seed_l = _merge_live(l_step_pool) if entry_l is not None else None
                    hdr_b = set(seed_b)
                    hdr_l = _copy_live(seed_l)
                    while True:
                        b_loop = set(hdr_b)
                        l_loop = _copy_live(hdr_l)
                        _kill_bound_and_live(b_loop, l_loop, tgt_kill)
                        if b_loop == b0_start and l_loop == l0_start:
                            break
                        pass_brks: list[set[str]] = []
                        pass_conts: list[set[str]] = []
                        pass_brk_ls: list[dict[str, set[int]]] = []
                        pass_cont_ls: list[dict[str, set[int]]] = []
                        ft_l = replace(
                            self,
                            bound_defs=b_loop,
                            is_module_top=True,
                            collect_findings=False,
                            live_defs=l_loop,
                            exc_acc=None,
                            break_snaps=pass_brks,
                            cont_snaps=pass_conts,
                            break_lives=pass_brk_ls,
                            cont_lives=pass_cont_ls,
                        ).visit(stmt.body)
                        l_brks.extend(pass_brks)
                        l_brk_ls.extend(pass_brk_ls)
                        back_b_pool = ([b_loop] if ft_l else []) + pass_conts
                        next_hdr_b = (
                            hdr_b & set.intersection(*([seed_b] + back_b_pool)) if back_b_pool else set(hdr_b)
                        )
                        next_hdr_l = _copy_live(hdr_l)
                        if next_hdr_l is not None:
                            back_l_pool = ([l_loop] if (ft_l and l_loop is not None) else []) + pass_cont_ls
                            if back_l_pool:
                                next_hdr_l = _merge_live(
                                    ([seed_l] if seed_l is not None else []) + [next_hdr_l] + back_l_pool
                                )
                        if next_hdr_b == hdr_b and next_hdr_l == hdr_l:
                            break
                        hdr_b = next_hdr_b
                        hdr_l = next_hdr_l
                else:
                    hdr_b = set()
                    hdr_l = {} if entry_l is not None else None
                normal_state = set(hdr_b)
                exit_states = list(l_brks)
                exit_lives = list(l_brk_ls)
                if normal_reached:
                    if stmt.orelse:
                        be = set(normal_state)
                        le = _copy_live(hdr_l)
                        ft_e = replace(self, bound_defs=be, is_module_top=True, live_defs=le).visit(
                            stmt.orelse
                        )
                        if ft_e:
                            exit_states.append(be)
                            if le is not None:
                                exit_lives.append(le)
                    else:
                        exit_states.append(normal_state)
                        if hdr_l is not None:
                            exit_lives.append(hdr_l)
            else:
                hdr_b = set(entry_b)
                hdr_l = _copy_live(entry_l)
                pass_idx = 0
                while True:
                    b_loop = set(hdr_b)
                    l_loop = _copy_live(hdr_l)
                    pass_exc_acc = self.exc_acc if pass_idx == 0 else None
                    _kill_bound_and_live(b_loop, l_loop, tgt_kill, pass_exc_acc)
                    l_brks = []
                    l_conts = []
                    l_brk_ls = []
                    l_cont_ls = []
                    ft_l = replace(
                        self,
                        bound_defs=b_loop,
                        is_module_top=True,
                        collect_findings=bool(self.collect_findings and pass_idx == 0),
                        live_defs=l_loop,
                        exc_acc=pass_exc_acc,
                        break_snaps=l_brks,
                        cont_snaps=l_conts,
                        break_lives=l_brk_ls,
                        cont_lives=l_cont_ls,
                    ).visit(stmt.body)
                    back_b_pool = ([b_loop] if ft_l else []) + l_conts
                    next_hdr_b = set(hdr_b)
                    if back_b_pool:
                        next_hdr_b = hdr_b & set.intersection(*([entry_b] + back_b_pool))
                    next_hdr_l = _copy_live(hdr_l)
                    if next_hdr_l is not None:
                        back_l_pool = ([l_loop] if (ft_l and l_loop is not None) else []) + l_cont_ls
                        if back_l_pool:
                            next_hdr_l = _merge_live(
                                ([entry_l] if entry_l is not None else []) + [next_hdr_l] + back_l_pool
                            )
                    if next_hdr_b == hdr_b and next_hdr_l == hdr_l:
                        break
                    hdr_b = next_hdr_b
                    hdr_l = next_hdr_l
                    pass_idx += 1
                if pass_idx > 0:
                    _exc_acc_sync(self.exc_acc, set(hdr_b) - tgt_kill_all, hdr_l)
                normal_state = set(hdr_b)
                exit_states = list(l_brks)
                exit_lives = list(l_brk_ls)
                if stmt.orelse:
                    be = set(normal_state)
                    le = _copy_live(hdr_l)
                    ft_e = replace(self, bound_defs=be, is_module_top=True, live_defs=le).visit(stmt.orelse)
                    if ft_e:
                        exit_states.append(be)
                        if le is not None:
                            exit_lives.append(le)
                else:
                    exit_states.append(normal_state)
                    if hdr_l is not None:
                        exit_lives.append(hdr_l)
            if not exit_states:
                return False
            self.bound_defs.clear()
            self.bound_defs.update(set.intersection(*exit_states))
            if self.live_defs is not None:
                merged_f = _merge_live(exit_lives)
                self.live_defs.clear()
                self.live_defs.update(merged_f)
        else:
            ft_b = self._nested_scope(
                self.scope_allow_rng, self.scope_allow_tl_rng, self.scope_shadowed_eager
            ).visit(stmt.body)
            may_brk_f, may_cont_f, _ = _ast_stmts_exit_info(
                stmt.body, allow_builtin_range=self.scope_allow_rng, allow_tl_range=self.scope_allow_tl_rng
            )
            body_adv_f = ft_b or may_cont_f
            if (
                _ast_iter_is_definitely_nonempty(
                    stmt.iter,
                    allow_builtin_range=self.scope_allow_rng,
                    allow_tl_range=self.scope_allow_tl_rng,
                )
                and not body_adv_f
            ):
                if not may_brk_f:
                    return False
                return True
            if stmt.orelse:
                ft_e = self._nested_scope(
                    self.scope_allow_rng, self.scope_allow_tl_rng, self.scope_shadowed_eager
                ).visit(stmt.orelse)
                if not ft_e and not may_brk_f:
                    return False
        return True

    def _with(self, stmt: ast.With | ast.AsyncWith) -> bool:
        keep_top = bool(self.is_module_top)
        for item in stmt.items:
            if keep_top:
                _kill_bound_and_live(
                    self.bound_defs, self.live_defs, self._walrus(item.context_expr), self.exc_acc
                )
            if self.collect_findings:
                self._scan(item.context_expr, stmt)
            if item.optional_vars is not None:
                if self.collect_findings:
                    self._scan(item.optional_vars, stmt)
                if keep_top:
                    _kill_bound_and_live(
                        self.bound_defs, self.live_defs, self._walrus(item.optional_vars), self.exc_acc
                    )
                    _kill_bound_and_live(
                        self.bound_defs,
                        self.live_defs,
                        _ast_assigned_name_ids(item.optional_vars),
                        self.exc_acc,
                    )
        if stmt.body:
            w_acc = _exc_acc_new(self.bound_defs, self.live_defs) if keep_top else None
            ft_w = replace(self, exc_acc=w_acc).visit(stmt.body)
            if keep_top and w_acc is not None:
                _exc_acc_fold(self.exc_acc, w_acc)
                # Always merge exception-suppression paths even when `with` body also falls through cleanly (kills R18 P1-04!).
                b_cands = ([set(self.bound_defs)] if ft_w else []) + [w_acc.bound]
                self.bound_defs.clear()
                self.bound_defs.update(set.intersection(*b_cands))
                if self.live_defs is not None and w_acc.live is not None:
                    l_cands = ([_copy_live(self.live_defs) or {}] if ft_w else []) + [w_acc.live]
                    merged_wl = _merge_live(l_cands)
                    self.live_defs.clear()
                    self.live_defs.update(merged_wl)
            elif (not keep_top) and (not ft_w) and _with_body_returns_cleanly(stmt.body):
                return False
        return True

    def _try(self, stmt: TryNode) -> bool:
        keep_top = bool(self.is_module_top)
        has_fin = bool(stmt.finalbody)
        inner_brks = (
            []
            if (keep_top and has_fin and self.break_snaps is not None)
            else (self.break_snaps if keep_top else None)
        )
        inner_conts = (
            []
            if (keep_top and has_fin and self.cont_snaps is not None)
            else (self.cont_snaps if keep_top else None)
        )
        inner_brk_ls = (
            []
            if (keep_top and has_fin and self.break_lives is not None)
            else (self.break_lives if keep_top else None)
        )
        inner_cont_ls = (
            []
            if (keep_top and has_fin and self.cont_lives is not None)
            else (self.cont_lives if keep_top else None)
        )
        b_try = set(self.bound_defs)
        l_try = _copy_live(self.live_defs)
        local_acc = _exc_acc_new(self.bound_defs, self.live_defs) if keep_top else None
        ft_try = (
            replace(
                self,
                bound_defs=b_try,
                live_defs=l_try,
                exc_acc=local_acc,
                break_snaps=inner_brks,
                cont_snaps=inner_conts,
                break_lives=inner_brk_ls,
                cont_lives=inner_cont_ls,
            ).visit(stmt.body)
            if stmt.body
            else True
        )
        if keep_top and ft_try and local_acc is not None:
            _exc_acc_sync(local_acc, b_try, l_try)
        if keep_top and not has_fin:
            _exc_acc_fold(self.exc_acc, local_acc)
        exc_entry = set(local_acc.bound) if (keep_top and local_acc is not None) else set()
        exc_live_entry = _copy_live(local_acc.live) if (keep_top and local_acc is not None) else None
        h_acc = local_acc if (keep_top and has_fin) else (self.exc_acc if keep_top else None)
        if stmt.handlers:
            h_exits: list[set[str]] = []
            h_exit_ls: list[dict[str, set[int]]] = []
            any_h_ft = False
            h_type_b = set(exc_entry)
            h_type_l = _copy_live(exc_live_entry)
            for h in stmt.handlers:
                if h.type is not None:
                    if keep_top:
                        _kill_bound_and_live(h_type_b, h_type_l, self._walrus(h.type), h_acc)
                    if self.collect_findings:
                        self._scan(h.type, stmt)
                bh = set(h_type_b)
                lh = _copy_live(h_type_l)
                h_nm = getattr(h, "name", None)
                if keep_top and isinstance(h_nm, str):
                    _kill_bound_and_live(bh, lh, {h_nm}, h_acc)
                h_brks: list[set[str]] | None = [] if (keep_top and inner_brks is not None) else None
                h_conts: list[set[str]] | None = [] if (keep_top and inner_conts is not None) else None
                h_brk_ls: list[dict[str, set[int]]] | None = (
                    [] if (keep_top and inner_brk_ls is not None) else None
                )
                h_cont_ls: list[dict[str, set[int]]] | None = (
                    [] if (keep_top and inner_cont_ls is not None) else None
                )
                ft_h = replace(
                    self,
                    bound_defs=bh,
                    live_defs=lh,
                    exc_acc=h_acc,
                    break_snaps=h_brks,
                    cont_snaps=h_conts,
                    break_lives=h_brk_ls,
                    cont_lives=h_cont_ls,
                ).visit(h.body)
                if keep_top and isinstance(h_nm, str):
                    _kill_bound_and_live(bh, lh, {h_nm}, h_acc)
                    if h_brks is not None:
                        for hb in h_brks:
                            hb.discard(h_nm)
                    if h_conts is not None:
                        for hc in h_conts:
                            hc.discard(h_nm)
                    if h_brk_ls is not None:
                        for hbl in h_brk_ls:
                            hbl.pop(h_nm, None)
                    if h_cont_ls is not None:
                        for hcl in h_cont_ls:
                            hcl.pop(h_nm, None)
                if inner_brks is not None and h_brks is not None:
                    inner_brks.extend(h_brks)
                if inner_conts is not None and h_conts is not None:
                    inner_conts.extend(h_conts)
                if inner_brk_ls is not None and h_brk_ls is not None:
                    inner_brk_ls.extend(h_brk_ls)
                if inner_cont_ls is not None and h_cont_ls is not None:
                    inner_cont_ls.extend(h_cont_ls)
                if ft_h:
                    any_h_ft = True
                    if keep_top:
                        h_exits.append(bh)
                        if lh is not None:
                            h_exit_ls.append(lh)
            ft_else = False
            if stmt.orelse and ft_try:
                ft_else = replace(
                    self,
                    bound_defs=b_try,
                    live_defs=l_try,
                    exc_acc=h_acc,
                    break_snaps=inner_brks,
                    cont_snaps=inner_conts,
                    break_lives=inner_brk_ls,
                    cont_lives=inner_cont_ls,
                ).visit(stmt.orelse)
            elif not stmt.orelse:
                ft_else = ft_try
            if keep_top and ft_else:
                h_exits.append(b_try)
                if l_try is not None:
                    h_exit_ls.append(l_try)
            ft_overall = bool(ft_else or any_h_ft)
            if keep_top and h_exits:
                self.bound_defs.clear()
                self.bound_defs.update(set.intersection(*h_exits))
                if self.live_defs is not None:
                    merged_h = _merge_live(h_exit_ls)
                    self.live_defs.clear()
                    self.live_defs.update(merged_h)
        else:
            ft_else = False
            if stmt.orelse and ft_try:
                ft_else = replace(
                    self,
                    bound_defs=b_try,
                    live_defs=l_try,
                    exc_acc=h_acc,
                    break_snaps=inner_brks,
                    cont_snaps=inner_conts,
                    break_lives=inner_brk_ls,
                    cont_lives=inner_cont_ls,
                ).visit(stmt.orelse)
            elif not stmt.orelse:
                ft_else = ft_try
            ft_overall = ft_else
            if keep_top and ft_overall:
                self.bound_defs.clear()
                self.bound_defs.update(b_try)
                if self.live_defs is not None and l_try is not None:
                    self.live_defs.clear()
                    self.live_defs.update(l_try)
        if stmt.finalbody:
            # Materialize definitions on ordinary fall-through first. Replaying a
            # pending break/continue uses the same identities without emitting
            # duplicate evidence or reordering live wrapper aliases.
            fin_in: set[str] = set(self.bound_defs) if keep_top and ft_overall else set(exc_entry)
            fin_live: dict[str, set[int]] | None = _copy_live(
                self.live_defs if keep_top and ft_overall and self.live_defs is not None else exc_live_entry
            )
            pending_exit: _ExceptionalExit | None = (
                _exc_acc_new(local_acc.bound, local_acc.live)
                if self.exc_acc is not None
                and local_acc is not None
                and (local_acc.bound != fin_in or local_acc.live != fin_live)
                else None
            )
            ft_fin: bool = replace(self, bound_defs=fin_in, live_defs=fin_live).visit(stmt.finalbody)
            if keep_top and ft_fin and self.exc_acc is not None:
                _exc_acc_sync(self.exc_acc, fin_in, fin_live)
            if keep_top:

                def _run_finally_on_pending(
                    pending_b: list[set[str]] | None,
                    out_b: list[set[str]] | None,
                    out_l: list[dict[str, set[int]]] | None,
                    pending_l: list[dict[str, set[int]]] | None = None,
                    out_acc: _ExceptionalExit | None = None,
                ) -> None:
                    if not pending_b and not pending_l:
                        return
                    n_items = max(len(pending_b or ()), len(pending_l or ()))
                    seen_p: set[frozenset[str]] = set()
                    for idx_p in range(n_items):
                        sb = (
                            set(pending_b[idx_p])
                            if (pending_b is not None and idx_p < len(pending_b))
                            else set()
                        )
                        sl = (
                            _copy_live(pending_l[idx_p])
                            if (pending_l is not None and idx_p < len(pending_l))
                            else (_copy_live(exc_live_entry) if self.live_defs is not None else None)
                        )
                        sig_p = frozenset(sb)
                        if sig_p in seen_p and sl is None:
                            continue
                        seen_p.add(sig_p)
                        fb_out: list[set[str]] | None = [] if self.break_snaps is not None else None
                        fc_out: list[set[str]] | None = [] if self.cont_snaps is not None else None
                        fbl_out: list[dict[str, set[int]]] | None = (
                            [] if self.break_lives is not None else None
                        )
                        fcl_out: list[dict[str, set[int]]] | None = (
                            [] if self.cont_lives is not None else None
                        )
                        f_acc = _exc_acc_new(sb, sl) if out_acc is not None else None
                        ft_p = replace(
                            self,
                            bound_defs=sb,
                            is_module_top=True,
                            collect_findings=False,
                            live_defs=sl,
                            exc_acc=f_acc,
                            break_snaps=fb_out,
                            cont_snaps=fc_out,
                            break_lives=fbl_out,
                            cont_lives=fcl_out,
                        ).visit(stmt.finalbody)
                        if self.break_snaps is not None and fb_out:
                            self.break_snaps.extend(fb_out)
                        if self.cont_snaps is not None and fc_out:
                            self.cont_snaps.extend(fc_out)
                        if self.break_lives is not None and fbl_out:
                            self.break_lives.extend(fbl_out)
                        if self.cont_lives is not None and fcl_out:
                            self.cont_lives.extend(fcl_out)
                        if out_acc is not None:
                            _exc_acc_fold(out_acc, f_acc)
                        if ft_p:
                            if out_b is not None:
                                out_b.append(sb)
                            if out_l is not None and sl is not None:
                                out_l.append(sl)
                            if out_acc is not None:
                                _exc_acc_sync(out_acc, sb, sl)

                _run_finally_on_pending(
                    inner_brks, self.break_snaps, self.break_lives, inner_brk_ls, out_acc=None
                )
                _run_finally_on_pending(
                    inner_conts, self.cont_snaps, self.cont_lives, inner_cont_ls, out_acc=None
                )
                if pending_exit is not None:
                    _run_finally_on_pending(
                        [pending_exit.bound],
                        None,
                        None,
                        [pending_exit.live] if pending_exit.live is not None else None,
                        out_acc=self.exc_acc,
                    )
            if not ft_fin or not ft_overall:
                return False
            if keep_top:
                self.bound_defs.clear()
                self.bound_defs.update(fin_in)
                if self.live_defs is not None and fin_live is not None:
                    self.live_defs.clear()
                    self.live_defs.update(fin_live)
        elif not ft_overall:
            return False
        return True

    def _match(self, stmt: ast.Match) -> bool:
        keep_top = bool(self.is_module_top)
        if keep_top:
            _kill_bound_and_live(self.bound_defs, self.live_defs, self._walrus(stmt.subject), self.exc_acc)
        if self.collect_findings:
            self._scan(stmt.subject, stmt)
        cur_b = set(self.bound_defs)
        cur_l = _copy_live(self.live_defs)
        c_bs: list[set[str]] = []
        c_ls: list[dict[str, set[int]]] = []
        any_c_ft = False
        has_irref = False
        for mc in stmt.cases:
            pat_names = _ast_match_pattern_names(mc.pattern) if keep_top else set()
            guard_node = getattr(mc, "guard", None)
            guard_walrus = (
                self._walrus(guard_node) if (keep_top and guard_node is not None) else (set(), set())
            )
            if guard_node is not None and self.collect_findings:
                self._scan(guard_node, stmt)
            bc = set(cur_b)
            lc = _copy_live(cur_l)
            if keep_top:
                _kill_bound_and_live(bc, lc, pat_names, self.exc_acc)
                _kill_bound_and_live(bc, lc, guard_walrus, self.exc_acc)
            gtv = _ast_static_truth(guard_node)
            if gtv is not False:
                ft_c = replace(self, bound_defs=bc, live_defs=lc).visit(mc.body)
                if ft_c:
                    any_c_ft = True
                    if keep_top:
                        c_bs.append(bc)
                        if lc is not None:
                            c_ls.append(lc)
            is_irref_mc = _ast_match_pattern_is_irrefutable(mc.pattern)
            if keep_top and guard_node is not None:
                if is_irref_mc:
                    _kill_bound_and_live(cur_b, cur_l, pat_names, self.exc_acc)
                    _kill_bound_and_live(cur_b, cur_l, guard_walrus, self.exc_acc)
                else:
                    # Refutable pattern-miss retains `cur_l`; only pattern-match + guard-miss adds bindings to `b_miss_g`/`l_miss_g` (kills R16 P2-02!).
                    b_miss_g = set(cur_b)
                    l_miss_g = _copy_live(cur_l)
                    _kill_bound_and_live(b_miss_g, l_miss_g, pat_names, self.exc_acc)
                    _kill_bound_and_live(b_miss_g, l_miss_g, guard_walrus, self.exc_acc)
                    cur_b &= b_miss_g
                    if cur_l is not None and l_miss_g is not None:
                        cur_l = _merge_live([cur_l, l_miss_g])
            if is_irref_mc and (guard_node is None or gtv is True):
                has_irref = True
                break
        if stmt.cases and has_irref and not any_c_ft:
            return False
        if keep_top:
            if not has_irref:
                c_bs.append(cur_b)
                if cur_l is not None:
                    c_ls.append(cur_l)
            if c_bs:
                self.bound_defs.clear()
                self.bound_defs.update(set.intersection(*c_bs))
            if self.live_defs is not None and c_ls:
                merged_m = _merge_live(c_ls)
                self.live_defs.clear()
                self.live_defs.update(merged_m)
        return True


@dataclass
class _Collector:
    """Own state shared by multiple embedded async_compile source units."""

    kernels: list[Kernel] = field(default_factory=list)
    seen: set[str] = field(default_factory=set)
    embedded_parse_errors: list[str] = field(default_factory=list)

    def collect(
        self,
        src_text: str,
        *,
        origin: str = "top_level",
        explicit_entrypoints: frozenset[str] = frozenset(),
        caller: CallSite | None = None,
    ) -> tuple[set[str], set[str]]:
        sub_tree = ast.parse(src_text)
        allow_rng_mod, allow_tl_rng_mod = _ast_scope_range_flags(sub_tree.body)
        shadowed_eager_mod = _ast_scope_shadowed_eager(sub_tree.body)

        source: SourceUnit = SourceUnit(
            src_text,
            origin,
            explicit_entrypoints,
            (allow_rng_mod, allow_tl_rng_mod),
            shadowed_eager_mod,
            caller,
        )
        flow: _Flow = _Flow(
            source, self, set(), set(), allow_rng_mod, allow_tl_rng_mod, shadowed_eager_mod, live_defs={}
        )
        ft_mod: bool = flow.visit(sub_tree.body)
        definitely_bound_defs: set[str] = flow.bound_defs if ft_mod else set()
        live_defs_top: dict[str, set[int]] = flow.live_defs or {}
        live_indices: set[int] = set()
        if ft_mod:
            for name, ids in live_defs_top.items():
                for index in ids:
                    if index < 0:
                        source.aliases.setdefault(index, []).append(name)
                    else:
                        live_indices.add(index)
        for fn, index in source.index.items():
            if index not in live_indices:
                continue
            # The full source-unit path plus a definition's coordinates uniquely
            # identifies it, including repeated text at distinct compile sites.
            location: str = f"{origin}:{fn.name}@L{fn.lineno}C{fn.col_offset}"
            if location not in self.seen:
                self.seen.add(location)
                self.kernels.append(Kernel(location, fn, source))
        return definitely_bound_defs, flow.maybe_defs


def collect_definitions(text: str) -> Definitions:
    collector: _Collector = _Collector()
    parse_error: str | None = None
    try:
        collector.collect(text)
    except SyntaxError as exc:
        parse_error = f"SyntaxError: {exc.msg} (line {exc.lineno})"
    return Definitions(
        collector.kernels,
        parse_error,
        collector.embedded_parse_errors,
    )
