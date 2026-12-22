"""Recover TorchInductor symbol provenance from Python syntax and comments."""

from __future__ import annotations

import ast
import io
import re
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from proofline.evidence.inductor.extraction import (
    CallSite,
    Definitions,
    SourceUnit,
    collect_definitions,
    is_compiler_call,
)
from proofline.evidence.inductor.reachability import (
    _ast_iter_is_definitely_empty,
    _ast_static_truth,
    _iter_reachable_ast_nodes,
)

from .policy import ScanBudget, scan_budget

_INDUCTOR_ORIG_LINE_RE = re.compile(
    r"#\s*(?:Original aten:\s*(.+)|Topologically Sorted Source Nodes:\s*(.+)|Source:\s*(.+)|File\s+\"([^\"]+)\",\s*line\s+(\d+)(?:,\s*in\s+(\S+))?)"
)


def _extract_comment_note(comment_text: str) -> str | None:
    m_orig = _INDUCTOR_ORIG_LINE_RE.search(comment_text)
    if not m_orig:
        return None
    if m_orig.group(4) and m_orig.group(5):
        p_orig = Path(m_orig.group(4))
        rel_hint = f"{p_orig.parent.name}/{p_orig.name}" if p_orig.parent.name else p_orig.name
        fn_part = f" in {m_orig.group(6)}" if m_orig.group(6) else ""
        return f"{rel_hint}:{m_orig.group(5)}{fn_part}"
    return next((g.strip() for g in m_orig.groups()[:3] if g), None)


def _tokenize_comment_notes(src_text: str) -> dict[int, str]:
    """Collect `{lineno: note}` strictly from Python COMMENT tokens (NEVER matching docstrings or string literals!)."""
    comments_by_line: dict[int, str] = {}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src_text).readline):
            if tok.type == tokenize.COMMENT:
                note = _extract_comment_note(tok.string)
                if note:
                    comments_by_line[tok.start[0]] = note
    except tokenize.TokenError:
        pass
    return comments_by_line


def _is_triton_def_ast(node: ast.FunctionDef) -> bool:
    from proofline.evidence.inductor.decorators import _is_triton_kernel_decorator

    return any(_is_triton_kernel_decorator(dec) for dec in node.decorator_list)


def _collect_nested_scope_lines(
    fn_body: list[ast.stmt], src_lines: list[str], parent_hdr_ln: int
) -> set[int]:
    excl: set[int] = set()
    st_stack: list[ast.AST] = list(fn_body)
    while st_stack:
        cur_n = st_stack.pop()
        if isinstance(cur_n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            # Include decorator lines AND contiguous leading comment lines above nested defs/classes so nested `# Source:` notes never leak to parent!
            dec_lns = [
                int(getattr(d, "lineno", getattr(cur_n, "lineno", 1)))
                for d in (getattr(cur_n, "decorator_list", None) or ())
            ]
            s_l = min([int(getattr(cur_n, "lineno", 1))] + dec_lns)
            e_l = int(getattr(cur_n, "end_lineno", s_l))
            excl.update(range(s_l, e_l + 1))
            prev_ln = s_l - 1
            while prev_ln > parent_hdr_ln and 1 <= prev_ln <= len(src_lines):
                s_raw = src_lines[prev_ln - 1].strip()
                if s_raw == "" or s_raw.startswith("#"):
                    excl.add(prev_ln)
                    prev_ln -= 1
                else:
                    break
            continue
        st_stack.extend(ast.iter_child_nodes(cur_n))
    return excl


def _header_call_count(site: CallSite) -> int:
    """Only attach a header comment when it identifies a single reachable call."""
    scope_allow_rng, scope_allow_tl_rng, shadowed = site.allow_range, site.allow_tl_range, site.shadowed

    def _count_emb_in(expr: ast.AST | None) -> int:
        if expr is None:
            return 0
        return sum(
            is_compiler_call(node)
            for node in _iter_reachable_ast_nodes(
                expr,
                allow_builtin_range=scope_allow_rng,
                allow_tl_range=scope_allow_tl_rng,
                shadowed_eager=shadowed,
            )
        )

    st_n: ast.stmt = site.statement
    if isinstance(st_n, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return (
            sum(_count_emb_in(d) for d in st_n.decorator_list)
            + _count_emb_in(st_n.args)
            + _count_emb_in(st_n.returns)
        )
    if isinstance(st_n, ast.ClassDef):
        return (
            sum(_count_emb_in(d) for d in st_n.decorator_list)
            + sum(_count_emb_in(b) for b in st_n.bases)
            + sum(_count_emb_in(kw) for kw in st_n.keywords)
        )
    if isinstance(st_n, ast.Assign):
        return _count_emb_in(st_n.value) + sum(_count_emb_in(t) for t in st_n.targets)
    if isinstance(st_n, ast.AnnAssign):
        return (
            _count_emb_in(st_n.annotation)
            + _count_emb_in(st_n.target)
            + (_count_emb_in(st_n.value) if st_n.value is not None else 0)
        )
    if isinstance(st_n, ast.Assert):
        return _count_emb_in(st_n.test) + (
            _count_emb_in(st_n.msg) if _ast_static_truth(st_n.test) is not True else 0
        )
    if isinstance(st_n, (ast.With, ast.AsyncWith)):
        return sum(_count_emb_in(it.context_expr) + _count_emb_in(it.optional_vars) for it in st_n.items)
    if isinstance(st_n, (ast.For, ast.AsyncFor)):
        return _count_emb_in(st_n.iter) + (
            _count_emb_in(st_n.target)
            if not _ast_iter_is_definitely_empty(
                st_n.iter, allow_builtin_range=scope_allow_rng, allow_tl_range=scope_allow_tl_rng
            )
            else 0
        )
    return _count_emb_in(st_n)


@dataclass
class _Comments:
    notes: dict[int, str]
    lines: list[str]

    def preceding(self, stmt: ast.stmt, limit: int) -> tuple[list[str], bool]:
        # A previous statement or suite header ends the comment block. A
        # comment indented inside a closed suite belongs to that suite.
        backwards: list[str] = []
        for line in range(stmt.lineno - 1, 0, -1):
            raw: str = self.lines[line - 1]
            stripped: str = raw.lstrip(" \t")
            if stripped and not stripped.startswith(("#", "@")):
                break
            if stripped.startswith("#"):
                indent: int = len(raw[: len(raw) - len(stripped)].expandtabs(8))
                if indent > stmt.col_offset:
                    break
            if line in self.notes:
                backwards.append(self.notes[line])
        ordered: list[str] = list(dict.fromkeys(reversed(backwards)))
        return ordered[-limit:] if limit else [], len(ordered) > limit


def source_records(definitions: Definitions) -> list[dict[str, Any]]:
    """Project notes and live wrapper aliases from the same graph as inspection."""
    budget: ScanBudget = scan_budget()
    records: list[dict[str, Any]] = []
    comments: dict[SourceUnit, _Comments] = {}

    def index(unit: SourceUnit) -> _Comments:
        if unit not in comments:
            comments[unit] = _Comments(_tokenize_comment_notes(unit.text), unit.text.splitlines())
        return comments[unit]

    for kernel in definitions.kernels:
        source: SourceUnit = kernel.source
        stmt: ast.FunctionDef = kernel.function
        site: CallSite | None = source.caller
        notes: list[str] = []
        truncated: bool = False
        aliases: list[str] = [stmt.name]
        explicit: bool = stmt.name in source.explicit_entrypoints
        if site is not None:
            if explicit:
                aliases.extend(
                    name for name in site.source.aliases.get(site.binding, ()) if name != stmt.name
                )
            if (explicit or not source.explicit_entrypoints) and _header_call_count(site) == 1:
                notes, truncated = index(site.source).preceding(site.statement, budget.max_preceding_notes)

        comments_here: _Comments = index(source)
        preceding, clipped = comments_here.preceding(stmt, budget.max_preceding_notes)
        notes.extend(note for note in preceding if note not in notes)
        excluded: set[int] = _collect_nested_scope_lines(stmt.body, comments_here.lines, stmt.lineno)
        for line in range(stmt.lineno, (stmt.end_lineno or stmt.lineno) + 1):
            note: str | None = comments_here.notes.get(line)
            if line not in excluded and note and note not in notes:
                notes.append(note)
        records.append(
            {
                "kernel_names": aliases,
                "primary_name": stmt.name,
                "origin": kernel.origin,
                "notes": notes[: budget.max_kernel_notes],
                "notes_truncated": truncated or clipped or len(notes) > budget.max_kernel_notes,
            }
        )
    return records


def _extract_inductor_source_map(py_text: str) -> tuple[list[dict[str, Any]], list[str]]:
    definitions: Definitions = collect_definitions(py_text)
    errors: list[str] = (
        [definitions.parse_error] if definitions.parse_error else definitions.embedded_parse_errors
    )
    return source_records(definitions), errors
