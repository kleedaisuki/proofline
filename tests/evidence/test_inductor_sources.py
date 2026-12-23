"""One definition graph drives inspection and provenance for each cache file."""

import ast
import sys
from pathlib import Path
from typing import Any

import pytest

from proofline.config import use_config
from proofline.evidence.artifacts.inductor import inspect_inductor_cache
from proofline.evidence.artifacts.source_map import _extract_inductor_source_map
from proofline.evidence.inductor.reachability import (
    _ast_expr_walrus_split,
    _iter_reachable_expr_nodes,
)
from proofline.evidence.ptx_perf import inspect_inductor_kernels

_CHILD: str = "def k():\n    # Source: matmul\n    return tl.load(x)"
_SOURCE: str = f"""for _ in range(2):
    try:
        break
    finally:
        # Source: input
        # Source: wrapper
        keep = drop = async_compile.triton("k", {_CHILD!r})
drop = 0
"""


def test_cache_inspection_reuses_one_parse_and_surviving_aliases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "output_code.py").write_text(_SOURCE, encoding="utf-8")
    parses: list[str] = []
    parse = ast.parse

    def track(source: str, *args: Any, **kwargs: Any) -> ast.AST:
        if source in (_SOURCE, _CHILD):
            parses.append(source)
        return parse(source, *args, **kwargs)

    monkeypatch.setattr(ast, "parse", track)
    report: dict[str, Any] = inspect_inductor_cache(tmp_path)
    assert parses == [_SOURCE, _CHILD]
    assert not report["parse_errors"]
    kernels: dict[str, Any] = {k["kernel_name"]: k for k in report["kernels"]}
    assert kernels.keys() == {"k", "keep"}
    assert kernels["k"]["inductor_ast"]["tl_loads"] == 1
    for kernel in kernels.values():
        assert kernel["pytorch_source_lines"] == ["input", "wrapper", "matmul"]


@pytest.mark.parametrize(
    "leading,total,expected",
    [(1, 16, ["wrapper", "matmul"]), (8, 1, ["input"]), (0, 0, [])],
)
def test_note_budgets_are_scoped(leading: int, total: int, expected: list[str]) -> None:
    limits: dict[str, int] = {"max_preceding_notes": leading, "max_kernel_notes": total}
    with use_config({"catalogs": {"reconciliation": {"scan": limits}}}):
        rows, errors = _extract_inductor_source_map(_SOURCE)
        assert not errors
        assert rows[0]["notes"] == expected
        assert rows[0]["notes_truncated"]
        assert rows[0]["kernel_names"] == ["k", "keep"]
    assert _extract_inductor_source_map(_SOURCE)[0][0]["notes"] == ["input", "wrapper", "matmul"]


def test_ambiguous_outer_note_is_scoped_out_and_child_errors_are_preserved() -> None:
    source: str = f"""# Source: ambiguous
pair = (async_compile.triton('k', {_CHILD!r}), async_compile.triton('missing', 'pass'))
"""
    rows, errors = _extract_inductor_source_map(source)
    assert len(rows) == 1 and rows[0]["notes"] == ["matmul"]
    assert len(errors) == 1 and "missing explicit entrypoint 'missing'" in errors[0]


def test_dict_comprehension_evaluates_key_then_value() -> None:
    node: ast.expr = ast.parse("{(key := x): (value := x) for x in range(1)}", mode="eval").body
    assignments: list[str] = [
        item.target.id
        for item in _iter_reachable_expr_nodes(node)
        if isinstance(item, ast.NamedExpr) and isinstance(item.target, ast.Name)
    ]
    assert assignments == ["key", "value"]
    assert _ast_expr_walrus_split(node) == ({"key", "value"}, set())


@pytest.mark.skipif(sys.version_info < (3, 15), reason="PEP 798 unpacking comprehensions")
@pytest.mark.parametrize("count", (0, 1))
def test_unpacking_comprehension_visits_only_live_kernel_sources(count: int) -> None:
    mapping: str = f"{{'compiled': async_compile.triton('k', {_CHILD!r})}}"
    source: str = f"{{**(bundle := {mapping}) for _ in range({count})}}"
    node: ast.expr = ast.parse(source, mode="eval").body
    assert _ast_expr_walrus_split(node) == ({"bundle"} if count else set(), set())
    report: dict[str, Any] = inspect_inductor_kernels(source)
    assert report["n_inspected_triton_kernels"] == count
    rows, errors = _extract_inductor_source_map(source)
    assert not errors
    assert [row["primary_name"] for row in rows] == ["k"] * count
