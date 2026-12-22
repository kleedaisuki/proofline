"""Compile a numeric expression to an immutable Proofline kernel tape.

Only the syntax tree crosses the Python frontend. Name resolution is positional
and no Python code or callbacks run during native evaluation.
"""

from __future__ import annotations

import ast
import keyword
import math
from collections.abc import Iterable
from functools import lru_cache
from typing import NoReturn, TypeAlias

from proofline._native.expression import Expression, compile_formula

_Node: TypeAlias = (
    str
    | float
    | tuple[str | list[str], list["_Node"]]
    | tuple[str, list["_Node"], int, int]
)
Source: TypeAlias = str | int | float

_BINARY: dict[type[ast.operator], str] = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.FloorDiv: "//",
    ast.Mod: "%",
}
_COMPARE: dict[type[ast.cmpop], str] = {
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
    ast.Eq: "==",
    ast.NotEq: "!=",
}
_UNARY: dict[type[ast.unaryop], str] = {ast.UAdd: "", ast.USub: "neg", ast.Not: "not"}


def _text(source: Source) -> str:
    if isinstance(source, str):
        return source.strip()
    if isinstance(source, float) and not math.isfinite(source):
        raise ValueError(f"expected a finite number, got {source!r}")
    if isinstance(source, (int, float)):
        return repr(source)
    raise ValueError(f"expected a numeric expression, got {type(source).__name__}")


class _Syntax:
    """Adapt Python source locations and conventions into native formulas."""

    def __init__(self, source: str) -> None:
        self.source: str = source

    def fail(self, node: ast.expr, detail: str) -> NoReturn:
        raise ValueError(
            f"{self.source!r}, line {node.lineno} column {node.col_offset + 1}: {detail}"
        )

    def visit(self, node: ast.expr) -> _Node:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            try:
                value: float = float(node.value)
            except OverflowError:
                self.fail(node, "literal exceeds binary64 range")
            if not math.isfinite(value):
                self.fail(node, "expected a finite number")
            return value
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            operand: _Node = self.visit(node.operand)
            op: str = _UNARY[type(node.op)]
            return (op, [operand]) if op else operand
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                return (
                    "pow",
                    [self.visit(node.left), self.visit(node.right)],
                    node.lineno,
                    node.col_offset + 1,
                )
            if type(node.op) in _BINARY:
                return (
                    _BINARY[type(node.op)],
                    [self.visit(node.left), self.visit(node.right)],
                )
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.keywords:
                self.fail(node, "functions take positional arguments only")
            return (
                node.func.id,
                [self.visit(arg) for arg in node.args],
                node.lineno,
                node.col_offset + 1,
            )
        if isinstance(node, ast.IfExp):
            return (
                "if",
                [self.visit(node.test), self.visit(node.body), self.visit(node.orelse)],
            )
        if isinstance(node, ast.BoolOp):
            return (
                "and" if isinstance(node.op, ast.And) else "or",
                [self.visit(term) for term in node.values],
            )
        if isinstance(node, ast.Compare):
            operators: list[str] = []
            for relation in node.ops:
                if type(relation) not in _COMPARE:
                    self.fail(node, f"unsupported comparison {type(relation).__name__}")
                operators.append(_COMPARE[type(relation)])
            return (
                operators,
                [
                    self.visit(node.left),
                    *(self.visit(term) for term in node.comparators),
                ],
            )
        self.fail(node, f"unsupported expression: {type(node).__name__}")


@lru_cache(maxsize=1024)
def _symbolic(source: str) -> Expression:
    try:
        return compile_formula(
            source, _Syntax(source).visit(ast.parse(source, mode="eval").body)
        )
    except SyntaxError as exc:
        raise ValueError(
            f"invalid expression {source!r} at column {exc.offset}: {exc.msg}"
        ) from exc
    except RecursionError as exc:
        raise ValueError("expression nesting exceeds parser depth") from exc


def expression_names(source: Source) -> frozenset[str]:
    """Collect referenced variable names, including both branches, excluding callees."""
    return frozenset(symbolic_expression(source).names)


def symbolic_expression(source: Source) -> Expression:
    """Parse once with only referenced names, ready for native frame binding."""
    return _symbolic(_text(source))


@lru_cache(maxsize=1024)
def _compile(source: str, names: tuple[str, ...]) -> Expression:
    for name in names:
        if (
            not isinstance(name, str)
            or not name.isidentifier()
            or keyword.iskeyword(name)
        ):
            raise ValueError(f"invalid input name {name!r} for {source!r}")
    return _symbolic(source).bind(names)


def compile_expression(source: Source, names: Iterable[str] = ()) -> Expression:
    """Bind identifiers to the ordered columns of a numeric input frame."""
    if isinstance(names, str):
        raise TypeError("expected an iterable of input names, not a string")
    return _compile(_text(source), tuple(names))


__all__ = ["Expression", "compile_expression", "expression_names"]
