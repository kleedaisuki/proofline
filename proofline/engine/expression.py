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

from proofline._native.expression import Expression

Source: TypeAlias = str | int | float
_Instruction: TypeAlias = tuple[str, float]

_BINARY: dict[type[ast.operator], str] = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.FloorDiv: "//",
    ast.Mod: "%",
    ast.Pow: "pow",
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
_ARITY: dict[str, int] = {
    "sqrt": 1,
    "log": 1,
    "log2": 1,
    "exp": 1,
    "ceil": 1,
    "floor": 1,
    "round": 1,
    "abs": 1,
    "pow": 2,
    "ceildiv": 2,
}


def _text(source: Source) -> str:
    if isinstance(source, str):
        return source.strip()
    if isinstance(source, float) and not math.isfinite(source):
        raise ValueError(f"expected a finite number, got {source!r}")
    if isinstance(source, (int, float)):
        return repr(source)
    raise ValueError(f"expected a numeric expression, got {type(source).__name__}")


class _Lowering:
    """One AST walk emits branch targets and a first-use symbol table."""

    def __init__(self, source: str) -> None:
        self.source: str = source
        self.symbols: dict[str, int] = {}
        self.code: list[_Instruction] = []

    def fail(self, node: ast.expr, detail: str) -> NoReturn:
        raise ValueError(
            f"{self.source!r}, line {node.lineno} column {node.col_offset + 1}: {detail}"
        )

    def emit(self, op: str, operand: float = 0.0) -> int:
        self.code.append((op, operand))
        return len(self.code) - 1

    def patch(self, slot: int) -> None:
        self.code[slot] = self.code[slot][0], len(self.code)

    def visit(self, node: ast.expr) -> None:
        if isinstance(node, ast.Name):
            self.emit("load", self.symbols.setdefault(node.id, len(self.symbols)))
        elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            try:
                value: float = float(node.value)
            except OverflowError:
                self.fail(node, "literal exceeds binary64 range")
            if not math.isfinite(value):
                self.fail(node, "expected a finite number")
            self.emit("literal", value)
        elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            self.visit(node.operand)
            op: str = _UNARY[type(node.op)]
            if op:
                self.emit(op)
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            self.visit(node.left)
            self.visit(node.right)
            self.emit(_BINARY[type(node.op)])
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            self.call(node)
        elif isinstance(node, ast.IfExp):
            self.visit(node.test)
            otherwise: int = self.emit("false")
            self.visit(node.body)
            end: int = self.emit("jump")
            self.patch(otherwise)
            self.visit(node.orelse)
            self.patch(end)
        elif isinstance(node, (ast.BoolOp, ast.Compare)):
            self.condition(node)
        else:
            self.fail(node, f"unsupported expression: {type(node).__name__}")

    def condition(self, node: ast.BoolOp | ast.Compare) -> None:
        exits: list[int] = []
        if isinstance(node, ast.BoolOp):
            self.visit(node.values[0])
            for term in node.values[1:]:
                exits.append(self.emit("and" if isinstance(node.op, ast.And) else "or"))
                self.visit(term)
        else:
            self.visit(node.left)
            for i, (op, term) in enumerate(zip(node.ops, node.comparators)):
                if type(op) not in _COMPARE:
                    self.fail(node, f"unsupported comparison {type(op).__name__}")
                self.visit(term)
                chained: bool = i + 1 < len(node.ops)
                if chained:
                    self.emit("preserve")
                self.emit(_COMPARE[type(op)])
                if chained:
                    exits.append(self.emit("chain"))
        for slot in exits:
            self.patch(slot)

    def call(self, node: ast.Call) -> None:
        assert isinstance(node.func, ast.Name)
        name: str = node.func.id
        if node.keywords:
            self.fail(node, "functions take positional arguments only")
        if name in ("min", "max"):
            if not node.args:
                self.fail(node, f"{name} requires at least one operand")
            self.visit(node.args[0])
            for arg in node.args[1:]:
                self.visit(arg)
                self.emit(name)
            return
        if name not in _ARITY:
            self.fail(node, f"unknown function {name!r}")
        if len(node.args) != _ARITY[name]:
            self.fail(
                node, f"{name} expects {_ARITY[name]} arguments, got {len(node.args)}"
            )
        for arg in node.args:
            self.visit(arg)
        self.emit(name)


@lru_cache(maxsize=1024)
def _lower(source: str) -> tuple[tuple[str, ...], tuple[_Instruction, ...]]:
    lowering: _Lowering = _Lowering(source)
    try:
        lowering.visit(ast.parse(source, mode="eval").body)
    except SyntaxError as exc:
        raise ValueError(
            f"invalid expression {source!r} at column {exc.offset}: {exc.msg}"
        ) from exc
    except RecursionError as exc:
        raise ValueError("expression nesting exceeds parser depth") from exc
    return tuple(lowering.symbols), tuple(lowering.code)


def expression_names(source: Source) -> frozenset[str]:
    """Collect referenced variable names, including both branches, excluding callees."""
    return frozenset(_lower(_text(source))[0])


@lru_cache(maxsize=1024)
def _compile(source: str, names: tuple[str, ...]) -> Expression:
    symbols, tape = _lower(source)
    slots: dict[str, int] = {name: i for i, name in enumerate(names)}
    if len(slots) != len(names):
        raise ValueError(f"duplicate expression inputs: {names!r}")
    for name in names:
        if (
            not isinstance(name, str)
            or not name.isidentifier()
            or keyword.iskeyword(name)
        ):
            raise ValueError(f"invalid input name {name!r} for {source!r}")
    missing: list[str] = [s for s in symbols if s not in slots]
    if missing:
        raise ValueError(f"{source!r}: unknown variable(s) {', '.join(missing)}")
    if symbols == names:
        return Expression(source, names, tape)
    linked: list[_Instruction] = [
        (op, slots[symbols[int(arg)]] if op == "load" else arg) for op, arg in tape
    ]
    return Expression(source, names, linked)


def compile_expression(source: Source, names: Iterable[str] = ()) -> Expression:
    """Bind identifiers to the ordered columns of a numeric input frame."""
    if isinstance(names, str):
        raise TypeError("expected an iterable of input names, not a string")
    return _compile(_text(source), tuple(names))


__all__ = ["Expression", "compile_expression", "expression_names"]
