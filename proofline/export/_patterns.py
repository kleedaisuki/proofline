"""Map unambiguous Python expressions to typed compiler facts, never executing user code."""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass, field
from typing import TypeAlias

Expression: TypeAlias = ast.expr


def name(node: Expression) -> str:
    return node.id if isinstance(node, ast.Name) else ""


def member(node: Expression, owner: str) -> str:
    return (
        node.attr
        if isinstance(node, ast.Attribute) and name(node.value) == owner
        else ""
    )


def one_input(node: Expression, owner: str) -> tuple[str, Expression] | None:
    if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
        attr: str = member(node.func, owner)
        if attr:
            return attr, node.args[0]
    return None


def matmul(node: Expression) -> tuple[Expression, Expression] | None:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
        return node.left, node.right
    if (
        isinstance(node, ast.Call)
        and not node.keywords
        and isinstance(node.func, ast.Attribute)
    ) and node.func.attr in {"matmul", "mm"}:
        if len(node.args) == 1 and name(node.func.value) != "torch":
            return node.func.value, node.args[0]
        if len(node.args) == 2 and name(node.func.value) == "torch":
            return node.args[0], node.args[1]
    return None


@dataclass
class Product:
    leaves: list[Expression] = field(default_factory=list)
    steps: list[tuple[int, int]] = field(default_factory=list)

    def visit(self, node: Expression) -> int:
        pair: tuple[Expression, Expression] | None = matmul(node)
        if pair is None:
            self.leaves.append(node)
            return len(self.leaves) - 1
        left: int = self.visit(pair[0])
        right: int = self.visit(pair[1])
        self.steps.append((left, right))
        return -len(self.steps)

    def original(self) -> tuple[tuple[int, int], ...]:
        def slot(index: int) -> int:
            return index if index >= 0 else len(self.leaves) - 1 - index

        return tuple((slot(i), slot(j)) for i, j in self.steps)


_PURE: frozenset[str] = frozenset(
    {"sin", "cos", "relu", "tanh", "exp", "square", "sigmoid", "abs"}
)


@dataclass(frozen=True)
class Reuse:
    operand: str
    expression: str
    reduced: str
    operations: frozenset[str]
    uses_torch: bool


def repeated_call(node: Expression, replacement: str) -> Reuse | None:
    """Only reuse ephemeral results consumed by arithmetic, never two observable outputs."""
    if not isinstance(node, ast.BinOp):
        return None
    calls: dict[str, int] = {}
    operations: set[str] = set()
    uses_torch: bool = False
    operand: str = ""

    def pure(expression: Expression) -> bool:
        nonlocal operand, uses_torch
        if isinstance(expression, ast.Constant):
            return isinstance(expression.value, (int, float))
        if isinstance(expression, ast.BinOp) and isinstance(
            expression.op, (ast.Add, ast.Sub, ast.Mult)
        ):
            return pure(expression.left) and pure(expression.right)
        if isinstance(expression, ast.Call) and not expression.keywords:
            arg: str = ""
            if len(expression.args) == 1 and member(expression.func, "torch") in _PURE:
                arg = name(expression.args[0])
                uses_torch = True
            elif (
                isinstance(expression.func, ast.Attribute)
                and not expression.args
                and expression.func.attr in _PURE
            ):
                arg = name(expression.func.value)
            if arg and (not operand or arg == operand):
                assert isinstance(expression.func, ast.Attribute)
                operations.add(expression.func.attr)
                operand = arg
                call: str = ast.unparse(expression)
                calls[call] = calls.get(call, 0) + 1
                return True
        return False

    if not pure(node):
        return None
    duplicate: str | None = next(
        (call for call, count in calls.items() if count > 1), None
    )
    if duplicate is None:
        return None

    # The grammar above admits only literal arithmetic and pure calls over
    # one name. Substitute the repeated call as a node, not a string prefix.
    class Substitute(ast.NodeTransformer):
        def visit_Call(self, call: ast.Call) -> ast.expr:
            if ast.unparse(call) == duplicate:
                return ast.Name(replacement, ast.Load())
            return call

    reduced: ast.AST = Substitute().visit(copy.deepcopy(node))
    return Reuse(
        operand, duplicate, ast.unparse(reduced), frozenset(operations), uses_torch
    )


def _negative(node: Expression, value: int) -> bool:
    return (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and node.operand.value == value
    )


def attention(node: Expression) -> tuple[str, str, str] | None:
    """Recognize unmasked softmax(Q @ K.transpose / sqrt(head_dim)) @ V."""
    pair: tuple[Expression, Expression] | None = matmul(node)
    if pair is None or not isinstance(pair[0], ast.Call):
        return None
    softmax: ast.Call = pair[0]
    if member(softmax.func, "torch") != "softmax":
        return None
    if (
        len(softmax.args) == 1
        and len(softmax.keywords) == 1
        and softmax.keywords[0].arg == "dim"
    ):
        dim: Expression = softmax.keywords[0].value
    elif len(softmax.args) == 2 and not softmax.keywords:
        dim = softmax.args[1]
    else:
        return None
    logits: Expression = softmax.args[0]
    if not (
        _negative(dim, 1)
        and isinstance(logits, ast.BinOp)
        and isinstance(logits.op, ast.Div)
    ):
        return None
    scale: tuple[str, Expression] | None = one_input(logits.right, "math")
    product: tuple[Expression, Expression] | None = matmul(logits.left)
    if scale is None or scale[0] != "sqrt" or product is None:
        return None
    q: str = name(product[0])
    k_t: Expression = product[1]
    if not (
        q
        and isinstance(k_t, ast.Call)
        and isinstance(k_t.func, ast.Attribute)
        and k_t.func.attr == "transpose"
        and len(k_t.args) == 2
        and not k_t.keywords
        and _negative(k_t.args[0], 2)
        and _negative(k_t.args[1], 1)
        and ast.unparse(scale[1]) in {f"{q}.shape[-1]", f"{q}.size(-1)"}
    ):
        return None
    k: str = name(k_t.func.value)
    v: str = name(pair[1])
    return (q, k, v) if k and v else None


def inline_return(
    body: list[ast.stmt], uses: dict[str, list[ast.Name]]
) -> ast.expr | None:
    """Recover a pattern across a suffix of single-use local assignments.

    The expanded tree is only *matched*. Code generation always keeps the
    original statements as the fallback; normal effect checks still apply.
    """
    if len(body) < 2 or not isinstance(body[-1], ast.Return):
        return None
    value: ast.expr | None = body[-1].value
    if not isinstance(value, (ast.BinOp, ast.Call)):
        return None
    expanded: ast.expr = copy.deepcopy(value)
    first: ast.Assign | None = None

    class Inline(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.expr:
            return copy.deepcopy(assignment.value) if node.id == key else node

    for statement in reversed(body[:-1]):
        if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
            break
        assignment: ast.Assign = statement
        key: str = name(assignment.targets[0])
        if not key or not isinstance(assignment.value, (ast.Call, ast.BinOp)):
            break
        if (
            sum(isinstance(n, ast.Name) and n.id == key for n in ast.walk(expanded))
            != 1
        ):
            break
        if any(
            use.lineno < statement.lineno or use.lineno > body[-1].lineno
            for use in uses.get(key, ())
        ):
            return None
        expanded = Inline().visit(expanded)
        first = assignment
    if first is None:
        return None
    expanded.lineno, expanded.col_offset = first.lineno, first.col_offset
    expanded.end_lineno, expanded.end_col_offset = (
        body[-1].end_lineno,
        body[-1].end_col_offset,
    )
    return expanded
