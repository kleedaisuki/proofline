"""Contract of the arithmetic frontend shared by program and operator catalogs."""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import MappingProxyType

import pytest

from proofline.engine.expression import Expression, compile_expression, expression_names


def test_bind_named_frame_and_reuse() -> None:
    text: str = "max(1, ceildiv(rows, 16)) * cols"
    expr: Expression = compile_expression(text, ["cols", "rows"])
    assert expr.names == ("cols", "rows") and expr.arity == 2
    assert expr is compile_expression(" " + text, ("cols", "rows"))
    assert expr(MappingProxyType({"rows": 17, "cols": 9})) == 18.0
    assert expr.evaluate((9, 17, 0)) == 18.0
    assert compile_expression(text, ("rows", "cols")).evaluate((9, 17)) == 17.0
    assert expression_names("max(1, x) if defined else z") == {"x", "defined", "z"}
    assert expression_names(2) == frozenset()
    assert compile_expression(-7.5).evaluate(()) == -7.5


@pytest.mark.parametrize(
    ("formula", "expected"),
    [
        ("2 ** 3 ** 2", 512),
        ("max(16, min(128, round(sqrt(2304))))", 48),
        ("1 < 3 <= 4 == 4 != 2 > 1 >= 0", 1),
        ("7 + (1 < 2 < 1 < 1/0)", 7),
        ("-(3 < 2) or (0 and 1/0) or 8", 8),
        ("1/0 if 2 < 1 else 4 if not False else log(-1)", 4),
        ("2 and +3 and -7", -7),
        ("-1 or sqrt(-1)", -1),
        ("ceil(log2(9)) + floor(log(exp(2.2)))", 6),
        ("abs(pow(-3,3))", 27),
        ("round(-0.5)+round(2.5)+round(3.5)+round(-4.5)", 2),
        ("0 < 5 < (3 if True else 1/0) < log(0)", 0),
    ],
)
def test_control_flow_and_arithmetic(formula: str, expected: int) -> None:
    assert compile_expression(formula).evaluate(()) == expected


def test_floor_conventions_and_concurrent_batches() -> None:
    rows: list[tuple[float, float]] = [
        (a, b) for a in range(-37, 38) for b in (-7.0, -0.1, 0.1, 5.0)
    ]
    formulas: dict[str, list[float]] = {
        "a // b": [a // b for a, b in rows],
        "a % b": [a % b for a, b in rows],
        "ceildiv(a,b)": [-(-a // b) for a, b in rows],
    }
    for source, expected in formulas.items():
        expr: Expression = compile_expression(source, ("a", "b"))
        with ThreadPoolExecutor(max_workers=2) as pool:
            assert list(pool.map(expr.evaluate_many, [rows] * 4)) == [expected] * 4


@pytest.mark.parametrize(
    "text",
    [
        "x.y",
        "x[1]",
        "unknown(4)",
        "pow(x)",
        "max()",
        "exp(x=1)",
        "x in y",
        "1e9999",
        "[1]",
        "1;2",
        "2 +",
        "x << 2",
        "(lambda: 1)()",
    ],
)
def test_syntax_is_declarative(text: str) -> None:
    with pytest.raises(ValueError):
        expression_names(text)


def test_errors_have_context() -> None:
    with pytest.raises(ValueError, match="unknown variable.*width"):
        compile_expression("width * n", ("n",))
    with pytest.raises(ValueError, match="duplicate"):
        compile_expression("x", ("x", "x"))
    expr: Expression = compile_expression("1024 / rate", ("rate",))
    with pytest.raises(ValueError, match="missing input rate"):
        expr({})
    with pytest.raises(ValueError, match="non-finite input rate"):
        expr.evaluate((math.nan,))
    with pytest.raises(ValueError, match="1024 / rate: division by zero"):
        expr.evaluate((0,))
    with pytest.raises(ValueError, match="at least 1"):
        expr.evaluate([])
    with pytest.raises(ValueError, match="non-finite result"):
        compile_expression("min(100, exp(1000))").evaluate([])


def test_batches_report_bad_row_and_preserve_constant_shape() -> None:
    constant: Expression = compile_expression(6)
    assert constant.evaluate_many([(), (), ()]) == [6.0] * 3
    assert constant.evaluate_many([]) == []
    with pytest.raises(ValueError, match="finite"):
        compile_expression(float("inf"), ("inf",))
    with pytest.raises(ValueError, match="row 1.*division by zero"):
        compile_expression("8 / n", ("n",)).evaluate_many([(4,), (0,), (2,)])
    large: Expression = compile_expression(
        "v19 * (v3 + v4)", [f"v{i}" for i in range(20)]
    )
    assert large.evaluate(range(20)) == 19 * 7
    assert large.evaluate_many([range(20), range(21)]) == [19 * 7, 19 * 7]
    with pytest.raises(TypeError):
        large.evaluate(3)  # type: ignore[arg-type]


def test_native_default_contraction_matches_packaged_model() -> None:
    from proofline._native.compiler import default_contraction

    path: Path = (
        Path(__file__).resolve().parents[2] / "proofline/config/data/work_models.json"
    )
    rule: dict = json.loads(path.read_text(encoding="utf-8"))["contraction"]
    native: Expression = default_contraction()
    packaged: Expression = compile_expression(rule["work"], rule["inputs"])
    assert native.names == packaged.names
    frames: list[tuple[float, float, float]] = [
        (macs, factor, adds)
        for macs in (0, 1, 257, 2**38)
        for factor in (1, 2, 4)
        for adds in (0, 64, 4096)
    ]
    assert native.evaluate_many(frames) == packaged.evaluate_many(frames)


def test_native_short_circuit_preserves_python_syntax_and_diagnostics() -> None:
    source: str = "max(1, α) if β and 0 < α <= 10 < 1 / γ else 0x10"
    expr: Expression = compile_expression(source, ("α", "β", "γ"))
    assert expr.source == source
    assert expr.evaluate_many([(0, 1, 0), (12, 1, 0), (1, 0, 0), (3, 1, 0.01)]) == [
        16,
        16,
        16,
        3,
    ]
    with pytest.raises(ValueError, match="line 1 column 5: unknown function 'foo'"):
        compile_expression("1 + foo(1)")
