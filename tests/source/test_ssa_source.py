"""Replay Python edits whose operands have different definition and use spans."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files


def _emit(
    tmp_path: Path,
    source: str,
    *,
    inputs: dict[str, list[int]] | None = None,
    semantics: str = "algebraic",
) -> str:
    root: Path = tmp_path / "input"
    root.mkdir()
    path: Path = root / "layer.py"
    path.write_text(source, encoding="utf-8")
    output: Path = tmp_path / "out"
    compile_files(
        root,
        stage="optimize",
        entry="Layer",
        inputs=inputs,
        backend="torch",
        semantics=semantics,
        emit_source=output,
    )
    return (output / path.name).read_text(encoding="utf-8")


def _forward(text: str) -> ast.FunctionDef:
    return next(
        node
        for node in ast.walk(ast.parse(text))
        if isinstance(node, ast.FunctionDef) and node.name == "forward"
    )


def test_absorbed_actual_is_not_replayed_when_inlining_its_consumer(
    tmp_path: Path,
) -> None:
    text: str = _emit(
        tmp_path,
        """import torch
def finish(h, weight):
    return torch.relu(h @ weight)

class Layer(torch.nn.Module):
    def forward(self, x, u, d):
        return finish(
            x @ u,  # absorbed product
            d,
        )  # keep the interface
""",
        inputs={"x": [256, 8], "u": [8, 64], "d": [64, 8]},
    )
    assert "# absorbed product" in text and "# keep the interface" in text
    body: ast.FunctionDef = _forward(text)
    products: list[ast.BinOp] = [
        node
        for node in ast.walk(body)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult)
    ]
    assert len(products) == 2
    assert ast.unparse(products[0]) == "x @ (u @ d)"


def test_operand_is_read_before_local_rebinding(tmp_path: Path) -> None:
    torch: Any = pytest.importorskip("torch")
    text: str = _emit(
        tmp_path,
        """import torch
class Layer(torch.nn.Module):
    def forward(self, x, u, d):
        projected = torch.mm(mat2=u, input=x)
        x = x.sin()
        return torch.mm(input=projected, mat2=d) + x
""",
        inputs={"x": [256, 8], "u": [8, 64], "d": [64, 8]},
    )
    namespace: dict[str, Any] = {}
    exec(text, namespace)  # noqa: S102 - the exported, fixed test fixture
    layer: Any = namespace["Layer"]()
    x: Any = torch.arange(2048, dtype=torch.float64).view(256, 8)
    u: Any = torch.ones(8, 64, dtype=torch.float64)
    d: Any = torch.ones(64, 8, dtype=torch.float64)
    assert "mat2=u" not in text
    torch.testing.assert_close(layer(x, u, d), (x @ u) @ d + x.sin())


def test_assignment_chain_reuses_the_input_name(tmp_path: Path) -> None:
    text: str = _emit(
        tmp_path,
        """import torch
class Layer(torch.nn.Module):
    def forward(self, x, u, d):
        x = x @ u
        x = x @ d
        return x.relu()
""",
        inputs={"x": [256, 8], "u": [8, 64], "d": [64, 8]},
    )
    assert "x = (x @ (u @ d))" in text
    assert text.count("x =") == 1


def test_erase_keeps_observable_work_and_literal_slices(tmp_path: Path) -> None:
    text: str = _emit(
        tmp_path,
        """import torch
class Layer(torch.nn.Module):
    def forward(self, x):
        unused = torch.relu(x)  # redundant temporary
        also_unused = unused.sin()
        torch.relu(torch.rand_like(x))
        return x.reshape(-1, 8).sum(dim=-1)
""",
        semantics="exact",
    )
    assert "unused" not in text
    assert "# redundant temporary" in text
    assert text.count("torch.rand_like(x)") == 1
    assert "x.reshape(-1, 8).sum(dim=-1)" in text


def test_nested_reuse_covers_the_entire_duplicate(tmp_path: Path) -> None:
    text: str = _emit(
        tmp_path,
        """import torch
class Layer(torch.nn.Module):
    def forward(self, x):
        return torch.relu(x).sin() + torch.relu(x).sin()
""",
        semantics="exact",
    )
    assert text.count("torch.relu(") == text.count(".sin()") == 1


@pytest.mark.parametrize("op", ["bmm", "matmul"])
def test_reassociation_preserves_batched_operator(tmp_path: Path, op: str) -> None:
    batch: list[int] = [4] if op == "bmm" else []
    text: str = _emit(
        tmp_path,
        f"""import torch
class Layer(torch.nn.Module):
    def forward(self, x, u, d):
        return torch.{op}(torch.{op}(x, u), d)
""",
        inputs={"x": [4, 128, 8], "u": [*batch, 8, 64], "d": [*batch, 64, 8]},
    )
    assert f"return torch.{op}(x, torch.{op}(u, d))" in text


def test_dynamic_shared_matrices_use_all_leading_rows(tmp_path: Path) -> None:
    torch: Any = pytest.importorskip("torch")
    text: str = _emit(
        tmp_path,
        """import torch
class Layer(torch.nn.Module):
    def forward(self, x, u, d):
        return (x @ u) @ d
""",
    )
    namespace: dict[str, Any] = {}
    exec(text, namespace)  # noqa: S102 - the exported, fixed test fixture
    layer: Any = namespace["Layer"]()
    generator: Any = torch.Generator().manual_seed(941)
    u: Any = torch.randn(8, 64, generator=generator)
    d: Any = torch.randn(64, 8, generator=generator)
    for shape in ((2, 8), (2, 2, 8), (64, 2, 8), (32, 2, 2, 8)):
        x: Any = torch.randn(*shape, generator=generator)
        # A bitwise check distinguishes the executed association from a
        # numerically close alternative, including a batch of short rows.
        expected: Any = x @ (u @ d) if x.numel() // 8 >= 128 else (x @ u) @ d
        torch.testing.assert_close(layer(x, u, d), expected, atol=0, rtol=0)


@pytest.mark.parametrize("op", ["bmm", "matmul"])
def test_dynamic_per_batch_weights_keep_batch_separate_from_rows(
    tmp_path: Path, op: str
) -> None:
    torch: Any = pytest.importorskip("torch")
    text: str = _emit(
        tmp_path,
        f"""import torch
class Layer(torch.nn.Module):
    def forward(self, x, u, d):
        return torch.{op}(torch.{op}(x, u), d)
""",
    )
    namespace: dict[str, Any] = {}
    exec(text, namespace)  # noqa: S102 - the exported, fixed test fixture
    layer: Any = namespace["Layer"]()
    mm: Any = getattr(torch, op)
    batch: tuple[int, ...] = (32,) if op == "bmm" else (4, 8)
    generator: Any = torch.Generator().manual_seed(307)
    u: Any = torch.randn(*batch, 8, 64, generator=generator)
    d: Any = torch.randn(*batch, 64, 8, generator=generator)
    for rows in (2, 128):
        x: Any = torch.randn(*batch, rows, 8, generator=generator)
        expected: Any = mm(x, mm(u, d)) if rows == 128 else mm(mm(x, u), d)
        torch.testing.assert_close(layer(x, u, d), expected, atol=0, rtol=0)
