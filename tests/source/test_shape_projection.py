"""Rank-polymorphic dimension maps survive saved IR and feed kernel selection."""

from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files, from_ir

Document = dict[str, Any]


def _shapes(report: Document, suffix: str) -> list[list[str] | None]:
    table: Document = next(
        f for f in report["linkage"]["functions"] if f["symbol"].endswith(suffix)
    )
    return [t["type"]["shape"] for t in table["facts"]]


@pytest.mark.parametrize(
    "dims",
    [
        "[n if j == 1 or j == rank - 1 else 1 for j, n in enumerate(t.shape)]",
        "[n if j in keep else 1 for j, n in enumerate(t.size())]",
        "[1 if j != 1 and j != len(t.shape) - 1 else n for j, n in enumerate(dims)]",
        "tuple(n if j in (1-rank, -1) else 1 for j, n in enumerate(t.size(), start=-rank))",
        "[n if j-rank in {1-rank, -1} else 1 for j, n in enumerate(dims)]",
        "[dims[j] if j in (1, rank-1) else 1 for j in range(len(dims))]",
        "[1 if j not in (1-rank, -1) else t.shape[j] for j in range(-rank, 0)]",
        "*[n if j in [1, t.dim() - 1] else 1 for j, n in enumerate(t.shape)]",
    ],
)
def test_shape_comprehension_is_a_rank_polymorphic_projection(
    tmp_path: Path, dims: str
) -> None:
    (tmp_path / "model.py").write_text(
        f"""import torch
def project(table, t):
    dims = t.shape
    rank = t.ndim
    keep = (1, rank - 1)
    return table.view({dims})
class Net(torch.nn.Module):
    def forward(self, unknown, x):
        return project(unknown, x)
"""
    )
    image: Document = compile_files(tmp_path)
    for shape, expected in (
        ([2, 128, 8, 4], ["1", "128", "1", "4"]),
        (["B", "T", 8, 5, "D"], ["1", "T", "1", "1", "D"]),
    ):
        linked: Document = from_ir(
            image, stage="link", entry="Net", inputs={"x": shape}
        )
        assert _shapes(linked, "Net.forward")[-2] == expected


def test_shape_map_and_automatic_rotary_costs(tmp_path: Path) -> None:
    (tmp_path / "model.py").write_text(
        """from torch import nn
def broadcast(table, reference):
    rank = reference.ndim
    sizes = [extent if i == 1 or i == rank-1 else 1 for i, extent in enumerate(reference.shape)]
    return table.view(sizes)
class Rotate(nn.Module):
    def forward(self, a, b, angles, phase):
        c = broadcast(angles, a)
        s = broadcast(phase, a)
        real = a * c - b * s
        imag = a * s + b * c
        return real, imag
"""
    )
    for t in (128, 512):
        shape: list[int] = [1, t, 8, 4]
        report: Document = compile_files(
            tmp_path,
            stage="optimize",
            entry="Rotate",
            inputs={"a": shape, "b": shape},
            backend="auto",
            gpu="a10g",
            inference=True,
            semantics="numerical",
        )
        assert _shapes(report, "broadcast")[-2] == ["1", str(t), "1", "4"]
        cut: Document = next(
            row
            for row in report["deployment"]["decisions"]
            if row["rule"] == "gpu_rotary"
        )
        assert cut["selected"] == "triton.rotary"
        assert cut["alternatives"][1]["cost"]["bytes"] == (4 * 8 + 2) * t * 4 * 4


@pytest.mark.parametrize("pair", ("(x @ x.T, x.T @ x)", "[x @ x.T, x.T @ x]"))
def test_aggregate_returns_follow_call_axes_without_duplicate_work(
    tmp_path: Path, pair: str
) -> None:
    (tmp_path / "model.py").write_text(
        f"""from torch import nn
def products(x):
    return {pair}
def forward_products(v):
    return products(v)
class Net(nn.Module):
    def forward(self, a, b):
        p, q = forward_products(a)
        r = forward_products(b)[-1]
        return p, q, r
"""
    )
    report: Document = compile_files(
        tmp_path, stage="link", entry="Net", inputs={"a": [2, 4], "b": [3, 6]}
    )
    outputs: list[list[str] | None] = _shapes(report, "Net.forward")
    assert [shape for shape in outputs[3:] if shape] == [
        ["2", "2"],
        ["4", "4"],
        ["6", "6"],
    ]
    body: Document = next(
        fn
        for fn in report["linkage"]["functions"]
        if fn["symbol"].endswith("Net.forward")
    )
    assert not any(row["flops"] for row in body["facts"])


def test_return_guard_uses_only_agreed_scalar_arguments(tmp_path: Path) -> None:
    (tmp_path / "model.py").write_text(
        """from torch import nn
def project(x, copies):
    if copies == 1:
        return x, x
    b, t, h, d = x.shape
    expanded = x[:, :, :, None, :].expand(b, t, h, copies, d).reshape(b, t, h * copies, d)
    return x, expanded
class Batch(nn.Module):
    def __init__(self, total=8, groups=4):
        self.repeat = total // groups
    def forward(self, x):
        a, b = project(x, copies=self.repeat)
        return b
class Mixed(nn.Module):
    def forward(self, x):
        a, b = project(x, 1)
        c, d = project(x, 2)
        return a, b, c, d
"""
    )
    image: Document = compile_files(tmp_path)
    for count in (1, 2):
        linked: Document = from_ir(
            image,
            stage="link",
            entry="Batch",
            inputs={"x": [1, 128, 4, 8]},
            bindings={"total": 4 * count},
        )
        assert _shapes(linked, "Batch.forward")[-2] == ["1", "128", str(4 * count), "8"]
        assert linked["program"] == image["program"]
    mixed: Document = from_ir(
        image, stage="link", entry="Mixed", inputs={"x": [1, 128, 4, 8]}
    )
    body: Document = next(
        fn
        for fn in mixed["program"]["functions"]
        if fn["symbol"].endswith("Mixed.forward")
    )
    items: list[int] = [term["id"] for term in body["terms"] if term["op"] == "getitem"]
    assert [_shapes(mixed, "Mixed.forward")[idx] for idx in items] == [
        ["1", "128", "4", "8"],
        None,
        ["1", "128", "4", "8"],
        None,
    ]
