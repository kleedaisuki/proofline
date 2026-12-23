"""Published inference can ask for fewer rows without changing the model's other paths."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files

torch: Any = pytest.importorskip("torch")

_READOUT: str = """from torch import nn

class Tile(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(4), nn.Linear(4, 9), nn.GELU(), nn.Linear(9, 4))

    def forward(self, x):
        return self.net(x) + x

class Readout(nn.Module):
    def __init__(self):
        super().__init__()
        self.tile = Tile()
        self.proj = nn.Linear(4, 7)
"""

_PROJECTOR: str = (
    _READOUT
    + """
    def forward(self, x, keep: int = 1, all_rows: bool = False):
        result = self.proj(self.tile(x))
        if all_rows:
            return result
        return result[:, -keep:, :]
"""
)


def _publish(
    tmp_path: Path, source: str, inputs: dict[str, list[int]] | None = None
) -> tuple[torch.nn.Module, torch.nn.Module]:
    project: Path = tmp_path / "source"
    project.mkdir()
    original: Path = project / "readout.py"
    original.write_text(source, encoding="utf-8")
    destination: Path = tmp_path / "replacement"
    compile_files(
        project,
        stage="optimize",
        entry="Readout",
        inputs=inputs or {"x": [2, 11, 4]},
        inference=True,
        backend="torch",
        semantics="algebraic",
        emit_source=destination,
    )
    reference: torch.nn.Module = runpy.run_path(str(original))["Readout"]().eval()
    candidate: torch.nn.Module = runpy.run_path(str(destination / "readout.py"))[
        "Readout"
    ]().eval()
    candidate.load_state_dict(reference.state_dict(), strict=True)
    return reference, candidate


def test_dynamic_row_demand_crosses_the_mlp_but_respects_the_other_branch(
    tmp_path: Path,
) -> None:
    reference, candidate = _publish(tmp_path, _PROJECTOR)
    x: torch.Tensor = torch.randn(2, 11, 4)
    lengths: list[int] = []
    with (
        torch.no_grad(),
        candidate.tile.net.register_forward_pre_hook(
            lambda module, args: lengths.append(args[0].size(1))
        ),
    ):
        for keep, all_rows in (
            (3, False),
            (1, True),
            (0, False),
            (-2, False),
            (42, False),
        ):
            torch.testing.assert_close(
                candidate(x, keep, all_rows), reference(x, keep, all_rows)
            )
        torch.testing.assert_close(candidate.train()(x), reference.train()(x))
    # -0: selects everything. A negative count is a positive start rather
    # than an idempotent suffix, so it remains on the original result.
    assert lengths == [3, 11, 11, 11, 11, 11]


def test_strided_slice_stops_at_a_shared_full_result(tmp_path: Path) -> None:
    source: str = (
        _READOUT
        + """
    def forward(self, x):
        full = self.tile(x)
        projected = self.proj(full)
        return projected[:, 2:10:3, :], full
"""
    )
    reference, candidate = _publish(tmp_path, source)
    x: torch.Tensor = torch.randn(2, 11, 4)
    lengths: list[int] = []
    with (
        torch.no_grad(),
        candidate.proj.register_forward_pre_hook(
            lambda module, args: lengths.append(args[0].size(1))
        ),
    ):
        torch.testing.assert_close(candidate(x), reference(x))
        torch.testing.assert_close(candidate.train()(x), reference.train()(x))
    assert lengths == [3, 11]


def test_rows_survive_batch_broadcast_and_input_rebinding(tmp_path: Path) -> None:
    source: str = (
        _READOUT
        + """
    def forward(self, x, bias):
        y = self.proj(x) + bias
        x = 1
        return y[:, 1:6]
"""
    )
    reference, candidate = _publish(tmp_path, source, {"x": [11, 4], "bias": [2, 1, 7]})
    x: torch.Tensor = torch.randn(11, 4)
    bias: torch.Tensor = torch.randn(2, 1, 7)
    lengths: list[int] = []
    with (
        torch.no_grad(),
        candidate.proj.register_forward_pre_hook(
            lambda module, args: lengths.append(args[0].size(0))
        ),
    ):
        torch.testing.assert_close(candidate(x, bias), reference(x, bias))
        torch.testing.assert_close(
            candidate.train()(x, bias), reference.train()(x, bias)
        )
    assert lengths == [5, 11]


@pytest.mark.parametrize(
    ("selection", "width"),
    [
        ("hidden.select(1, -1)", 1),
        ("torch.narrow(start=-3, length=3, input=hidden, dim=-2)", 3),
    ],
)
def test_call_selection_propagates_through_an_inline_gated_residual(
    tmp_path: Path, selection: str, width: int
) -> None:
    source: str = f"""import torch
from torch import nn

class Readout(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(4, 4)
        self.gate = nn.Linear(4, 4)

    def forward(self, x):
        h = x + nn.functional.scaled_dot_product_attention(x, x, x, is_causal=True)
        hidden = h + self.up(h) * nn.functional.silu(self.gate(h))
        return {selection}
"""
    reference, candidate = _publish(tmp_path, source)
    x: torch.Tensor = torch.randn(2, 11, 4)
    lengths: list[int] = []
    with (
        torch.no_grad(),
        candidate.gate.register_forward_pre_hook(
            lambda module, args: lengths.append(args[0].size(1))
        ),
    ):
        torch.testing.assert_close(candidate(x), reference(x))
        torch.testing.assert_close(candidate.train()(x), reference.train()(x))
    assert lengths == [width, 11]
