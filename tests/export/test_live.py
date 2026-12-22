"""Round-trip a live model without reconstructing the model or reloading its file."""

from __future__ import annotations

import gc
import inspect
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from proofline.commands.models import load_source_file
from proofline.export.live import materialize


def test_rewrite_locals_defaults_tied_weights_and_mode() -> None:
    base: float = 3.0
    events: list[str] = []

    def make_default() -> int:
        events.append("default")
        return 2

    class Parent(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + base

    class Layer(Parent):
        def __init__(self) -> None:
            super().__init__()
            events.append("init")
            self.__value = nn.Parameter(torch.tensor(1.0))

        def forward(
            self, x: torch.Tensor, *, count: int = make_default()
        ) -> torch.Tensor:
            return super().forward(x) * self.__value * count

    layer: Layer = Layer()
    model: nn.Sequential = nn.Sequential(layer, layer)
    assert events == ["default", "init"]
    optimizer: torch.optim.Optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    original: str = Path(__file__).read_text()
    edited: str = original.replace(
        "self.__value * count", "self.__value * (count + 1)", 1
    )
    compiled: nn.Module = materialize(model, original, edited, {}, path=Path(__file__))
    assert events == ["default", "init"]
    assert inspect.signature(compiled[0].forward) == inspect.signature(layer.forward)
    assert compiled[0] is compiled[1] and compiled[0] is not layer
    assert next(compiled.parameters()) is next(model.parameters())
    assert compiled.state_dict().keys() == model.state_dict().keys()
    base = 1.0
    x: torch.Tensor = torch.tensor(1.0)
    assert compiled(x).item() == 21
    assert model(x).item() == 10
    compiled.eval()
    assert model.training and layer.training
    compiled(x).backward()
    optimizer.step()
    assert compiled(x).item() != 21


def test_bound_module_reuses_live_hooks_and_generated_helpers(tmp_path: Path) -> None:
    original: str = """import torch
class Hello(torch.nn.Module):
    @torch.no_grad()
    def forward(self, x):
        return x + 1
"""
    path: Path = tmp_path / "layer.py"
    path.write_text(original)
    model: nn.Module = load_source_file(str(path)).Hello()
    called: list[nn.Module] = []
    handle = model.register_forward_hook(lambda m, args, result: called.append(m))
    edited: str = """import torch as _pl_torch
def _pl_square(x):
    return _pl_torch.square(x)
""" + original.replace("x + 1", "_proofline_kernels_1234.run(_pl_square(x))")
    helper: str = """from pathlib import Path
def run(x):
    assert Path(__file__).is_file()
    return x + 4
def proofline_dispatch_stats():
    return __file__
def reset_proofline_dispatch_stats():
    pass
"""
    files: dict[str, str] = {"_proofline_kernels_1234.py": helper}
    graph: nn.Module = nn.Sequential(model)
    compiled: nn.Module = materialize(
        graph, "", "", {}, path=None, extra={path: (original, edited, files)}
    )
    x: torch.Tensor = torch.tensor(3.0, requires_grad=True)
    y: torch.Tensor = compiled(x)
    assert not y.requires_grad and y.item() == 13
    assert called == [compiled[0]]
    handle.remove()
    assert model(x).item() == 4
    kernel: Path = Path(compiled[0].forward.proofline_dispatch_stats())
    assert kernel.exists()
    assert not any(key.startswith("_proofline_kernels_1234") for key in sys.modules)
    called.clear()
    del compiled
    gc.collect()
    assert not kernel.exists()


def test_unmatched_edit_reports_the_site() -> None:
    source: str = "class Other:\n    def forward(self, x): return x"
    with pytest.raises(ValueError, match="Other"):
        materialize(nn.Identity(), source, source + " + 1", {}, path=None)
