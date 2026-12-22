"""An author exports a src-layout model and checks an independently patched checkout."""

from __future__ import annotations

import importlib
import json
import runpy
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch
from torch import nn

import proofline as pl

_ENTRY: str = """from torch import nn, Tensor
import probe_lab.net.layers as blocks

class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.left = blocks.Mix()
        self.right = blocks.Mix()
        self.right.proj = self.left.proj
    def forward(self, x: Tensor) -> Tensor:
        return self.left(x) + self.right(-x)
"""
_LAYER: str = """import torch
from torch import nn, Tensor

class Mix(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Parameter(torch.randn(4, 64))
        self.back = nn.Parameter(torch.randn(64, 4))
        self.register_buffer("calls",torch.zeros((), dtype=torch.int32))

    def forward(self, x: Tensor) -> Tensor:
        self.calls.add_(1)
        if x.sum().item() > 0:
            return (x @ self.proj) @ self.back
        return torch.relu(x + 1.0) * x
"""


@pytest.fixture
def model_modules() -> Iterator[None]:
    # The author may already have loaded their checkout before replaying a diff.
    previous: set[str] = set(sys.modules)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(331)
        try:
            yield
        finally:
            for name in set(sys.modules) - previous:
                if name.partition(".")[0] in {"native_result", "probe_lab"}:
                    sys.modules.pop(name)


@pytest.mark.usefixtures("model_modules")
def test_nested_project_training_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    git: str | None = shutil.which("git")
    if git is None:
        pytest.skip("Git is required for a real checkout")
    original: Path = tmp_path / "source"
    package: Path = Path("src/probe_lab/net")
    src: Path = original / package
    src.mkdir(parents=True)
    (src.parent / "__init__.py").write_text("", encoding="utf-8")
    (src / "__init__.py").write_text("from .api import Net\n", encoding="utf-8")
    (src / "api.py").write_text(_ENTRY, encoding="utf-8")
    (src / "layers.py").write_text(_LAYER, encoding="utf-8")
    subtree: Path = tmp_path / "patched"
    shutil.copytree(original, subtree)
    for project in (original, subtree):
        subprocess.run([git, "init", "-q"], cwd=project, check=True)
    patch: Path = tmp_path / "model.patch"
    output: Path = tmp_path / "native_result"
    export: pl.SourceExport = pl.export_source(
        f"{src / '__init__.py'}:Net",
        (64, 4),
        gpu="h100",
        dtype="fp32",
        mode="training",
        semantics="algebraic",
        backend="triton",
        output=output,
        patch=patch,
    )
    assert any(d["status"] == "applied" for d in export.manifest["decisions"])
    subprocess.run([git, "apply", str(patch)], cwd=subtree, check=True)
    assert (src / "layers.py").read_text(encoding="utf-8") == _LAYER
    assert (subtree / package / "layers.py").read_text(encoding="utf-8") != _LAYER

    # Load the artifact before the author's project can supply missing imports.
    monkeypatch.syspath_prepend(str(tmp_path))
    artifact: ModuleType = importlib.import_module("native_result")
    emitted: nn.Module = artifact.Net()
    monkeypatch.syspath_prepend(str(original / "src"))
    baseline: nn.Module = importlib.import_module("probe_lab.net").Net()
    assert emitted.get_parameter("left.proj") is emitted.get_parameter("right.proj")
    for size in (64, 7):
        with torch.no_grad():
            baseline.get_parameter("left.proj").normal_()
        emitted.load_state_dict(baseline.state_dict(), strict=True)
        data: torch.Tensor = torch.randn(size, 4).abs()
        for model, x in ((baseline, data), (emitted, data.clone())):
            model.zero_grad(set_to_none=True)
            result: torch.Tensor = model(x)
            torch.autograd.backward(result.mean())
        torch.testing.assert_close(baseline(data), emitted(data), rtol=1e-4, atol=1e-4)
        assert (
            emitted.get_buffer("left.calls").item()
            == baseline.get_buffer("left.calls").item()
        )
        for a, b in zip(baseline.parameters(), emitted.parameters(), strict=True):
            torch.testing.assert_close(a.grad, b.grad, rtol=1e-4, atol=1e-4)

    replay: Path = output / "validation.py"
    record: Path = tmp_path / "record.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(replay),
            "--original",
            str(original),
            "--candidate",
            str(subtree),
            "--output",
            str(record),
        ],
    )
    runpy.run_path(str(replay), run_name="__main__")
    assert json.loads(record.read_text(encoding="utf-8"))["validated"]
    # A stale absolute import from the original checkout hides this regression.
    layer: Path = subtree / package / "layers.py"
    edited: str = layer.read_text(encoding="utf-8")
    layer.write_text(
        edited.replace("self.calls.add_(1)", "self.calls.add_(1000)"), encoding="utf-8"
    )
    assert "self.calls.add_(1000)" in layer.read_text(encoding="utf-8")
    with pytest.raises(AssertionError, match=r"state|buffers"):
        runpy.run_path(str(replay), run_name="__main__")


@pytest.mark.usefixtures("model_modules")
def test_replay_preserves_individual_training_input_gradients(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source: Path = tmp_path / "raw.py"
    source.write_text(
        """import torch
from torch import nn, Tensor

class Raw(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(8, 4)

    def forward(self, x: Tensor, *, bias: Tensor, raw: bool = True) -> Tensor:
        if raw:
            x.sub_(0.5)
            if not bias.requires_grad:
                raise RuntimeError("The learned bias lost its gradient contract")
        return self.linear(x) + bias
""",
        encoding="utf-8",
    )
    x: torch.Tensor = torch.ones(4, 8)
    bias: torch.Tensor = torch.zeros(4, requires_grad=True)
    inputs: Path = tmp_path / "inputs.pt"
    torch.save({"args": [x], "kwargs": {"bias": bias}}, inputs)
    folder: Path = tmp_path / "candidate"
    pl.export_source(
        f"{source}:Raw",
        ((x,), {"bias": bias}),
        output=folder,
        mode="training",
        dtype="fp32",
    )
    report: Path = tmp_path / "result.json"
    script: Path = folder / "validation.py"
    argv: list[str] = [str(script), "--original", str(source), "--output", str(report)]
    from_file: list[str] = ["--inputs", str(inputs)]
    for raw, flags, expected in (
        (True, [], [False, True]),
        (True, from_file, [False, True]),
        (False, [*from_file, "--input-grad"], [True, True]),
        (False, [*from_file, "--no-input-grad"], [False, False]),
    ):
        if not raw:
            torch.save({"args": [x], "kwargs": {"bias": bias, "raw": False}}, inputs)
        monkeypatch.setattr(sys, "argv", [*argv, *flags])
        runpy.run_path(str(script), run_name="__main__")
        evidence: dict[str, Any] = json.loads(report.read_text(encoding="utf-8"))
        assert evidence["validated"] and evidence["backward_executed"]
        assert evidence["input_requires_grad"] == expected
        assert evidence["max_abs_error"]["input_grads"] == 0
        assert evidence["max_abs_error"]["parameter_grads"] == 0
