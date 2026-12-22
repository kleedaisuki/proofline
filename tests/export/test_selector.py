"""Private source snapshots keep live forward imports tied to their own checkout."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch

from proofline import SourcePlan, plan_source


def _checkout(root: Path, value: int) -> Path:
    package: Path = root / "layers"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("from .model import Model\n")
    (package / "data.py").write_text(f"value = {value}\n")
    (package / "util.py").write_text("from .data import value\n")
    file: Path = package / "model.py"
    file.write_text(
        """from torch import nn
import torch

class Model(nn.Module):
    def forward(self, x):
        from layers.util import value
        return torch.relu(x + 1.) * x + value
"""
    )
    return file


def test_lazy_project_imports_do_not_share_module_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original: Path = _checkout(tmp_path / "original", 7)
    alternative: Path = _checkout(tmp_path / "trial", 13)
    # The caller already imported its own similarly named package.
    monkeypatch.syspath_prepend(str(original.parent.parent))
    names: tuple[str, ...] = ("layers", "layers.model", "layers.util", "layers.data")
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    try:
        author: ModuleType = importlib.import_module("layers")
        original_path: list[str] = list(sys.path)
        plan: SourcePlan = plan_source(
            f"{alternative}:Model",
            (32, 128),
            dtype="fp32",
            gpu="h100",
            backend="triton",
        )
        (alternative.parent / "data.py").write_text("value = 99\n")
        x: torch.Tensor = torch.ones(32, 128)
        first: torch.nn.Module = plan.compile()
        revised: SourcePlan = plan_source(
            f"{alternative}:Model",
            (32, 128),
            dtype="fp32",
            gpu="h100",
            backend="triton",
        )
        assert revised.plan_id != plan.plan_id
        with pytest.raises(ValueError, match="Source changed"):
            plan.export(tmp_path / "obsolete")
        second: torch.nn.Module = revised.compile()
        torch.testing.assert_close(first(x), x + 14)
        torch.testing.assert_close(second(x), x + 100)
        torch.testing.assert_close(author.Model()(x), x + 8)
        assert sys.path == original_path
        assert sys.modules["layers"] is author
        assert all(not name.startswith("_proofline_project_") for name in sys.modules)
    finally:
        for name in names:
            sys.modules.pop(name, None)
