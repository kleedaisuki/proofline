"""Exercise the shipped development tools independently of an installed Proofline."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from proofline.export import _replay
from proofline.export.replay import scripts

_SOURCE: str = """import torch
from torch import nn

class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(d))
        self.drop = nn.Dropout(.5)

    def forward(self, x, *, mask):
        return {"out": self.drop(x * self.weight) * mask, "input": x}
"""


def _case(root: Path) -> Path:
    source: Path = root / "example.py"
    source.write_text(_SOURCE)
    folder: Path = root / "generated"
    folder.mkdir()
    for name, body in scripts().items():
        (folder / name).write_text(body, encoding="utf-8")
    (folder / "model.py").write_text(
        _SOURCE.replace("x * self.weight", "self.weight * x")
    )
    (folder / "__init__.py").write_text("from .model import Block")
    manifest: dict[str, Any] = {
        "mode": "training",
        "symbol": "Block",
        "source": "example.py",
        "constructor": "((4,), {})",
        "dtype": "fp32",
        "atol": 0.0001,
        "rtol": 0.0001,
        "inputs": [
            {"name": None, "shape": [3, 4], "dtype": "float32"},
            {"name": "mask", "shape": [3, 4], "dtype": "bool"},
        ],
    }
    (folder / "optimization.json").write_text(json.dumps(manifest))
    return folder


def test_standalone_benchmark(tmp_path: Path) -> None:
    folder: Path = _case(tmp_path)
    checkpoint: Path = tmp_path / "weights.pt"
    samples: Path = tmp_path / "input.pt"
    torch.save({"weight": torch.arange(4).float()}, checkpoint)
    torch.save(
        {"args": [torch.randn(4, 3).T], "kwargs": {"mask": torch.tensor(True)}}, samples
    )
    output: Path = tmp_path / "evidence.json"
    proc: subprocess.CompletedProcess[str] = subprocess.run(
        [
            sys.executable,
            "-I",
            str(folder / "benchmark.py"),
            "--warmup",
            "1",
            "--rounds",
            "2",
            "--checkpoint",
            str(checkpoint),
            "--inputs",
            str(samples),
            "--output",
            str(output),
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    result: dict[str, Any] = json.loads(proc.stdout)
    assert result == json.loads(output.read_text())
    assert result["validated"] and result["device"] == "cpu"
    assert result["scope"] == "forward_backward"
    assert result["max_abs_error"]["next_outputs"] == 0
    assert result["max_abs_error"]["input_grads"] == 0
    assert result["max_abs_error"]["parameter_grads"] == 0
    assert result["measured"]["paired_speedup"] > 0
    assert len(result["measured"]["samples_us"]["candidate"]) == 2


def test_replay_detects_output_alias_and_gradient_changes() -> None:
    x: torch.Tensor = torch.randn(4)
    for reason, reference, candidate in (
        ("aliases", _replay._aliases((x, x)), _replay._aliases((x, x.clone()))),
        ("gradients", x, x + 1),
    ):
        with pytest.raises(AssertionError, match=reason):
            _replay._compare({reason: reference}, {reason: candidate}, 0, 0)


def test_patch_checkout_vs_original_with_local_imports(tmp_path: Path) -> None:
    folder: Path = _case(tmp_path)
    for project in ("original", "patched"):
        path: Path = tmp_path / project / "nested"
        path.mkdir(parents=True)
        (path / "__init__.py").touch()
        (path / "helper.py").write_text("FACT = 1")
        (path / "example.py").write_text(
            "from .helper import FACT\n"
            + _SOURCE.replace("x * self.weight", "x * self.weight * FACT")
        )
    config_path: Path = folder / "optimization.json"
    manifest: dict[str, Any] = json.loads(config_path.read_text())
    manifest.update(mode="inference", source="nested/example.py", package=False)
    config_path.write_text(json.dumps(manifest))
    proc: subprocess.CompletedProcess[str] = subprocess.run(
        [
            sys.executable,
            "-I",
            str(folder / "validation.py"),
            "--original",
            "original",
            "--candidate",
            "patched",
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    result: dict[str, Any] = json.loads(proc.stdout)
    assert result["validated"] and "measured" not in result
    assert result["source_sha256"] == result["candidate_sha256"]


def test_lazy_absolute_imports_are_scoped_to_each_checkout(tmp_path: Path) -> None:
    contexts: list[_replay._Checkout] = []
    calls: list[Any] = []
    for label in ("original", "patched"):
        path: Path = tmp_path / label / "src" / "sample"
        path.mkdir(parents=True)
        (path / "__init__.py").touch()
        (path / "layers.py").write_text(f"VERSION = {label!r}")
        entry: Path = path / "model.py"
        entry.write_text(
            "def forward():\n    import sample.layers as layers\n    return layers.VERSION\n"
        )
        ctx: _replay._Checkout = _replay._Checkout(entry, label)
        contexts.append(ctx)
        with ctx.active():
            calls.append(ctx.load().forward)

    for i in (0, 1, 0, 1):
        with contexts[i].active():
            assert calls[i]() == ("original", "patched")[i]
    assert (
        contexts[0].revisions()["sample/layers.py"]
        != contexts[1].revisions()["sample/layers.py"]
    )
