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


@pytest.mark.parametrize("broken_hot", [True, False])
def test_replay_validates_newly_admitted_hot_variant(
    tmp_path: Path, broken_hot: bool
) -> None:
    import argparse

    original: Path = tmp_path / "original.py"
    original.write_text(
        """import torch
from torch import nn

class Double(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("calls", torch.zeros((), dtype=torch.int64))

    def forward(self, x):
        self.calls.add_(1)
        return x * 2.0
""",
        encoding="utf-8",
    )
    hot_expr: str = "x * 3.0" if broken_hot else "x * 2.0"
    helper: Path = tmp_path / "_mock_helper.py"
    helper.write_text(
        f"""from collections import Counter

_calls = 0
_counts = Counter()
_last = None

def run(ref, x):
    global _calls, _last
    _calls += 1
    if _calls < 4:
        _last = "reference:cold"
        _counts[_last] += 1
        return ref()
    if _calls == 4:
        _last = "triton:admit:4x1"
    else:
        _last = "triton:hot:4x1"
    _counts[_last] += 1
    return {hot_expr}

def proofline_dispatch_stats():
    return {{"op_1_0": {{"backend": "triton", "mode": "jit", "last": _last, "counts": dict(_counts)}}}}
""",
        encoding="utf-8",
    )
    folder: Path = tmp_path / "pkg"
    folder.mkdir()
    (folder / "_mock_helper.py").write_text(helper.read_text(encoding="utf-8"), encoding="utf-8")
    (folder / "model.py").write_text(
        """import importlib.util, sys
from pathlib import Path
from torch import nn

_path = Path(__file__).with_name("_mock_helper.py")
_spec = importlib.util.spec_from_file_location(__name__ + "._mock_helper", _path)
_helper = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _helper
_spec.loader.exec_module(_helper)

class Double(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("calls", __import__("torch").zeros((), dtype=__import__("torch").int64))

    def forward(self, x):
        self.calls.add_(1)
        return _helper.run(lambda: x * 2.0, x)
""",
        encoding="utf-8",
    )
    (folder / "__init__.py").write_text("from .model import Double\n", encoding="utf-8")
    config: dict[str, Any] = {
        "mode": "inference",
        "symbol": "Double",
        "source": "original.py",
        "entry": "model.py",
        "dtype": "fp32",
        "atol": 1e-5,
        "rtol": 1e-5,
        "inputs": [{"name": None, "shape": [4], "dtype": "float32"}],
    }
    (folder / "optimization.json").write_text(json.dumps(config), encoding="utf-8")
    args = argparse.Namespace(
        original=original,
        candidate=None,
        checkpoint=None,
        inputs=None,
        input_grad=None,
        factory=None,
        constructor=None,
        device=torch.device("cpu"),
        seed=7,
        atol=None,
        rtol=None,
        compiled_baseline=False,
        warmup=4,
        rounds=2,
    )
    if broken_hot:
        with pytest.raises(AssertionError, match="outputs"):
            _replay._replay(config, folder, args, benchmark=True)
    else:
        report: dict[str, Any] = _replay._replay(config, folder, args, benchmark=True)
        assert report["validated"] is True
        assert any(v.endswith(":op_1_0:triton:4x1") for v in report["validated_variants"])
        assert report["max_abs_error"]["outputs"] == 0.0
        assert report["measured"]["paired_speedup"] > 0
