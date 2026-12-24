"""Source-only journeys: statically link a package in a torch-free interpreter."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from proofline.source import compile_files


def _extract(root: Path, paths: list[Path]) -> dict[str, Any]:
    # Guard the entire command, including lazy imports. Failing after the call
    # also catches dependencies hidden behind "except ImportError".
    script: str = """
import sys
class BlockTorch:
    attempted: list[str] = []
    def find_spec(self, name: str, *args: object) -> None:
        if name.split(".")[0] == "torch":
            self.attempted.append(name)
            raise ImportError(name)
sys.meta_path.insert(0, BlockTorch())
from proofline.cli import main
main(sys.argv[1:])
assert not BlockTorch.attempted, BlockTorch.attempted
assert "torch" not in sys.modules
"""
    out: str = subprocess.check_output(
        [
            sys.executable,
            "-c",
            script,
            "source",
            "extract",
            "--root",
            str(root),
            "--json",
            *(str(path) for path in paths),
        ],
        text=True,
        encoding="utf-8",
    )
    return json.loads(out)


def test_model_closure_and_exact_decorated_spans(tmp_path: Path) -> None:
    pkg: Path = tmp_path / "modelkit"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        "from .base import _Root as Public\n__all__ = ('Public',)\n",
        encoding="utf-8",
    )
    (pkg / "base.py").write_text(
        """from torch.nn import Module as Parent
Alias = Parent
Parent = object
class Decoy(Parent): pass
class _Root(Alias): pass
""",
        encoding="utf-8",
    )
    (pkg / "child.py").write_text(
        """from . import *
class Layer(Public): pass
""",
        encoding="utf-8",
    )
    source: str = (
        "@register_model(\r\n"
        "    name='网络',\r\n"
        ")\r\n"
        "@other\r\n"
        "class 网络(Mixin, Child):\r\n"
        "    def forward(self, 张量):\r\n"
        "        return 张量"
    )
    header: str = (
        "# 编码测试\r\n"
        "raise RuntimeError('the compiler executed a user module')\r\n"
        "from .child import Layer as Child\r\n"
        "class Mixin: pass\r\n"
    )
    (pkg / "model.py").write_bytes((header + source + "  # end\r\n").encode())
    paths: list[Path] = sorted(pkg.glob("*.py"), reverse=True)
    document: dict[str, Any] = _extract(tmp_path, paths)
    assert (
        document["classes"]
        == compile_files([pkg], root=tmp_path, stage="extract")["classes"]
    )
    models: dict[str, Any] = {row["symbol"]: row for row in document["classes"]}
    assert set(models) == {
        "modelkit.base._Root",
        "modelkit.child.Layer",
        "modelkit.model.网络",
    }
    model: dict[str, Any] = models["modelkit.model.网络"]
    assert model["bases"] == ["modelkit.model.Mixin", "modelkit.child.Layer"]
    assert model["source"] == source
    loc: dict[str, Any] = model["location"]
    assert Path(loc["path"]).name == "model.py"
    assert loc["begin"] == len(header.encode())
    assert loc["end"] == len((header + source).encode())
    assert (loc["line"], loc["column"]) == (5, 0)
    assert (loc["end_line"], loc["end_column"]) == (
        11,
        len("        return 张量".encode()),
    )


def test_static_shadowing_and_runtime_bases(tmp_path: Path) -> None:
    path: Path = tmp_path / "classes.py"
    path.write_text(
        """import torch.nn as nn
class Plain: pass
class Nested:
    class Affine(nn.Linear): pass
class Export(Nested.Affine): pass
class Factory(build_base()): pass
class Inherited(Factory): pass
class Choice(nn.Module if flag else Plain): pass
class Mixed(get_base(), nn.Module): pass
class ByName(getattr(nn, name)): pass
class Indexed(options[0]): pass
if flag:
    Base = Plain
else:
    Base = nn.Module
class DynamicAlias(Base): pass
Previous = nn
nn = unrelated_library()
class Shadow(nn.Module): pass
class Retained(Previous.Module): pass
try:
    from local_accelerator import Base
except ImportError:
    from torch.nn import Module as Base
class RuntimeFallback(Base): pass
import torch
try:
    import torch._logging
except ImportError:
    pass
class Wrapper(torch.nn.Module): pass
""",
        encoding="utf-8",
    )
    result: dict[str, Any] = compile_files([path], stage="extract")
    assert {row["symbol"] for row in result["classes"]} == {
        "classes.Nested.Affine",
        "classes.Export",
        "classes.Retained",
        "classes.Wrapper",
    }


def test_shared_definition_and_direct_optimization(tmp_path: Path) -> None:
    """Keep distinct call sites; transform the child only under its own input."""
    layer: Path = tmp_path / "layer.py"
    layer.write_text(
        """import torch
from torch import nn
class Chain(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Parameter(torch.randn(16, 256))
        self.down = nn.Parameter(torch.randn(256, 16))

    def forward(self, x):
        return (x @ self.up) @ self.down
""",
        encoding="utf-8",
    )
    model: Path = tmp_path / "model.py"
    model.write_text(
        """from layer import Chain as Projection
from torch.nn import Module
class Net(Module):
    def __init__(self):
        super().__init__()
        self.project = Projection()

    def forward(self, small, large):
        small_result = self.project(small)
        large_result = self.project(large)
        return small_result, large_result
""",
        encoding="utf-8",
    )
    report: dict[str, Any] = compile_files(
        [layer, model], root=tmp_path, stage="link", entry="model.Net"
    )
    calls: list[dict[str, Any]] = [
        call
        for call in report["linkage"]["calls"]
        if call["caller"] == "model.Net.forward" and call["receiver"] == "self.project"
    ]
    assert len({call["site"] for call in calls}) == 2
    assert {call["location"]["line"] for call in calls} == {9, 10}
    assert {call["target"] for call in calls} == {"layer.Chain.forward"}
    assert (
        sum(
            fn["symbol"] == "layer.Chain.forward"
            for fn in report["program"]["functions"]
        )
        == 1
    )
    optimized: dict[str, Any] = compile_files(
        [layer, model],
        root=tmp_path,
        stage="optimize",
        entry="layer.Chain.forward",
        inputs={"x": [256, 16]},
        semantics="algebraic",
    )
    assert [
        (edit["original_work"], edit["replacement_work"])
        for function in optimized["optimization"]["functions"]
        if function["symbol"] == "layer.Chain.forward"
        for edit in function["edits"]
        if edit["action"] == "reassociate"
    ] == [(4_194_304, 262_144)]
