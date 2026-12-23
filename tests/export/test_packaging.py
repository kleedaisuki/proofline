"""Consume the source package and Git patch from isolated directories."""

from __future__ import annotations

import json
import py_compile
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from proofline.export.packaging import publish


def _run(directory: Path, code: str) -> None:
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            "import sys; sys.path.insert(0, '.'); " + code,
        ],
        cwd=directory,
        check=True,
    )


@pytest.mark.skipif(shutil.which("git") is None, reason="requires git apply")
def test_project_export_and_patch(tmp_path: Path) -> None:
    repo: Path = tmp_path / "source"
    parent: Path = repo / "src"
    pkg: Path = parent / "layers"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("from .model import Model\n")
    (pkg / "base.py").write_text("value = 7\n")
    (pkg / "other.py").write_text("from . import base\nvalue = base.value\n")
    (pkg / "unrelated.py").write_text("raise AssertionError()\n")
    (repo / "pyproject.toml").touch()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    model: Path = pkg / "model.py"
    source: str = (
        "# coding: utf-8\r\n# 局部模型\r\n"
        "import layers.other, math as m\r\n"
        "import layers.other as sibling\r\n"
        "from layers.base import value  # retain comment\r\n"
        "class Model:\r\n"
        "    def evaluate(self):\r\n"
        "        return 2 * value + m.floor(sibling.value) - layers.other.value\r\n"
        "def factory(): return Model()"
    )
    model.write_bytes(source.encode())
    optimized: str = source.replace(
        "        return 2 * value",
        "        from .fused import mul\r\n        return mul(value)",
    )
    pkg_root: Path = tmp_path / "independent"
    out: Path = pkg_root / "optimized"
    patch: Path = tmp_path / "my.patch"
    manifest: dict[str, Any] = publish(
        model,
        "factory",
        optimized,
        {"fused.py": "def mul(x): return x + x\n"},
        output=out,
        patch=patch,
        manifest={"class_name": "Model"},
        support={},
    )
    assert model.read_bytes() == source.encode()
    assert manifest["dependencies"] == []
    assert manifest["source"] == "src/layers/model.py"
    assert manifest["entry"] == "layers/model.py"
    assert manifest["patch_changed"]
    assert "# retain comment" in (out / manifest["entry"]).read_text()
    assert not (out / "layers/unrelated.py").exists()
    assert str(repo) not in (out / "optimization.json").read_text()
    clone: Path = tmp_path / "patched"
    shutil.copytree(repo, clone)
    shutil.rmtree(repo)
    _run(
        pkg_root,
        "from optimized import factory, Model; assert isinstance(factory(), Model) and factory().evaluate() == 14",
    )
    subprocess.run(["git", "apply", str(patch)], cwd=clone, check=True)
    assert (clone / manifest["source"]).read_bytes() == optimized.encode()
    _run(clone / "src", "from layers import Model; assert Model().evaluate() == 14")


def test_flat_imports_and_patch_only(tmp_path: Path) -> None:
    root: Path = tmp_path / "root"
    root.mkdir()
    model: Path = root / "layer.py"
    source: str = (
        "import lib\nclass Layers:\n    class Toy:\n        value = lib.factor\n"
    )
    model.write_text(source)
    (root / "lib.py").write_text("factor = 13\n")
    out: Path = tmp_path / "out" / "generated"
    result: dict[str, Any] = publish(
        model, "Layers.Toy", source, {}, output=out, patch=None, manifest={}, support={}
    )
    assert result["entry"] == "model.py"
    _run(out.parent, "from generated import Layers; assert Layers.Toy.value == 13")
    patch: Path = tmp_path / "patch" / "file.patch"
    publish(
        model,
        "Layers.Toy",
        source,
        {},
        output=None,
        patch=patch,
        manifest={},
        support={"validation.py": "pass\n"},
    )
    metadata: dict[str, Any] = json.loads(
        (patch.parent / "optimization.json").read_text()
    )
    assert metadata["entry"] is None and not metadata["patch_changed"]
    assert patch.read_bytes() == b""
    assert (patch.parent / "validation.py").is_file()
    assert not (patch.parent / "model.py").exists()


def test_flat_entry_cycle_preserves_module_and_class_identity(tmp_path: Path) -> None:
    import torch

    from proofline import SourceExport, SourcePlan, plan_source

    root: Path = tmp_path / "source"
    root.mkdir()
    entry: Path = root / "entry.py"
    entry.write_text(
        """import torch
WIDTH = 4
from dep import scale

class Model(torch.nn.Module):
    def forward(self, x):
        return scale(self, x)
"""
    )
    (root / "dep.py").write_text(
        """from entry import WIDTH

def scale(layer, x):
    import entry
    assert type(layer) is entry.Model
    return x * WIDTH
"""
    )
    out: Path = tmp_path / "destination" / "optimized"
    plan: SourcePlan = plan_source(f"{entry}:Model", (3, 4), dtype="fp32", gpu="h100")
    x: torch.Tensor = torch.ones(3, 4)
    torch.testing.assert_close(plan.compile()(x), x * 4)
    exported: SourceExport = plan.export(out)
    assert exported.manifest["entry"] == "entry.py"
    assert exported.manifest["relocated_imports"] == ["dep.py", "entry.py"]
    _run(
        out.parent,
        "import torch, optimized, optimized.model, optimized.entry; "
        "assert optimized.Model is optimized.model.Model is optimized.entry.Model; "
        "x = torch.ones(3, 4); torch.testing.assert_close(optimized.Model()(x), x * 4)",
    )
    result: bytes = subprocess.check_output(
        [sys.executable, "-I", str(out / "validation.py"), "--original", str(root)],
        cwd=out.parent,
    )
    assert json.loads(result)["validated"]


@pytest.mark.parametrize(
    ("name", "entry"), [("entry.py", "entry.py"), ("net.v2.py", "__entry.py")]
)
def test_model_package_keeps_its_import_slot(
    tmp_path: Path, name: str, entry: str
) -> None:
    root: Path = tmp_path / "source"
    package: Path = root / "model"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("width = 4\n")
    (root / "_entry.py").write_text("depth = 8\n")
    model: Path = root / name
    source: str = (
        "from model import width\nfrom _entry import depth\n"
        "class Net: size = width * depth\n"
    )
    model.write_text(source)
    out: Path = tmp_path / "destination" / "optimized"
    manifest: dict[str, Any] = publish(
        model, "Net", source, {}, output=out, patch=None, manifest={}, support={}
    )
    assert manifest["entry"] == entry
    assert not (out / "model.py").exists()
    _run(
        out.parent,
        "from optimized import Net, model; assert Net.size == 32 and model.width == 4",
    )


def test_preserve_project_on_conflicting_destinations(tmp_path: Path) -> None:
    model: Path = tmp_path / "model.py"
    model.write_text("class Model: pass\n")
    with pytest.raises(ValueError, match="overwrite source"):
        publish(
            model,
            "Model",
            "class Model: x=1\n",
            {},
            output=tmp_path,
            patch=None,
            manifest={},
            support={},
        )
    assert model.read_text() == "class Model: pass\n"
    assert not (tmp_path / "__init__.py").exists()


def test_multi_file_revision_and_unreachable_extra(tmp_path: Path) -> None:
    pkg: Path = tmp_path / "source" / "author"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("from .model import Model\n")
    (pkg.parent / ".git").mkdir()
    model: Path = pkg / "model.py"
    source: str = "from .layers import Layer\nclass Model(Layer): pass\n"
    model.write_text(source)
    layer: Path = pkg / "layers.py"
    layer.write_text("class Layer: value = 2\n")
    unrelated: Path = pkg / "unrelated.py"
    unrelated.write_text("pass\n")
    value: str = "from .utility import VALUE\nclass Layer: value = VALUE\n"
    out: Path = tmp_path / "out" / "bundle"
    patch: Path = tmp_path / "edit.patch"
    with pytest.raises(ValueError, match="unrelated.py"):
        publish(
            model,
            "Model",
            source,
            {},
            output=out,
            patch=patch,
            manifest={},
            support={},
            extra={unrelated: ("pass\n", {})},
        )
    assert not out.exists() and not patch.exists()
    result: dict[str, Any] = publish(
        model,
        "Model",
        source,
        {},
        output=out,
        patch=patch,
        manifest={},
        support={},
        extra={layer: (value, {"utility.py": "VALUE = 2\n"})},
    )
    assert sorted(result["source_revisions"]) == ["author/layers.py", "author/model.py"]
    assert "author/layers.py" in patch.read_text()
    assert "author/utility.py" in patch.read_text()
    assert "author/model.py" not in patch.read_text()
    _run(out.parent, "from bundle import Model; assert Model.value == 2")


def test_publish_preserves_local_edits_and_refreshes_owned_files(
    tmp_path: Path,
) -> None:
    model: Path = tmp_path / "source.py"
    source: str = "class Model: value = 1\n"
    model.write_text(source)
    output: Path = tmp_path / "package"
    patch: Path = tmp_path / "change.patch"

    def export(value: int) -> None:
        publish(
            model,
            "Model",
            source.replace("1", str(value)),
            {},
            output=output,
            patch=patch,
            manifest={},
            support={},
        )

    export(1)
    caches: list[Path] = []
    for level in (0, 1, 2):
        bytecode: str | None = py_compile.compile(
            str(output / "model.py"), optimize=level, doraise=True
        )
        assert bytecode is not None
        caches.append(Path(bytecode))
    export(2)
    assert all(not cache.exists() for cache in caches)
    _run(output.parent, "from package import Model; assert Model.value == 2")
    assert (output / "model.py").read_text() == "class Model: value = 2\n"
    previous: bytes = patch.read_bytes()
    (output / "model.py").write_text("# User change\n")
    with pytest.raises(ValueError, match="local changes"):
        export(3)
    assert patch.read_bytes() == previous
    assert (output / "model.py").read_text() == "# User change\n"


def test_stale_source_does_not_create_misleading_patch(tmp_path: Path) -> None:
    model: Path = tmp_path / "source.py"
    source: str = "class Model: value = 1\n"
    model.write_text(source)
    patch: Path = tmp_path / "change.patch"
    with pytest.raises(ValueError, match="changed during compilation"):
        publish(
            model,
            "Model",
            source,
            {},
            output=None,
            patch=patch,
            manifest={},
            support={},
            expected={model: "# previous revision"},
        )
    assert not patch.exists()


def test_patch_destination_protects_unrelated_and_edited_files(tmp_path: Path) -> None:
    model: Path = tmp_path / "source.py"
    source: str = "class Model: value = 1\n"
    model.write_text(source)
    unrelated: Path = tmp_path / "existing.patch"
    unrelated.write_text("# important user content\n")
    out: Path = tmp_path / "pkg"
    with pytest.raises(ValueError, match="local changes"):
        publish(
            model,
            "Model",
            source.replace("1", "2"),
            {},
            output=out,
            patch=unrelated,
            manifest={},
            support={},
        )
    assert unrelated.read_text() == "# important user content\n"
    assert not out.exists()

    with pytest.raises(ValueError, match="local changes"):
        publish(
            model,
            "Model",
            source.replace("1", "2"),
            {},
            output=None,
            patch=unrelated,
            manifest={},
            support={},
        )
    assert unrelated.read_text() == "# important user content\n"

    managed_patch: Path = tmp_path / "managed.patch"
    publish(
        model,
        "Model",
        source.replace("1", "2"),
        {},
        output=out,
        patch=managed_patch,
        manifest={},
        support={},
    )
    managed_patch.write_text("# user edited patch\n")
    with pytest.raises(ValueError, match="local changes"):
        publish(
            model,
            "Model",
            source.replace("1", "3"),
            {},
            output=out,
            patch=managed_patch,
            manifest={},
            support={},
        )
    assert managed_patch.read_text() == "# user edited patch\n"
    assert (out / "model.py").read_text() == "class Model: value = 2\n"
