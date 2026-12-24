"""Publish a checkout and consume its patch independently of the compiler."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from proofline.cli import main
from proofline.source import compile_files


def _chain(name: str) -> str:
    return f"""import torch
from torch import nn

class {name}(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Parameter(torch.randn(16, 256))
        self.down = nn.Parameter(torch.randn(256, 16))

    def forward(self, x):
        return (x @ self.up) @ self.down  # keep me"""


def _snapshot(directory: Path) -> dict[str, bytes]:
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in directory.rglob("*")
        if ".git" not in path.relative_to(directory).parts and path.is_file()
    }


def _round_trip(
    source: Path,
    out: Path,
    patch: Path,
    clone: Path,
    metadata: tuple[Path, ...] = (),
) -> None:
    # Apply from the checkout root, rather than the import root, and check
    # every byte including any extra files introduced by the compiler.
    shutil.copytree(source, clone)

    def git(*args: str) -> None:
        subprocess.run(
            ["git", "-c", "core.autocrlf=false", *args], cwd=clone, check=True
        )

    git("init", "-q")
    git("add", "--force", ".")
    git("apply", "--index", "--check", str(patch))
    git("apply", "--index", str(patch))
    expected: dict[str, bytes] = _snapshot(out)
    for path in metadata:
        del expected[path.relative_to(out).as_posix()]
    assert _snapshot(clone) == expected
    git("apply", "--index", "--reverse", str(patch))
    assert _snapshot(clone) == _snapshot(source)


@pytest.mark.skipif(shutil.which("git") is None, reason="requires git apply")
def test_mixed_encodings_and_checkout_relative_patch(tmp_path: Path) -> None:
    source: Path = tmp_path / "training checkout"
    imports: Path = source / "src with spaces"
    package: Path = imports / "kit"
    package.mkdir(parents=True)
    (source / "pyproject.toml").write_text("[tool.example]\n", encoding="utf-8")
    (source / "weights.bin").write_bytes(b"\x00weights\r\n\xff")
    (package / "__init__.py").write_bytes(b"")
    (package / "network.py").write_text(
        """from torch import nn
from .first import Alpha
from .层 import Beta

class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.alpha = Alpha()
        self.beta = Beta()

    def forward(self, x):
        return self.alpha(x), self.beta(x)
""",
        encoding="utf-8",
    )
    alpha: str = "# coding: cp1252\n# café €\n" + _chain("Alpha")
    beta: str = "# 模型测试\n" + _chain("Beta")
    (package / "first.py").write_bytes(alpha.replace("\n", "\r\n").encode("cp1252"))
    (package / "层.py").write_bytes(beta.encode("utf-8-sig"))
    original: dict[str, bytes] = _snapshot(source)
    out: Path = tmp_path / "deployment"
    patch: Path = tmp_path / "changes.patch"
    compile_files(
        package,
        root=imports,
        project_root=source,
        stage="optimize",
        entry="Network",
        inputs={"x": [256, 16]},
        semantics="algebraic",
        backend="torch",
        emit_source=out,
        emit_patch=patch,
    )
    assert _snapshot(source) == original
    files: dict[str, bytes] = _snapshot(out)
    for path in ("src with spaces/kit/first.py", "src with spaces/kit/层.py"):
        assert files[path] != original[path]
        assert files[path].endswith(b"# keep me")
        compile(files[path], path, "exec", dont_inherit=True)
    assert files["src with spaces/kit/层.py"].startswith(
        "# 模型测试\n".encode("utf-8-sig")
    )
    western: bytes = files["src with spaces/kit/first.py"]
    assert western.startswith("# coding: cp1252\r\n# café €\r\n".encode("cp1252"))
    assert b"\n" not in western.replace(b"\r\n", b"")
    assert files["weights.bin"] == original["weights.bin"]
    assert b"\\ No newline at end of file" in patch.read_bytes()

    _round_trip(source, out, patch, tmp_path / "patched")


@pytest.mark.skipif(shutil.which("git") is None, reason="requires git apply")
def test_switch_backend_retires_generated_companion(tmp_path: Path) -> None:
    root: Path = tmp_path / "source"
    root.mkdir()
    (root / "model.py").write_text(
        """import torch
from torch import nn

class Layer(nn.Module):
    def forward(self, x):
        return torch.relu(x + 2.0) * x
""",
        encoding="utf-8",
    )
    out: Path = tmp_path / "exported"
    patch: Path = tmp_path / "changes.patch"
    compile_files(
        root,
        stage="optimize",
        project_root=root,
        entry="Layer",
        inputs={"x": {"shape": [128, 64], "dtype": "fp32"}},
        backend="triton",
        semantics="algebraic",
        emit_source=out,
        emit_patch=patch,
    )
    companions: list[Path] = [p for p in out.glob("*.py") if p.name != "model.py"]
    assert companions
    assert b"new file mode 100644" in patch.read_bytes()
    _round_trip(root, out, patch, tmp_path / "patched")
    note: Path = out / "my_helpers.py"
    note.write_text("KEEP = True\n", encoding="utf-8")
    compile_files(
        root,
        stage="optimize",
        project_root=root,
        entry="Layer",
        inputs={"x": {"shape": [128, 64], "dtype": "fp32"}},
        backend="torch",
        semantics="algebraic",
        emit_source=out,
        emit_patch=patch,
    )
    assert all(not path.exists() for path in companions)
    assert note.read_bytes().strip() == b"KEEP = True"


def test_repeat_nested_cli_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root: Path = tmp_path / "checkout"
    root.mkdir()
    source: Path = root / "model.py"
    original: bytes = (_chain("Chain") + "\n").encode()
    source.write_bytes(original)
    out: Path = root / "build" / "optimized"
    patch: Path = root / "build" / "optimized.patch"
    report: Path = root / "build" / "plan.json"
    # Git is a consumer of the patch, not a dependency of the source command.
    monkeypatch.setenv("PATH", "")
    command: list[str] = [
        "source",
        "optimize",
        str(root),
        "--project-root",
        str(root),
        "--entry",
        "Chain",
        "--input",
        "x=256,16:fp32",
        "--semantics",
        "algebraic",
        "--backend",
        "torch",
        "--emit-source",
        str(out),
        "--emit-patch",
        str(patch),
        "-o",
        str(report),
    ]
    main(command)
    first: dict[str, bytes] = _snapshot(out)
    diff: bytes = patch.read_bytes()
    assert first["model.py"] != original
    assert b"diff --git a/model.py b/model.py" in diff
    assert json.loads(report.read_bytes())["stage"] == "optimize"
    main(command)
    assert _snapshot(out) == first
    assert source.read_bytes() == original
    assert patch.read_bytes() == diff


def test_report_can_share_the_export_without_replacing_project_files(
    tmp_path: Path,
) -> None:
    root: Path = tmp_path / "source"
    root.mkdir()
    model: Path = root / "net.py"
    model.write_text(
        "import torch\n"
        "class Layer(torch.nn.Module):\n"
        "    def forward(self, x): return torch.relu(x + 2.0) * x\n",
        encoding="utf-8",
    )
    (root / "weights.bin").write_bytes(b"\0\xffparameters")
    (root / "config.json").write_text('{"dim": 64}', encoding="utf-8")
    original: dict[str, bytes] = _snapshot(root)
    out: Path = tmp_path / "export"
    patch: Path = out / "review" / "changes.patch"
    report: Path = out / "review" / "plan.json"
    command: list[str] = [
        "source",
        "optimize",
        str(root),
        "--backend",
        "triton",
        "--input",
        "x=128,64:fp32",
        "--semantics",
        "algebraic",
        "--emit-source",
        str(out),
        "--emit-patch",
        str(patch),
        "-o",
    ]
    main([*command, str(report)])
    deployment: dict[str, Any] = json.loads(report.read_bytes())["deployment"]
    helper: Path = out / deployment["companions"][0]["name"]
    assert helper.is_file() and b"new file mode" in patch.read_bytes()
    published: dict[str, bytes] = _snapshot(out)
    main([*command, str(report)])
    assert _snapshot(out) == published
    if shutil.which("git"):
        _round_trip(root, out, patch, tmp_path / "patched", (report, patch))
    for bad_report in (
        out / "net.py",
        out / "weights.bin",
        helper,
        patch,
        root / "config.json",
    ):
        with pytest.raises(SystemExit) as exc:
            main([*command, str(bad_report)])
        assert exc.value.code == 2
        assert _snapshot(out) == published
        assert _snapshot(root) == original


def test_report_replaces_the_destination_entry_not_its_hardlinked_origin(
    tmp_path: Path,
) -> None:
    root: Path = tmp_path / "original"
    root.mkdir()
    model: Path = root / "model.py"
    before: bytes = _chain("Chain").encode()
    model.write_bytes(before)
    report: Path = tmp_path / "report.json"
    report.hardlink_to(model)
    main(
        [
            "source",
            "optimize",
            str(root),
            "--emit-source",
            str(tmp_path / "out"),
            "-o",
            str(report),
        ]
    )
    assert model.read_bytes() == before
    assert json.loads(report.read_bytes())["stage"] == "optimize"
