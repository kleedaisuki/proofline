"""Publish from a torch-free source checkout and repeat the query from saved IR."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from proofline.cli import main
from proofline.source import compile_files, from_ir

_MODEL: str = """# coding: latin-1
# Entrée
from torch import nn
raise RuntimeError('the compiler imported the model')
class Layer(nn.Module):
    def __init__(self, up, down):
        super().__init__()
        self.up = nn.Parameter(up)
        self.down = nn.Parameter(down)

    def forward(self, x):
        return (x @ self.up) @ self.down  # café
"""


def test_source_export_separates_import_project_and_report_roots(
    tmp_path: Path,
) -> None:
    project: Path = tmp_path / "workspace"
    imports: Path = project / "src"
    imports.mkdir(parents=True)
    original: Path = imports / "model.py"
    before: bytes = _MODEL.replace("\n", "\r\n").encode("latin-1")
    original.write_bytes(before)
    (project / "weights.bin").write_bytes(b"\xfe\x01\x00")
    exported: Path = tmp_path / "published model"
    patch: Path = tmp_path / "diffs" / "layer.patch"
    report: Path = project / "plan.json"
    report.write_text("stale plan", encoding="utf-8")
    script: str = """
import sys
from proofline.cli import main
main(sys.argv[1:])
assert "torch" not in sys.modules
"""
    out: str = subprocess.check_output(
        [
            sys.executable,
            "-c",
            script,
            "source",
            "optimize",
            str(original),
            "--root",
            str(imports),
            "--project-root",
            str(project),
            "--entry",
            "model.Layer",
            "--input",
            "x=N,16:bf16",
            "--bind",
            "N=256.0",
            "--member",
            "Layer.up=16,256:bf16",
            "--member",
            "Layer.down=256,16:bf16",
            "--semantics",
            "algebraic",
            "--backend",
            "torch",
            "--frozen",
            "--emit-source",
            str(exported),
            "--emit-patch",
            str(patch),
            "-o",
            str(report),
            "--json",
        ],
        text=True,
        encoding="utf-8",
    )
    assert report.read_text(encoding="utf-8") == out
    result: dict[str, Any] = json.loads(out)
    assert result["classes"][0]["symbol"] == "model.Layer"
    body: dict[str, Any] = result["optimization"]["functions"][0]
    assert any(
        edit["action"] == "reassociate" and edit["replacement_work"] == 262144
        for edit in body["edits"]
    )
    deployment: dict[str, Any] = result["deployment"]
    assert deployment["backend"] == "torch"
    assert deployment["target"]["dtype"] == "bf16"
    assert deployment["frozen"] and deployment["inference"]
    assert "src/model.py" in deployment["files"]
    assert original.read_bytes() == before
    after: bytes = (exported / "src/model.py").read_bytes()
    assert b"Entr\xe9e\r\n" in after and b"caf\xe9\r\n" in after
    assert after != before
    compile(after, "src/model.py", "exec")
    assert (exported / "weights.bin").read_bytes() == b"\xfe\x01\x00"
    assert not (exported / report.name).exists()
    assert b"+++ b/src/model.py" in patch.read_bytes()


def test_source_export_replays_ir_and_hardware_profile(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root: Path = tmp_path / "checkout"
    root.mkdir()
    source: Path = root / "layer.py"
    source.write_bytes(_MODEL.encode("latin-1"))
    image: Path = tmp_path / "program.json"
    compiled: dict[str, Any] = compile_files(source)
    image.write_text(json.dumps(compiled), encoding="utf-8")
    body: dict[str, Any] = next(
        fn
        for fn in compiled["program"]["functions"]
        if fn["symbol"].endswith(".forward")
    )
    site: str = f"{body['symbol']}:{body['outputs'][0]}"
    profile: Path = tmp_path / "device.json"
    profile.write_text(
        json.dumps({"launch_us": 3.25, "choices": {site: "reassociate"}}),
        encoding="utf-8",
    )
    patch: Path = tmp_path / "model.patch"
    main(
        [
            "source",
            "optimize",
            "--from",
            "ir",
            str(image),
            "--project-root",
            str(root),
            "--entry",
            "Layer",
            "--input",
            "x=4096,16:bf16",
            "--member",
            "Layer.up=16,4096",
            "--member",
            "Layer.down=4096,16",
            "--semantics",
            "algebraic",
            "--backend",
            "inductor",
            "--inference",
            "--gpu",
            "h100",
            "--dtype",
            "fp32",
            "--profile",
            str(profile),
            "--emit-patch",
            str(patch),
            "--json",
        ]
    )
    result: dict[str, Any] = json.loads(capsys.readouterr().out)
    deployment: dict[str, Any] = result["deployment"]
    assert deployment["backend"] == "inductor"
    assert deployment["inference"] and not deployment["frozen"]
    assert deployment["target"]["launch_us"] == 3.25
    assert deployment["target"]["dtype"] == "fp32"
    assert b"+++ b/layer.py" in patch.read_bytes()

    # A deployment measurement can outweigh the arithmetic score. Reopen
    # the CLI report itself, so the first edit must not become the new input.
    decision: dict[str, Any] = result["optimization"]["functions"][0]["decisions"][0]
    assert decision["requested"] and decision["site"] == site
    key: str = site + "@4096,16,4096,16"
    replay: dict[str, Any] = from_ir(
        result,
        project_root=root,
        stage="optimize",
        entry="Layer",
        inputs={"x": ["N", 16]},
        members={"Layer.up": [16, 4096], "Layer.down": [4096, 16]},
        bindings={"N": 4096.0},
        semantics="algebraic",
        backend="inductor",
        inference=True,
        profile={"measurements": {key: {"original": 140.0, "work": 181.5}}},
        emit_patch=patch,
    )
    choice: dict[str, Any] = replay["optimization"]["functions"][0]["decisions"][0]
    assert choice["site"] == key and choice["selected"] == "original"
    assert replay["deployment"]["files"] == []
    assert patch.read_bytes() == b""


def test_profile_error_identifies_file_and_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    profile: Path = tmp_path / "measured.json"
    profile.write_text('{\n  "launch_us":\n}', encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(["source", "optimize", str(tmp_path), "--profile", str(profile)])
    assert exc.value.code == 2
    assert f"{profile}:3:1:" in capsys.readouterr().err


def test_peak_memory_objective_and_byte_budget_change_the_same_choice(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source: Path = tmp_path / "products.py"
    source.write_text(
        "from torch import nn\n"
        "class Layer(nn.Module):\n"
        "    def forward(self, x, a, b): return (x @ a) @ b\n",
        encoding="utf-8",
    )
    image: dict[str, Any] = compile_files(source)
    body: dict[str, Any] = image["program"]["functions"][0]
    site: str = f"{body['symbol']}:{body['outputs'][0]}"
    profile: dict[str, Any] = {
        "measurements": {site: {"original": 10, "work": 14}},
        "peak_measurements": {site: {"original": 327680, "work": 8192}},
    }
    data: Path = tmp_path / "measured.json"
    data.write_text(json.dumps(profile), encoding="utf-8")
    main(
        [
            "source",
            "optimize",
            str(source),
            "--entry",
            "Layer",
            "--input",
            "x=256,16;a=16,256;b=256,16",
            "--semantics",
            "algebraic",
            "--training",
            "--objective",
            "memory",
            "--memory-budget",
            "1.5MiB",
            "--profile",
            str(data),
            "--json",
        ]
    )
    result: dict[str, Any] = json.loads(capsys.readouterr().out)
    deployment: dict[str, Any] = result["deployment"]
    assert deployment["training"] and not deployment["inference"]
    assert deployment["target"]["objective"] == "memory"
    assert deployment["target"]["memory_budget"] == 1572864
    decision: dict[str, Any] = result["optimization"]["functions"][0]["decisions"][0]
    assert decision["selected"] == "work"
    for variant in decision["alternatives"]:
        peak: int = profile["peak_measurements"][site][variant["name"]]
        assert variant["peak_bytes"] == variant["measured_peak_bytes"] == peak
        assert variant["feasible"] and variant["pareto"]

    # Under a latency objective the faster implementation wins until its
    # peak exceeds the caller's device budget. Both use the same observations.
    for budget, expected in ((None, "original"), (8192, "work")):
        study: dict[str, Any] = from_ir(
            image,
            stage="optimize",
            entry="Layer",
            inputs={"x": [256, 16], "a": [16, 256], "b": [256, 16]},
            semantics="algebraic",
            training=True,
            memory_budget=budget,
            profile=profile,
        )
        choice: dict[str, Any] = study["optimization"]["functions"][0]["decisions"][0]
        assert choice["selected"] == expected


def test_unpriced_storage_is_distinct_from_a_measured_zero(tmp_path: Path) -> None:
    source: Path = tmp_path / "model.py"
    source.write_text(
        "import torch\n"
        "class Block(torch.nn.Module):\n"
        "    def forward(self, x): return torch.relu(x) + torch.relu(x)\n",
        encoding="utf-8",
    )
    options: dict[str, Any] = {
        "stage": "optimize",
        "entry": "Block",
        "backend": "torch",
        "memory_budget": 0,
    }
    unknown: dict[str, Any] = compile_files(source, **options)["deployment"]["memory"]
    assert unknown["unpriced_regions"] == 1
    assert unknown["peak_bytes"] is None and unknown["feasible"] is None
    readings: dict[str, Any] = {
        "peak_measurements": {"reuse": {"original": 64, "shared": 0}}
    }
    known: dict[str, Any] = compile_files(source, profile=readings, **options)[
        "deployment"
    ]["memory"]
    assert known["priced_regions"] == 1
    assert known["peak_bytes"] == 0 and known["feasible"] is True
