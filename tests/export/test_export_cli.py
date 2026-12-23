"""Use source export through the same command line and RPC request as an author."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from proofline.cli import main
from proofline.commands.mcp.registry import dispatch
from proofline.config import ConfigError, load_config, use_config


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    source: Path = tmp_path / "chain.py"
    source.write_text(
        """import torch
from torch import nn

class Chain(nn.Module):
    def __init__(self, width=8):
        super().__init__()
        self.b = nn.Parameter(torch.randn(width, 256))
        self.c = nn.Parameter(torch.randn(256, width))

    def forward(self, x):
        if x.ndim == 2:
            return (x @ self.b) @ self.c
        return x
""",
        encoding="utf-8",
    )
    (tmp_path / "proofline.toml").write_text(
        """[catalogs.targets.chain]
target = "chain.py:Chain"
params = { width = 16 }
input = "256,16"

[defaults.compile]
target = "@chain"
semantics = "algebraic"
dtype = "fp32"
gpu = "h100"
""",
        encoding="utf-8",
    )
    return source


def test_compile_recipe_package_and_patch(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    initial: bytes = project.read_bytes()
    main(
        ["compile", "--output", "out/pkg", "--emit-patch", "out/change.patch", "--json"]
    )
    report: dict[str, Any] = json.loads(capsys.readouterr().out)
    manifest: dict[str, Any] = json.loads(
        Path("out/pkg/optimization.json").read_text(encoding="utf-8")
    )
    assert report["decisions"] == manifest["decisions"]
    assert report["semantics"] == "algebraic" and report["dtype"] == "fp32"
    assert any(row["status"] == "applied" for row in report["decisions"])
    assert Path(report["output"]).resolve() == Path("out/pkg").resolve()
    assert "chain.py" in Path(report["patch"]).read_text(encoding="utf-8")
    assert project.read_bytes() == initial


def test_optimize_patch_only_and_training(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(
        [
            "optimize",
            "@chain",
            "--dtype",
            "fp32",
            "--train",
            "--emit-patch",
            "diff/train.patch",
        ]
    )
    assert "train.patch" in capsys.readouterr().out
    manifest: dict[str, Any] = json.loads(
        Path("diff/optimization.json").read_text(encoding="utf-8")
    )
    assert manifest["mode"] == "training"
    assert Path("diff/train.patch").is_file()
    assert project.is_file()


def test_combined_analysis_and_export(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(
        [
            "optimize",
            "@chain",
            "--dtype",
            "fp32",
            "--gpu",
            "h100",
            "--depth",
            "graph",
            "--emit-source",
            "out/combined",
            "--json",
        ]
    )
    report: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert report["source_export"]["symbol"] == "Chain"
    assert (project.parent / "out" / "combined" / "optimization.json").is_file()
    assert report["depth"] == "graph"


def test_joint_analysis_and_export_share_one_package_factory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from proofline.hardware.calibrate import save_profile
    from proofline.hardware.devices import GPU_PRESETS

    package: Path = tmp_path / "package"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "layers.py").write_text(
        """import torch
from torch import nn

class Block(nn.Module):
    def forward(self, x):
        return torch.relu(x + 1.) * x
""",
        encoding="utf-8",
    )
    entry: Path = package / "model.py"
    entry.write_text(
        """from pathlib import Path
from torch import nn
from .layers import Block

class Main(nn.Module):
    def __init__(self):
        super().__init__()
        with Path(__file__).with_suffix(".calls").open("a") as log:
            log.write("created\\n")
        # A concurrent calibration refresh should only affect the next request.
        Path(__file__).with_suffix(".json").write_text("{}")
        self.child = Block()

    def forward(self, x):
        return self.child(x)
""",
        encoding="utf-8",
    )
    device: Path = save_profile(GPU_PRESETS["h100"], 0.0, entry.with_suffix(".json"))
    revision: str = sha256(device.read_bytes()).hexdigest()
    main(
        [
            "optimize",
            f"{entry}:Main",
            "--input",
            "64,32",
            "--gpu",
            str(device),
            "--dtype",
            "fp32",
            "--depth",
            "graph",
            "--backend",
            "triton",
            "--semantics",
            "algebraic",
            "--json",
            "--output",
            str(tmp_path / "optimized"),
        ]
    )
    report: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert entry.with_suffix(".calls").read_text(encoding="utf-8").splitlines() == [
        "created"
    ]
    assert report["depth"] == "graph"
    assert report["source_export"]["profile_sha256"] == revision
    assert any(
        row["source"].endswith("layers.py")
        and row["kind"] == "triton_pointwise"
        and row["status"] == "applied"
        for row in report["source_export"]["decisions"]
    )


@pytest.mark.parametrize(
    "flags",
    [
        ["--mem-budget-mb", "0.15"],
        ["--memory-budget", "150KB"],
        ["--mem-budget-mb", "0.15", "--memory-budget-mb", "0.15"],
        [],
    ],
)
def test_joint_backward_budget_controls_published_checkpoints(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], flags: list[str]
) -> None:
    source: Path = Path(__file__).resolve().parents[2] / "examples" / "source_export.py"
    output: Path = tmp_path / "training"
    config: Path = tmp_path / "study.toml"
    # Explicit options take precedence over the shared default.
    config.write_text(
        f"[defaults.compile]\nmemory_budget_mb = {8.0 if flags else 0.15}\n",
        encoding="utf-8",
    )
    main(
        [
            "optimize",
            f"{source}:TrainingStack",
            "--config",
            str(config),
            "--input",
            "64,32",
            "--gpu",
            "h100",
            "--dtype",
            "fp32",
            "--backward",
            "--depth",
            "graph",
            "--json",
            "--output",
            str(output),
            *flags,
        ]
    )
    report: dict[str, Any] = json.loads(capsys.readouterr().out)
    manifest: dict[str, Any] = json.loads(
        (output / "optimization.json").read_text(encoding="utf-8")
    )
    assert (
        report["execution_contract"]["memory_budget_mb"]
        == manifest["memory_budget_mb"]
        == 0.15
    )
    assert report["source_export"]["plan_id"] == manifest["plan_id"]
    row: dict[str, Any] = next(
        d for d in manifest["decisions"] if d["kind"] == "activation_checkpoint"
    )
    assert row["status"] == "applied"
    assert row["saved_bytes_after"] <= 150_000 < row["saved_bytes_before"]


def test_conflicting_joint_budgets_stop_before_publication(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "optimize",
                "@chain",
                "--backward",
                "--mem-budget-mb",
                "1",
                "--memory-budget",
                "150KB",
                "--output",
                "net",
            ]
        )
    assert exc.value.code == 2 and "same activation budget" in capsys.readouterr().err
    assert not (project.parent / "net").exists()


@pytest.mark.parametrize(
    ("flag", "size", "mb"),
    [
        ("--memory-budget", "24GiB", 25769.803776),
        ("--memory-budget", "0.5 GB", 500.0),
        ("--memory-budget-mb", "64", 64.0),
    ],
)
def test_training_budget_units(
    project: Path, capsys: pytest.CaptureFixture[str], flag: str, size: str, mb: float
) -> None:
    main(
        [
            "compile",
            "--output",
            "net",
            "--train",
            "--objective",
            "training-throughput",
            flag,
            size,
            "--json",
        ]
    )
    report: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert report["memory_budget_mb"] == pytest.approx(mb)
    assert report["objective"] == "training-throughput"
    assert report["mode"] == "training"


def test_activation_budget_requires_training(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["compile", "--output", "model", "--memory-budget", "4GiB"])
    assert exc.value.code == 2 and "train" in capsys.readouterr().err
    assert not Path("model").exists()


def test_compile_mcp_honors_scope(project: Path) -> None:
    with use_config(Path("proofline.toml")):
        report: dict[str, Any] = dispatch(
            "proofline_compile",
            {
                "target": "@chain",
                "input_spec": "128,16",
                "emit_source": "pkg",
                "dynamic": False,
                "mode": "training",
                "objective": "memory",
                "memory_budget_mb": 768,
            },
        )
    assert report["inputs"][0]["shape"] == [128, 16]
    assert report["objective"] == "memory" and report["memory_budget_mb"] == 768
    assert report["dynamic"] is False and report["semantics"] == "algebraic"
    assert (project.parent / "pkg" / "__init__.py").exists()


def test_failed_publication_names_the_destination(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    Path("not-a-directory").write_text("reserved", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(["compile", "--output", "not-a-directory/pkg"])
    assert exc.value.code == 2 and "not-a-directory" in capsys.readouterr().err
    assert Path("not-a-directory").read_text(encoding="utf-8") == "reserved"


def test_export_options_report_missing_destination(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["compile", "missing.py:Model", "--backend", "triton"])
    assert exc.value.code == 2 and "--emit-source" in capsys.readouterr().err
    with pytest.raises(ValueError, match="emit_source"):
        dispatch("proofline_compile", {"target": "missing.py:Model"})


@pytest.mark.parametrize(("key", "value"), [("semantics", "lossy"), ("atol", -1.0)])
def test_bad_export_settings_identify_the_option(key: str, value: str | float) -> None:
    with pytest.raises(ConfigError, match=f"defaults.compile.{key}"):
        load_config({"defaults": {"compile": {key: value}}}, discover=False)
