"""Dispatch policy belongs to a deployment request, not the saved program."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, get_args

import pytest

from proofline.cli import main
from proofline.source import Backend, Dispatch, SourceSession, compile_files, from_ir


def test_dispatch_policy_survives_cli_replay_and_reuses_linkage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source: Path = tmp_path / "source"
    source.mkdir()
    (source / "model.py").write_text(
        "import torch\n"
        "class Block(torch.nn.Module):\n"
        "    def forward(self, x, y): return torch.relu(x + y) * x\n",
        encoding="utf-8",
    )
    saved: Path = tmp_path / "program.json"
    saved.write_text(json.dumps(compile_files(source)), encoding="utf-8")
    session: SourceSession = SourceSession()
    query: dict[str, Any] = {
        "stage": "optimize",
        "entry": "Block",
        "inputs": {"x": [8, 16], "y": [8, 16]},
        "inference": True,
        "backend": "triton",
        "session": session,
    }
    initial: dict[str, Any] = compile_files(source, **query)
    assert initial["deployment"]["dispatch"] == "multiversion"
    assert initial["deployment"]["instrument_dispatch"] is False
    replay: list[str] = [
        "source",
        "optimize",
        "--from",
        "ir",
        str(saved),
        "--project-root",
        str(source),
        "--entry",
        "Block",
        "--input",
        "x=8,16",
        "--input",
        "y=8,16",
        "--inference",
        "--backend",
        "triton",
    ]
    for mode in get_args(Dispatch):
        opts: list[str] = [*replay, "--dispatch", mode]
        for instrumented in (True, False):
            direct: dict[str, Any] = compile_files(
                source, dispatch=mode, instrument_dispatch=instrumented, **query
            )
            assert session.stats["reused_linkage"] and not session.stats["parsed_files"]
            assert direct["program"] == initial["program"]
            flags: list[str] = ["--instrument-dispatch"] if instrumented else []
            main([*opts, *flags, "--json"])
            report: dict[str, Any] = json.loads(capsys.readouterr().out)
            deployment: dict[str, Any] = report["deployment"]
            assert deployment == json.loads(json.dumps(direct["deployment"]))
            assert deployment["dispatch"] == mode
            assert deployment["instrument_dispatch"] is instrumented
        main([*opts, "--diagnostics"])
        assert (
            f"source dispatch: {mode}, instrumentation: off" in capsys.readouterr().out
        )


def test_unknown_dispatch_mode_reports_the_requested_value(tmp_path: Path) -> None:
    options: dict[str, Any] = {"dispatch": "unsupported"}
    with pytest.raises(ValueError, match="dispatch mode: unsupported"):
        compile_files(tmp_path, stage="optimize", **options)


@pytest.mark.parametrize("backend", ["triton", "cuda"])
def test_fixed_features_and_open_reduction_are_distinct_domains(
    tmp_path: Path, backend: Backend
) -> None:
    model: Path = tmp_path / "model.py"
    model.write_text(
        """import torch
from torch import nn

class Mix(nn.Module):
    def forward(self, x, w):
        return torch.relu(x @ w)

class Normalize(nn.Module):
    def forward(self, x):
        return torch.softmax(x.relu() * 2.0, dim=-1)
""",
        encoding="utf-8",
    )
    product: dict[str, Any] = compile_files(
        model,
        project_root=tmp_path,
        stage="optimize",
        entry="Mix",
        backend=backend,
        inference=True,
        semantics="numerical",
        dispatch="static",
        inputs={"x": ["B", 37], "w": [37, 7]},
    )
    (region,) = product["deployment"]["device_regions"]
    (call,) = region["launches"]
    assert {f"{call}.k=37", f"{call}.n=7"} <= set(region["folded"])

    # A symbolic row width can exceed an entire GPU block. A direct, fixed
    # reduction would then normalize only a prefix of each row.
    for mode in ("static", "multiversion"):
        report: dict[str, Any] = compile_files(
            model,
            project_root=tmp_path,
            stage="optimize",
            entry="Normalize",
            backend=backend,
            inference=True,
            semantics="numerical",
            dispatch=mode,
            inputs={"x": ["B", "D"]},
        )
        plan: dict[str, Any] = report["deployment"]
        assert bool(plan["device_regions"]) == (mode == "multiversion")
        assert bool(plan["companions"]) == (mode == "multiversion")
