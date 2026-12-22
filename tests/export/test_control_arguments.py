"""A profile describes the sampled route, never a permanent Python branch choice."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

import proofline as pl
from examples.routed_activation import RoutedActivation

SELECTOR: str = "examples/routed_activation.py:RoutedActivation"
SIGNATURE: str = (
    'x=8,16:float32;enabled=@true;route=@"left;alt";repeat=@2;residual=@null'
)


def test_route_and_loop_change_independently_of_the_plan(tmp_path: Path) -> None:
    study: pl.CapturedProgram = pl.capture(SELECTOR, SIGNATURE, target="h100")
    plan: pl.SourcePlan = study.optimize(backend="triton")
    assert plan.explain()["inputs"][1:] == [
        {"name": "enabled", "value": True},
        {"name": "route", "value": "left;alt"},
        {"name": "repeat", "value": 2},
        {"name": "residual", "value": None},
    ]
    assert sum(row["status"] == "applied" for row in plan.explain()["decisions"]) >= 2
    compiled: torch.nn.Module = plan.compile()
    model: RoutedActivation = RoutedActivation()
    x: torch.Tensor = torch.linspace(-1.0, 1.0, 128).view(8, 16)
    assert compiled(x, enabled=False) is x
    for route, repeat, residual in (
        ("positive", 1, None),
        ("left;alt", 2, x),
        ("positive", 0, x),
    ):
        args: dict[str, Any] = {"route": route, "repeat": repeat, "residual": residual}
        torch.testing.assert_close(compiled(x, **args), model(x, **args))

    folder: Path = tmp_path / "routed"
    plan.export(folder)
    replay: subprocess.CompletedProcess[str] = subprocess.run(
        [sys.executable, "-I", str(folder / "validation.py"), "--device", "cpu"],
        text=True,
        capture_output=True,
        check=False,
    )
    assert replay.returncode == 0, replay.stderr
    assert json.loads(replay.stdout)["validated"]


def test_tensor_shapes_and_numeric_controls_remain_distinct() -> None:
    from proofline.host.models import parse_input_spec

    args: Any = parse_input_spec('x=4;count=@4;scale=@0.25;tag=@"a=b"')
    assert args["x"].shape == (4,)
    assert (args["count"], args["scale"], args["tag"]) == (4, 0.25, "a=b")
    sample: torch.Tensor = torch.ones(8, 16)
    plan: pl.SourcePlan = pl.plan_source(
        RoutedActivation(),
        ((sample,), {"enabled": False, "repeat": 0, "residual": None}),
    )
    assert plan.explain()["inputs"][1]["value"] is False
    assert plan.compile()(sample, enabled=False) is sample
    with pytest.raises(ValueError, match="route"):
        parse_input_spec("x=8,16;route=@invalid")


def test_command_and_mcp_use_the_typed_invocation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from proofline.cli import main
    from proofline.commands.mcp.registry import dispatch

    cli: list[str] = [
        SELECTOR,
        "--input",
        SIGNATURE,
        "--gpu",
        "h100",
        "--backend",
        "triton",
        "--json",
    ]
    main(["compile", *cli, "--output", str(tmp_path / "package")])
    standalone: dict[str, Any] = json.loads(capsys.readouterr().out)
    main(["optimize", *cli, "--depth", "graph", "--output", str(tmp_path / "combined")])
    joint: dict[str, Any] = json.loads(capsys.readouterr().out)["source_export"]
    tool: dict[str, Any] = dispatch(
        "proofline_compile",
        {
            "target": SELECTOR,
            "gpu": "h100",
            "backend": "triton",
            "input_spec": SIGNATURE,
            "emit_source": str(tmp_path / "server"),
        },
    )
    assert standalone["dtype"] == "fp32"
    assert joint["plan_id"] == standalone["plan_id"] == tool["plan_id"]
