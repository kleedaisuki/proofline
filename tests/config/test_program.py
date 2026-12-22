"""Use the same compiled engine through a named project and a positional document."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from proofline.cli import main
from proofline.config import ConfigError, Configuration, load_config, validate_config
from proofline.engine import CompiledProgram, compile_program


def test_solve_project_and_overlay(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lab: str = str(Path(__file__).resolve().parents[2] / "examples" / "lab.toml")

    def run(*arguments: str) -> dict[str, Any]:
        main([*arguments, "--json"])
        return json.loads(capsys.readouterr().out)

    all_points: dict[str, Any] = run("--config", lab, "solve")
    assert all_points == run("solve", lab)
    assert all_points["evaluated"] == 3
    assert list(all_points["objectives"]) == ["latency_s", "rows_per_second"]
    medium: dict[str, Any] = all_points["rows"][1]
    assert medium["metrics"]["demand_compute"] == 2 * 1024 * 512 * 2048
    assert medium["metrics"]["time_memory"] == pytest.approx(7340032 / 2.8e12)
    chosen: dict[str, Any] = run("solve", lab, "--set", "m=1024")
    assert chosen == run("solve", "--config", lab, "--set", "m=1024")
    assert chosen["evaluated"] == 1
    assert chosen["rows"][0]["metrics"] == medium["metrics"]

    overlay: Path = tmp_path / "wide.toml"
    overlay.write_text("[program.inputs]\nn=4096\n", encoding="utf-8")
    selected: dict[str, Any] = run(
        "--config", lab, "solve", str(overlay), "--set", "m=1024"
    )
    assert (
        selected["rows"][0]["metrics"]["demand_compute"]
        == 2 * medium["metrics"]["demand_compute"]
    )


def test_solver_custom_resources_and_ordered_objectives() -> None:
    config: Configuration = load_config(
        {
            "defaults": {
                "solver": {
                    "resources": {"network": "bandwidth / 2"},
                    "objectives": {"rate": "max"},
                }
            },
            "program": {
                "inputs": {"payload": [1024, 4096]},
                "stages": [{"name": "upload", "demand": {"network": "payload"}}],
                "metrics": {"rate": "payload / latency_s"},
            },
        },
        discover=False,
    )
    validate_config(config)
    plan: CompiledProgram = compile_program(config=config)
    result: dict[str, Any] = plan.solve()
    assert list(result["objectives"].items()) == [("latency_s", "min"), ("rate", "max")]
    assert result["rows"][0]["binding_resource"] == "network"
    assert result["rows"][0]["metrics"]["demand_network"] == 1024
    replay: Configuration = load_config(config.to_dict(), discover=False)
    assert compile_program(config=replay).solve() == result


def test_validation_rejects_program_with_unbound_symbol(tmp_path: Path) -> None:
    source: Path = tmp_path / "broken.toml"
    source.write_text(
        '[[program.stages]]\nname="fetch"\ndemand = { memory = "missing_bytes" }\n',
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match=r"broken\.toml.*missing_bytes"):
        validate_config(source)
