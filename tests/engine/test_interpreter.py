"""Operational scenarios for the editable program language and the compiled kernel."""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from proofline import (
    GPU_PRESETS,
    CompiledProgram,
    ConfigError,
    compile_program,
    load_config,
    program_schema,
    solve,
    use_config,
    validate_config,
)
from proofline.cli import main

ROOT: Path = Path(__file__).resolve().parents[2]
OFFLOAD: Path = ROOT / "examples" / "offload.toml"
CHECKPOINT: Path = ROOT / "examples" / "checkpoint.toml"


def test_correlated_service_tiers_without_hardware(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The host studying storage has no GPU catalog entry for the remote device.
    # A study without a hardware selector does not need to resolve one.
    with use_config({"defaults": {"analysis": {"gpu": "remote-unmounted.json"}}}):
        plan: CompiledProgram = compile_program(CHECKPOINT)
    all_rows: dict[str, Any] = plan.solve()
    best: dict[str, Any] = plan.solve(frontier_only=True)
    assert best["evaluated"] == 12 and best["feasible"] == 7
    assert best["frontier"] == [2, 5, 6, 10]
    assert best["rows"] == [all_rows["rows"][i] for i in best["frontier"]]
    row: dict[str, Any]
    for row in all_rows["rows"]:
        assert row["device"] is None and row["dtype"] is None
        terms: dict[str, float] = row["case_values"]
        writers: int = row["inputs"]["writers"]
        rate: float = min(terms["writer_Bps"] * writers, terms["aggregate_Bps"])
        expected: float = 32 * 2**30 / rate + writers * terms["setup_s"]
        assert row["metrics"]["latency_s"] == pytest.approx(expected)
        if row["case"] == "reserved":
            assert terms["writer_Bps"] == 1.5e9 and terms["setup_s"] == 0.003
    main(["solve", str(CHECKPOINT)])
    output: str = capsys.readouterr().out
    assert "archive" in output and "8.94193 s" in output and "None" not in output


def test_correlated_workloads_cross_device_sweeps_and_mcp() -> None:
    from proofline.commands.mcp.solve import invoke

    program: dict[str, Any] = {
        "device": ["h100", "h200"],
        "cases": {
            "decode": {"extends": "prefill", "tokens": 1},
            "prefill": {"tokens": 512, "hidden": 4096},
            "other": {"hidden": 2048, "tokens": 128},
        },
        "inputs": {"batch": [1, 4]},
        "stages": [
            {
                "name": "read",
                "demand": {"memory": "tokens * batch * hidden * element_bytes"},
            }
        ],
    }
    via_mcp: dict[str, Any] = invoke({"program": program})
    assert via_mcp == solve(program)
    assert via_mcp["evaluated"] == 12
    assert [r["case"] for r in via_mcp["rows"][:6]] == [
        "decode",
        "decode",
        "prefill",
        "prefill",
        "other",
        "other",
    ]
    assert via_mcp["rows"][5]["metrics"]["demand_memory"] == 128 * 4 * 2048 * 2
    assert via_mcp["rows"][6]["device"] == "h200"


def test_expert_placement_frontier_and_diagnostics() -> None:
    # Compute the fork/join and shared-bus bounds independently of the lowering.
    program: CompiledProgram = compile_program(OFFLOAD)
    all_points: dict[str, Any] = program.solve()
    compact: dict[str, Any] = program.solve(frontier_only=True)
    assert all_points["evaluated"] == 2 * 2 * 3 * 3
    expected: list[int] = []
    feasible: list[dict[str, Any]] = []
    point: dict[str, Any]
    with use_config(load_config(OFFLOAD)):
        for point in all_points["rows"]:
            gpu = GPU_PRESETS[point["device"]]
            dtype: str = point["dtype"]
            tokens: int = int(point["inputs"]["tokens"])
            resident: float = point["inputs"]["resident"]
            width: int = 2 if dtype == "bf16" else 1
            weights: int = 3 * 4096 * 11008 * width
            fetch: float = weights * (1 - resident)
            act: int = tokens * 4096 * width
            rate: float = gpu.peak_flops(dtype)
            route: float = max(
                2 * tokens * 4096 * 64 / rate, act / gpu.BW, gpu.tau_graph
            )
            dma: float = fetch / (gpu.host_bw_gbs * 1e9)
            expert: float = max(
                6 * tokens * 4096 * 11008 / rate,
                (weights + 2 * act) / gpu.BW,
                gpu.tau_graph,
            )
            # The local compute and remote transfer share HBM.
            elapsed: float = max(
                max(route, dma) + expert, (weights + 3 * act + fetch) / gpu.BW
            )
            assert point["metrics"]["latency_s"] == pytest.approx(elapsed)
            assert point["feasible"] == (elapsed <= 1e-3)
            assert point["objective_values"]["reserved"] == pytest.approx(
                weights * 64 * resident
            )
            if point["feasible"]:
                feasible.append(point)
    assert 0 < len(feasible) == all_points["feasible"] < all_points["evaluated"]

    def dominates(a: dict[str, float], b: dict[str, float]) -> bool:
        return (
            a["usd_per_million"] <= b["usd_per_million"]
            and a["tokens_per_second"] >= b["tokens_per_second"]
            and a["reserved"] <= b["reserved"]
            and a != b
        )

    row: dict[str, Any]
    for row in feasible:
        if not any(
            dominates(other["objective_values"], row["objective_values"])
            for other in feasible
        ):
            expected.append(row["id"])
    assert compact["frontier"] == all_points["frontier"] == expected
    assert compact["rows"] == [all_points["rows"][i] for i in expected]
    assert compact["rejected"]["step_budget"] == 36 - len(feasible)


def test_linker_orders_independent_branches_and_ties() -> None:
    model: dict[str, Any] = {
        "inputs": {"work": [16, 8, 8]},
        "let": {"scaled": "piece * 2", "piece": "work / 2"},
        "resources": {"network": 8, "flush": {"seconds_per_unit": 0.25}},
        "stages": [
            {"name": "finish", "after": ["left", "right"], "latency": 0.25},
            {"name": "left", "demand": {"network": "scaled", "flush": 2}},
            {"name": "right", "repeat": 2, "demand": {"network": "piece"}},
        ],
        "metrics": {"units_per_s": "work * hz", "hz": "1 / latency_s"},
    }
    report: dict[str, Any] = solve(model)
    assert report["frontier"] == [1, 2]
    first: dict[str, Any] = report["rows"][0]
    assert first["binding_resource"] == "network"
    assert first["metrics"]["latency_s"] == 4.0
    assert first["metrics"]["critical_path_s"] == 2.25
    assert first["metrics"]["serial_s"] == 4.25
    assert first["metrics"]["units_per_s"] == 4.0
    assert first["critical_path"] == ["left", "finish"]


def test_unused_resources_and_zero_overhead_do_not_require_a_reciprocal() -> None:
    model: dict[str, Any] = {
        "catalogs": {"devices": {"ideal": {"extends": "h100", "tau_graph": 0}}},
        "program": {
            "device": "ideal",
            "stages": [{"name": "copy", "demand": {"dispatch": 100}, "latency": 1}],
        },
    }
    config = load_config(model, discover=False)
    validate_config(config)
    assert solve(config=config)["rows"][0]["metrics"]["time_dispatch"] == 0
    option: dict[str, Any] = {
        "resources": {"link": "1 / unavailable"},
        "inputs": {"unavailable": 0, "bytes": 0},
        "stages": [{"name": "read", "demand": {"link": "bytes"}}],
    }
    plan: CompiledProgram = compile_program(option)
    assert plan.solve()["rows"][0]["metrics"]["latency_s"] == 0
    with pytest.raises(ConfigError, match="candidate 1: link"):
        plan.solve({"bytes": [0, 1000]})


def test_plan_pins_device_and_is_safe_for_reuse_across_threads() -> None:
    model: dict[str, Any] = {
        "device": "h100",
        "inputs": {"bytes": 4},
        "stages": [{"name": "load", "demand": {"memory": "bytes"}}],
    }
    with use_config({"catalogs": {"devices": {"h100": {"BW": 1e12}}}}):
        plan: CompiledProgram = compile_program(model)
    model["inputs"]["bytes"] = 0
    assert plan.solve()["rows"][0]["metrics"]["latency_s"] == 4e-12

    def run(size: int) -> float:
        with use_config({"catalogs": {"devices": {"h100": {"BW": float(size)}}}}):
            return plan.solve({"bytes": size})["rows"][0]["metrics"]["latency_s"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(run, range(1, 65))) == [n / 1e12 for n in range(1, 65)]


def test_failed_precondition_has_no_stale_outputs_or_winner() -> None:
    data: dict[str, Any] = {
        "inputs": {"width": [4, 0, 2]},
        "require": {"positive": "width > 0"},
        "stages": [{"name": "read", "latency": "1 / width"}],
        "constraints": {"deadline": "latency_s < 0.1"},
    }
    report: dict[str, Any] = solve(data)
    assert report["status"] == "infeasible"
    assert report["rejected"] == {"positive": 1, "deadline": 2}
    assert report["frontier"] == [] and solve(data, frontier_only=True)["rows"] == []
    assert "metrics" not in report["rows"][1]
    assert report["rows"][2]["metrics"]["latency_s"] == 0.5


def test_device_objective_provenance(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    program: dict[str, Any] = {
        "device": ["h100", "h200"],
        "stages": [{"name": "work", "demand": {"compute": 100}}],
        "objectives": {"hourly_usd": "min"},
    }
    row: dict[str, Any] = solve(program, frontier_only=True)["rows"][0]
    assert row["objective_values"] == {
        "hourly_usd": GPU_PRESETS[row["device"]].hourly_usd
    }
    file: Path = tmp_path / "work.json"
    file.write_text(json.dumps(program), encoding="utf-8")
    main(["solve", str(file)])
    assert "hourly_usd=" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("patch", "error"),
    [
        ({"let": {"x": "y", "y": "x"}}, "cycle"),
        ({"inputs": {"x": math.inf}}, "finite"),
        ({"cases": {}}, "one named case"),
        ({"cases": {"A": {"x": 1}, "B": {"y": 2}}}, r"cases.B:.*missing.*x.*extra.*y"),
        ({"cases": {"dup": {"extends": "dup"}}}, "cycle"),
        ({"cases": {"t": {"a": False}}}, r"cases.t.a"),
        ({"cases": {"t": {"tau_graph": 1}}, "device": "h100"}, "already supplies"),
        ({"cases": {"t": {"x": 1}}, "inputs": {"x": 2}}, "already supplied"),
        ({"resources": {"network": "-0.5"}}, "nonnegative"),
        ({"metrics": {"latency_s": 1}}, "already bound"),
        ({"stages": [{"name": "load", "latency": 2, "after": ["load"]}]}, "cycle"),
        ({"stages": [{"name": "step", "demand": {"typo": 12}}]}, "typo"),
        ({"stages": [{"name": "step", "repeat": 0.5, "latency": 1}]}, "repeat"),
        ({"stages": [{"name": "step", "after": ["lost"], "latency": 1}]}, "lost"),
        ({"resources": {"link": {"units": 2}}}, "seconds_per_unit"),
        ({"objectives": {"misspelled": "min"}}, "misspelled"),
    ],
)
def test_configuration_errors_name_the_fault(patch: dict[str, Any], error: str) -> None:
    with pytest.raises(ConfigError, match=error):
        solve({"stages": [{"name": "original", "latency": 3}], **patch})


def test_schema_describes_shipped_programs() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    for path in (
        OFFLOAD,
        CHECKPOINT,
        ROOT / "examples/lab.toml",
        ROOT / "benchmarks/split_k.json",
    ):
        program: dict[str, Any] = load_config(path, discover=False).to_dict()["program"]
        jsonschema.validate(program, program_schema())
