"""MCP task contracts across config scopes and the native solver boundary."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from proofline.config import use_config
from proofline.mcp_server import handle_mcp_message


def rpc(method: str, **params: Any) -> dict[str, Any]:
    response: dict[str, Any] | None = handle_mcp_message(
        {"jsonrpc": "2.0", "id": "request-17", "method": method, "params": params}
    )
    assert response and response["id"] == "request-17"
    return response["result"]


def call(tool: str, **args: Any) -> dict[str, Any]:
    response: dict[str, Any] = rpc("tools/call", name=tool, arguments=args)
    assert response["isError"] is False, response["content"][0]["text"]
    return json.loads(response["content"][0]["text"])


def schemas() -> dict[str, dict[str, Any]]:
    tools: list[dict[str, Any]] = rpc("tools/list")["tools"]
    return {entry["name"]: entry["inputSchema"] for entry in tools}


def test_tools_list_is_unique_and_keeps_all_published_names() -> None:
    tools: list[dict[str, Any]] = rpc("tools/list")["tools"]
    names: set[str] = {tool["name"] for tool in tools}
    assert len(names) == len(tools)
    published: set[str] = {
        "proofline_check",
        "proofline_fit",
        "proofline_diff",
        "proofline_advise",
        "proofline_plan",
        "proofline_lint_triton",
        "proofline_blueprint",
        "proofline_verify_ptx",
        "proofline_optimize",
        "proofline_schedule",
        "proofline_reconcile",
        "proofline_bench",
        "proofline_autoloop",
        "proofline_locate_error",
        "proofline_cluster",
        "proofline_forge",
        "proofline_discover",
        "proofline_autoopt",
        "proofline_pareto",
        "proofline_solve",
    }
    assert published <= names
    for tool in tools:
        assert tool["description"].strip()
        schema: dict[str, Any] = tool["inputSchema"]
        assert schema["type"] == "object"
        assert schema.get("properties") or schema.get("oneOf")
        if "allOf" in schema:
            choices: list[str] = [branch["if"]["properties"]["action"]["const"] for branch in schema["allOf"]]
            assert sorted(choices) == sorted(schema["properties"]["action"]["enum"])


def test_scoped_custom_target_and_input_override() -> None:
    recipe: dict[str, Any] = {
        "target": "torch.nn:Linear",
        "args": [4, 8],
        "params": {"bias": False},
        "input": "2,4",
    }
    with use_config({"catalogs": {"targets": {"test_linear": recipe}}}):
        default: dict[str, Any] = call("proofline_check", target="@test_linear")
        overridden: dict[str, Any] = call("proofline_check", target="@test_linear", input_spec="4,4")
    assert overridden["W_GFLOP"] == 2 * default["W_GFLOP"] > 0
    outside: dict[str, Any] = rpc("tools/call", name="proofline_check", arguments={"target": "@test_linear"})
    assert outside["isError"] and "test_linear" in outside["content"][0]["text"]


def test_mcp_solve_matches_python_for_mixed_workloads() -> None:
    from proofline.engine import program_schema, solve

    program: dict[str, Any] = {
        "inputs": {"m": [32, 64]},
        "stages": [{"name": "mul", "demand": {"compute": "2*m**3"}}],
    }
    schema: dict[str, Any] = schemas()["proofline_solve"]
    assert schema["required"] == ["program"]
    assert schema["properties"]["program"] == program_schema()
    result: dict[str, Any] = call("proofline_solve", program=program)
    assert result == json.loads(json.dumps(solve(program), allow_nan=False))


def test_mcp_check_uses_scoped_defaults_and_honors_explicit_request() -> None:
    baseline: dict[str, Any] = schemas()["proofline_check"]
    with use_config(
        {"defaults": {"analysis": {"gpu": "h200"}, "check": {"prompt_len": 264, "quant": "fp32"}}}
    ):
        scoped: dict[str, Any] = schemas()["proofline_check"]["properties"]
        assert scoped["gpu"]["default"] == "h200"
        assert scoped["prompt_len"]["default"] == 264
        assert scoped["quant"]["default"] == "fp32"
        analysis: dict[str, Any] = call("proofline_check", target="llama3-8b")
        assert analysis["prompt_len"] == 264
        assert analysis["device"] == "H200"
        assert analysis["quant_label"].startswith("FP32/")
        explicit: dict[str, Any] = call("proofline_check", target="llama3-8b", prompt_len=16, quant="bf16")
        assert explicit["prompt_len"] == 16
        assert explicit["quant_label"].startswith("BF16/")
    assert schemas()["proofline_check"] == baseline


@pytest.mark.parametrize(
    ("tool", "arguments", "field"),
    [
        ("proofline_solve", {"program": []}, "program"),
        ("proofline_solve", {"program": {}, "target": "other"}, "target"),
        ("proofline_schedule", {"family": "gemm", "q_len": 64}, "q_len"),
        ("proofline_cluster", {"action": "numbers", "arrival_qps": 5}, "arrival_qps"),
        ("proofline_autoloop", {"action": "session_status", "baseline": "other"}, "baseline"),
    ],
)
def test_unknown_or_cross_action_keys_return_tool_error(
    tool: str, arguments: dict[str, Any], field: str
) -> None:
    response: dict[str, Any] = rpc("tools/call", name=tool, arguments=arguments)
    assert response["isError"]
    assert field in response["content"][0]["text"]


def test_partial_trace_is_not_a_valid_mcp_check_or_diff() -> None:
    # Linear(4,4) can be constructed and traced, but the input has three columns.
    target: str = "torch.nn:Linear(4,4)"
    report: dict[str, Any] = rpc(
        "tools/call", name="proofline_check", arguments={"target": target, "input_spec": "2,3"}
    )
    assert report["isError"]
    result: dict[str, Any] = json.loads(report["content"][0]["text"])
    assert result["ok"] is False and result["error"]
    compared: dict[str, Any] = rpc(
        "tools/call",
        name="proofline_diff",
        arguments={
            "target_a": "torch.nn:Linear(3,4)",
            "target_b": target,
            "input_spec": "2,3",
            "max_regression_pct": 5,
        },
    )
    assert compared["isError"]
    diff: dict[str, Any] = json.loads(compared["content"][0]["text"])
    assert diff["trace_errors"] and diff["gate_passed"] is False


def test_mcp_directed_search_and_derived_cost_families() -> None:
    with use_config(
        {
            "catalogs": {
                "precision_costs": {"decode_rpc": {"extends": "gemm", "shape": {"m": 1}}},
                "nongemm": {
                    "test_norm": {"extends": "rmsnorm"},
                    "test_policy": {"extends": "reduction", "threads": [128]},
                },
            }
        }
    ):
        declarations: dict[str, dict[str, Any]] = schemas()
        assert "decode_rpc" in declarations["proofline_pareto"]["properties"]["op_family"]["enum"]
        report: dict[str, Any] = call(
            "proofline_pareto", action="operator", op_family="decode_rpc", verify_cpu=False
        )
        assert report["op_family"] == "decode_rpc"
        schedule: dict[str, Any] = call(
            "proofline_schedule", family="reduction", policy="test_policy", op_kind="test_norm"
        )
        assert schedule["op_kind"] == "test_norm"
        assert schedule["best_schedule"]["block_threads"] == 128
    assert "decode_rpc" not in schemas()["proofline_pareto"]["properties"]["op_family"]["enum"]


def test_native_solve_over_stdio_scoped_device_and_diagnostic_recovery(tmp_path: Path) -> None:
    config: Path = tmp_path / "active.toml"
    config.write_text(
        '[defaults.analysis]\ngpu = "rpc_device"\n[catalogs.devices.rpc_device]\nextends = "h100"\nF = 1e12\nBW = 1e11\n',
        encoding="utf-8",
    )

    def request(num: int, expr: str, device: str | None = None) -> dict[str, Any]:
        program: dict[str, Any] = {
            "inputs": {"m": [32, 64]},
            "stages": [{"name": "mul", "demand": {"compute": expr}}],
        }
        if device is not None:
            program["device"] = device
        return {
            "jsonrpc": "2.0",
            "method": "tools/call",
            "id": num,
            "params": {"name": "proofline_solve", "arguments": {"program": program}},
        }

    messages: list[dict[str, Any]] = [
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        request(2, "2*missing**3"),
        request(3, "2*m**3"),
        request(4, "2*m**3", "h100"),
        request(5, "2*m**3"),
    ]
    completed: subprocess.CompletedProcess[str] = subprocess.run(
        [sys.executable, "-E", "-s", "-B", "-m", "proofline.cli", "mcp", "--config", str(config)],
        input="".join(json.dumps(message) + "\n" for message in messages),
        text=True,
        capture_output=True,
        check=True,
        timeout=60,
    )
    rows: list[dict[str, Any]] = [json.loads(line) for line in completed.stdout.splitlines()]
    assert [row["id"] for row in rows] == [1, 2, 3, 4, 5]
    check: dict[str, Any] = next(
        tool for tool in rows[0]["result"]["tools"] if tool["name"] == "proofline_check"
    )
    assert check["inputSchema"]["properties"]["gpu"]["default"] == "rpc_device"
    err: dict[str, Any] = rows[1]["result"]
    assert err["isError"] and "stages.mul.demand.compute" in err["content"][0]["text"]
    assert "missing" in err["content"][0]["text"]
    result: dict[str, Any] = json.loads(rows[2]["result"]["content"][0]["text"])
    assert result["rows"][0]["device"] == "rpc_device"
    assert result["rows"][0]["metrics"]["latency_s"] == pytest.approx(2 * 32**3 / 1e12, abs=0)
    assert result["rows"][1]["metrics"]["latency_s"] == pytest.approx(2 * 64**3 / 1e12, abs=0)
    assert json.loads(rows[3]["result"]["content"][0]["text"])["rows"][0]["device"] == "h100"
    assert json.loads(rows[4]["result"]["content"][0]["text"]) == result
