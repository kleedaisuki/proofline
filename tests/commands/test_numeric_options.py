"""The CLI, TOML/JSON defaults, RPC schemas and RPC calls share a numeric domain."""

from __future__ import annotations

from typing import Any

import pytest

from proofline.cli import main
from proofline.commands.mcp.registry import describe_tools, dispatch
from proofline.config import ConfigError, use_config


@pytest.mark.parametrize(
    "verb, positional, key, wire, invalid, bound, edge",
    [
        ("check", ["llama3-8b"], "batch_size", "batch_size", 0, "minimum", 1),
        ("fit", ["llama3-8b"], "prefix_hit", "prefix_cache_hit_rate", 1.01, "maximum", 1),
        ("fit", ["llama3-8b"], "ttft_slo_ms", "ttft_slo_ms", 0, "exclusiveMinimum", 0),
        ("diff", ["llama3-8b", "llama3-8b"], "gen_len", "gen_len", -1, "minimum", 0),
        ("schedule", ["gemm"], "max_regs", "max_regs_per_thread", 256, "maximum", 255),
        ("schedule", ["attention"], "kv_heads", "num_kv_heads", 0, "minimum", 1),
        ("schedule", ["moe"], "skew", "skew_factor", 0.9, "minimum", 1),
    ],
)
def test_invalid_values_rejected_at_each_input_boundary(
    verb: str,
    positional: list[str],
    key: str,
    wire: str,
    invalid: int | float,
    bound: str,
    edge: int,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(ConfigError, match=f"defaults.{verb}.{key}"):
        with use_config({"defaults": {verb: {key: invalid}}}):
            pytest.fail("the invalid layer must not become active")
    flag: str = "--" + key.replace("_", "-")
    with pytest.raises(SystemExit) as invalid_flag:
        main([verb, *positional, flag, str(invalid)])
    assert invalid_flag.value.code == 2
    assert flag in capsys.readouterr().err

    tool: str = f"proofline_{verb}"
    schema: dict[str, Any] = next(t["inputSchema"] for t in describe_tools() if t["name"] == tool)
    args: dict[str, Any]
    if verb == "schedule":
        args = {"family": positional[0]}
        schema = next(s for s in schema["oneOf"] if s["properties"]["family"]["const"] == args["family"])
    elif verb == "diff":
        args = {"target_a": positional[0], "target_b": positional[1]}
    else:
        args = {"target": positional[0]}
    assert schema["properties"][wire][bound] == edge
    for rejected in (invalid, None, False):
        with pytest.raises(ValueError, match=wire):
            dispatch(tool, {**args, wire: rejected})


def test_prefill_only_and_zero_budget_are_distinct_from_omission() -> None:
    with use_config({"defaults": {"check": {"gen_len": 0}, "diff": {"fail_on_regression": 0}}}):
        check: dict[str, Any] = dispatch("proofline_check", {"target": "llama3-8b"})
        assert check["gen_len"] == 0
        comparison: dict[str, Any] = dispatch(
            "proofline_diff", {"target_a": "llama3-8b", "target_b": "llama3-8b"}
        )
        assert comparison["gate_status"] == "PASS"
        assert comparison["primary_regression_pct"] == 0
