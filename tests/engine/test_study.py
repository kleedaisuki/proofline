"""The application binds names once, then solves independent named requests."""

from __future__ import annotations

from typing import Any

import pytest

from proofline import CompiledProgram, ConfigError, compile_program


def test_replay_preserves_symbol_order_and_correlated_witness() -> None:
    program: CompiledProgram = compile_program(
        {
            "cases": {"slow": {"rate": 1}, "fast": {"rate": 4}},
            "inputs": {"payload": [2, 4], "repeat": 1},
            "let": {"scaled": "payload * multiplier", "multiplier": "repeat + 1"},
            "stages": [
                {"name": "join", "after": ["later", "earlier"], "latency": 1},
                {"name": "earlier", "latency": "scaled / rate"},
                {"name": "later", "latency": "scaled / rate"},
            ],
            "metrics": {"cost": "latency_s * repeat"},
            "objectives": {"cost": "min"},
        }
    )
    assert program.inputs == ("payload", "repeat")
    assert program.results[-7:] == (
        "duration_later",
        "finish_later",
        "duration_earlier",
        "finish_earlier",
        "duration_join",
        "finish_join",
        "cost",
    )
    override: dict[str, Any] = program.solve(
        {"repeat": [2, 3], "payload": 8}, frontier_only=True
    )
    assert override["frontier"] == [2]
    selected: dict[str, Any] = override["rows"][0]
    assert selected["case"] == "fast" and selected["id"] == 2
    assert selected["inputs"] == {"payload": 8, "repeat": 2}
    assert selected["derived"] == {"multiplier": 3, "scaled": 24}
    assert selected["critical_path"] == ["later", "join"]
    assert selected["objective_values"] == {"cost": 14}
    with pytest.raises(ConfigError, match=r"inputs.rate: unknown program input"):
        program.solve({"rate": 100})
    assert program.solve()["rows"][2]["objective_values"] == {"cost": 2}
