"""Interpret a declarative program using the same front end as proofline solve."""

from __future__ import annotations

from typing import Any


def description() -> dict[str, Any]:
    from proofline.engine import program_schema

    return {
        "description": "Evaluate a declarative resource and workload program using Proofline's native solver.",
        "inputSchema": {
            "type": "object",
            "properties": {"program": program_schema()},
            "required": ["program"],
            "additionalProperties": False,
        },
    }


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    program: Any = args.get("program")
    if not isinstance(program, dict):
        raise ValueError("'program' must be a JSON object")

    from proofline.engine import solve

    return solve(program)
