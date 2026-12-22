"""The public shape of the program language, also embedded in the MCP tool schema."""

from __future__ import annotations

from typing import Any


def program_schema() -> dict[str, Any]:
    """Return a self-contained schema suitable for embedding below another schema root."""
    identifier: dict[str, Any] = {"type": "string", "minLength": 1}
    expression: dict[str, Any] = {"oneOf": [identifier, {"type": "number"}]}

    def array(item: dict[str, Any]) -> dict[str, Any]:
        return {"type": "array", "items": item, "minItems": 1}

    def table(item: dict[str, Any]) -> dict[str, Any]:
        return {"type": "object", "additionalProperties": item}

    selector: dict[str, Any] = {"oneOf": [identifier, array(identifier)]}
    column: dict[str, Any] = {"oneOf": [{"type": "number"}, array({"type": "number"})]}
    formulas: dict[str, Any] = table(expression)
    cost: dict[str, Any] = {
        "type": "object",
        "properties": {"seconds_per_unit": expression},
        "required": ["seconds_per_unit"],
        "additionalProperties": False,
    }
    stage: dict[str, Any] = {
        "type": "object",
        "properties": {
            "name": identifier,
            "after": {"type": "array", "items": identifier, "uniqueItems": True},
            "demand": {
                **formulas,
                "description": "Work in each declared resource's units.",
            },
            "latency": {
                **expression,
                "description": "Independent minimum seconds per iteration.",
            },
            "repeat": expression,
            "when": {"oneOf": [expression, {"type": "boolean"}]},
        },
        "required": ["name"],
        "anyOf": [{"required": ["demand"]}, {"required": ["latency"]}],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "name": identifier,
            "device": selector,
            "dtype": selector,
            "cases": {
                **table(
                    {
                        "type": "object",
                        "properties": {"extends": identifier},
                        "additionalProperties": {"type": "number"},
                    }
                ),
                "minProperties": 1,
                "description": "Named rows of correlated numeric parameters. Supply a device or dtype to add hardware fields.",
            },
            "inputs": {
                **table(column),
                "description": "Constants and Cartesian sweep axes.",
            },
            "let": formulas,
            "require": {**formulas, "description": "Predicates before scheduling."},
            "resources": {
                **table({"oneOf": [expression, cost]}),
                "description": "Capacities (units per second) or per-unit costs (seconds).",
            },
            "stages": array(stage),
            "metrics": formulas,
            "constraints": {
                **formulas,
                "description": "Predicates on completed outcomes.",
            },
            "objectives": {**table({"enum": ["min", "max"]}), "minProperties": 1},
        },
        "additionalProperties": False,
        "required": ["stages"],
    }
