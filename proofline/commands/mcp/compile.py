"""Source export over MCP. Paths refer to the host running the server."""

from __future__ import annotations

from typing import Any

from proofline.commands.mcp.arguments import (
    _opt_nonempty_str,
    _req_nonempty_str,
    _req_strict_bool,
)
from proofline.commands.mcp.numbers import NumericFields
from proofline.commands.mcp.schema import _b, _ns, _s
from proofline.config import effective_settings
from proofline.config.export import CHOICES

_NUMBERS: NumericFields = NumericFields("compile", "atol", "rtol", "memory_budget_mb")


def description() -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("compile")
    return {
        "description": (
            "Compile a PyTorch model into an editable source package or a project patch "
            "on the server filesystem. Returns the manifest with changed and skipped sites."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": _ns("file.py:Class, module:factory, or @target recipe"),
                "input_spec": _ns(
                    "Tensor input shape or typed specifications",
                    default=policy["input"],
                ),
                "gpu": _ns(default=policy["gpu"]),
                "dtype": _ns(default=policy["dtype"]),
                "emit_source": _ns("Destination package directory"),
                "emit_patch": _ns("Output file for a unified source diff"),
                "dynamic": _b(default=policy["dynamic"]),
                "profile": {
                    "type": "object",
                    "description": "Workload shape distribution and dispatch costs",
                },
                "rewrite_policy": _ns("Named policy from catalogs.rewrites"),
                **{
                    key: _s(enum=list(choices), default=policy[key])
                    for key, choices in CHOICES.items()
                },
                **_NUMBERS.schema(policy),
            },
            "required": ["target"],
            "anyOf": [{"required": ["emit_source"]}, {"required": ["emit_patch"]}],
            "additionalProperties": False,
        },
    }


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    output: str | None = _opt_nonempty_str(args, "emit_source")
    patch: str | None = _opt_nonempty_str(args, "emit_patch")
    if output is None and patch is None:
        raise ValueError("supply emit_source or emit_patch")
    if "profile" in args and not isinstance(args["profile"], dict):
        raise ValueError("profile must be an object")
    policy: dict[str, Any] = effective_settings("compile")
    for key, choices in CHOICES.items():
        value: str = _req_nonempty_str(args, key, policy[key])
        if value not in choices:
            raise ValueError(f"{key} must be one of {choices}")
        policy[key] = value

    from proofline.export.api import export_source

    return export_source(
        _req_nonempty_str(args, "target"),
        _opt_nonempty_str(args, "input_spec") or policy["input"],
        output=output,
        patch=patch,
        gpu=_req_nonempty_str(args, "gpu", policy["gpu"]),
        dtype=_opt_nonempty_str(args, "dtype"),
        backend=policy["backend"],
        mode=policy["mode"],
        objective=policy["objective"],
        semantics=policy["semantics"],
        dynamic=_req_strict_bool(args, "dynamic", policy["dynamic"]),
        specialize=policy["specialize"],
        profile=args.get("profile"),
        **_NUMBERS.decode(args, policy),
        rewrite_policy=_opt_nonempty_str(args, "rewrite_policy"),
    ).as_dict()
