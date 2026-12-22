"""MCP adapter for the shared diff application."""

from __future__ import annotations

from typing import Any

from proofline.commands.mcp.arguments import (
    _req_nonempty_str,
)
from proofline.commands.mcp.check import request_for, workload_fields
from proofline.commands.mcp.numbers import NumericFields
from proofline.commands.mcp.schema import _s
from proofline.config import effective_settings

_LIMIT: NumericFields = NumericFields("diff", max_regression_pct="fail_on_regression")


def description() -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("diff")
    return {
        "description": "Compare two @recipes, PyTorch models, LLM configs, or GPUs side by side and optionally check a regression budget.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_a": _s(),
                "target_b": _s(),
                **workload_fields("diff", policy),
                "gpu_a": _s(default=policy["gpu"]),
                "gpu_b": _s(default=policy.get("gpu_b")),
                **_LIMIT.schema(policy),
            },
            "required": ["target_a", "target_b"],
            "additionalProperties": False,
        },
    }


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    from dataclasses import replace

    from proofline.commands.application import CheckRequest, diff
    from proofline.presentation.reporting import format_diff_markdown

    policy: dict[str, Any] = effective_settings("diff")
    baseline: CheckRequest = request_for(args, policy, section="diff", target="target_a", gpu="gpu_a")
    candidate: CheckRequest = replace(
        baseline,
        target=_req_nonempty_str(args, "target_b"),
        gpu=_req_nonempty_str(args, "gpu_b", policy.get("gpu_b") or baseline.gpu),
    )
    report: dict[str, Any] = diff(baseline, candidate, include_gpu=True, **_LIMIT.decode(args, policy)).report
    return {**report, "markdown": format_diff_markdown(report)}
