"""MCP adapter for the shared check application."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from proofline.commands.mcp.arguments import (
    _opt_nonempty_str,
    _req_nonempty_str,
    _req_strict_bool,
)
from proofline.commands.mcp.numbers import NumericFields
from proofline.commands.mcp.schema import _b, _s
from proofline.config import effective_settings

if TYPE_CHECKING:
    from proofline.commands.application import CheckRequest


_WORKLOADS: dict[str, NumericFields] = {
    name: NumericFields(name, "prompt_len", "gen_len", "batch_size") for name in ("check", "diff")
}


def workload_fields(section: str, policy: dict[str, Any]) -> dict[str, Any]:
    """Keep single-target and paired checks on the same measurement surface."""
    workload: dict[str, Any] = _WORKLOADS[section].schema(policy)
    workload["gen_len"]["description"] = "Output tokens; 0 selects prefill only for LLM and GGUF targets."
    return {
        "input_spec": _s("PyTorch input spec e.g. '1,256,512' or '1,512:long'", default=policy["input"]),
        "dtype": _s(default=policy["dtype"]),
        **workload,
        "quant": _s(default=policy["quant"]),
    }


def description() -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("check")
    return {
        "description": (
            "Zero-GPU latency, VRAM, and bottleneck check for a PyTorch model spec ('file.py:Class(k=v)' or "
            "'torch.nn:Linear(4096,4096)'), local HuggingFace config.json/dir, LLM preset, .gguf, or .onnx file."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": _s(
                    "@recipe from catalogs.targets, model spec, LLM preset, config.json, .gguf, or .onnx path"
                ),
                **workload_fields("check", policy),
                "gpu": _s(
                    "Single GPU preset (e.g. 'h200', 'rtx5090_measured') or profile .json",
                    default=policy["gpu"],
                ),
                "formal_z3": _b(default=False),
            },
            "required": ["target"],
            "additionalProperties": False,
        },
    }


def request_for(
    args: dict[str, Any],
    policy: dict[str, Any],
    *,
    section: str,
    target: str,
    gpu: str,
    formal_z3: bool = False,
) -> CheckRequest:
    from proofline.commands.application import CheckRequest

    return CheckRequest(
        target=_req_nonempty_str(args, target),
        gpu=_req_nonempty_str(args, gpu, policy["gpu"]),
        dtype=_req_nonempty_str(args, "dtype", policy["dtype"]),
        input_spec=_opt_nonempty_str(args, "input_spec") or policy.get("input"),
        **_WORKLOADS[section].decode(args, policy),
        quant=_req_nonempty_str(args, "quant", policy["quant"]),
        formal_z3=formal_z3,
    )


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.commands.application import check

    request: CheckRequest = request_for(
        args,
        effective_settings("check"),
        section="check",
        target="target",
        gpu="gpu",
        formal_z3=_req_strict_bool(args, "formal_z3", False),
    )
    return check(request).payload()
