"""MCP schema and request adapter for proofline_blueprint."""

from __future__ import annotations

from typing import Any

from proofline.commands.mcp.arguments import (
    _req_strict_bool,
    _req_strict_int,
)
from proofline.commands.mcp.planning import GraphPlan, graph_plan, properties
from proofline.commands.mcp.schema import _BWD_GATE, _b, _i
from proofline.config import effective_settings


def description() -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("blueprint")
    return {
        "description": (
            "Zero-GPU Roofline kernel fusion partitioner: synthesizes multi-kernel Mermaid blueprint, "
            "2D SRAM Halo tiles, FlashAttention/FlashDecoding online-softmax tiling, Min-Cut L2 edges, "
            "eval static caches, joint forward+backward & rematerialization planning, PipeLink SM resource contracts, "
            "and D2K-Bench L1/L2/L3 coding prompt."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                **properties(policy),
                "max_halo_radius": _i(0),
                "emit_tensorlean": _b(default=False),
            },
            "required": ["target", "input_spec"],
            **_BWD_GATE,
            "additionalProperties": False,
        },
    }


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.compiler.fusion_blueprint import plan_fusion_blueprint

    radius: int | None = (
        _req_strict_int(args, "max_halo_radius", 0, min_val=0) if "max_halo_radius" in args else None
    )
    emit: bool = _req_strict_bool(args, "emit_tensorlean", False)
    request: GraphPlan = graph_plan(args, effective_settings("blueprint"), "proofline_blueprint")
    return plan_fusion_blueprint(
        request.model,
        request.inputs,
        gpu=request.gpu,
        dtype=request.dtype,
        eval_mode=request.eval_mode,
        max_regs_per_thread=request.max_regs_per_thread,
        max_halo_radius=radius,
        include_backward=request.include_backward,
        recompute_policy=request.recompute_policy,
        memory_budget_mb=request.memory_budget_mb,
        emit_tensorlean=emit,
    )
