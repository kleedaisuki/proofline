"""MCP schema and request adapter for proofline_schedule."""

from __future__ import annotations

from typing import Any

from proofline.commands.mcp.arguments import (
    _opt_nonempty_str,
    _req_nonempty_str,
    _req_strict_bool,
)
from proofline.commands.mcp.numbers import NumericFields
from proofline.commands.mcp.schema import _b, _i, _ns, _s
from proofline.config import effective_settings

_COMMON: NumericFields = NumericFields("schedule", "top_k", max_regs_per_thread="max_regs")
_FAMILIES: dict[str, NumericFields] = {
    "gemm": NumericFields("schedule", "m", "n", "k", "batch"),
    "attention": NumericFields(
        "schedule",
        "batch",
        "q_len",
        "kv_len",
        "head_dim",
        "v_head_dim",
        "mla_rope_dim",
        num_q_heads="heads",
        num_kv_heads="kv_heads",
        mla_kv_lora_rank="mla_rank",
        paged_kv_block_size="paged_kv_block",
    ),
    "moe": NumericFields(
        "schedule",
        "top_k_experts",
        num_experts="experts",
        total_tokens="tokens",
        hidden_dim="hidden",
        ffn_dim="ffn",
        skew_factor="skew",
    ),
    "reduction": NumericFields("schedule", num_rows="rows", hidden_dim="hidden"),
}


def description() -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("schedule")
    common: dict[str, Any] = {
        "gpu": _s(default=policy["gpu"]),
        "dtype": _s(default=policy["dtype"]),
        **_COMMON.schema(policy),
    }

    def _sched_fam(fam: str, extra_props: dict[str, Any]) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "family": {"const": fam},
                "policy": _ns(
                    "Named search space in catalogs.schedules (GEMM) or catalogs.nongemm.",
                    default=policy[f"{fam}_policy"],
                ),
                **common,
                **_FAMILIES[fam].schema(policy),
                **extra_props,
            },
            "required": ["family"],
            "additionalProperties": False,
        }

    return {
        "description": (
            "Direct zero-GPU discrete kernel schedule solver for Attention (FlashAttention/GQA/MLA/Paged-KV/split-KV), "
            "MoE Grouped GEMM (routing skew & persistent vs padded vs looped), Row-wise Fused Reductions "
            "(RMSNorm/LayerNorm/Softmax/CrossEntropy/RoPE crossover), or Dense GEMM."
        ),
        "inputSchema": {
            "type": "object",
            "oneOf": [
                _sched_fam(
                    "attention",
                    {
                        "kv_dtype": _s(default=policy["kv_dtype"]),
                        "causal": _b(default=policy["causal"]),
                    },
                ),
                _sched_fam(
                    "moe",
                    {
                        "weight_dtype": _s(default=policy["weight_dtype"]),
                        "routing_counts": {"type": "array", "items": _i(0)},
                        "gated_mlp": _b(default=policy["gated_mlp"]),
                    },
                ),
                _sched_fam(
                    "reduction",
                    {
                        "op_kind": _ns("Reduction operation in catalogs.nongemm", default=policy["op"]),
                    },
                ),
                _sched_fam("gemm", {"use_z3": _b(default=False)}),
            ],
        },
    }


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.commands.application import _parse_single_gpu_spec
    from proofline.commands.verbs.schedule import solve_schedule

    policy: dict[str, Any] = effective_settings("schedule")
    family: str = _req_nonempty_str(args, "family")
    gpu_spec: str = _req_nonempty_str(args, "gpu", policy["gpu"])

    if family not in _FAMILIES:
        raise ValueError(f"Unknown schedule family {family!r}")
    kwargs: dict[str, Any] = {
        "dtype": _req_nonempty_str(args, "dtype", policy["dtype"]),
        **_COMMON.decode(args, policy),
        **_FAMILIES[family].decode(args, policy),
    }
    domain: str | None = policy[f"{family}_policy"]
    if "policy" in args or domain is not None:
        kwargs["policy"] = _req_nonempty_str(args, "policy", domain)
    if family == "attention":
        kwargs.update(
            causal=_req_strict_bool(args, "causal", policy["causal"]),
            kv_dtype=_opt_nonempty_str(args, "kv_dtype") or policy["kv_dtype"],
        )
    elif family == "moe":
        counts: Any = args.get("routing_counts")
        if "routing_counts" in args and (
            not isinstance(counts, list)
            or not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in counts)
        ):
            raise ValueError("routing_counts must be a JSON array of non-negative integers")
        kwargs.update(
            routing_counts=counts,
            gated_mlp=_req_strict_bool(args, "gated_mlp", policy["gated_mlp"]),
            weight_dtype=_opt_nonempty_str(args, "weight_dtype") or policy["weight_dtype"],
        )
    elif family == "reduction":
        kwargs.update(
            op_kind=_req_nonempty_str(args, "op_kind", policy["op"]),
        )
    return solve_schedule(
        family,
        device=_parse_single_gpu_spec(gpu_spec, command="proofline_schedule"),
        kwargs=kwargs,
        use_z3=_req_strict_bool(args, "use_z3", False),
    )
