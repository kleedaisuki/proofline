"""MCP schema and request adapter for proofline_plan."""

from __future__ import annotations

from typing import Any

from proofline.commands.mcp.arguments import (
    _opt_nonempty_str,
    _req_nonempty_str,
    _req_strict_int,
)
from proofline.commands.mcp.schema import _i, _s
from proofline.config import effective_settings

# The wire protocol predates the CLI mode names.
_MODES: dict[str, str] = {
    "train_saturate": "train",
    "lora": "lora",
    "grpo": "grpo",
    "recommend_parallel": "parallel",
}


def _default_mode() -> str:
    mode: str = effective_settings("plan")["mode"]
    # CLI-only fuse/diffusion plans have their own entry points and no matching wire mode.
    return next((wire for wire, cli in _MODES.items() if cli == mode), "lora")


def description() -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("plan")
    return {
        "description": "Plan full fine-tuning saturation, LoRA/QLoRA, GRPO post-training, or multi-GPU parallelism.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": _s(enum=list(_MODES), default=_default_mode()),
                "target": _s(),
                "input_spec": _s("Required for PyTorch module targets (e.g. '4,128,512')"),
                "gpu": _s(default=policy["gpu"]),
                "dtype": _s(default=policy["dtype"]),
                "base_quant": _s(
                    "Base weight quant for mode='lora' or rollout quant for mode='grpo' (default dtype)"
                ),
                "lora_rank": _i(0, desc="LoRA rank (>=1 for mode='lora'; >=0 for mode='grpo')"),
                "world_size": _i(1, desc="Cluster GPU count (only mode='grpo' or 'recommend_parallel')"),
                "group_size": _i(
                    1,
                    default=effective_settings("plan_grpo")["group_size"],
                    desc="GRPO group size (only mode='grpo')",
                ),
                "batch_size": _i(1, desc="Batch size / prompts_per_batch (only mode='lora' or 'grpo')"),
                "seq_len": _i(
                    1, desc="Sequence length (only mode='lora', or mode='grpo' >=2 splitting prompt/gen)"
                ),
                "prompt_len": _i(1, desc="Prompt length (only mode='grpo')"),
                "gen_len": _i(1, desc="Generation length (only mode='grpo')"),
            },
            "required": ["target"],
            "additionalProperties": False,
        },
    }


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.commands.verbs.plan import PlanRequest

    policy: dict[str, Any] = effective_settings("plan")

    for ak, av in args.items():
        if av is None:
            raise ValueError(f"'{ak}' must not be null (omit the field to use default)")
    mode: str = _req_nonempty_str(args, "mode", _default_mode())
    if mode not in _MODES:
        raise ValueError(
            f"'mode' must be one of 'train_saturate', 'lora', 'grpo', 'recommend_parallel', got {mode!r}"
        )
    mode_allowed: dict[str, set[str]] = {
        "lora": {
            "mode",
            "target",
            "input_spec",
            "gpu",
            "dtype",
            "base_quant",
            "lora_rank",
            "batch_size",
            "seq_len",
        },
        "grpo": {
            "mode",
            "target",
            "gpu",
            "dtype",
            "base_quant",
            "lora_rank",
            "world_size",
            "group_size",
            "batch_size",
            "seq_len",
            "prompt_len",
            "gen_len",
        },
        "recommend_parallel": {"mode", "target", "input_spec", "gpu", "dtype", "world_size"},
        "train_saturate": {"mode", "target", "input_spec", "gpu", "dtype"},
    }
    disallowed = sorted(set(args.keys()) - mode_allowed[mode])
    if disallowed:
        raise ValueError(f"Argument(s) {disallowed} are not supported for proofline_plan mode={mode!r}")
    target = _req_nonempty_str(args, "target")
    if target.strip().lower().endswith(".gguf"):
        raise ValueError(
            "GGUF targets are supported by proofline_check/proofline_fit/proofline_advise, not proofline_plan"
        )
    gpu_spec = _req_nonempty_str(args, "gpu", policy["gpu"])

    if mode == "grpo" and "seq_len" in args and ("prompt_len" in args or "gen_len" in args):
        raise ValueError("'seq_len' cannot be combined with 'prompt_len' or 'gen_len' for mode='grpo'")

    def option(key: str, minimum: int = 1) -> int | None:
        return _req_strict_int(args, key, minimum, min_val=minimum) if key in args else None

    request: PlanRequest = PlanRequest(
        mode=_MODES[mode],
        target=target,
        gpu=gpu_spec,
        dtype=_req_nonempty_str(args, "dtype", policy["dtype"]),
        input_spec=_opt_nonempty_str(args, "input_spec"),
        base_quant=_opt_nonempty_str(args, "base_quant"),
        lora_rank=option("lora_rank", 0 if mode == "grpo" else 1),
        world_size=option("world_size"),
        group_size=option("group_size"),
        batch_size=option("batch_size"),
        seq_len=option("seq_len", 2 if mode == "grpo" else 1),
        prompt_len=option("prompt_len"),
        gen_len=option("gen_len"),
    )
    return request.execute()
