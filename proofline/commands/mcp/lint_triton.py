"""MCP schema and request adapter for proofline_lint_triton."""

from __future__ import annotations

from typing import Any

from proofline.commands.mcp.arguments import _req_nonempty_str
from proofline.commands.mcp.schema import _i, _s
from proofline.config import effective_settings


def description() -> dict[str, Any]:
    from proofline.commands.verbs.lint_triton import parse_grid

    policy: dict[str, Any] = effective_settings("lint_triton")
    return {
        "description": "Static pre-GPU Roofline, SM-wave fill, SMEM limit, and coalescing linter for a @triton.jit kernel ('file.py:kernel_fn').",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": _s("'file.py:kernel_fn' or 'module:kernel_fn'"),
                "grid": {
                    "type": "array",
                    "minItems": 1,
                    "items": _i(1),
                    "default": list(parse_grid(policy["grid"])),
                },
                "block_sizes": {"type": "object", "additionalProperties": _i(1)},
                "gpu": _s(default=policy["gpu"]),
                "dtype": _s(default=policy["dtype"]),
            },
            "required": ["target"],
            "additionalProperties": False,
        },
    }


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.cli import load_target
    from proofline.commands.application import _parse_single_gpu_spec
    from proofline.commands.verbs.lint_triton import parse_blocks, parse_grid
    from proofline.presentation.ecosystem import lint_triton_kernel

    policy: dict[str, Any] = effective_settings("lint_triton")

    target = _req_nonempty_str(args, "target")
    gpu_spec = _req_nonempty_str(args, "gpu", policy["gpu"])
    dtype = _req_nonempty_str(args, "dtype", policy["dtype"])
    if "grid" in args:
        raw_grid = args["grid"]
        if not isinstance(raw_grid, list) or len(raw_grid) == 0:
            raise ValueError("'grid' must be a non-empty list of positive integers")
        grid_vals: list[int] = []
        for gx in raw_grid:
            if isinstance(gx, bool) or not isinstance(gx, int) or gx <= 0:
                raise ValueError(f"'grid' entries must be positive integers, got {gx!r}")
            grid_vals.append(gx)
        grid = tuple(grid_vals)
    else:
        grid = parse_grid(policy["grid"])
    if "block_sizes" in args:
        block_sizes = args["block_sizes"]
        if not isinstance(block_sizes, dict):
            raise ValueError("'block_sizes' must be an object mapping block names to positive integers")
        clean_bs: dict[str, int] = {}
        for bk, bv in block_sizes.items():
            if not isinstance(bk, str) or not bk.strip():
                raise ValueError(f"'block_sizes' keys must be non-empty strings, got {bk!r}")
            bk_s = bk.strip()
            if bk_s in clean_bs:
                raise ValueError(f"Duplicate 'block_sizes' key after stripping whitespace: {bk_s!r}")
            if isinstance(bv, bool) or not isinstance(bv, int) or bv <= 0:
                raise ValueError(f"'block_sizes[{bk!r}]' must be a positive integer, got {bv!r}")
            clean_bs[bk_s] = bv
        block_sizes = clean_bs
    else:
        block_sizes = parse_blocks(policy["block"]) or None
    gpu = _parse_single_gpu_spec(gpu_spec, command="proofline_lint_triton")
    fn = load_target(target)
    return lint_triton_kernel(
        fn,
        grid=grid,
        block_sizes=block_sizes,
        dtype=dtype,
        gpu=gpu,
    )
