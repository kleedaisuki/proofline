"""MCP schema and request adapter for proofline_advise."""

from __future__ import annotations

from typing import Any

from proofline.commands.mcp.arguments import (
    _opt_nonempty_str,
    _req_nonempty_str,
    _req_strict_bool,
)
from proofline.commands.mcp.schema import _b, _ns
from proofline.config import effective_settings


def _parse_advise_args(args: dict[str, Any]) -> tuple[str, str | None, str, str, bool]:
    from proofline.graph.meter import _parse_dtype

    policy: dict[str, Any] = effective_settings("analysis")

    target = _req_nonempty_str(args, "target")
    gpu_spec = _req_nonempty_str(args, "gpu", policy["gpu"])
    dtype = _req_nonempty_str(args, "dtype", policy["dtype"])
    _parse_dtype(dtype)
    include_backward = _req_strict_bool(args, "include_backward", False)
    is_gguf = target.lower().endswith(".gguf")
    if is_gguf and include_backward:
        raise ValueError("'include_backward=True' is not supported for .gguf targets")
    input_spec = _opt_nonempty_str(args, "input_spec")
    if not is_gguf and not input_spec:
        raise ValueError("'input_spec' is required for PyTorch advise targets")
    return target, input_spec, gpu_spec, dtype, include_backward


def description() -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("analysis")
    return {
        "description": "Run ranked computation-graph optimization waterfall (saved microseconds & concrete actions) on a PyTorch model or .gguf.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": _ns(),
                "input_spec": _ns("Required for PyTorch module targets (e.g. '1,256,512')"),
                "gpu": _ns(default=policy["gpu"]),
                "dtype": _ns(default=policy["dtype"]),
                "include_backward": _b(default=False),
            },
            "required": ["target"],
            "if": {"properties": {"target": {"not": {"pattern": "\\.[gG][gG][uU][fF]\\s*$"}}}},
            "then": {"required": ["target", "input_spec"]},
            "else": {"properties": {"include_backward": {"const": False}}},
            "additionalProperties": False,
        },
    }


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.cli import _instantiate_model, parse_input_spec
    from proofline.commands.application import _parse_single_gpu_spec
    from proofline.compiler.advisor import advise_gguf_graph, advise_torch_graph

    target, input_spec, gpu_spec, dtype, include_backward = _parse_advise_args(args)
    gpu = _parse_single_gpu_spec(gpu_spec, command="proofline_advise")
    if target.lower().endswith(".gguf"):
        return advise_gguf_graph(target, gpu=gpu)
    assert input_spec is not None
    _lbl, model = _instantiate_model(target, meta_init=True)
    inp = parse_input_spec(input_spec, default_dtype=dtype)
    return advise_torch_graph(model, inp, gpu=gpu, dtype=dtype, include_backward=include_backward)
