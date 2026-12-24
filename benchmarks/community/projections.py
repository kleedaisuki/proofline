"""Benchmark-only, pinned stories260K projection adapters for Proofline's existing pack rule."""

from __future__ import annotations

import inspect
import textwrap
from copy import deepcopy
from types import MethodType
from typing import Any

import torch
from torch import Tensor, fx, nn

from proofline.compiler.fx_rewrites import optimize_fx_module


class _QKV(nn.Module):
    """Expose just the shared-input region; the rotary helper branches on shape."""

    def __init__(self, layer: nn.Module) -> None:
        super().__init__()
        self.wq: nn.Linear = layer.wq
        self.wk: nn.Linear = layer.wk
        self.wv: nn.Linear = layer.wv

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return self.wq(x), self.wk(x), self.wv(x)


def _consumer(attention: nn.Module, *, last_query: bool = False) -> Any:
    source: str = textwrap.dedent(inspect.getsource(type(attention).forward))
    expression: str = "self.wq(x), self.wk(x), self.wv(x)"
    if source.count(expression) != 1:
        raise ValueError("Expected the pinned Attention.forward projection tuple")
    if last_query:
        # The final causal row sees every key. A [1,T] upper-left causal
        # mask would instead expose just the first token. Slice Q *after*
        # applying the original absolute rotary positions, keeping K,V whole.
        source = (
            source.replace("xq.transpose(1, 2)", "xq[:, -1:, :, :].transpose(1, 2)")
            .replace("is_causal=True", "is_causal=False")
            .replace("view(bsz, seqlen, -1)", "view(bsz, 1, -1)")
        )
    namespace: dict[str, Any] = {}
    exec(  # noqa: S102 - the pinned upstream forward with a packed projection
        compile(source.replace(expression, "self.qkv(x)"), "<packed-QKV>", "exec"),
        attention.forward.__globals__,
        namespace,
    )
    return namespace["forward"]


def _final_block(self: nn.Module, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    h: Tensor = x[:, -1:, :] + self.attention.forward(self.attention_norm(x), cos, sin)
    return h + self.feed_forward.forward(self.ffn_norm(h))


def last_token_only(packed: nn.Module) -> nn.Module:
    """Inference-only probe for the pinned, unpadded single-next-token workload."""
    candidate: nn.Module = deepcopy(packed)
    final: nn.Module = candidate.layers[-1]
    attention: nn.Module = final.attention
    attention.forward = MethodType(_consumer(attention, last_query=True), attention)
    final.forward = MethodType(_final_block, final)
    return candidate.eval()


def _expose_views(group: fx.GraphModule) -> int:
    # The standalone QKV module has three observable outputs. In this caller all
    # consumers read them without mutation or dependence on a contiguous T stride.
    copies: list[fx.Node] = [
        node
        for node in group.graph.nodes
        if node.op == "call_method" and node.target == "clone"
    ]
    for node in copies:
        node.replace_all_uses_with(node.args[0])
        group.graph.erase_node(node)
    group.graph.lint()
    group.recompile()
    return len(copies)


@torch.no_grad()
def pack(
    model: nn.Module,
    example: Tensor,
    *,
    attention: bool = True,
    feedforward: bool = True,
    copy_qkv: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """CPU eval snapshots; example is the upstream token batch, not hidden states."""
    candidate: nn.Module = deepcopy(model).eval()
    example_x: Tensor = candidate.tok_embeddings(example)
    shim: Any = _consumer(candidate.layers[0].attention) if attention else None
    groups: dict[str, int] = {"qkv": 0, "ffn": 0}
    copies: int = 0
    code: dict[str, str] = {}
    for block in candidate.layers:
        if attention:
            attn: nn.Module = block.attention
            qkv, counts = optimize_fx_module(_QKV(attn).eval(), example_x)
            groups["qkv"] += counts["fused_shared_input_linear_groups"]
            if not copy_qkv:
                copies += _expose_views(qkv)
            qkv.delete_all_unused_submodules()
            code.setdefault("qkv", qkv.code)
            attn.qkv = qkv
            attn.forward = MethodType(shim, attn)
            for name in ("wq", "wk", "wv"):
                delattr(attn, name)
        if feedforward:
            ffn, counts = optimize_fx_module(block.feed_forward, example_x)
            groups["ffn"] += counts["fused_shared_input_linear_groups"]
            ffn.delete_all_unused_submodules()
            code.setdefault("ffn", ffn.code)
            block.feed_forward = ffn
    return candidate.eval(), {
        "backend": "Proofline optimize_fx_module on scoped projections",
        "groups": groups,
        "experimental_clone_elisions": copies,
        "copy_qkv": copy_qkv,
        "code": code,
    }
