"""Expressions for fx_triton_codegen."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def _emit_cuda_graph_runner(class_name: str = "FusedModuleGraphRunner") -> str:
    return (
        f"class {class_name}:\n"
        '    """CUDA Graph replay runner with static I/O buffer cache (zero eager launch tax)."""\n'
        "    def __init__(self, fn, warmup: int = 3):\n"
        "        self.fn = fn\n"
        "        self.warmup = warmup\n"
        "        self._graphs = {}\n\n"
        "    def __call__(self, *inputs):\n"
        "        if not inputs or not all(torch.is_tensor(t) and t.is_cuda for t in inputs):\n"
        "            return self.fn(*inputs)\n"
        "        key = tuple((tuple(t.shape), t.dtype, t.device) for t in inputs)\n"
        "        entry = self._graphs.get(key)\n"
        "        if entry is None:\n"
        "            static_in = tuple(t.clone() for t in inputs)\n"
        "            s = torch.cuda.Stream()\n"
        "            s.wait_stream(torch.cuda.current_stream())\n"
        "            with torch.cuda.stream(s):\n"
        "                for _ in range(self.warmup):\n"
        "                    static_out = self.fn(*static_in)\n"
        "            torch.cuda.current_stream().wait_stream(s)\n"
        "            g = torch.cuda.CUDAGraph()\n"
        "            with torch.cuda.graph(g):\n"
        "                static_out = self.fn(*static_in)\n"
        "            entry = (g, static_in, static_out)\n"
        "            self._graphs[key] = entry\n"
        "        g, static_in, static_out = entry\n"
        "        for dst, src in zip(static_in, inputs):\n"
        "            dst.copy_(src)\n"
        "        g.replay()\n"
        "        return static_out\n"
    )


def _triton_pointwise_expr(
    desc: Mapping[str, Any],
    a_expr: str,
    b_expr: str | None = None,
    *,
    fast_math_sfu: bool = False,
) -> str:
    op = str(desc["op"])
    if op == "identity":
        return a_expr
    if op == "silu":
        if fast_math_sfu:
            return f"({a_expr}) / (1.0 + tl.math.exp2(-({a_expr}) * 1.4426950408889634))"
        return f"({a_expr}) * tl.sigmoid({a_expr})"
    if op == "gelu":
        if str(desc.get("approximate", "none")) == "tanh":
            return (
                f"0.5 * ({a_expr}) * (1.0 + tl.extra.cuda.libdevice.tanh("
                f"0.7978845608028654 * (({a_expr}) + 0.044715 * ({a_expr}) * ({a_expr}) * ({a_expr}))))"
            )
        return f"0.5 * ({a_expr}) * (1.0 + tl.extra.cuda.libdevice.erf(({a_expr}) * 0.7071067811865476))"
    if op == "relu":
        return f"tl.maximum({a_expr}, 0.0)"
    if op == "sigmoid":
        if fast_math_sfu:
            return f"1.0 / (1.0 + tl.math.exp2(-({a_expr}) * 1.4426950408889634))"
        return f"tl.sigmoid({a_expr})"
    if op == "tanh":
        return f"tl.extra.cuda.libdevice.tanh({a_expr})"
    if op == "exp":
        if fast_math_sfu:
            return f"tl.math.exp2(({a_expr}) * 1.4426950408889634)"
        return f"tl.exp({a_expr})"
    if op == "log":
        return f"tl.log({a_expr})"
    if op == "sqrt":
        return f"tl.sqrt({a_expr})"
    if op == "rsqrt":
        if fast_math_sfu:
            return f"tl.extra.cuda.libdevice.rsqrt({a_expr})"
        return f"1.0 / tl.sqrt({a_expr})"
    if op == "square":
        return f"({a_expr}) * ({a_expr})"
    if op == "neg":
        return f"-({a_expr})"
    if op == "abs":
        return f"tl.abs({a_expr})"
    if op == "pow":
        exp_v = float(desc.get("exponent", 2.0))
        if abs(exp_v - 2.0) < 1e-12:
            return f"({a_expr}) * ({a_expr})"
        if abs(exp_v - 0.5) < 1e-12:
            return f"tl.sqrt({a_expr})"
        return f"tl.extra.cuda.libdevice.pow({a_expr}, {exp_v!r})"
    if op == "clamp":
        mn = desc.get("min_val")
        mx = desc.get("max_val")
        if mn is not None and mx is not None:
            return f"tl.clamp({a_expr}, {float(mn)!r}, {float(mx)!r})"
        if mn is not None:
            return f"tl.maximum({a_expr}, {float(mn)!r})"
        if mx is not None:
            return f"tl.minimum({a_expr}, {float(mx)!r})"
        return a_expr
    # Binary ops
    assert b_expr is not None
    alpha = float(desc.get("alpha", 1.0))
    rhs_scaled = f"({alpha!r} * ({b_expr}))" if abs(alpha - 1.0) > 1e-12 else f"({b_expr})"
    if op == "add":
        return f"({a_expr}) + {rhs_scaled}"
    if op == "sub":
        return f"({a_expr}) - {rhs_scaled}"
    if op == "mul":
        return f"({a_expr}) * ({b_expr})"
    if op == "div":
        return f"({a_expr}) / ({b_expr})"
    if op == "maximum":
        return f"tl.maximum({a_expr}, {b_expr})"
    if op == "minimum":
        return f"tl.minimum({a_expr}, {b_expr})"
    raise ValueError(f"Unsupported pointwise op {op!r}")
