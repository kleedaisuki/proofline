"""Reduction for kernel_forge."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from proofline.compiler.forge.common import _next_pow2
from proofline.compiler.forge.launches import _emit_cuda_graph_wrapper


def _render_reduction_triton(
    op_kind: str,
    hidden_dim: int,
    bs: Mapping[str, Any],
    include_wrapper: bool,
    *,
    config_overrides: Mapping[str, Any] | None = None,
) -> str:
    ov = dict(config_overrides or {})
    fast_math_sfu = bool(ov.get("fast_math_sfu", False))
    fp32_accum = bool(ov.get("fp32_accum", True))
    acc_tl_dtype = "tl.float32" if fp32_accum else "tl.float16"
    sfu_tag = " | fast_math_sfu=True" if fast_math_sfu else ""
    sfu_param = ", FAST_SFU: tl.constexpr" if fast_math_sfu else ""
    sfu_arg = ", FAST_SFU=True" if fast_math_sfu else ""
    sfu_comment = "    # Fast-math SFU mode enabled (ex2.approx / fast_rsqrtf ~2 ULP)\n" if fast_math_sfu else ""
    regime = str(bs.get("regime", "persistent_register"))
    nw = max(1, min(32, int(bs.get("num_warps", 8))))
    block_n = min(4096, _next_pow2(hidden_dim))
    if op_kind == "rmsnorm_residual_rope":
        block_n = max(2, block_n)  # ensures half = BLOCK_N // 2 >= 1 (valid power-of-2 tl.arange)
    wrapper = ("\n\n" + _emit_cuda_graph_wrapper("FusedReduction", True)) if include_wrapper else ""
    if op_kind == "softmax":
        exp_m = "tl.math.exp2((m_i - m_new) * 1.4426950408889634)" if fast_math_sfu else "tl.exp(m_i - m_new)"
        exp_x = "tl.math.exp2((x - m_new) * 1.4426950408889634)" if fast_math_sfu else "tl.exp(x - m_new)"
        inv_l_line = (
            "    inv_l = tl.math.fast_dividef(1.0, tl.maximum(l_i, 1e-6))\n"
            if fast_math_sfu
            else "    inv_l = 1.0 / tl.maximum(l_i, 1e-6)\n"
        )
        y_line = (
            "        y = tl.math.exp2((x - m_i) * 1.4426950408889634) * inv_l\n"
            if fast_math_sfu
            else "        y = tl.exp(x - m_i) * inv_l\n"
        )
        return (
            f'"""Proofline Forge Fused Softmax scaffold (regime={regime} | BLOCK_N={block_n} | warps={nw} | tiled for arbitrary N{sfu_tag})."""\n'
            "import torch\nimport triton\nimport triton.language as tl\n\n"
            "@triton.jit\n"
            f"def proofline_fused_reduction_kernel(x_ptr, y_ptr, stride_x, stride_y, N, BLOCK_N: tl.constexpr{sfu_param}):\n"
            f"{sfu_comment}"
            "    row = tl.program_id(0)\n"
            "    m_i = float('-inf')\n"
            "    l_i = 0.0\n"
            "    for col0 in range(0, N, BLOCK_N):\n"
            "        cols = col0 + tl.arange(0, BLOCK_N)\n"
            "        mask = cols < N\n"
            f"        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=float('-inf')).to({acc_tl_dtype})\n"
            "        m_blk = tl.max(x, axis=0)\n"
            "        m_new = tl.maximum(m_i, m_blk)\n"
            f"        l_i = l_i * {exp_m} + tl.sum(tl.where(mask, {exp_x}, 0.0), axis=0)\n"
            "        m_i = m_new\n"
            f"{inv_l_line}"
            "    for col0 in range(0, N, BLOCK_N):\n"
            "        cols = col0 + tl.arange(0, BLOCK_N)\n"
            "        mask = cols < N\n"
            f"        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=float('-inf')).to({acc_tl_dtype})\n"
            f"{y_line}"
            "        tl.store(y_ptr + row * stride_y + cols, y.to(y_ptr.dtype.element_ty), mask=mask)\n\n"
            "def launch_proofline_reduction(x: torch.Tensor) -> torch.Tensor:\n"
            "    rows, N = x.shape\n"
            "    y = torch.empty_like(x)\n"
            f"    proofline_fused_reduction_kernel[(rows,)](x, y, x.stride(0), y.stride(0), N, BLOCK_N={block_n}{sfu_arg}, num_warps={nw})\n"
            "    return y\n"
            f"{wrapper}"
        )
    if op_kind == "cross_entropy":
        exp_m = "tl.math.exp2((m_i - m_new) * 1.4426950408889634)" if fast_math_sfu else "tl.exp(m_i - m_new)"
        exp_x = "tl.math.exp2((x - m_new) * 1.4426950408889634)" if fast_math_sfu else "tl.exp(x - m_new)"
        log_expr = (
            "tl.math.log2(tl.maximum(l_i, 1e-12)) * 0.6931471805599453"
            if fast_math_sfu
            else "tl.log(tl.maximum(l_i, 1e-12))"
        )
        return (
            f'"""Proofline Forge Online Fused Cross-Entropy scaffold (regime={regime} | BLOCK_N={block_n} | warps={nw}{sfu_tag})."""\n'
            "import torch\nimport triton\nimport triton.language as tl\n\n"
            "@triton.jit\n"
            f"def proofline_fused_reduction_kernel(logits_ptr, target_ptr, loss_ptr, stride_x, N, BLOCK_N: tl.constexpr{sfu_param}):\n"
            f"{sfu_comment}"
            "    row = tl.program_id(0)\n"
            "    tgt = tl.load(target_ptr + row)\n"
            "    m_i = float('-inf')\n"
            "    l_i = 0.0\n"
            "    tgt_logit = 0.0\n"
            "    for col0 in range(0, N, BLOCK_N):\n"
            "        cols = col0 + tl.arange(0, BLOCK_N)\n"
            "        mask = cols < N\n"
            f"        x = tl.load(logits_ptr + row * stride_x + cols, mask=mask, other=float('-inf')).to({acc_tl_dtype})\n"
            "        m_new = tl.maximum(m_i, tl.max(x, axis=0))\n"
            f"        l_i = l_i * {exp_m} + tl.sum(tl.where(mask, {exp_x}, 0.0), axis=0)\n"
            "        m_i = m_new\n"
            "        tgt_logit += tl.sum(tl.where(cols == tgt, x, 0.0), axis=0)\n"
            f"    loss = (m_i + {log_expr}) - tgt_logit\n"
            "    tl.store(loss_ptr + row, loss)\n\n"
            "def launch_proofline_reduction(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:\n"
            "    rows, N = logits.shape\n"
            f"    loss = torch.empty((rows,), device=logits.device, dtype={'torch.float32' if fp32_accum else 'logits.dtype'})\n"
            f"    proofline_fused_reduction_kernel[(rows,)](logits, targets, loss, logits.stride(0), N, BLOCK_N={block_n}{sfu_arg}, num_warps={nw})\n"
            "    return loss\n"
            f"{wrapper}"
        )
    if op_kind == "layernorm":
        rstd_line = (
            "    rstd = tl.extra.cuda.libdevice.fast_rsqrtf(var + eps)  # Fast-SFU rsqrt.approx.ftz\n"
            if fast_math_sfu
            else "    rstd = tl.rsqrt(var + eps)\n"
        )
        return (
            f'"""Proofline Forge Fused LayerNorm scaffold (regime={regime} | BLOCK_N={block_n} | warps={nw} | tiled for arbitrary N{sfu_tag})."""\n'
            "import torch\nimport triton\nimport triton.language as tl\n\n"
            "@triton.jit\n"
            f"def proofline_fused_reduction_kernel(x_ptr, w_ptr, b_ptr, y_ptr, stride_x, stride_y, N, eps, BLOCK_N: tl.constexpr{sfu_param}):\n"
            f"{sfu_comment}"
            "    row = tl.program_id(0)\n"
            "    s1 = 0.0\n"
            "    s2 = 0.0\n"
            "    for col0 in range(0, N, BLOCK_N):\n"
            "        cols = col0 + tl.arange(0, BLOCK_N)\n"
            "        mask = cols < N\n"
            f"        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to({acc_tl_dtype})\n"
            "        s1 += tl.sum(x, axis=0)\n"
            "        s2 += tl.sum(x * x, axis=0)\n"
            "    mean = s1 / float(N)\n"
            "    var = tl.maximum(0.0, s2 / float(N) - mean * mean)\n"
            f"{rstd_line}"
            "    for col0 in range(0, N, BLOCK_N):\n"
            "        cols = col0 + tl.arange(0, BLOCK_N)\n"
            "        mask = cols < N\n"
            f"        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to({acc_tl_dtype})\n"
            f"        w = tl.load(w_ptr + cols, mask=mask, other=1.0).to({acc_tl_dtype})\n"
            f"        b = tl.load(b_ptr + cols, mask=mask, other=0.0).to({acc_tl_dtype})\n"
            "        y = ((x - mean) * rstd) * w + b\n"
            "        tl.store(y_ptr + row * stride_y + cols, y.to(y_ptr.dtype.element_ty), mask=mask)\n\n"
            "def launch_proofline_reduction(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:\n"
            "    rows, N = x.shape\n"
            "    y = torch.empty_like(x)\n"
            f"    proofline_fused_reduction_kernel[(rows,)](x, w, b, y, x.stride(0), y.stride(0), N, eps, BLOCK_N={block_n}{sfu_arg}, num_warps={nw})\n"
            "    return y\n"
            f"{wrapper}"
        )
    if op_kind == "rmsnorm_residual_rope":
        rstd_line = (
            "    rstd = tl.extra.cuda.libdevice.fast_rsqrtf(ss / float(N) + eps)  # Fast-SFU rsqrt.approx.ftz\n"
            if fast_math_sfu
            else "    rstd = tl.rsqrt(ss / float(N) + eps)\n"
        )
        return (
            f'"""Proofline Forge Fused Residual+RMSNorm+RoPE scaffold (regime={regime} | BLOCK_N={block_n} | warps={nw} | tiled for arbitrary N{sfu_tag})."""\n'
            "import torch\nimport triton\nimport triton.language as tl\n\n"
            "@triton.jit\n"
            f"def proofline_fused_reduction_kernel(x_ptr, res_ptr, w_ptr, cos_ptr, sin_ptr, u_ptr, y_ptr, stride_x, stride_y, N, eps, BLOCK_N: tl.constexpr{sfu_param}):\n"
            f"{sfu_comment}"
            "    row = tl.program_id(0)\n"
            "    ss = 0.0\n"
            "    for col0 in range(0, N, BLOCK_N):\n"
            "        cols = col0 + tl.arange(0, BLOCK_N)\n"
            "        mask = cols < N\n"
            f"        u = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to({acc_tl_dtype}) + tl.load(res_ptr + row * stride_x + cols, mask=mask, other=0.0).to({acc_tl_dtype})\n"
            "        tl.store(u_ptr + row * stride_y + cols, u.to(u_ptr.dtype.element_ty), mask=mask)\n"
            "        ss += tl.sum(u * u, axis=0)\n"
            f"{rstd_line}"
            "    half = BLOCK_N // 2\n"
            "    for col0 in range(0, N, BLOCK_N):\n"
            "        pair = tl.arange(0, half)\n"
            "        c0 = col0 + 2 * pair\n"
            "        c1 = c0 + 1\n"
            "        m0 = c0 < N\n"
            "        m1 = c1 < N\n"
            f"        u0 = tl.load(u_ptr + row * stride_y + c0, mask=m0, other=0.0).to({acc_tl_dtype}) * rstd * tl.load(w_ptr + c0, mask=m0, other=1.0).to({acc_tl_dtype})\n"
            f"        u1 = tl.load(u_ptr + row * stride_y + c1, mask=m1, other=0.0).to({acc_tl_dtype}) * rstd * tl.load(w_ptr + c1, mask=m1, other=1.0).to({acc_tl_dtype})\n"
            f"        cs = tl.load(cos_ptr + row * (N // 2) + (col0 // 2) + pair, mask=m1, other=1.0).to({acc_tl_dtype})\n"
            f"        sn = tl.load(sin_ptr + row * (N // 2) + (col0 // 2) + pair, mask=m1, other=0.0).to({acc_tl_dtype})\n"
            "        tl.store(y_ptr + row * stride_y + c0, (u0 * cs - u1 * sn).to(y_ptr.dtype.element_ty), mask=m0)\n"
            "        tl.store(y_ptr + row * stride_y + c1, (u0 * sn + u1 * cs).to(y_ptr.dtype.element_ty), mask=m1)\n\n"
            "def launch_proofline_reduction(x: torch.Tensor, residual: torch.Tensor, w: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float = 1e-6):\n"
            "    rows, N = x.shape\n"
            "    u = torch.empty_like(x)\n"
            "    y = torch.empty_like(x)\n"
            f"    proofline_fused_reduction_kernel[(rows,)](x, residual, w, cos, sin, u, y, x.stride(0), y.stride(0), N, eps, BLOCK_N={block_n}{sfu_arg}, num_warps={nw})\n"
            "    return y, u\n"
            f"{wrapper}"
        )
    # Default: rmsnorm (tiled over full N)
    rstd_line = (
        "    rstd = tl.extra.cuda.libdevice.fast_rsqrtf(ss / float(N) + eps)  # Fast-SFU rsqrt.approx.ftz\n"
        if fast_math_sfu
        else "    rstd = tl.rsqrt(ss / float(N) + eps)\n"
    )
    return (
        f'"""Proofline Forge Fused RMSNorm scaffold (regime={regime} | BLOCK_N={block_n} | warps={nw} | tiled for arbitrary N{sfu_tag})."""\n'
        "import torch\nimport triton\nimport triton.language as tl\n\n"
        "@triton.jit\n"
        f"def proofline_fused_reduction_kernel(x_ptr, w_ptr, y_ptr, stride_x, stride_y, N, eps, BLOCK_N: tl.constexpr{sfu_param}):\n"
        f"{sfu_comment}"
        "    row = tl.program_id(0)\n"
        "    ss = 0.0\n"
        "    for col0 in range(0, N, BLOCK_N):\n"
        "        cols = col0 + tl.arange(0, BLOCK_N)\n"
        "        mask = cols < N\n"
        f"        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to({acc_tl_dtype})\n"
        "        ss += tl.sum(x * x, axis=0)\n"
        f"{rstd_line}"
        "    for col0 in range(0, N, BLOCK_N):\n"
        "        cols = col0 + tl.arange(0, BLOCK_N)\n"
        "        mask = cols < N\n"
        f"        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to({acc_tl_dtype})\n"
        f"        w = tl.load(w_ptr + cols, mask=mask, other=1.0).to({acc_tl_dtype})\n"
        "        tl.store(y_ptr + row * stride_y + cols, (x * rstd * w).to(y_ptr.dtype.element_ty), mask=mask)\n\n"
        "def launch_proofline_reduction(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:\n"
        "    rows, N = x.shape\n"
        "    y = torch.empty_like(x)\n"
        f"    proofline_fused_reduction_kernel[(rows,)](x, w, y, x.stride(0), y.stride(0), N, eps, BLOCK_N={block_n}{sfu_arg}, num_warps={nw})\n"
        "    return y\n"
        f"{wrapper}"
    )
