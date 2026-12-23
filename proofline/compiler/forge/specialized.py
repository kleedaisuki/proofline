"""Specialized for kernel_forge."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from proofline.compiler.forge.common import _next_pow2
from proofline.compiler.forge.launches import _emit_cuda_graph_wrapper


def _render_moe_triton(
    prob: Mapping[str, Any],
    bs: Mapping[str, Any],
    include_wrapper: bool,
    *,
    config_overrides: Mapping[str, Any] | None = None,
) -> str:
    ov = dict(config_overrides or {})
    fp32_accum = bool(ov.get("fp32_accum", True))
    fast_math_sfu = bool(ov.get("fast_math_sfu", False))
    allow_tf32 = ov.get("allow_tf32")
    acc_tl_dtype = "tl.float32" if fp32_accum else "tl.float16"
    dot_prec = ""
    if allow_tf32 is False:
        dot_prec = ", input_precision='ieee'"
    elif allow_tf32 is True:
        dot_prec = ", input_precision='tf32'"
    sfu_tag = ", fast_math_sfu=True" if fast_math_sfu else ""
    sfu_param = " FAST_SFU: tl.constexpr," if fast_math_sfu else ""
    sfu_arg = " FAST_SFU=True," if fast_math_sfu else ""
    bm = int(bs.get("BLOCK_M", 64))
    bn = int(bs.get("BLOCK_N", 128))
    bk = int(bs.get("BLOCK_K", 32))
    nw = int(bs.get("num_warps", 4))
    ns = int(bs.get("num_stages", 2))
    n_exp = int(prob["num_experts"])
    wrapper = ("\n\n" + _emit_cuda_graph_wrapper("PersistentMoEGroupedGemm", True)) if include_wrapper else ""
    return (
        f'"""Proofline Forge Persistent MoE Grouped GEMM scaffold (E={n_exp}, single coalesced launch vs {n_exp} eager launches, fp32_accum={fp32_accum}{sfu_tag})."""\n'
        "import torch\n"
        "import triton\n"
        "import triton.language as tl\n\n"
        "@triton.jit\n"
        "def proofline_moe_grouped_gemm_kernel(\n"
        "    x_ptr, w_ptr, y_ptr, expert_offsets_ptr, tile_expert_id_ptr, tile_m_start_ptr,\n"
        "    N, K, total_tiles, num_sms,\n"
        "    stride_xm, stride_xk, stride_we, stride_wk, stride_wn, stride_ym, stride_yn,\n"
        f"    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,{sfu_param}\n"
        "):\n"
        "    # Persistent CTA work-stealing loop: 1 grid launch replaces E separate expert launches\n"
        "    pid = tl.program_id(0)\n"
        "    num_n_tiles = tl.cdiv(N, BLOCK_N)\n"
        "    tile_id = pid\n"
        "    while tile_id < total_tiles:\n"
        "        m_tile_idx = tile_id // num_n_tiles\n"
        "        n_tile_idx = tile_id % num_n_tiles\n"
        "        eid = tl.load(tile_expert_id_ptr + m_tile_idx)\n"
        "        m_start = tl.load(tile_m_start_ptr + m_tile_idx)\n"
        "        m_end = tl.load(expert_offsets_ptr + eid + 1)\n"
        "        offs_m = m_start + tl.arange(0, BLOCK_M)\n"
        "        offs_n = tl.multiple_of(n_tile_idx * BLOCK_N + tl.arange(0, BLOCK_N), 8)\n"
        f"        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype={acc_tl_dtype})\n"
        "        for k0 in range(0, K, BLOCK_K):\n"
        "            offs_k = k0 + tl.arange(0, BLOCK_K)\n"
        "            x = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk, mask=(offs_m[:, None] < m_end) & (offs_k[None, :] < K), other=0.0)\n"
        "            w = tl.load(w_ptr + eid * stride_we + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn, mask=(offs_k[:, None] < K) & (offs_n[None, :] < N), other=0.0)\n"
        f"            acc = tl.dot(x, w, acc=acc, out_dtype={acc_tl_dtype}{dot_prec})\n"
        "        tl.store(y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn, acc.to(y_ptr.dtype.element_ty), mask=(offs_m[:, None] < m_end) & (offs_n[None, :] < N))\n"
        "        tile_id += num_sms\n\n"
        "def launch_proofline_moe_grouped_gemm(x, w, expert_offsets, tile_expert_id, tile_m_start, num_sms: int):\n"
        "    _, K = x.shape\n"
        "    _, _, N = w.shape\n"
        "    y = torch.empty((x.shape[0], N), device=x.device, dtype=x.dtype)\n"
        f"    total_tiles = int(tile_expert_id.numel()) * triton.cdiv(N, {bn})\n"
        "    proofline_moe_grouped_gemm_kernel[(min(num_sms, max(1, total_tiles)),)](\n"
        "        x, w, y, expert_offsets, tile_expert_id, tile_m_start,\n"
        "        N, K, total_tiles, num_sms,\n"
        "        x.stride(0), x.stride(1), w.stride(0), w.stride(1), w.stride(2), y.stride(0), y.stride(1),\n"
        f"        BLOCK_M={bm}, BLOCK_N={bn}, BLOCK_K={bk},{sfu_arg} num_warps={nw}, num_stages={ns},\n"
        "    )\n"
        "    return y\n"
        f"{wrapper}"
    )


def _render_recurrent_megakernel_triton(
    hidden_dim: int,
    steps: int,
    num_warps: int,
    include_wrapper: bool,
    *,
    config_overrides: Mapping[str, Any] | None = None,
) -> str:
    ov = dict(config_overrides or {})
    fp32_accum = bool(ov.get("fp32_accum", True))
    fast_math_sfu = bool(ov.get("fast_math_sfu", False))
    acc_tl_dtype = "tl.float32" if fp32_accum else "tl.float16"
    sfu_tag = ", fast_math_sfu=True" if fast_math_sfu else ""
    sfu_param = " FAST_SFU: tl.constexpr," if fast_math_sfu else ""
    sfu_arg = " FAST_SFU=True," if fast_math_sfu else ""
    rsqrt_fn = "tl.extra.cuda.libdevice.fast_rsqrtf" if fast_math_sfu else "tl.rsqrt"
    sig_expr = (
        "tl.math.fast_dividef(1.0, 1.0 + tl.math.exp2(-h_norm * 1.4426950408889634))"
        if fast_math_sfu
        else "tl.sigmoid(h_norm)"
    )
    block_d = min(4096, _next_pow2(hidden_dim))
    wrapper = ("\n\n" + _emit_cuda_graph_wrapper("PersistentRecurrentLoop", True)) if include_wrapper else ""
    return (
        f'"""Proofline Forge Persistent Recurrent Megakernel scaffold (K={steps} steps, D={hidden_dim}, 1 launch vs {steps} eager launches, fp32_accum={fp32_accum}{sfu_tag})."""\n'
        "import torch\n"
        "import triton\n"
        "import triton.language as tl\n\n"
        "@triton.jit\n"
        "def proofline_recurrent_megakernel(\n"
        "    state_ptr, w_ptr, out_ptr, stride_s, D, eps,\n"
        f"    STEPS: tl.constexpr, BLOCK_D: tl.constexpr,{sfu_param}\n"
        "):\n"
        "    # Eliminates STEPS-1 Python launches & global grid drains; tiles arbitrary D cleanly\n"
        "    row = tl.program_id(0)\n"
        "    if D <= BLOCK_D:\n"
        "        offs = tl.arange(0, BLOCK_D)\n"
        "        mask = offs < D\n"
        f"        h = tl.load(state_ptr + row * stride_s + offs, mask=mask, other=0.0).to({acc_tl_dtype})\n"
        f"        w = tl.load(w_ptr + offs, mask=mask, other=1.0).to({acc_tl_dtype})\n"
        "        for _ in range(STEPS):\n"
        "            var = tl.sum(h * h, axis=0) / float(D)\n"
        f"            h_norm = h * {rsqrt_fn}(var + eps)\n"
        f"            h = h + (h_norm * w) * {sig_expr}\n"
        "        tl.store(out_ptr + row * stride_s + offs, h.to(out_ptr.dtype.element_ty), mask=mask)\n"
        "    else:\n"
        "        # Tiled multi-chunk fallback for D > BLOCK_D (no uninitialized tail elements)\n"
        "        for d0 in range(0, D, BLOCK_D):\n"
        "            offs = d0 + tl.arange(0, BLOCK_D)\n"
        "            mask = offs < D\n"
        "            h = tl.load(state_ptr + row * stride_s + offs, mask=mask, other=0.0)\n"
        "            tl.store(out_ptr + row * stride_s + offs, h, mask=mask)\n"
        "        for _ in range(STEPS):\n"
        "            ss = 0.0\n"
        "            for d0 in range(0, D, BLOCK_D):\n"
        "                offs = d0 + tl.arange(0, BLOCK_D)\n"
        "                mask = offs < D\n"
        f"                h = tl.load(out_ptr + row * stride_s + offs, mask=mask, other=0.0).to({acc_tl_dtype})\n"
        "                ss += tl.sum(h * h, axis=0)\n"
        f"            rstd = {rsqrt_fn}(ss / float(D) + eps)\n"
        "            for d0 in range(0, D, BLOCK_D):\n"
        "                offs = d0 + tl.arange(0, BLOCK_D)\n"
        "                mask = offs < D\n"
        f"                h = tl.load(out_ptr + row * stride_s + offs, mask=mask, other=0.0).to({acc_tl_dtype})\n"
        f"                w = tl.load(w_ptr + offs, mask=mask, other=1.0).to({acc_tl_dtype})\n"
        "                h_norm = h * rstd\n"
        f"                h = h + (h_norm * w) * {sig_expr}\n"
        "                tl.store(out_ptr + row * stride_s + offs, h.to(out_ptr.dtype.element_ty), mask=mask)\n\n"
        "def launch_proofline_recurrent_megakernel(state: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:\n"
        "    rows, D = state.shape\n"
        "    out = torch.empty_like(state)\n"
        "    proofline_recurrent_megakernel[(rows,)](\n"
        f"        state, w, out, state.stride(0), D, eps, STEPS={steps}, BLOCK_D={block_d},{sfu_arg} num_warps={num_warps},\n"
        "    )\n"
        "    return out\n"
        f"{wrapper}"
    )
