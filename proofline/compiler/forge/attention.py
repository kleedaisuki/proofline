"""Attention for kernel_forge."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from proofline.compiler.forge.common import _next_pow2
from proofline.compiler.forge.launches import _emit_cuda_graph_wrapper


def _render_attention_triton(
    prob: Mapping[str, Any],
    bs: Mapping[str, Any],
    include_wrapper: bool,
    *,
    config_overrides: Mapping[str, Any] | None = None,
) -> str:
    ov = dict(config_overrides or {})
    fast_math_sfu = bool(ov.get("fast_math_sfu", False))
    fp32_accum = bool(ov.get("fp32_accum", True))
    allow_tf32 = ov.get("allow_tf32")
    acc_tl_dtype = "tl.float32" if fp32_accum else "tl.float16"
    dot_prec = ""
    if allow_tf32 is False:
        dot_prec = ", input_precision='ieee'"
    elif allow_tf32 is True:
        dot_prec = ", input_precision='tf32'"
    br = int(bs.get("Br", 64))
    bc = int(bs.get("Bc", 64))
    nw = int(bs.get("num_warps", 4))
    ns = int(bs.get("num_stages", 2))
    skv = int(bs.get("split_kv", 1))
    d_actual = int(prob["head_dim"])
    hd = _next_pow2(d_actual)
    causal_flag = "True" if prob.get("causal", True) else "False"
    sfu_tag = ", fast_math_sfu=True" if fast_math_sfu else ""
    sfu_param = " FAST_SFU: tl.constexpr," if fast_math_sfu else ""
    sfu_arg = " FAST_SFU=True," if fast_math_sfu else ""
    qk_scale_line = (
        "    qk_scale = sm_scale * 1.4426950408889634  # Fast-SFU ex2.approx mode (MUFU.EX2, ~2 ULP)\n"
        if fast_math_sfu
        else "    qk_scale = sm_scale  # IEEE natural-base softmax scale (set fast_math_sfu=True for ex2.approx)\n"
    )
    p_expr = "tl.math.exp2(qk - safe_m_ij[:, None])" if fast_math_sfu else "tl.exp(qk - safe_m_ij[:, None])"
    alpha_expr = "tl.math.exp2(m_i - safe_m_ij)" if fast_math_sfu else "tl.exp(m_i - safe_m_ij)"
    out_expr = (
        "tl.math.fast_dividef(acc, tl.maximum(l_i[:, None], 1e-6))"
        if fast_math_sfu
        else "acc / tl.maximum(l_i[:, None], 1e-6)"
    )
    lse_expr = (
        "m_i + tl.math.log2(tl.maximum(l_i, 1e-6))"
        if fast_math_sfu
        else "m_i + tl.log(tl.maximum(l_i, 1e-6))"
    )
    acc_update = (
        f"        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, out_dtype={acc_tl_dtype}{dot_prec})\n"
        if fp32_accum
        else f"        acc = (acc * alpha[:, None]).to(tl.float16) + tl.dot(p.to(v.dtype), v, out_dtype={acc_tl_dtype}{dot_prec})\n"
    )
    wrapper = ("\n\n" + _emit_cuda_graph_wrapper("FlashAttnDecode", True)) if include_wrapper else ""
    return (
        f'"""Proofline Forge Attention scaffold (Br={br}, Bc={bc}, split_kv={skv}, warps={nw}, stages={ns}, causal={causal_flag}, fp32_accum={fp32_accum}{sfu_tag})."""\n'
        "import math\n"
        "import torch\n"
        "import triton\n"
        "import triton.language as tl\n\n"
        "@triton.jit\n"
        "def proofline_flash_attn_kernel(\n"
        "    q_ptr, k_ptr, v_ptr, o_ptr, lse_ptr,\n"
        "    sm_scale, n_q_heads, q_len, kv_len, gqa_group,\n"
        "    stride_qb, stride_qh, stride_qm, stride_qd,\n"
        "    stride_kb, stride_kh, stride_kn, stride_kd,\n"
        "    stride_vb, stride_vh, stride_vn, stride_vd,\n"
        "    stride_ob, stride_oh, stride_om, stride_od,\n"
        f"    BR: tl.constexpr, BC: tl.constexpr, D_ACTUAL: tl.constexpr, HEAD_DIM: tl.constexpr, CAUSAL: tl.constexpr,{sfu_param}\n"
        "):\n"
        "    pid_m = tl.program_id(0)\n"
        "    pid_bh = tl.program_id(1)\n"
        "    pid_b = pid_bh // n_q_heads\n"
        "    pid_h = pid_bh % n_q_heads\n"
        "    pid_kvh = pid_h // gqa_group\n"
        "    offs_m = pid_m * BR + tl.arange(0, BR)\n"
        "    offs_d = tl.multiple_of(tl.arange(0, HEAD_DIM), 8)\n"
        "    d_mask = offs_d[None, :] < D_ACTUAL\n"
        "    q_mask = (offs_m[:, None] < q_len) & d_mask\n"
        "    q_base = q_ptr + pid_b * stride_qb + pid_h * stride_qh\n"
        "    k_base = k_ptr + pid_b * stride_kb + pid_kvh * stride_kh\n"
        "    v_base = v_ptr + pid_b * stride_vb + pid_kvh * stride_vh\n"
        "    o_base = o_ptr + pid_b * stride_ob + pid_h * stride_oh\n"
        "    q = tl.load(q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd, mask=q_mask, other=0.0)\n"
        "    m_i = tl.full([BR], float('-inf'), dtype=tl.float32)\n"
        "    l_i = tl.zeros([BR], dtype=tl.float32)\n"
        f"    acc = tl.zeros([BR, HEAD_DIM], dtype={acc_tl_dtype})\n"
        f"{qk_scale_line}"
        "    hi = tl.maximum(0, tl.minimum(kv_len, (pid_m + 1) * BR + (kv_len - q_len))) if CAUSAL else kv_len\n"
        "    for start_n in range(0, hi, BC):\n"
        "        offs_n = start_n + tl.arange(0, BC)\n"
        "        k_mask = (offs_n[:, None] < kv_len) & d_mask\n"
        "        k = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=k_mask, other=0.0)\n"
        "        v = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd, mask=k_mask, other=0.0)\n"
        f"        qk = tl.dot(q, tl.trans(k), out_dtype={acc_tl_dtype}{dot_prec}) * qk_scale\n"
        "        if CAUSAL:\n"
        "            causal_mask = (offs_m[:, None] + (kv_len - q_len)) >= offs_n[None, :]\n"
        "            qk = tl.where(causal_mask & (offs_n[None, :] < kv_len), qk, float('-inf'))\n"
        "        else:\n"
        "            qk = tl.where(offs_n[None, :] < kv_len, qk, float('-inf'))\n"
        "        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))\n"
        "        valid_row = m_ij > float('-inf')\n"
        "        safe_m_ij = tl.where(valid_row, m_ij, 0.0)\n"
        f"        p = tl.where(valid_row[:, None], {p_expr}, 0.0)\n"
        f"        alpha = tl.where(m_i > float('-inf'), {alpha_expr}, 0.0)\n"
        f"{acc_update}"
        "        l_i = l_i * alpha + tl.sum(p, axis=1)\n"
        "        m_i = m_ij\n"
        f"    out = tl.where(l_i[:, None] > 0.0, {out_expr}, 0.0)\n"
        "    tl.store(o_base + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od, out.to(o_ptr.dtype.element_ty), mask=q_mask)\n"
        f"    lse_val = tl.where(l_i > 0.0, {lse_expr}, float('-inf'))\n"
        "    tl.store(lse_ptr + pid_bh * q_len + offs_m, lse_val, mask=(offs_m < q_len))\n\n"
        "def launch_proofline_flash_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:\n"
        "    B, Hq, Q, D = q.shape\n"
        "    _, Hkv, KV, _ = k.shape\n"
        "    o = torch.empty_like(q)\n"
        "    lse = torch.empty((B * Hq, Q), device=q.device, dtype=torch.float32)\n"
        f"    grid = (triton.cdiv(Q, {br}), B * Hq)\n"
        "    proofline_flash_attn_kernel[grid](\n"
        "        q, k, v, o, lse, 1.0 / math.sqrt(D), Hq, Q, KV, max(1, Hq // Hkv),\n"
        "        q.stride(0), q.stride(1), q.stride(2), q.stride(3),\n"
        "        k.stride(0), k.stride(1), k.stride(2), k.stride(3),\n"
        "        v.stride(0), v.stride(1), v.stride(2), v.stride(3),\n"
        "        o.stride(0), o.stride(1), o.stride(2), o.stride(3),\n"
        f"        BR={br}, BC={bc}, D_ACTUAL={d_actual}, HEAD_DIM={hd}, CAUSAL={causal_flag},{sfu_arg} num_warps={nw}, num_stages={ns},\n"
        "    )\n"
        "    return o\n"
        f"{wrapper}"
    )
