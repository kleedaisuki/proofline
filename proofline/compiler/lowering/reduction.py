"""Reduction for fx_triton_codegen."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from proofline.compiler.lowering.expressions import _triton_pointwise_expr
from proofline.compiler.lowering.types import _next_pow2
from proofline.hardware.arch_specs import get_arch_capability
from proofline.hardware.devices import GPU


def _emit_rowwise_reduction_kernel(
    group: Mapping[str, Any],
    kernel_id: str,
    dev: GPU,
    prec: Mapping[str, Any],
) -> dict[str, Any]:
    r = group["reduction"]
    red_kind = str(r["red_kind"])
    hidden_dim = int(r["hidden_dim"])
    eps_val = float(r["eps"])
    has_res = group["residual_node"] is not None
    save_res = bool(group["save_residual"])
    has_w = r["weight_kind"] is not None
    has_b = r["bias_kind"] is not None
    ep_steps: Sequence[Mapping[str, Any]] = group["epilogue"]
    cap = get_arch_capability(dev)
    fast_sfu = bool(prec["fast_math_sfu"])
    eff_dtype = str(prec["dtype"])

    block_n = min(4096, max(16, _next_pow2(hidden_dim)))
    num_warps = 4 if block_n <= 1024 else 8

    ext_tensors: list[tuple[Any, str, str]] = []
    ext_node_to_param: dict[Any, tuple[str, str]] = {}
    for st in ep_steps:
        en = st["ext_node"]
        if en is not None and en not in ext_node_to_param:
            pname = f"ep{len(ext_tensors)}"
            ext_tensors.append((en, st["ext_bcast"], pname))
            ext_node_to_param[en] = (pname, st["ext_bcast"])

    sig_ptrs = ["x_ptr"]
    if has_res:
        sig_ptrs.append("res_ptr")
    if has_w:
        sig_ptrs.append("w_ptr")
    if has_b:
        sig_ptrs.append("b_ptr")
    for _, _, pname in ext_tensors:
        sig_ptrs.append(f"{pname}_ptr")
    sig_ptrs.append("y_ptr")
    if save_res:
        sig_ptrs.append("res_out_ptr")

    sig_strides = ["stride_x"]
    if has_res:
        sig_strides.append("stride_res")
    sig_strides.append("stride_y")
    if save_res:
        sig_strides.append("stride_res_out")
    for _, bcast, pname in ext_tensors:
        if bcast == "same":
            sig_strides.append(f"stride_{pname}")

    def _rsqrt_expr(arg: str) -> str:
        return f"tl.extra.cuda.libdevice.rsqrt({arg})" if fast_sfu else f"1.0 / tl.sqrt({arg})"

    def _exp_expr(arg: str) -> str:
        return f"tl.math.exp2(({arg}) * 1.4426950408889634)" if fast_sfu else f"tl.exp({arg})"

    def _emit_post_epilogue(indent: str, col_expr: str) -> list[str]:
        lines: list[str] = []
        loaded: set[str] = set()
        for st in ep_steps:
            en = st["ext_node"]
            ext_var = None
            if en is not None:
                pname, bcast = ext_node_to_param[en]
                ext_var = f"v_{pname}"
                if pname not in loaded:
                    loaded.add(pname)
                    if bcast == "same":
                        lines.append(
                            f"{indent}{ext_var} = tl.load({pname}_ptr + row * stride_{pname} + {col_expr}, mask=mask, other=0.0).to(tl.float32)"
                        )
                    elif bcast == "last_dim":
                        lines.append(
                            f"{indent}{ext_var} = tl.load({pname}_ptr + {col_expr}, mask=mask, other=0.0).to(tl.float32)"
                        )
                    elif bcast == "row":
                        lines.append(f"{indent}{ext_var} = tl.load({pname}_ptr + row).to(tl.float32)")
                    else:
                        lines.append(f"{indent}{ext_var} = tl.load({pname}_ptr).to(tl.float32)")
            desc = st["desc"]
            if desc["kind"] == "binary":
                if st["cur_side"] == "both":
                    ex = _triton_pointwise_expr(desc, "y", "y", fast_math_sfu=fast_sfu)
                elif st["cur_side"] == "lhs":
                    re_ = ext_var if ext_var is not None else repr(float(st["scalar_val"]))
                    ex = _triton_pointwise_expr(desc, "y", re_, fast_math_sfu=fast_sfu)
                else:
                    le_ = ext_var if ext_var is not None else repr(float(st["scalar_val"]))
                    ex = _triton_pointwise_expr(desc, le_, "y", fast_math_sfu=fast_sfu)
            else:
                ex = _triton_pointwise_expr(desc, "y", fast_math_sfu=fast_sfu)
            lines.append(f"{indent}y = {ex}  # fused {desc['op']}")
        return lines

    # Single-pass (N <= BLOCK_N) + Two-pass tiled (N > BLOCK_N) body
    body: list[str] = [
        f"    # reduction={red_kind} | residual={has_res} (save={save_res}) | fast_math_sfu={fast_sfu} | arch={cap.arch} | dtype={eff_dtype}",
        "    row = tl.program_id(0)",
        "    if N <= BLOCK_N:",
        "        cols = tl.arange(0, BLOCK_N)",
        "        mask = cols < N",
    ]

    if red_kind == "softmax":
        if has_res:
            body.append("        x_raw = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)")
            body.append("        r_raw = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)")
            body.append("        u = x_raw + r_raw")
            if save_res:
                body.append("        tl.store(res_out_ptr + row * stride_res_out + cols, u.to(res_out_ptr.dtype.element_ty), mask=mask)")
            body.append("        x = tl.where(mask, u, float('-inf'))")
        else:
            body.append("        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=float('-inf')).to(tl.float32)")
        body.append("        m_i = tl.max(x, axis=0)")
        body.append(f"        e_i = tl.where(mask, {_exp_expr('x - m_i')}, 0.0)")
        body.append("        y = e_i / tl.maximum(tl.sum(e_i, axis=0), 1e-12)")
        body.extend(_emit_post_epilogue("        ", "cols"))
        body.append("        tl.store(y_ptr + row * stride_y + cols, y.to(y_ptr.dtype.element_ty), mask=mask)")
        body.append("    else:")
        body.append("        m_i = float('-inf')")
        body.append("        l_i = 0.0")
        body.append("        for col0 in range(0, N, BLOCK_N):")
        body.append("            cols = col0 + tl.arange(0, BLOCK_N)")
        body.append("            mask = cols < N")
        if has_res:
            body.append("            u = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32) + tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)")
            if save_res:
                body.append("            tl.store(res_out_ptr + row * stride_res_out + cols, u.to(res_out_ptr.dtype.element_ty), mask=mask)")
            body.append("            x = tl.where(mask, u, float('-inf'))")
        else:
            body.append("            x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=float('-inf')).to(tl.float32)")
        body.append("            m_new = tl.maximum(m_i, tl.max(x, axis=0))")
        body.append("            valid_m = m_new > float('-inf')")
        body.append("            safe_m_new = tl.where(valid_m, m_new, 0.0)")
        body.append(f"            alpha_m = tl.where(m_i > float('-inf'), {_exp_expr('m_i - safe_m_new')}, 0.0)")
        body.append(f"            l_i = l_i * alpha_m + tl.sum(tl.where(mask & valid_m, {_exp_expr('x - safe_m_new')}, 0.0), axis=0)")
        body.append("            m_i = m_new")
        body.append("        inv_l = 1.0 / tl.maximum(l_i, 1e-12)")
        body.append("        for col0 in range(0, N, BLOCK_N):")
        body.append("            cols = col0 + tl.arange(0, BLOCK_N)")
        body.append("            mask = cols < N")
        if has_res:
            body.append("            u = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32) + tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)")
            body.append("            x = tl.where(mask, u, float('-inf'))")
        else:
            body.append("            x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=float('-inf')).to(tl.float32)")
        body.append(f"            y = tl.where(mask, {_exp_expr('x - m_i')} * inv_l, 0.0)")
        body.extend(_emit_post_epilogue("            ", "cols"))
        body.append("            tl.store(y_ptr + row * stride_y + cols, y.to(y_ptr.dtype.element_ty), mask=mask)")
    else:
        # RMSNorm or LayerNorm
        body.append("        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)")
        if has_res:
            body.append("        r = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)")
            body.append("        x = x + r")
            if save_res:
                body.append("        tl.store(res_out_ptr + row * stride_res_out + cols, x.to(res_out_ptr.dtype.element_ty), mask=mask)")
        if red_kind == "rmsnorm":
            body.append("        ms = tl.sum(x * x, axis=0) / float(N)")
            body.append(f"        rstd = {_rsqrt_expr('ms + eps')}")
            body.append("        y = x * rstd")
        else:
            body.append("        mean = tl.sum(x, axis=0) / float(N)")
            body.append("        diff = tl.where(mask, x - mean, 0.0)")
            body.append("        var = tl.sum(diff * diff, axis=0) / float(N)")
            body.append(f"        rstd = {_rsqrt_expr('var + eps')}")
            body.append("        y = (x - mean) * rstd")
        if has_w:
            body.append("        w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)")
            body.append("        y = y * w")
        if has_b:
            body.append("        b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)")
            body.append("        y = y + b")
        body.extend(_emit_post_epilogue("        ", "cols"))
        body.append("        tl.store(y_ptr + row * stride_y + cols, y.to(y_ptr.dtype.element_ty), mask=mask)")

        # Two-pass tiled fallback for N > BLOCK_N
        body.append("    else:")
        if red_kind == "rmsnorm":
            body.append("        ss = 0.0")
            body.append("        for col0 in range(0, N, BLOCK_N):")
            body.append("            cols = col0 + tl.arange(0, BLOCK_N)")
            body.append("            mask = cols < N")
            body.append("            x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)")
            if has_res:
                body.append("            x = x + tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)")
                if save_res:
                    body.append("            tl.store(res_out_ptr + row * stride_res_out + cols, x.to(res_out_ptr.dtype.element_ty), mask=mask)")
            body.append("            ss += tl.sum(x * x, axis=0)")
            body.append(f"        rstd = {_rsqrt_expr('ss / float(N) + eps')}")
        else:
            body.append("        s1 = 0.0")
            body.append("        s2 = 0.0")
            body.append("        for col0 in range(0, N, BLOCK_N):")
            body.append("            cols = col0 + tl.arange(0, BLOCK_N)")
            body.append("            mask = cols < N")
            body.append("            x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)")
            if has_res:
                body.append("            x = x + tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)")
                if save_res:
                    body.append("            tl.store(res_out_ptr + row * stride_res_out + cols, x.to(res_out_ptr.dtype.element_ty), mask=mask)")
            body.append("            s1 += tl.sum(x, axis=0)")
            body.append("            s2 += tl.sum(x * x, axis=0)")
            body.append("        mean = s1 / float(N)")
            body.append("        var = tl.maximum(0.0, s2 / float(N) - mean * mean)")
            body.append(f"        rstd = {_rsqrt_expr('var + eps')}")

        body.append("        for col0 in range(0, N, BLOCK_N):")
        body.append("            cols = col0 + tl.arange(0, BLOCK_N)")
        body.append("            mask = cols < N")
        body.append("            x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)")
        if has_res:
            body.append("            x = x + tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)")
        body.append("            y = x * rstd" if red_kind == "rmsnorm" else "            y = (x - mean) * rstd")
        if has_w:
            body.append("            y = y * tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)")
        if has_b:
            body.append("            y = y + tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)")
        body.extend(_emit_post_epilogue("            ", "cols"))
        body.append("            tl.store(y_ptr + row * stride_y + cols, y.to(y_ptr.dtype.element_ty), mask=mask)")

    kfn = f"{kernel_id}_kernel"
    lfn = f"launch_{kernel_id}"
    eps_param = ", eps" if red_kind != "softmax" else ""
    kernel_str = (
        f"@triton.jit\n"
        f"def {kfn}(\n"
        f"    {', '.join(sig_ptrs)},\n"
        f"    {', '.join(sig_strides)}, N{eps_param},\n"
        f"    BLOCK_N: tl.constexpr,\n"
        f"):\n"
        + "\n".join(body)
        + "\n"
    )

    # Launcher
    l_args = ["x: torch.Tensor"]
    if has_res:
        l_args.append("residual: torch.Tensor")
    if has_w:
        l_args.append("weight: torch.Tensor")
    if has_b:
        l_args.append("bias: torch.Tensor")
    for _, _, pname in ext_tensors:
        l_args.append(f"{pname}: torch.Tensor")
    if red_kind != "softmax":
        l_args.append(f"eps: float = {eps_val!r}")

    l_body = [
        "    orig_shape = x.shape",
        "    N = orig_shape[-1]",
        "    x_2d = x.reshape(-1, N).contiguous()",
        "    rows = x_2d.shape[0]",
        "    y = torch.empty_like(x_2d)",
    ]
    call_ptrs = ["x_2d"]
    call_strides = ["x_2d.stride(0)"]
    if has_res:
        l_body.append("    res_2d = residual.reshape(rows, N).contiguous()")
        call_ptrs.append("res_2d")
        call_strides.append("res_2d.stride(0)")
    if has_w:
        l_body.append("    w_c = weight.reshape(N).contiguous()")
        call_ptrs.append("w_c")
    if has_b:
        l_body.append("    b_c = bias.reshape(N).contiguous()")
        call_ptrs.append("b_c")
    extra_s: list[str] = []
    for _, bcast, pname in ext_tensors:
        if bcast == "same":
            l_body.append(f"    {pname}_c = {pname}.reshape(rows, N).contiguous()")
            extra_s.append(f"{pname}_c.stride(0)")
        elif bcast == "last_dim":
            l_body.append(f"    {pname}_c = {pname}.reshape(N).contiguous()")
        elif bcast == "row":
            l_body.append(f"    {pname}_c = {pname}.reshape(rows).contiguous()")
        else:
            l_body.append(f"    {pname}_c = {pname}.reshape(1).contiguous()")
        call_ptrs.append(f"{pname}_c")
    call_ptrs.append("y")
    call_strides.append("y.stride(0)")
    if save_res:
        l_body.append("    res_out = torch.empty_like(x_2d)")
        call_ptrs.append("res_out")
        call_strides.append("res_out.stride(0)")
    call_strides.extend(extra_s)
    eps_call = ", eps" if red_kind != "softmax" else ""
    l_body.extend(
        [
            f"    {kfn}[(rows,)](",
            f"        {', '.join(call_ptrs)},",
            f"        {', '.join(call_strides)}, N{eps_call},",
            f"        BLOCK_N={block_n}, num_warps={num_warps},",
            "    )",
        ]
    )
    if save_res:
        l_body.append("    return y.reshape(orig_shape), res_out.reshape(orig_shape)")
    else:
        l_body.append("    return y.reshape(orig_shape)")

    launcher_str = f"def {lfn}({', '.join(l_args)}):\n" + "\n".join(l_body) + "\n"
    header = (
        f'"""Proofline FX->Triton Fused Rowwise Reduction ({kernel_id} | {red_kind} | '
        f'N={hidden_dim} | residual={has_res} | fast_math_sfu={fast_sfu} | arch={cap.arch})."""\n'
        "import torch\n"
        "import triton\n"
        "import triton.language as tl\n\n"
    )
    return {
        "standalone_code": header + kernel_str + "\n" + launcher_str,
        "kernel_and_launcher_code": kernel_str + "\n" + launcher_str,
        "launcher_name": lfn,
        "ext_tensors": ext_tensors,
        "has_res": has_res,
        "save_res": save_res,
        "has_w": has_w,
        "has_b": has_b,
    }
