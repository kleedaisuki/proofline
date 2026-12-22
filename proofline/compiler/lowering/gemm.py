"""Gemm for fx_triton_codegen."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from typing import Any

from proofline._native.codegen import FxGemmLaunch, fx_gemm_launch
from proofline.compiler.forge.policy import TUNING, Tuning
from proofline.compiler.lowering.expressions import (
    _emit_cuda_graph_runner,
    _triton_pointwise_expr,
)
from proofline.config import current_config
from proofline.hardware.arch_specs import get_arch_capability
from proofline.hardware.devices import GPU


def _launch_cache() -> Callable[[int, int, int, str, GPU, bool], FxGemmLaunch]:
    # Repeated projections share an immutable native launch, scoped to this
    # configuration's ISA, search domain and code generation defaults.
    return lru_cache(maxsize=256)(_plan_gemm_tile)


def _choose_gemm_tile(
    m: int, n: int, k: int, dtype: str, dev: GPU, fp8_epilogue: bool
) -> FxGemmLaunch:
    try:
        hash(dev)
    except TypeError:
        return _plan_gemm_tile(m, n, k, dtype, dev, fp8_epilogue)
    return current_config().memoize(_launch_cache)(m, n, k, dtype, dev, fp8_epilogue)


def _plan_gemm_tile(
    m: int, n: int, k: int, dtype: str, dev: GPU, fp8_epilogue: bool
) -> FxGemmLaunch:
    from proofline._native.gemm_search import GemmPlanner
    from proofline.scheduling.defaults import INHERIT, ScheduleDefaults
    from proofline.scheduling.gemm_domain import prepare_gemm_planner

    policy: Tuning = TUNING["default"]
    default: FxGemmLaunch = FxGemmLaunch(*policy.fx_tile, policy.fx_warps, policy.fx_stages)
    max_regs: int = ScheduleDefaults().count("max_regs", INHERIT, "max_regs_per_thread")
    try:
        planner: GemmPlanner = prepare_gemm_planner(dev, dtype)
        return fx_gemm_launch(planner, m, n, k, max_regs, default, fp8_epilogue)
    except (ValueError, KeyError, OverflowError, TypeError):
        # A custom precision may have no schedule model. Keep the
        # configured fallback and the same FP8 scale ownership rule.
        return fx_gemm_launch(None, m, n, k, max_regs, default, fp8_epilogue)


def _emit_gemm_epilogue_kernel(
    group: Mapping[str, Any],
    kernel_id: str,
    dev: GPU,
    prec: Mapping[str, Any],
) -> dict[str, Any]:
    g = group["gemm"]
    ep_steps: Sequence[Mapping[str, Any]] = group["epilogue"]
    cap = get_arch_capability(dev)
    group_m: int = TUNING["default"].fx_group_m
    fp32_accum = bool(prec["fp32_accum"])
    allow_tf32 = prec["allow_tf32"]
    fast_sfu = bool(prec["fast_math_sfu"])
    fp8_ep = bool(prec["fuse_fp8_epilogue"])
    eff_dtype = str(prec["dtype"])
    qmode = str(prec["quant_mode"])

    tile: FxGemmLaunch = _choose_gemm_tile(g["m"], g["n"], g["k"], eff_dtype, dev, fp8_ep)
    acc_tl = "tl.float32" if fp32_accum else "tl.float16"
    dot_prec = ""
    if allow_tf32 is True:
        dot_prec = ", input_precision='tf32'"
    elif allow_tf32 is False:
        dot_prec = ", input_precision='ieee'"

    has_bias = g["bias_kind"] is not None
    # Deduplicate external epilogue tensor inputs
    ext_tensors: list[tuple[Any, str, str]] = []  # (fx_node, bcast_kind, param_name)
    ext_node_to_param: dict[Any, tuple[str, str]] = {}
    for st in ep_steps:
        en = st["ext_node"]
        if en is not None and en not in ext_node_to_param:
            pname = f"ep{len(ext_tensors)}"
            ext_tensors.append((en, st["ext_bcast"], pname))
            ext_node_to_param[en] = (pname, st["ext_bcast"])

    # Build kernel signature
    sig_ptrs = ["a_ptr", "b_ptr"]
    if has_bias:
        sig_ptrs.append("bias_ptr")
    for _, _, pname in ext_tensors:
        sig_ptrs.append(f"{pname}_ptr")
    sig_ptrs.append("c_ptr")
    if fp8_ep:
        sig_ptrs.append("scale_ptr")

    sig_strides = ["stride_am", "stride_ak", "stride_bk", "stride_bn", "stride_cm", "stride_cn"]
    if fp8_ep:
        sig_strides.extend(["stride_sm", "stride_sn"])
    for _, bcast, pname in ext_tensors:
        if bcast == "same":
            sig_strides.extend([f"stride_{pname}_m", f"stride_{pname}_n"])

    ep_names = [st["desc"]["op"] for st in ep_steps]
    if fp8_ep:
        ep_names.append("fp8_quant_1x128")

    # Build epilogue body in registers
    ep_body: list[str] = []
    if has_bias:
        ep_body.append("    bias_val = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)")
        ep_body.append("    acc = acc.to(tl.float32) + bias_val[None, :]")
    elif ep_steps or fp8_ep:
        if not fp32_accum:
            ep_body.append("    acc = acc.to(tl.float32)")

    loaded_ext: set[str] = set()
    for st in ep_steps:
        en = st["ext_node"]
        ext_var = None
        if en is not None:
            pname, bcast = ext_node_to_param[en]
            ext_var = f"v_{pname}"
            if pname not in loaded_ext:
                loaded_ext.add(pname)
                if bcast == "same":
                    ep_body.append(
                        f"    {ext_var} = tl.load({pname}_ptr + offs_m[:, None] * stride_{pname}_m "
                        f"+ offs_n[None, :] * stride_{pname}_n, mask=c_mask, other=0.0).to(tl.float32)"
                    )
                elif bcast == "last_dim":
                    ep_body.append(
                        f"    {ext_var} = tl.load({pname}_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)[None, :]"
                    )
                elif bcast == "row":
                    ep_body.append(
                        f"    {ext_var} = tl.load({pname}_ptr + offs_m, mask=m_mask, other=0.0).to(tl.float32)[:, None]"
                    )
                else:
                    ep_body.append(f"    {ext_var} = tl.load({pname}_ptr).to(tl.float32)")

        desc = st["desc"]
        if desc["kind"] == "binary":
            if st["cur_side"] == "both":
                expr = _triton_pointwise_expr(desc, "acc", "acc", fast_math_sfu=fast_sfu)
            elif st["cur_side"] == "lhs":
                rhs_e = ext_var if ext_var is not None else repr(float(st["scalar_val"]))
                expr = _triton_pointwise_expr(desc, "acc", rhs_e, fast_math_sfu=fast_sfu)
            else:
                lhs_e = ext_var if ext_var is not None else repr(float(st["scalar_val"]))
                expr = _triton_pointwise_expr(desc, lhs_e, "acc", fast_math_sfu=fast_sfu)
        else:
            expr = _triton_pointwise_expr(desc, "acc", fast_math_sfu=fast_sfu)
        ep_body.append(f"    acc = {expr}  # fused {desc['op']}")

    # Store block (standard vs fused blockwise 1x128 FP8 scale+clamp+cast)
    store_lines: list[str] = []
    if fp8_ep:
        store_lines.extend(
            [
                "    # Fused blockwise 1x128 FP8 E4M3 quantization epilogue (scale + clamp + cast in registers)",
                "    acc_f32 = acc.to(tl.float32)",
                "    tile_amax = tl.maximum(tl.max(tl.where(c_mask, tl.abs(acc_f32), 0.0), axis=1, keep_dims=True), 1e-12)",
                "    fp8_scale = tile_amax / 448.0",
                "    acc_fp8 = tl.clamp(acc_f32 / fp8_scale, -448.0, 448.0).to(tl.float8e4nv)",
                "    tl.store(c_ptrs, acc_fp8, mask=c_mask)",
                "    scale_mask = m_mask & (pid_n < tl.cdiv(N, BLOCK_N))",
                "    tl.store(scale_ptr + offs_m * stride_sm + pid_n * stride_sn, tl.reshape(fp8_scale, (BLOCK_M,)), mask=scale_mask)",
            ]
        )
    else:
        store_lines.append("    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=c_mask)")

    kfn = f"{kernel_id}_kernel"
    lfn = f"launch_{kernel_id}"
    runner_cls = f"{kernel_id.title().replace('_', '')}GraphRunner"

    # Launcher signature
    l_args = ["a: torch.Tensor", "b: torch.Tensor"]
    if has_bias:
        l_args.append("bias: torch.Tensor")
    for _, _, pname in ext_tensors:
        l_args.append(f"{pname}: torch.Tensor")
    if fp8_ep:
        l_args.append("return_fp8: bool = False")

    # Launcher body
    l_body: list[str] = [
        "    orig_batch = a.shape[:-1]",
        "    K = a.shape[-1]",
        "    a_2d = a.reshape(-1, K).contiguous()",
        "    M = a_2d.shape[0]",
    ]
    if g["transpose_b"]:
        l_body.extend(
            [
                "    N = b.shape[0]",
                "    b_contig = b.contiguous()",
                "    stride_bk, stride_bn = b_contig.stride(1), b_contig.stride(0)",
            ]
        )
    else:
        l_body.extend(
            [
                "    N = b.shape[1]",
                "    b_contig = b.contiguous()",
                "    stride_bk, stride_bn = b_contig.stride(0), b_contig.stride(1)",
            ]
        )
    if has_bias:
        l_body.append("    bias_c = bias.contiguous()")

    call_args = ["a_2d", "b_contig"]
    if has_bias:
        call_args.append("bias_c")
    extra_stride_args: list[str] = []
    for _, bcast, pname in ext_tensors:
        if bcast == "same":
            l_body.append(f"    {pname}_c = {pname}.reshape(M, N).contiguous()")
            extra_stride_args.extend([f"{pname}_c.stride(0)", f"{pname}_c.stride(1)"])
        elif bcast == "last_dim":
            l_body.append(f"    {pname}_c = {pname}.reshape(N).contiguous()")
        elif bcast == "row":
            l_body.append(f"    {pname}_c = {pname}.reshape(M).contiguous()")
        else:
            l_body.append(f"    {pname}_c = {pname}.reshape(1).contiguous()")
        call_args.append(f"{pname}_c")

    if fp8_ep:
        l_body.extend(
            [
                "    c_fp8 = torch.empty((M, N), device=a.device, dtype=torch.float8_e4m3fn)",
                f"    n_scale_cols = triton.cdiv(N, {tile.n})",
                "    scales = torch.empty((M, n_scale_cols), device=a.device, dtype=torch.float32)",
            ]
        )
        call_args.extend(["c_fp8", "scales"])
        stride_call = [
            "a_2d.stride(0)",
            "a_2d.stride(1)",
            "stride_bk",
            "stride_bn",
            "c_fp8.stride(0)",
            "c_fp8.stride(1)",
            "scales.stride(0)",
            "scales.stride(1)",
            *extra_stride_args,
        ]
    else:
        l_body.append("    c = torch.empty((M, N), device=a.device, dtype=a.dtype)")
        call_args.append("c")
        stride_call = [
            "a_2d.stride(0)",
            "a_2d.stride(1)",
            "stride_bk",
            "stride_bn",
            "c.stride(0)",
            "c.stride(1)",
            *extra_stride_args,
        ]

    l_body.extend(
        [
            f"    grid = (triton.cdiv(M, {tile.m}) * triton.cdiv(N, {tile.n}),)",
            f"    {kfn}[grid](",
            f"        {', '.join(call_args)},",
            "        M, N, K,",
            f"        {', '.join(stride_call)},",
            f"        BLOCK_M={tile.m}, BLOCK_N={tile.n}, BLOCK_K={tile.k}, GROUP_M={group_m},",
            f"        num_warps={tile.warps}, num_stages={tile.stages},",
            "    )",
        ]
    )
    if fp8_ep:
        l_body.extend(
            [
                "    if return_fp8:",
                "        return c_fp8.reshape(*orig_batch, N), scales.reshape(*orig_batch, n_scale_cols)",
                f"    scale_exp = scales.repeat_interleave({tile.n}, dim=1)[:, :N]",
                "    return (c_fp8.to(torch.float32) * scale_exp).to(a.dtype).reshape(*orig_batch, N)",
            ]
        )
    else:
        l_body.append("    return c.reshape(*orig_batch, N)")

    quant_comment = f"    # quant_mode={qmode} | arch={cap.arch} | dtype={eff_dtype} | fp32_accum={fp32_accum} | allow_tf32={allow_tf32}"
    kernel_body_str = (
        f"@triton.jit\n"
        f"def {kfn}(\n"
        f"    {', '.join(sig_ptrs)},\n"
        f"    M, N, K,\n"
        f"    {', '.join(sig_strides)},\n"
        f"    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,\n"
        f"):\n"
        f"{quant_comment}\n"
        "    pid = tl.program_id(0)\n"
        "    num_pid_m = tl.cdiv(M, BLOCK_M)\n"
        "    num_pid_n = tl.cdiv(N, BLOCK_N)\n"
        "    num_pid_in_group = GROUP_M * num_pid_n\n"
        "    group_id = pid // num_pid_in_group\n"
        "    first_pid_m = group_id * GROUP_M\n"
        "    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)\n"
        "    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)\n"
        "    pid_n = (pid % num_pid_in_group) // group_size_m\n"
        "    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)\n"
        "    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)\n"
        "    offs_k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K)\n"
        "    m_mask = offs_m < M\n"
        "    n_mask = offs_n < N\n"
        "    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak\n"
        "    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn\n"
        f"    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype={acc_tl})\n"
        "    for kt in range(0, tl.cdiv(K, BLOCK_K)):\n"
        "        k_mask = (kt * BLOCK_K + offs_k) < K\n"
        "        a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)\n"
        "        b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)\n"
        f"        acc = tl.dot(a, b, acc=acc, out_dtype={acc_tl}{dot_prec})\n"
        "        a_ptrs += BLOCK_K * stride_ak\n"
        "        b_ptrs += BLOCK_K * stride_bk\n"
        "    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn\n"
        "    c_mask = m_mask[:, None] & n_mask[None, :]\n"
        + ("\n".join(ep_body) + "\n" if ep_body else "")
        + "\n".join(store_lines)
        + "\n"
    )

    launcher_str = f"def {lfn}({', '.join(l_args)}):\n" + "\n".join(l_body) + "\n"
    header = (
        f'"""Proofline FX->Triton Fused GEMM+Epilogue ({kernel_id} | {g["m"]}x{g["n"]}x{g["k"]} | '
        f'arch={cap.arch} | dtype={eff_dtype} | quant={qmode} | epilogue={ep_names})."""\n'
        "import torch\n"
        "import triton\n"
        "import triton.language as tl\n\n"
    )
    standalone_code = header + kernel_body_str + "\n" + launcher_str + "\n" + _emit_cuda_graph_runner(runner_cls)
    return {
        "standalone_code": standalone_code,
        "kernel_and_launcher_code": kernel_body_str + "\n" + launcher_str,
        "launcher_name": lfn,
        "ext_tensors": ext_tensors,
        "has_bias": has_bias,
        "fp8_epilogue": fp8_ep,
    }
