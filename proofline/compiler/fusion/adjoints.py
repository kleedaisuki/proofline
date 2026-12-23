"""Native VJP requirements and user-facing reverse operator names."""

from __future__ import annotations

from typing import Any

from proofline._native import primals as native
from proofline.compiler.fusion.roles import _IMPURE_OPS, _RESAMPLE_UP_NAMES
from proofline.graph.autodiff_bounds import OpNode


def _op_needs_input_for_dw(nd: OpNode) -> bool:
    return native.needs_input(nd)


def _node_primary_out_bytes(nd: OpNode) -> float:
    return float(nd.attrs.get("primary_out_bytes", nd.attrs.get("out_bytes", 0.0)))


def _op_needs_param_for_dw(nd: OpNode) -> bool:
    return native.needs_parameter(nd)


def _op_required_operand_indices(
    nd: OpNode,
    *,
    need_dx: bool,
    need_dw: bool,
    output_already_materialized: bool = False,
) -> dict[str, Any]:
    return native.requirements(nd, need_dx, need_dw, output_already_materialized)


def _op_is_recomputable(nd: OpNode) -> bool:
    return native.recomputable(nd, nd.name.lower() in _IMPURE_OPS)


def _backward_adjoint_op_name(fwd_op: str | OpNode, *, is_dw: bool = False) -> str:
    """Map forward ATen op/node to its accurate reverse-mode adjoint operator name."""
    if isinstance(fwd_op, OpNode):
        nd_obj: OpNode | None = fwd_op
        op_str = fwd_op.name
    else:
        nd_obj = None
        op_str = str(fwd_op)
    nm = op_str.lower()
    if nm in (
        "fft_rfft2",
        "rfft2",
        "_fft_r2c",
        "fft_rfft",
        "rfft",
        "fft_rfftn",
        "rfftn",
    ):
        ndim = (
            int(nd_obj.attrs.get("fft_ndim", 1 if nm in ("fft_rfft", "rfft") else 2))
            if nd_obj is not None
            else (1 if nm in ("fft_rfft", "rfft") else 2)
        )
        return f"cuFFT_irfft{ndim}"
    if nm in (
        "fft_irfft2",
        "irfft2",
        "_fft_c2r",
        "fft_irfft",
        "irfft",
        "fft_irfftn",
        "irfftn",
    ):
        ndim = (
            int(nd_obj.attrs.get("fft_ndim", 1 if nm in ("fft_irfft", "irfft") else 2))
            if nd_obj is not None
            else (1 if nm in ("fft_irfft", "irfft") else 2)
        )
        return f"cuFFT_rfft{ndim}"
    if nm in ("_fft_c2c", "fft_fft", "fft_fft2", "fft_ifft", "fft_ifft2"):
        ndim = (
            int(nd_obj.attrs.get("fft_ndim", 2 if "2" in nm else 1))
            if nd_obj is not None
            else (2 if "2" in nm else 1)
        )
        is_fwd_c2c = (
            bool(nd_obj.attrs.get("fft_forward", "ifft" not in nm))
            if nd_obj is not None
            else ("ifft" not in nm)
        )
        return f"cuFFT_ifft{ndim}" if is_fwd_c2c else f"cuFFT_fft{ndim}"
    if "fft" in nm:
        return f"cuFFT_{nm}_bwd"
    if (
        nm == "mul"
        and nd_obj is not None
        and bool(nd_obj.attrs.get("is_complex", False))
    ):
        return "conj_mul_dW" if is_dw else "conj_mul_bwd(conj(W))"
    if "upsample" in nm or any(tok in nm for tok in _RESAMPLE_UP_NAMES):
        u_mode = (
            str(nd_obj.attrs.get("upsample_mode", "")) if nd_obj is not None else ""
        )
        if not u_mode:
            if "nearest_exact" in nm:
                u_mode = "nearest-exact"
            elif "nearest" in nm:
                u_mode = "nearest"
            elif "bicubic" in nm:
                u_mode = "bicubic"
            elif "trilinear" in nm:
                u_mode = "trilinear"
            elif "linear" in nm and "bilinear" not in nm:
                u_mode = "linear"
            else:
                u_mode = "bilinear"
        mode_map = {
            "nearest": "NearestUpBwd",
            "nearest-exact": "NearestExactUpBwd",
            "bilinear": "BilinearUpBwd",
            "bicubic": "BicubicUpBwd",
            "linear": "LinearUp1dBwd",
            "trilinear": "TrilinearUp3dBwd",
        }
        return mode_map.get(u_mode, "BilinearUpBwd")
    if "avg_pool" in nm:
        return "avg_pool2d_bwd"
    if "max_pool" in nm:
        return "max_pool2d_bwd"
    if "conv" in nm:
        if nd_obj is not None and not nd_obj.attrs.get("is_depthwise", False):
            return "Conv_dW" if is_dw else "Conv_dX"
        return "DWConv_dW" if is_dw else "DWConv_dX"
    if nm in ("linear", "addmm", "baddbmm", "mm", "bmm", "matmul"):
        return f"{op_str}_dW" if is_dw else f"{op_str}_dX"
    return f"{op_str}_dW" if is_dw else f"{op_str}_bwd"
