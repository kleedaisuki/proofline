"""Fusion planning: adjoints."""
from __future__ import annotations

import math
from typing import Any, Sequence

from proofline.compiler.fusion.roles import (
    _IMPURE_OPS,
    _NORM_TOKENS,
    _RESAMPLE_UP_NAMES,
    _is_fft_op,
)
from proofline.graph.autodiff_bounds import (
    OpNode,
)

_PURE_LINEAR_DX_OPS = frozenset({
    "fft", "ifft", "rfft", "irfft", "fft2", "ifft2", "rfft2", "irfft2",
    "fftn", "ifftn", "rfftn", "irfftn",
    "fft_fft", "fft_ifft", "fft_rfft", "fft_irfft",
    "fft_fft2", "fft_ifft2", "fft_rfft2", "fft_irfft2",
    "fft_fftn", "fft_ifftn", "fft_rfftn", "fft_irfftn",
    "_fft_r2c", "_fft_c2r", "_fft_c2c",
    "upsample_bilinear2d", "upsample_nearest2d", "upsample_bicubic2d",
    "upsample_linear1d", "upsample_trilinear3d", "interpolate",
    "avg_pool2d", "avg_pool1d", "adaptive_avg_pool2d",
    "add", "sub", "rsub", "neg", "sum", "mean",
    "cat", "stack", "flip", "roll", "repeat", "repeat_interleave",
    "constant_pad_nd", "reflection_pad1d", "reflection_pad2d", "reflection_pad3d",
    "replication_pad1d", "replication_pad2d", "replication_pad3d",
    "clone", "contiguous", "to", "_to_copy", "type_as",
})

_OUTPUT_SUFFICIENT_OPS = frozenset({
    "sigmoid", "tanh", "relu", "softmax", "_softmax", "_safe_softmax", "_log_softmax",
})


def _op_needs_input_for_dw(nd: OpNode) -> bool:
    """Return True iff computing `dW` for `nd` requires the forward input activation `X`."""
    if not nd.requires_grad_param:
        return False
    nm = nd.name.lower()
    if nm in ("add", "sub", "rsub", "neg") or nm in _PURE_LINEAR_DX_OPS or _is_fft_op(nd):
        return False
    if nd.kind == "gemm" or nm in ("linear", "addmm", "baddbmm", "mm", "bmm", "matmul"):
        if "weight_requires_grad" in nd.attrs:
            return bool(nd.attrs["weight_requires_grad"])
        if nd.W_bwd_dw <= 0.0:
            return False
        k_dim = int(nd.attrs.get("k", 1) or 1)
        m_dim = int(nd.attrs.get("m", 1) or 1)
        n_dim = int(nd.attrs.get("n", 1) or 1)
        b_dim = int(nd.attrs.get("batch", 1) or 1)
        if k_dim >= 2 and nd.W_bwd_dw < 1.5 * float(b_dim * m_dim * n_dim * k_dim):
            return False
        return True
    if nd.kind == "conv" or "conv" in nm:
        if "weight_requires_grad" in nd.attrs:
            return bool(nd.attrs["weight_requires_grad"])
        return nd.W_bwd_dw > 0.0
    if any(tok in nm for tok in _NORM_TOKENS):
        return True
    # Any non-linear / multiplicative / power op with a trainable parameter needs primal activation regardless of FLOP counter!
    return True


def _node_primary_out_bytes(nd: OpNode) -> float:
    """Return byte size of the primary output tensor `t{nd.id}` (excluding auxiliary dropout masks / BN save stats)."""
    return float(nd.attrs.get("primary_out_bytes", nd.attrs.get("out_bytes", 0.0)))


def _op_needs_param_for_dw(nd: OpNode) -> bool:
    """Return True iff computing `dW` for `nd` requires reading the parameter primal `W` itself (e.g. `pow(x, p)`)."""
    nm = nd.name.lower()
    if nm == "pow":
        return True
    if nm in ("exp", "exp2", "sin", "cos", "tan", "tanh", "sigmoid", "gelu", "silu", "div", "true_divide"):
        return bool(nd.requires_grad_param)
    return False


def _op_required_operand_indices(
    nd: OpNode,
    *,
    need_dx: bool,
    need_dw: bool,
    output_already_materialized: bool = False,
) -> dict[str, Any]:
    """Return exact operand indices (activations + module buffer primals) and auxiliary mandatory saves for backward."""
    nm = nd.name.lower()
    in_parents = nd.attrs.get("input_parents") or ()
    n_in = len(in_parents)
    op_cg = nd.attrs.get("operand_carries_grad") or ()
    op_is_p = nd.attrs.get("operand_is_param") or ()
    op_is_buf = nd.attrs.get("operand_is_buffer") or ()
    op_is_diff = nd.attrs.get("operand_is_diff_dtype") or ()

    def _cg(i: int) -> bool:
        return bool(op_cg[i]) if i < len(op_cg) else bool(need_dx or need_dw)

    def _is_p(i: int) -> bool:
        return bool(op_is_p[i]) if i < len(op_is_p) else False

    def _is_buf(i: int) -> bool:
        return bool(op_is_buf[i]) if i < len(op_is_buf) else False

    def _is_act(i: int) -> bool:
        return (0 <= i < n_in) and (not _is_p(i)) and (not _is_buf(i))

    def _is_nonparam(i: int) -> bool:
        return (0 <= i < n_in) and (not _is_p(i))

    def _want_grad(i: int) -> bool:
        if not _cg(i):
            return False
        if need_dx and need_dw:
            return True
        if need_dx:
            return (not _is_p(i)) and (not _is_buf(i))
        return _is_p(i)

    save_idxs: set[int] = set()
    buf_idxs: set[int] = set()
    extra_mandatory: list[tuple[str, Sequence[int], float, str]] = []

    def _mark_primal(i: int) -> None:
        if _is_act(i):
            save_idxs.add(i)
        elif _is_nonparam(i) and _is_buf(i):
            buf_idxs.add(i)

    if not need_dx and not need_dw:
        return {
            "save_operand_indices": save_idxs,
            "buffer_primal_indices": buf_idxs,
            "use_output_primal": False,
            "extra_mandatory_saves": extra_mandatory,
        }

    if nm in ("native_dropout", "_fused_dropout"):
        dp = float(nd.attrs.get("dropout_p", 0.0) or 0.0)
        dtr = bool(nd.attrs.get("dropout_train", True))
        if dp > 0.0 and dtr:
            m_sh = nd.attrs.get("dropout_mask_shape") or nd.attrs.get("out_shape") or ()
            m_b = float(nd.attrs.get("dropout_mask_bytes", 0.0) or 0.0)
            if m_b <= 0.0 and m_sh:
                m_b = float(math.prod(int(s) for s in m_sh))
            extra_mandatory.append(
                (f"t{nd.id}_mask", m_sh, m_b, "mandatory boolean dropout mask for exact backward replay")
            )
        return {
            "save_operand_indices": save_idxs,
            "buffer_primal_indices": buf_idxs,
            "use_output_primal": False,
            "extra_mandatory_saves": extra_mandatory,
        }

    if nm == "native_batch_norm":
        bn_tr = bool(nd.attrs.get("bn_training", True))
        if bn_tr:
            _mark_primal(0)
            st_sh = nd.attrs.get("bn_stats_shape") or ()
            st_b = float(nd.attrs.get("bn_save_stats_bytes", 0.0) or 0.0)
            if st_b <= 0.0:
                osh_bn = nd.attrs.get("out_shape") or ()
                c_bn = int(osh_bn[1]) if len(osh_bn) >= 2 else 1
                st_sh = (c_bn,)
                st_b = float(2 * c_bn * 4)
            extra_mandatory.append(
                (f"t{nd.id}_bn_stats", st_sh, st_b, "mandatory training BatchNorm saved (mean, invstd) stats")
            )
        elif need_dw and bool(nd.attrs.get("bn_weight_requires_grad", True)):
            _mark_primal(0)
    elif nm in ("index_select", "gather", "take", "embedding"):
        # Needs integer index operand(s) saved (whether dynamic activation or registered buffer!)
        for i in range(n_in):
            if _is_nonparam(i) and (i < len(op_is_diff) and not op_is_diff[i]):
                _mark_primal(i)
        if not save_idxs and not buf_idxs and n_in >= 2 and _is_nonparam(1):
            _mark_primal(1)
    elif nm in _PURE_LINEAR_DX_OPS or _is_fft_op(nd):
        pass
    elif nm == "where":
        _mark_primal(0)
    elif nm in ("masked_fill", "masked_fill_"):
        _mark_primal(1)
    elif nm in ("div", "true_divide"):
        n_tin = int(nd.attrs.get("n_tensor_inputs", n_in) or n_in)
        if n_tin <= 1:
            if nd.attrs.get("pos_scalar_idx") == 0 and _want_grad(0):
                _mark_primal(0)
        else:
            ctp = nd.attrs.get("const_tensor_pos")
            if ctp == 1:
                pass
            elif ctp == 0:
                if _want_grad(1):
                    _mark_primal(1)
            else:
                if _want_grad(0):
                    _mark_primal(1)
                if _want_grad(1):
                    _mark_primal(0)
                    _mark_primal(1)
    elif nm == "mul":
        n_tin = int(nd.attrs.get("n_tensor_inputs", n_in) or n_in)
        if n_tin >= 2 and nd.attrs.get("const_tensor_pos") is None:
            if _want_grad(0):
                _mark_primal(1)
            if _want_grad(1):
                _mark_primal(0)
    elif nm == "pow":
        n_tin = int(nd.attrs.get("n_tensor_inputs", n_in) or n_in)
        if n_tin <= 1:
            sc_args = nd.attrs.get("scalar_args") or ()
            exp_val = sc_args[0] if sc_args else None
            if exp_val not in (0, 1, 0.0, 1.0) and _want_grad(0):
                _mark_primal(0)
        elif _want_grad(0) or _want_grad(1):
            _mark_primal(0)
            _mark_primal(1)
    elif nd.kind == "gemm" or nm in ("linear", "addmm", "baddbmm", "mm", "bmm", "matmul"):
        if nm == "linear":
            if need_dw and _op_needs_input_for_dw(nd):
                _mark_primal(0)
        elif n_in >= 2:
            i0, i1 = n_in - 2, n_in - 1
            if _want_grad(i0):
                _mark_primal(i1)
            if _want_grad(i1):
                _mark_primal(i0)
    elif nd.kind == "conv" or "conv" in nm:
        if need_dw and _op_needs_input_for_dw(nd):
            _mark_primal(0)
    elif nm in _OUTPUT_SUFFICIENT_OPS and need_dx and not need_dw and output_already_materialized:
        return {
            "save_operand_indices": save_idxs,
            "buffer_primal_indices": buf_idxs,
            "use_output_primal": True,
            "extra_mandatory_saves": extra_mandatory,
        }
    elif any(tok in nm for tok in _NORM_TOKENS):
        _mark_primal(0)
    else:
        # Default non-linear op: save all non-param operands (activations in saved_activations, buffers as buffer primals)
        for i in range(n_in):
            _mark_primal(i)
    return {
        "save_operand_indices": save_idxs,
        "buffer_primal_indices": buf_idxs,
        "use_output_primal": False,
        "extra_mandatory_saves": extra_mandatory,
    }


def _op_is_recomputable(nd: OpNode) -> bool:
    """Return True iff `nd` is deterministic and side-effect-free enough to rematerialize in backward."""
    nm = nd.name.lower()
    if nm in _IMPURE_OPS or nd.attrs.get("is_inplace", False) or nd.attrs.get("is_host_sync", False):
        return False
    if nd.kind in ("scatter_atomic", "linalg_decomp"):
        return False
    if "dropout" in nm or "bernoulli" in nm or "rand" in nm:
        return False
    if "batch_norm" in nm and bool(nd.attrs.get("bn_training", True)):
        return False
    if nd.attrs.get("is_custom_op", False) and not bool(nd.attrs.get("recomputable", False)):
        return False
    return True


def _backward_adjoint_op_name(fwd_op: str | OpNode, *, is_dw: bool = False) -> str:
    """Map forward ATen op/node to its accurate reverse-mode adjoint operator name."""
    if isinstance(fwd_op, OpNode):
        nd_obj: OpNode | None = fwd_op
        op_str = fwd_op.name
    else:
        nd_obj = None
        op_str = str(fwd_op)
    nm = op_str.lower()
    if nm in ("fft_rfft2", "rfft2", "_fft_r2c", "fft_rfft", "rfft", "fft_rfftn", "rfftn"):
        ndim = int(nd_obj.attrs.get("fft_ndim", 1 if nm in ("fft_rfft", "rfft") else 2)) if nd_obj is not None else (1 if nm in ("fft_rfft", "rfft") else 2)
        return f"cuFFT_irfft{ndim}"
    if nm in ("fft_irfft2", "irfft2", "_fft_c2r", "fft_irfft", "irfft", "fft_irfftn", "irfftn"):
        ndim = int(nd_obj.attrs.get("fft_ndim", 1 if nm in ("fft_irfft", "irfft") else 2)) if nd_obj is not None else (1 if nm in ("fft_irfft", "irfft") else 2)
        return f"cuFFT_rfft{ndim}"
    if nm in ("_fft_c2c", "fft_fft", "fft_fft2", "fft_ifft", "fft_ifft2"):
        ndim = int(nd_obj.attrs.get("fft_ndim", 2 if "2" in nm else 1)) if nd_obj is not None else (2 if "2" in nm else 1)
        is_fwd_c2c = bool(nd_obj.attrs.get("fft_forward", "ifft" not in nm)) if nd_obj is not None else ("ifft" not in nm)
        return f"cuFFT_ifft{ndim}" if is_fwd_c2c else f"cuFFT_fft{ndim}"
    if "fft" in nm:
        return f"cuFFT_{nm}_bwd"
    if nm == "mul" and nd_obj is not None and bool(nd_obj.attrs.get("is_complex", False)):
        return "conj_mul_dW" if is_dw else "conj_mul_bwd(conj(W))"
    if "upsample" in nm or any(tok in nm for tok in _RESAMPLE_UP_NAMES):
        u_mode = str(nd_obj.attrs.get("upsample_mode", "")) if nd_obj is not None else ""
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
