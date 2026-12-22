"""Lower differentiability, activation traffic and tiled I/O for each ATen family."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from proofline._native.graph import gemm_io as _hong_kung_gemm_io
from proofline._native.graph import sdpa_io as _hong_kung_sdpa_io

from . import aten as torch_meter
from .ir import OpNode
from .metadata import Packet, TensorInfo
from .operator_policy import work

if TYPE_CHECKING:
    from proofline.graph.autodiff_bounds import _DAGTraceMeter


def _attention(trace: _DAGTraceMeter, call: Packet, node: OpNode) -> None:
    args: tuple[Any, ...] = call.args
    kwargs: dict[str, Any] = call.kwargs
    in_tensors: list[torch.Tensor] = call.inputs
    eff_grad_active: bool = call.grad_active
    req_grad_in: bool = node.requires_grad_in
    node_attrs: dict[str, Any] = node.attrs
    op_meta: dict[str, Any] = call.operands
    op_cg_eff: tuple[bool, ...] = node_attrs["operand_carries_grad"]
    qt, kt = in_tensors[0], in_tensors[1]
    vt = in_tensors[2] if len(in_tensors) >= 3 else kt
    b_h = torch_meter._prod(qt.shape[:-2]) if qt.dim() >= 2 else 1
    kv_tot = torch_meter._prod(kt.shape[:-2]) if kt.dim() >= 2 else b_h
    n_q, d_qk = int(qt.shape[-2]), int(qt.shape[-1])
    n_kv = int(kt.shape[-2])
    d_v = int(vt.shape[-1]) if vt.dim() >= 1 else d_qk
    h_q = int(qt.shape[-3]) if qt.dim() >= 4 else int(b_h)
    h_kv = int(kt.shape[-3]) if kt.dim() >= 4 else (int(kv_tot) if kt.dim() >= 3 else int(h_q))
    bsz_sdpa = torch_meter._prod(qt.shape[:-3]) if qt.dim() >= 4 else 1
    attn_mask_t = kwargs.get("attn_mask", kwargs.get("attn_bias"))
    if attn_mask_t is None and len(args) > 3 and torch.is_tensor(args[3]):
        attn_mask_t = args[3]
    has_attn_mask = attn_mask_t is not None
    attn_mask_bytes = torch_meter._tensor_nbytes(attn_mask_t) if torch.is_tensor(attn_mask_t) else 0
    is_causal = bool(kwargs.get("is_causal", False))
    if not is_causal:
        for a_pos in (5, 4, 6):
            if len(args) > a_pos and isinstance(args[a_pos], bool):
                is_causal = args[a_pos]
                break
    dropout_p = float(kwargs.get("dropout_p", 0.0))
    if dropout_p == 0.0:
        for a_pos in (4, 3):
            if len(args) > a_pos and isinstance(args[a_pos], float):
                dropout_p = float(args[a_pos])
                break
    scale_val = kwargs.get("scale", None)
    attn_mask_is_float = bool(torch.is_tensor(attn_mask_t) and attn_mask_t.is_floating_point())
    attn_mask_is_bool = bool(torch.is_tensor(attn_mask_t) and attn_mask_t.dtype == torch.bool)
    attn_mask_cg = bool(
        eff_grad_active
        and attn_mask_is_float
        and torch.is_tensor(attn_mask_t)
        and trace._tensor_carries_grad.get(id(attn_mask_t), False)
    )
    node_attrs.update(
        {
            "batch": int(bsz_sdpa),
            "b_heads": int(b_h),
            "kv_heads_total": int(kv_tot),
            "h_q": h_q,
            "h_kv": h_kv,
            "n_q": n_q,
            "n_kv": n_kv,
            "d_head": d_qk,
            "d_qk": d_qk,
            "d_v": d_v,
            "has_attn_mask": has_attn_mask,
            "attn_mask_bytes": int(attn_mask_bytes),
            "attn_mask_is_float": attn_mask_is_float,
            "attn_mask_is_bool": attn_mask_is_bool,
            "attn_mask_carries_grad": attn_mask_cg,
            "attn_mask_shape": tuple(int(s) for s in attn_mask_t.shape)
            if torch.is_tensor(attn_mask_t)
            else (),
            "q_carries_grad": bool(op_cg_eff[0]) if len(op_cg_eff) >= 1 else False,
            "k_carries_grad": bool(op_cg_eff[1]) if len(op_cg_eff) >= 2 else False,
            "v_carries_grad": bool(op_cg_eff[2]) if len(op_cg_eff) >= 3 else False,
            "is_causal": is_causal,
            "dropout_p": dropout_p,
            "scale": float(scale_val) if scale_val is not None else None,
        }
    )
    if op_meta["gqa_hits"]:
        k_hits = [h for h in op_meta["gqa_hits"] if h[0] == 1]
        v_hits = [h for h in op_meta["gqa_hits"] if h[0] == 2]
        if k_hits and v_hits and k_hits[0][1] == v_hits[0][1] and k_hits[0][2] == v_hits[0][2]:
            node_attrs["inferred_h_kv"] = k_hits[0][1]
            node_attrs["gqa_group_inferred"] = k_hits[0][2]
            node_attrs["gqa_expand_node_ids"] = sorted(
                {h[3] for h in (*k_hits, *v_hits) if h[3] is not None}
            )
    node.W_bwd_dx = trace._sdpa_backward_ratio * node.W_fwd if req_grad_in else 0.0
    node.W_bwd_dw = 0.0
    node.Q_hk_fwd = _hong_kung_sdpa_io(
        b_h, n_q, n_kv, d_qk, trace.b_elem, node.Q_fwd, trace.sm_sram_bytes, is_causal
    )
    node.Q_hk_bwd = trace._sdpa_backward_ratio * node.Q_hk_fwd if req_grad_in else node.Q_fwd


def _contraction(trace: _DAGTraceMeter, call: Packet, node: OpNode) -> None:
    short: str = call.short
    in_tensors: list[torch.Tensor] = call.inputs
    in_infos: list[TensorInfo] = call.bindings
    eff_grad_active: bool = call.grad_active
    req_grad_in: bool = node.requires_grad_in
    req_grad_param: bool = node.requires_grad_param
    node_attrs: dict[str, Any] = node.attrs
    op_meta: dict[str, Any] = call.operands
    has_param: bool = any(node_attrs["operand_is_param"])
    t0, t1 = in_tensors[-2], in_tensors[-1]
    if short == "linear":
        x, w = in_tensors[0], in_tensors[1]
        m = x.numel() // max(1, x.shape[-1])
        k = int(x.shape[-1])
        n = int(w.shape[0])
        batch = 1
        node_attrs["has_bias"] = len(in_tensors) >= 3
        node_attrs["is_linear"] = True
    elif short in ("bmm", "baddbmm") and t0.dim() >= 3 and t1.dim() >= 3:
        batch, m, k = int(t0.shape[0]), int(t0.shape[1]), int(t0.shape[2])
        n = int(t1.shape[2])
    elif t0.dim() >= 2 and t1.dim() >= 2:
        batch = 1
        m, k = int(t0.numel() // max(1, t0.shape[-1])), int(t0.shape[-1])
        n = int(t1.shape[-1])
    else:
        batch, m, k, n = 1, 1, 1, 1
    node_attrs.update({"batch": batch, "m": m, "k": k, "n": n})
    if short == "linear":
        node_attrs["is_linear"] = True
    elif short in ("addmm", "baddbmm"):
        node_attrs["is_linear"] = bool(in_infos[-2][4] or in_infos[-1][4])
        node_attrs["has_bias"] = len(in_tensors) >= 3
    elif has_param:
        node_attrs["is_linear"] = True
    if op_meta["gqa_hits"]:
        kv_hits = [h for h in op_meta["gqa_hits"] if h[0] >= 1]
        if kv_hits:
            node_attrs["inferred_h_kv"] = min(h[1] for h in kv_hits)
            node_attrs["gqa_group_inferred"] = max(h[2] for h in kv_hits)
            node_attrs["gqa_expand_node_ids"] = sorted({h[3] for h in kv_hits if h[3] is not None})
    node.Q_hk_fwd = _hong_kung_gemm_io(
        m, n, k, batch, trace.b_elem, node.Q_fwd, trace.sm_sram_bytes
    )
    node.Q_hk_bwd = (node.Q_hk_fwd if req_grad_in else 0.0) + (
        node.Q_hk_fwd if req_grad_param else 0.0
    )
    w_gemm_only: float = work("contraction", macs=batch * m * n * k, factor=1, adds=0)
    if short == "linear":
        act_grad = eff_grad_active and trace._tensor_carries_grad.get(id(in_tensors[0]), False)
        w_grad = eff_grad_active and trace._tensor_trainable_param.get(
            id(in_tensors[1]), in_infos[1][0] in trace._param_requires_grad
        )
        b_grad = (
            eff_grad_active
            and len(in_tensors) >= 3
            and trace._tensor_trainable_param.get(
                id(in_tensors[2]), in_infos[2][0] in trace._param_requires_grad
            )
        )
        node_attrs["weight_requires_grad"] = bool(w_grad)
        node_attrs["bias_requires_grad"] = bool(b_grad)
        node_attrs["weight_bytes"] = int(in_infos[1][3]) if in_infos[1][4] else 0
        node_attrs["bias_bytes"] = (
            int(in_infos[2][3]) if (len(in_infos) >= 3 and in_infos[2][4]) else 0
        )
        node_attrs["bias_shape"] = (
            tuple(int(s) for s in in_tensors[2].shape)
            if (len(in_infos) >= 3 and in_infos[2][4])
            else ()
        )
        node_attrs["weight_root_id"] = int(in_infos[1][0]) if in_infos[1][4] else None
        node_attrs["bias_root_id"] = (
            int(in_infos[2][0]) if (len(in_infos) >= 3 and in_infos[2][4]) else None
        )
        node.W_bwd_dx = w_gemm_only if act_grad else 0.0
        node.W_bwd_dw = (w_gemm_only if w_grad else 0.0) + (float(batch * m * n) if b_grad else 0.0)
    elif short in ("addmm", "baddbmm"):
        bias_t = in_tensors[0] if len(in_tensors) >= 3 else None
        t0_is_p = bool(in_infos[-2][4])
        t1_is_p = bool(in_infos[-1][4])
        t0_p_grad = (
            eff_grad_active
            and t0_is_p
            and trace._tensor_trainable_param.get(
                id(t0), in_infos[-2][0] in trace._param_requires_grad
            )
        )
        t1_p_grad = (
            eff_grad_active
            and t1_is_p
            and trace._tensor_trainable_param.get(
                id(t1), in_infos[-1][0] in trace._param_requires_grad
            )
        )
        t0_a_grad = (
            eff_grad_active and (not t0_is_p) and trace._tensor_carries_grad.get(id(t0), False)
        )
        t1_a_grad = (
            eff_grad_active and (not t1_is_p) and trace._tensor_carries_grad.get(id(t1), False)
        )
        b_p_grad = bool(
            eff_grad_active
            and bias_t is not None
            and in_infos[0][4]
            and trace._tensor_trainable_param.get(
                id(bias_t), in_infos[0][0] in trace._param_requires_grad
            )
        )
        b_a_grad = bool(
            eff_grad_active
            and bias_t is not None
            and (not in_infos[0][4])
            and trace._tensor_carries_grad.get(id(bias_t), False)
        )
        node_attrs["weight_requires_grad"] = bool(t0_p_grad or t1_p_grad)
        node_attrs["bias_requires_grad"] = bool(b_p_grad)
        node_attrs["bias_carries_grad"] = bool(b_a_grad)
        node_attrs["weight_bytes"] = int(
            (in_infos[-2][3] if t0_is_p else 0) + (in_infos[-1][3] if t1_is_p else 0)
        )
        node_attrs["bias_bytes"] = int(in_infos[0][3]) if bias_t is not None else 0
        node_attrs["bias_shape"] = tuple(int(s) for s in bias_t.shape) if bias_t is not None else ()
        node_attrs["bias_root_id"] = (
            int(in_infos[0][0]) if (bias_t is not None and in_infos[0][4]) else None
        )
        node_attrs["act_gemm_operands"] = (not t0_is_p, not t1_is_p)
        node_attrs["act_gemm_carries_grad"] = (bool(t0_a_grad), bool(t1_a_grad))
        n_act_g = int(t0_a_grad) + int(t1_a_grad)
        n_prm_g = int(t0_p_grad) + int(t1_p_grad)
        node.W_bwd_dx = float(n_act_g) * w_gemm_only
        node.W_bwd_dw = float(n_prm_g) * w_gemm_only + (float(batch * m * n) if b_p_grad else 0.0)
        node.Q_hk_bwd = (
            float(n_act_g + n_prm_g) * node.Q_hk_fwd if (n_act_g + n_prm_g) > 0 else node.Q_fwd
        )
    elif short in ("bmm", "mm", "matmul"):
        t0_is_p = bool(in_infos[-2][4])
        t1_is_p = bool(in_infos[-1][4])
        t0_p_grad = (
            eff_grad_active
            and t0_is_p
            and trace._tensor_trainable_param.get(
                id(t0), in_infos[-2][0] in trace._param_requires_grad
            )
        )
        t1_p_grad = (
            eff_grad_active
            and t1_is_p
            and trace._tensor_trainable_param.get(
                id(t1), in_infos[-1][0] in trace._param_requires_grad
            )
        )
        t0_a_grad = (
            eff_grad_active and (not t0_is_p) and trace._tensor_carries_grad.get(id(t0), False)
        )
        t1_a_grad = (
            eff_grad_active and (not t1_is_p) and trace._tensor_carries_grad.get(id(t1), False)
        )
        node_attrs["weight_requires_grad"] = bool(t0_p_grad or t1_p_grad)
        node_attrs["bias_requires_grad"] = False
        node_attrs["weight_bytes"] = int(
            (in_infos[-2][3] if t0_is_p else 0) + (in_infos[-1][3] if t1_is_p else 0)
        )
        node_attrs["act_gemm_operands"] = (not t0_is_p, not t1_is_p)
        node_attrs["act_gemm_carries_grad"] = (bool(t0_a_grad), bool(t1_a_grad))
        if not req_grad_param:
            n_grad_ops = int(t0_a_grad) + int(t1_a_grad)
            grad_mult = float(n_grad_ops) if n_grad_ops > 0 else (1.0 if req_grad_in else 0.0)
            node.W_bwd_dx = grad_mult * w_gemm_only if req_grad_in else 0.0
            node.W_bwd_dw = 0.0
            node.Q_hk_bwd = grad_mult * node.Q_hk_fwd if req_grad_in else node.Q_fwd
        else:
            n_act_g = int(t0_a_grad) + int(t1_a_grad)
            n_prm_g = int(t0_p_grad) + int(t1_p_grad)
            node.W_bwd_dx = float(n_act_g) * w_gemm_only
            node.W_bwd_dw = float(n_prm_g) * w_gemm_only
            node.Q_hk_bwd = (
                float(n_act_g + n_prm_g) * node.Q_hk_fwd if (n_act_g + n_prm_g) > 0 else node.Q_fwd
            )


def _convolution(trace: _DAGTraceMeter, call: Packet, node: OpNode) -> None:
    short: str = call.short
    args: tuple[Any, ...] = call.args
    kwargs: dict[str, Any] = call.kwargs
    in_tensors: list[torch.Tensor] = call.inputs
    out_tensors: list[torch.Tensor] = call.outputs
    in_infos: list[TensorInfo] = call.bindings
    eff_grad_active: bool = call.grad_active
    req_grad_in: bool = node.requires_grad_in
    req_grad_param: bool = node.requires_grad_param
    node_attrs: dict[str, Any] = node.attrs
    node.Q_hk_bwd = (node.Q_fwd if req_grad_in else 0.0) + (node.Q_fwd if req_grad_param else 0.0)
    x, w = in_tensors[0], in_tensors[1]
    ot = out_tensors[0] if out_tensors else None
    if x.dim() >= 3 and w.dim() == x.dim() and ot is not None and ot.dim() == x.dim():
        sp_ndim = x.dim() - 2

        def _norm_sp(val: Any, default_v: int) -> tuple[int, ...]:
            if isinstance(val, int):
                return (int(val),) * sp_ndim
            if isinstance(val, (tuple, list)):
                if len(val) >= sp_ndim:
                    return tuple(int(val[i]) for i in range(sp_ndim))
                if len(val) == 1:
                    return (int(val[0]),) * sp_ndim
            return (default_v,) * sp_ndim

        transposed = bool(
            kwargs.get(
                "transposed",
                args[6] if len(args) > 6 and isinstance(args[6], bool) else ("transpose" in short),
            )
        )
        stride_t = _norm_sp(kwargs.get("stride", args[3] if len(args) > 3 else 1), 1)
        pad_t = _norm_sp(kwargs.get("padding", args[4] if len(args) > 4 else 0), 0)
        dil_t = _norm_sp(kwargs.get("dilation", args[5] if len(args) > 5 else 1), 1)
        c_in_v = int(x.shape[1])
        c_out_v = int(ot.shape[1])
        if "groups" in kwargs:
            groups_int = max(1, int(kwargs["groups"]))
        elif len(args) > 8 and isinstance(args[8], int):
            groups_int = max(1, int(args[8]))
        elif transposed:
            groups_int = max(1, c_out_v // max(1, int(w.shape[1])))
        else:
            groups_int = max(1, c_in_v // max(1, int(w.shape[1])))
        k_sizes = tuple(int(k_d) for k_d in w.shape[2:])
        is_dw = bool(
            (not transposed)
            and groups_int > 1
            and groups_int == c_in_v
            and (c_out_v % max(1, c_in_v) == 0)
            and int(w.shape[1]) == 1
        )
        is_pw_1x1 = bool(
            (not transposed)
            and groups_int == 1
            and all(k_d == 1 for k_d in k_sizes)
            and all(s_d == 1 for s_d in stride_t)
            and all(p_d == 0 for p_d in pad_t)
        )
        conv_attrs: dict[str, Any] = {
            "batch": int(x.shape[0]),
            "c_in": c_in_v,
            "c_out": c_out_v,
            "spatial_ndim": sp_ndim,
            "kernel_size": k_sizes,
            "stride": stride_t,
            "padding": pad_t,
            "dilation": dil_t,
            "transposed": transposed,
            "groups": groups_int,
            "is_depthwise": is_dw,
            "is_pointwise_1x1": is_pw_1x1,
        }
        if sp_ndim == 2:
            conv_attrs.update(
                {
                    "kh": k_sizes[0],
                    "kw": k_sizes[1],
                    "h_out": int(ot.shape[2]),
                    "w_out": int(ot.shape[3]),
                    "stride_h": stride_t[0],
                    "stride_w": stride_t[1],
                    "padding_h": pad_t[0],
                    "padding_w": pad_t[1],
                    "dilation_h": dil_t[0],
                    "dilation_w": dil_t[1],
                }
            )
        elif sp_ndim == 1:
            conv_attrs.update(
                {
                    "kh": 1,
                    "kw": k_sizes[0],
                    "h_out": 1,
                    "w_out": int(ot.shape[2]),
                    "stride_h": 1,
                    "stride_w": stride_t[0],
                    "padding_h": 0,
                    "padding_w": pad_t[0],
                    "dilation_h": 1,
                    "dilation_w": dil_t[0],
                }
            )
        elif sp_ndim == 3:
            conv_attrs.update(
                {
                    "kd": k_sizes[0],
                    "kh": k_sizes[1],
                    "kw": k_sizes[2],
                    "d_out": int(ot.shape[2]),
                    "h_out": int(ot.shape[3]),
                    "w_out": int(ot.shape[4]),
                    "stride_h": stride_t[1],
                    "stride_w": stride_t[2],
                    "dilation_h": dil_t[1],
                    "dilation_w": dil_t[2],
                }
            )
        node_attrs.update(conv_attrs)
    w_grad_c = bool(
        eff_grad_active
        and in_infos[1][4]
        and trace._tensor_trainable_param.get(
            id(in_tensors[1]), in_infos[1][0] in trace._param_requires_grad
        )
    )
    b_grad_c = bool(
        eff_grad_active
        and len(in_tensors) >= 3
        and in_infos[2][4]
        and trace._tensor_trainable_param.get(
            id(in_tensors[2]), in_infos[2][0] in trace._param_requires_grad
        )
    )
    node_attrs["weight_requires_grad"] = w_grad_c
    node_attrs["bias_requires_grad"] = b_grad_c
    node_attrs["weight_bytes"] = int(in_infos[1][3]) if in_infos[1][4] else 0
    node_attrs["bias_bytes"] = int(in_infos[2][3]) if (len(in_infos) >= 3 and in_infos[2][4]) else 0
    node_attrs["bias_shape"] = (
        tuple(int(s) for s in in_tensors[2].shape)
        if (len(in_tensors) >= 3 and in_infos[2][4])
        else ()
    )
    if (not w_grad_c) and b_grad_c:
        node.W_bwd_dw = float(out_tensors[0].numel()) if out_tensors else 0.0


def annotate_adjoint(trace: _DAGTraceMeter, call: Packet, node: OpNode) -> None:
    kind: str = node.kind
    short: str = call.short
    args: tuple[Any, ...] = call.args
    kwargs: dict[str, Any] = call.kwargs
    in_tensors: list[torch.Tensor] = call.inputs
    out_tensors: list[torch.Tensor] = call.outputs
    req_grad_in: bool = node.requires_grad_in
    req_grad_param: bool = node.requires_grad_param
    node_attrs: dict[str, Any] = node.attrs
    if kind == "sdpa" and len(in_tensors) >= 2:
        _attention(trace, call, node)
    elif kind == "gemm" and len(in_tensors) >= 2:
        _contraction(trace, call, node)
    elif kind == "conv" and len(in_tensors) >= 2:
        _convolution(trace, call, node)
    elif kind == "reduce":
        node.W_bwd_dx = work("reduce_dx", forward=node.W_fwd) if req_grad_in else 0.0
        node.W_bwd_dw = work("reduce_dw", forward=node.W_fwd) if req_grad_param else 0.0
    elif kind == "linalg_decomp" and in_tensors and in_tensors[0].dim() >= 2:
        p_dim = min(int(in_tensors[0].shape[-2]), int(in_tensors[0].shape[-1]))
        trace.linalg_panel_steps += p_dim
        node.tau_fwd = 1.0
        node.tau_bwd = 1.0
        node_attrs["matrix_rank_min"] = p_dim
        node_attrs["panel_serial_steps"] = p_dim
        node_attrs["matrix_shape"] = (int(in_tensors[0].shape[-2]), int(in_tensors[0].shape[-1]))
    elif kind == "scatter_atomic" and in_tensors:
        out_primary = out_tensors[0] if out_tensors else None
        n_upd, unf_b, is_accum, (src_rows, dst_rows) = torch_meter._scatter_domain_info(
            short, args, kwargs, in_tensors, out_primary
        )
        node.Q_fwd = float(unf_b)
        node.Q_hk_fwd = node.Q_fwd
        node.Q_hk_bwd = node.Q_fwd
        node.W_bwd_dx = float(n_upd) if (req_grad_in and is_accum) else 0.0
        node.W_bwd_dw = 0.0
        node_attrs["atomic_fan_in"] = float(src_rows) / float(max(1, dst_rows))
        node_attrs["src_rows"] = int(src_rows)
        node_attrs["dst_rows"] = int(dst_rows)
        node_attrs["is_accumulating_rmw"] = bool(is_accum)
    elif kind == "pointwise":
        node.W_bwd_dx = node.W_fwd if req_grad_in else 0.0
        node.W_bwd_dw = 0.0
