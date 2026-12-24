"""Lower differentiability, activation traffic and tiled I/O for each ATen family."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch

from proofline._native import graph as _native_graph
from proofline._native.graph import gemm_io as _hong_kung_gemm_io
from proofline._native.graph import sdpa_io as _hong_kung_sdpa_io

from . import aten as torch_meter
from .ir import OpNode
from .metadata import Packet, TensorInfo
from .operator_policy import work

if TYPE_CHECKING:
    from proofline.graph.autodiff_bounds import _DAGTraceMeter


def _sdpa_active_counts(
    n_q: float, n_k: float, causal: bool, bottom_right: bool = False
) -> tuple[float, float, float]:
    fn = getattr(_native_graph, "sdpa_active_counts", None)
    if fn is not None:
        return fn(n_q, n_k, causal, bottom_right)
    if n_q <= 0.0 or n_k <= 0.0:
        return (0.0, 0.0, 0.0)
    if not causal:
        return (n_q * n_k, n_q, n_k)
    if not bottom_right:
        if n_q <= n_k:
            return (0.5 * n_q * (n_q + 1.0), n_q, n_q)
        return (n_k * n_q - 0.5 * n_k * (n_k - 1.0), n_q, n_k)
    if n_q <= n_k:
        return (n_q * n_k - 0.5 * n_q * (n_q - 1.0), n_q, n_k)
    return (0.5 * n_k * (n_k + 1.0), n_k, n_k)


def _sdpa_f_seg_py(L: float, d_out: float, d_eff_sq: float) -> float:
    if L <= 0.0 or d_out <= 0.0 or d_eff_sq <= 0.0 or not math.isfinite(L):
        return 0.0

    def eval_u(u: float) -> float:
        r = max(0.0, L - u)
        return (d_out * r * r) / (4.0 * d_eff_sq) + min(d_out * u, 0.5 * r * math.sqrt(max(0.0, u)))

    u_sw = min(L, max(0.0, L + 2.0 * d_out * d_out - 2.0 * d_out * math.sqrt(L + d_out * d_out)))
    best = max(eval_u(0.0), eval_u(u_sw), eval_u(L))
    if u_sw < L / 3.0:
        l_32 = L * math.sqrt(L)
        kappa = (d_out * math.sqrt(L)) / (4.0 * d_eff_sq)

        def h(y: float) -> float:
            om = 1.0 - y * y
            return l_32 * (kappa * om * om + 0.5 * om * y)

        def hp(y: float) -> float:
            y2 = y * y
            return l_32 * (-4.0 * kappa * y * (1.0 - y2) + 0.5 * (1.0 - 3.0 * y2))

        lo = math.sqrt(max(0.0, u_sw / L))
        hi = 1.0 / math.sqrt(3.0)
        if hp(lo) > 0.0:
            for _ in range(48):
                mid = 0.5 * (lo + hi)
                if hp(mid) > 0.0:
                    lo = mid
                else:
                    hi = mid
            best = max(best, h(lo) + max(0.0, hp(lo)) * (hi - lo))
    return best


def _gemm_hk_exact_compat(
    m: float,
    n: float,
    k: float,
    batch: float,
    b_a: float,
    b_b: float,
    b_c: float,
    fast_bytes: float,
    *,
    aliased_ab: bool = False,
    output_materialized: bool = True,
    g_a: bool = False,
    g_b: bool = False,
    a_param_fraction: float = 0.0,
    b_param_fraction: float = 0.0,
    backward: bool = False,
) -> float:
    desc_cls = getattr(_native_graph, "GemmDesc", None)
    fn = getattr(_native_graph, "gemm_hk_exact", None)
    if desc_cls is not None and fn is not None:
        desc = desc_cls(
            m=float(m),
            n=float(n),
            k=float(k),
            batch=float(batch),
            b_a=float(b_a),
            b_b=float(b_b),
            b_c=float(b_c),
            aliased_ab=bool(aliased_ab),
            output_materialized=bool(output_materialized),
            g_a=bool(g_a),
            g_b=bool(g_b),
            a_param_fraction=float(a_param_fraction),
            b_param_fraction=float(b_param_fraction),
        )
        return float(fn(desc, float(fast_bytes), 1.0, False, bool(backward)))
    if m <= 0.0 or n <= 0.0 or k <= 0.0 or batch <= 0.0 or fast_bytes <= 0.0:
        return 0.0
    mult = (1.0 if (g_a or g_b) else 0.0) if (backward and aliased_ab) else (
        (float(g_a) + float(g_b)) if backward else 1.0
    )
    if mult <= 0.0:
        return 0.0
    w_mul = mult * batch * m * n * k
    b_prod = math.sqrt(max(b_a, 1e-12) * max(b_b, 1e-12) * max(b_c, 1e-12))
    if aliased_ab and not backward:
        f_max = (2.0 * math.sqrt(2.0) * (fast_bytes ** 1.5)) / (min(b_a, b_b) * math.sqrt(b_c))
    else:
        f_max = (fast_bytes ** 1.5) / b_prod
    return max(0.0, 2.0 * fast_bytes * (math.ceil(w_mul / f_max) - 1.0)) if f_max > 0.0 else 0.0


def _sdpa_compulsory_bwd(
    batch: float,
    h_q: float,
    h_kv: float,
    n_q: float,
    n_k: float,
    d_q: float,
    d_v: float,
    b_q: float,
    b_k: float,
    b_v: float,
    b_o: float,
    causal: bool,
    bottom_right: bool,
    g_q: bool,
    g_k: bool,
    g_v: bool,
    *,
    allow_saved_p: bool,
) -> float:
    if not (g_q or g_k or g_v):
        return 0.0
    pairs_ph, n_q_eff, n_k_eff = _sdpa_active_counts(n_q, n_k, causal, bottom_right)
    q_writes = batch * (
        (h_q * n_q * d_q * b_q if g_q else 0.0)
        + (h_kv * n_k * d_q * b_k if g_k else 0.0)
        + (h_kv * n_k * d_v * b_v if g_v else 0.0)
    )
    need_v = 1.0 if (g_q or g_k) else 0.0
    q_read_remat = batch * (
        h_q * n_q_eff * (d_q * b_q + d_v * b_o)
        + h_kv * n_k_eff * (d_q * b_k + need_v * d_v * b_v)
    )
    if not allow_saved_p:
        return q_writes + q_read_remat
    b_min = min(b_q, b_k, b_v, b_o)
    n_pairs = batch * h_q * pairs_ph
    q_read_saved = n_pairs * b_min + batch * (
        h_q * n_q_eff * (d_v * b_o + (d_q * b_q if g_k else 0.0))
        + h_kv * n_k_eff * (need_v * d_v * b_v + (d_q * b_k if g_q else 0.0))
    )
    return q_writes + min(q_read_remat, q_read_saved)


def _sdpa_io_exact_compat(
    batch: float,
    h_q: float,
    h_kv: float,
    n_q: float,
    n_k: float,
    d_q: float,
    d_v: float,
    b_q: float,
    b_k: float,
    b_v: float,
    b_o: float,
    fast_bytes: float,
    *,
    causal: bool = False,
    bottom_right: bool = False,
    g_q: bool = True,
    g_k: bool = True,
    g_v: bool = True,
    backward: bool = False,
    allow_saved_p: bool = False,
) -> float:
    desc_cls = getattr(_native_graph, "SdpaDesc", None)
    fn_fwd = getattr(_native_graph, "sdpa_io_fwd_exact", None)
    fn_bwd = getattr(_native_graph, "sdpa_io_bwd_exact", None)
    if desc_cls is not None and fn_fwd is not None and fn_bwd is not None:
        desc = desc_cls(
            batch=float(batch),
            h_q=float(h_q),
            h_kv=float(h_kv),
            n_q=float(n_q),
            n_k=float(n_k),
            d_q=float(d_q),
            d_v=float(d_v),
            b_q=float(b_q),
            b_k=float(b_k),
            b_v=float(b_v),
            b_o=float(b_o),
            causal=bool(causal),
            bottom_right=bool(bottom_right),
            g_q=bool(g_q),
            g_k=bool(g_k),
            g_v=bool(g_v),
            allow_saved_p=bool(allow_saved_p),
        )
        if backward:
            return float(fn_bwd(desc, float(fast_bytes), 1.0, False, bool(allow_saved_p)))
        return float(fn_fwd(desc, float(fast_bytes), 1.0, False))

    pairs_ph, n_q_eff, n_k_eff = _sdpa_active_counts(n_q, n_k, causal, bottom_right)
    if not backward:
        q_comp = batch * (
            h_q * (n_q_eff * d_q * b_q + n_q * d_v * b_o)
            + h_kv * n_k_eff * (d_q * b_k + d_v * b_v)
        )
        if fast_bytes <= 0.0:
            return q_comp
        b = min(b_q, b_k, b_v, b_o)
        m_w = fast_bytes / max(b, 1e-12)
        d_eff_sq = (d_q + d_v) ** 2 if d_v <= d_q else 4.0 * d_q * d_v
        w_val = batch * h_q * pairs_ph * d_v
        best = 0.0
        for s in (m_w, 2.0 * m_w):
            f_seg = _sdpa_f_seg_py(m_w + s, d_v, d_eff_sq)
            if f_seg > 0.0:
                best = max(best, b * s * (math.ceil(w_val / f_seg) - 1.0))
        return max(q_comp, best)

    if not (g_q or g_k or g_v):
        return 0.0
    q_comp = _sdpa_compulsory_bwd(
        batch, h_q, h_kv, n_q, n_k, d_q, d_v, b_q, b_k, b_v, b_o,
        causal, bottom_right, g_q, g_k, g_v, allow_saved_p=allow_saved_p,
    )
    if fast_bytes <= 0.0:
        return q_comp
    b = min(b_q, b_k, b_v, b_o)
    m_w = fast_bytes / max(b, 1e-12)
    d_out = (d_v if g_v else 0.0) + (float(g_q) + float(g_k)) * d_q
    d_q_bwd = (1.0 + float(g_q)) * d_q + d_v
    d_k_bwd = (1.0 + float(g_k)) * d_q + (float(g_q or g_k) + float(g_v)) * d_v
    d_dv_sq = (d_q + d_v) ** 2 if d_v <= d_q else 4.0 * d_q * d_v
    if g_q and g_k and g_v:
        d_eff_sq = min(d_q_bwd * d_k_bwd, (2.0 * d_q + d_v) ** 2 + d_dv_sq)
    elif (g_q != g_k) and g_v:
        d_eff_sq = min(d_q_bwd * d_k_bwd, (2.0 * d_q + d_v) * (d_q + d_v) + d_dv_sq)
    elif g_q or g_k:
        d_eff_sq = d_q_bwd * d_k_bwd
    else:
        d_eff_sq = d_dv_sq
    w_out = batch * h_q * pairs_ph * d_out
    best = 0.0
    for s in (m_w, 2.0 * m_w):
        f_seg = _sdpa_f_seg_py(m_w + s, d_out, d_eff_sq)
        if f_seg > 0.0:
            best = max(best, b * s * (math.ceil(w_out / f_seg) - 1.0))
    return max(q_comp, best)


def _attention(trace: _DAGTraceMeter, call: Packet, node: OpNode) -> None:
    args: tuple[Any, ...] = call.args
    kwargs: dict[str, Any] = call.kwargs
    in_tensors: list[torch.Tensor] = call.inputs
    out_tensors: list[torch.Tensor] = call.outputs
    eff_grad_active: bool = call.grad_active
    node_attrs: dict[str, Any] = node.attrs
    op_meta: dict[str, Any] = call.operands
    op_cg_eff: tuple[bool, ...] = node_attrs["operand_carries_grad"]
    qt, kt = in_tensors[0], in_tensors[1]
    vt = in_tensors[2] if len(in_tensors) >= 3 else kt
    ot = out_tensors[0] if out_tensors else vt
    b_h = torch_meter._prod(qt.shape[:-2]) if qt.dim() >= 2 else 1
    kv_tot = torch_meter._prod(kt.shape[:-2]) if kt.dim() >= 2 else b_h
    n_q, d_qk = int(qt.shape[-2]), int(qt.shape[-1])
    n_kv = int(kt.shape[-2])
    d_v = int(vt.shape[-1]) if vt.dim() >= 1 else d_qk
    h_q = int(qt.shape[-3]) if qt.dim() >= 4 else int(b_h)
    h_kv = int(kt.shape[-3]) if kt.dim() >= 4 else (int(kv_tot) if kt.dim() >= 3 else int(h_q))
    bsz_sdpa = torch_meter._prod(qt.shape[:-3]) if qt.dim() >= 4 else 1
    b_q = float(qt.element_size())
    b_k = float(kt.element_size())
    b_v = float(vt.element_size())
    b_o = float(ot.element_size())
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
    g_q = bool(op_cg_eff[0]) if len(op_cg_eff) >= 1 else False
    g_k = bool(op_cg_eff[1]) if len(op_cg_eff) >= 2 else False
    g_v = bool(op_cg_eff[2]) if len(op_cg_eff) >= 3 else False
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
            "b_q": b_q,
            "b_k": b_k,
            "b_v": b_v,
            "b_o": b_o,
            "bottom_right": False,
            "has_attn_mask": has_attn_mask,
            "attn_mask_bytes": int(attn_mask_bytes),
            "attn_mask_is_float": attn_mask_is_float,
            "attn_mask_is_bool": attn_mask_is_bool,
            "attn_mask_carries_grad": attn_mask_cg,
            "attn_mask_shape": tuple(int(s) for s in attn_mask_t.shape)
            if torch.is_tensor(attn_mask_t)
            else (),
            "q_carries_grad": g_q,
            "k_carries_grad": g_k,
            "v_carries_grad": g_v,
            "is_causal": is_causal,
            "dropout_p": dropout_p,
            "scale": float(scale_val) if scale_val is not None else None,
        }
    )
    eff_h_kv = h_kv
    if op_meta["gqa_hits"]:
        k_hits = [h for h in op_meta["gqa_hits"] if h[0] == 1]
        v_hits = [h for h in op_meta["gqa_hits"] if h[0] == 2]
        if k_hits and v_hits and k_hits[0][1] == v_hits[0][1] and k_hits[0][2] == v_hits[0][2]:
            eff_h_kv = int(k_hits[0][1])
            node_attrs["inferred_h_kv"] = eff_h_kv
            node_attrs["gqa_group_inferred"] = k_hits[0][2]
            node_attrs["gqa_expand_node_ids"] = sorted(
                {h[3] for h in (*k_hits, *v_hits) if h[3] is not None}
            )

    any_qkv_grad = bool(g_q or g_k or g_v or attn_mask_cg)
    node.requires_grad_in = any_qkv_grad
    node.W_bwd_dx = trace._sdpa_backward_ratio * node.W_fwd if any_qkv_grad else 0.0
    node.W_bwd_dw = 0.0
    node.Q_hk_fwd = max(
        node.Q_fwd,
        _sdpa_io_exact_compat(
            bsz_sdpa, h_q, eff_h_kv, n_q, n_kv, d_qk, d_v, b_q, b_k, b_v, b_o,
            trace.sm_sram_bytes,
            causal=is_causal,
            bottom_right=False,
            backward=False,
        ),
    )
    if any_qkv_grad:
        node.Q_bwd_remat = _sdpa_compulsory_bwd(
            bsz_sdpa, h_q, eff_h_kv, n_q, n_kv, d_qk, d_v, b_q, b_k, b_v, b_o,
            is_causal, False, g_q, g_k, g_v, allow_saved_p=False,
        )
        node.Q_bwd_store = _sdpa_compulsory_bwd(
            bsz_sdpa, h_q, eff_h_kv, n_q, n_kv, d_qk, d_v, b_q, b_k, b_v, b_o,
            is_causal, False, g_q, g_k, g_v, allow_saved_p=True,
        )
        node.Q_hk_bwd = _sdpa_io_exact_compat(
            bsz_sdpa, h_q, eff_h_kv, n_q, n_kv, d_qk, d_v, b_q, b_k, b_v, b_o,
            trace.sm_sram_bytes,
            causal=is_causal,
            bottom_right=False,
            g_q=g_q,
            g_k=g_k,
            g_v=g_v,
            backward=True,
            allow_saved_p=False,
        )
        node.tau_bwd = 1.0
    else:
        node.Q_bwd_remat = 0.0
        node.Q_bwd_store = 0.0
        node.Q_hk_bwd = 0.0
        node.act_save_bytes = 0.0
        node.tau_bwd = 0.0


def _contraction(trace: _DAGTraceMeter, call: Packet, node: OpNode) -> None:
    short: str = call.short
    in_tensors: list[torch.Tensor] = call.inputs
    out_tensors: list[torch.Tensor] = call.outputs
    in_infos: list[TensorInfo] = call.bindings
    eff_grad_active: bool = call.grad_active
    req_grad_in: bool = node.requires_grad_in
    req_grad_param: bool = node.requires_grad_param
    node_attrs: dict[str, Any] = node.attrs
    op_meta: dict[str, Any] = call.operands
    has_param: bool = any(node_attrs["operand_is_param"])
    if short == "linear":
        t_a, t_b = in_tensors[0], in_tensors[1]
        info_a, info_b = in_infos[0], in_infos[1]
        m = t_a.numel() // max(1, t_a.shape[-1])
        k = int(t_a.shape[-1])
        n = int(t_b.shape[0])
        batch = 1
        node_attrs["has_bias"] = len(in_tensors) >= 3
        node_attrs["is_linear"] = True
    else:
        t_a, t_b = in_tensors[-2], in_tensors[-1]
        info_a, info_b = in_infos[-2], in_infos[-1]
        if short in ("bmm", "baddbmm") and t_a.dim() >= 3 and t_b.dim() >= 3:
            batch, m, k = int(t_a.shape[0]), int(t_a.shape[1]), int(t_a.shape[2])
            n = int(t_b.shape[2])
        elif t_a.dim() >= 2 and t_b.dim() >= 2:
            batch = 1
            m, k = int(t_a.numel() // max(1, t_a.shape[-1])), int(t_a.shape[-1])
            n = int(t_b.shape[-1])
        else:
            batch, m, k, n = 1, 1, 1, 1

    b_a = float(t_a.element_size())
    b_b = float(t_b.element_size())
    b_c = float(out_tensors[0].element_size()) if out_tensors else max(b_a, b_b)
    aliased_ab = bool(info_a[0] == info_b[0])
    a_param_frac = 1.0 if info_a[4] else 0.0
    b_param_frac = 1.0 if info_b[4] else 0.0

    node_attrs.update(
        {
            "batch": batch,
            "m": m,
            "k": k,
            "n": n,
            "b_a": b_a,
            "b_b": b_b,
            "b_c": b_c,
            "aliased_ab": aliased_ab,
            "output_materialized": True,
            "a_param_fraction": a_param_frac,
            "b_param_fraction": b_param_frac,
        }
    )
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

    w_gemm_only: float = work("contraction", macs=batch * m * n * k, factor=1, adds=0)
    g_a = False
    g_b = False
    bias_grad_b = 0.0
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
        g_a = bool(act_grad)
        g_b = bool(w_grad)
        bias_grad_b = float(in_infos[2][3]) if (b_grad and len(in_infos) >= 3) else 0.0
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
                id(t_a), in_infos[-2][0] in trace._param_requires_grad
            )
        )
        t1_p_grad = (
            eff_grad_active
            and t1_is_p
            and trace._tensor_trainable_param.get(
                id(t_b), in_infos[-1][0] in trace._param_requires_grad
            )
        )
        t0_a_grad = (
            eff_grad_active and (not t0_is_p) and trace._tensor_carries_grad.get(id(t_a), False)
        )
        t1_a_grad = (
            eff_grad_active and (not t1_is_p) and trace._tensor_carries_grad.get(id(t_b), False)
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
        g_a = bool(t0_a_grad or t0_p_grad)
        g_b = bool(t1_a_grad or t1_p_grad)
        bias_grad_b = float(in_infos[0][3]) if ((b_p_grad or b_a_grad) and bias_t is not None) else 0.0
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
    elif short in ("bmm", "mm", "matmul"):
        t0_is_p = bool(in_infos[-2][4])
        t1_is_p = bool(in_infos[-1][4])
        t0_p_grad = (
            eff_grad_active
            and t0_is_p
            and trace._tensor_trainable_param.get(
                id(t_a), in_infos[-2][0] in trace._param_requires_grad
            )
        )
        t1_p_grad = (
            eff_grad_active
            and t1_is_p
            and trace._tensor_trainable_param.get(
                id(t_b), in_infos[-1][0] in trace._param_requires_grad
            )
        )
        t0_a_grad = (
            eff_grad_active and (not t0_is_p) and trace._tensor_carries_grad.get(id(t_a), False)
        )
        t1_a_grad = (
            eff_grad_active and (not t1_is_p) and trace._tensor_carries_grad.get(id(t_b), False)
        )
        g_a = bool(t0_a_grad or t0_p_grad)
        g_b = bool(t1_a_grad or t1_p_grad)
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
        else:
            n_act_g = int(t0_a_grad) + int(t1_a_grad)
            n_prm_g = int(t0_p_grad) + int(t1_p_grad)
            node.W_bwd_dx = float(n_act_g) * w_gemm_only
            node.W_bwd_dw = float(n_prm_g) * w_gemm_only
    else:
        g_a = bool(req_grad_in)
        g_b = bool(req_grad_param)

    node_attrs["g_a"] = g_a
    node_attrs["g_b"] = g_b

    node.Q_hk_fwd = max(
        node.Q_fwd,
        _gemm_hk_exact_compat(
            m, n, k, batch, b_a, b_b, b_c, trace.sm_sram_bytes,
            aliased_ab=aliased_ab,
            output_materialized=True,
            g_a=g_a,
            g_b=g_b,
            a_param_fraction=a_param_frac,
            b_param_fraction=b_param_frac,
            backward=False,
        ),
    )

    has_any_bwd = bool(g_a or g_b or bias_grad_b > 0.0)
    if not has_any_bwd:
        node.Q_bwd_remat = 0.0
        node.Q_bwd_store = 0.0
        node.Q_hk_bwd = 0.0
        node.act_save_bytes = 0.0
        node.tau_bwd = 0.0
    else:
        # Theorem 2.3 / Fix CE-12: fused backward reads dY once and writes exact dA/dB widths.
        q_a = float(info_a[3])
        q_b = float(info_b[3])
        q_c = float(node_attrs.get("primary_out_bytes", node_attrs.get("out_bytes", 0.0)))
        if aliased_ab:
            q_remat = q_c + q_a + bias_grad_b
            q_store = q_c + 2.0 * q_a + bias_grad_b
        else:
            q_remat = q_c + (q_a if g_a else 0.0) + (q_b if g_b else 0.0) + bias_grad_b
            q_store = q_remat + (q_b if g_a else 0.0) + (q_a if g_b else 0.0)
        hk_bwd = _gemm_hk_exact_compat(
            m, n, k, batch, b_a, b_b, b_c, trace.sm_sram_bytes,
            aliased_ab=aliased_ab,
            output_materialized=True,
            g_a=g_a,
            g_b=g_b,
            a_param_fraction=a_param_frac,
            b_param_fraction=b_param_frac,
            backward=True,
        )
        node.Q_bwd_remat = q_remat
        node.Q_bwd_store = q_store
        node.Q_hk_bwd = max(q_store, hk_bwd)
        node.tau_bwd = 1.0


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
    if not (req_grad_in or req_grad_param):
        node.Q_hk_bwd = 0.0
        node.Q_bwd_store = 0.0
        node.Q_bwd_remat = 0.0
        node.act_save_bytes = 0.0
        node.tau_bwd = 0.0
    else:
        node.Q_hk_bwd = node.Q_bwd_store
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
        node.tau_bwd = 1.0 if (req_grad_in or req_grad_param) else 0.0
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
        node.Q_hk_bwd = node.Q_bwd_store if (req_grad_in or req_grad_param) else 0.0
        node.W_bwd_dx = float(n_upd) if (req_grad_in and is_accum) else 0.0
        node.W_bwd_dw = 0.0
        node_attrs["atomic_fan_in"] = float(src_rows) / float(max(1, dst_rows))
        node_attrs["src_rows"] = int(src_rows)
        node_attrs["dst_rows"] = int(dst_rows)
        node_attrs["is_accumulating_rmw"] = bool(is_accum)
    elif kind == "pointwise":
        node.W_bwd_dx = node.W_fwd if req_grad_in else 0.0
        node.W_bwd_dw = 0.0
