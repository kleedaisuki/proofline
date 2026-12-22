"""Shape and work adapters for attention operators."""

from __future__ import annotations

from typing import Any

import torch

from proofline._native.operators import band_size

from ..aten import _iter_tensors, _tensor_nbytes
from ..operator_policy import (
    CUSTOM_OPERATORS,
    AttentionWork,
    CustomPolicy,
    attention_work,
)
from .base import (
    CustomOpCost,
    _dedup_tensor_bytes,
    modeled_cost,
)


def _flash_attn_meta(
    q: torch.Tensor,
    k: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    *rest: Any,
    **kwargs: Any,
) -> Any:
    del k, rest
    return_softmax = bool(kwargs.get("return_attn_probs", False))
    if q.dim() == 5:
        # qkvpacked: (B, N, 3, H, D)
        out = torch.empty(
            (q.shape[0], q.shape[1], q.shape[3], q.shape[4]),
            device=q.device,
            dtype=q.dtype,
        )
    elif v is not None and v.shape[-1] != q.shape[-1]:
        out_shape = (*q.shape[:-1], v.shape[-1])
        out = torch.empty(out_shape, device=q.device, dtype=q.dtype)
    else:
        out = torch.empty_like(q)
    if return_softmax:
        return (
            out,
            torch.empty(
                (q.shape[0], q.shape[-2], q.shape[1]),
                device=q.device,
                dtype=torch.float32,
            ),
            None,
        )
    return out


def _causal_valid_pairs(n_q: int, n_kv: int, alignment: str = "top_left") -> int:
    """Exact causal domain with top-left (SDPA) or bottom-right (FlashAttention) anchor."""
    return band_size(int(n_q), int(n_kv), -1, 0, alignment == "bottom_right")


def _sdpa_validate_and_broadcast_shape(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    is_causal: bool = False,
    enable_gqa: bool = False,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Validate PyTorch SDPA operand shapes, mask dtype/broadcasting, and GQA divisibility; return `(out_lead, out_shape)`."""
    if query.dim() < 2 or key.dim() < 2 or value.dim() < 2:
        raise RuntimeError(
            f"scaled_dot_product_attention expects >=2D query/key/value tensors, got dims "
            f"Q={query.dim()}, K={key.dim()}, V={value.dim()}"
        )
    if is_causal and attn_mask is not None:
        raise RuntimeError("Explicit attn_mask should not be set when is_causal=True")
    if int(query.shape[-1]) != int(key.shape[-1]):
        raise RuntimeError(
            f"SDPA query/key head dim mismatch: query.shape[-1]={int(query.shape[-1])} != key.shape[-1]={int(key.shape[-1])}"
        )
    if int(key.shape[-2]) != int(value.shape[-2]):
        raise RuntimeError(
            f"SDPA key/value sequence length mismatch: key.shape[-2]={int(key.shape[-2])} != value.shape[-2]={int(value.shape[-2])}"
        )
    if enable_gqa:
        if query.dim() < 3 or key.dim() < 3 or value.dim() < 3:
            raise RuntimeError(
                "SDPA enable_gqa=True requires >=3D query, key, and value tensors"
            )
        h_q = int(query.shape[-3])
        h_k = int(key.shape[-3])
        h_v = int(value.shape[-3])
        if h_k <= 0 or h_v <= 0 or (h_q % h_k != 0) or (h_q % h_v != 0):
            raise RuntimeError(
                f"SDPA GQA head count mismatch: H_q={h_q}, H_k={h_k}, H_v={h_v} (require H_q % H_k == 0 and H_q % H_v == 0)"
            )
        batch_lead = tuple(
            int(s)
            for s in torch.broadcast_shapes(
                query.shape[:-3], key.shape[:-3], value.shape[:-3]
            )
        )
        out_lead = (*batch_lead, h_q)
    else:
        out_lead = tuple(
            int(s)
            for s in torch.broadcast_shapes(
                query.shape[:-2], key.shape[:-2], value.shape[:-2]
            )
        )

    n_q = int(query.shape[-2])
    n_kv = int(key.shape[-2])
    d_v = int(value.shape[-1])
    if attn_mask is not None and torch.is_tensor(attn_mask):
        if attn_mask.dtype not in (torch.bool, torch.float32, query.dtype):
            raise RuntimeError(
                f"SDPA attn_mask dtype must be torch.bool, torch.float32, or match query dtype ({query.dtype}), got {attn_mask.dtype}"
            )
        score_shape = (*out_lead, n_q, n_kv)
        if attn_mask.dim() < 1 or attn_mask.dim() > len(score_shape):
            raise RuntimeError(
                f"SDPA attn_mask shape {tuple(attn_mask.shape)} cannot broadcast into score shape {score_shape}"
            )
        bc_mask = tuple(
            int(s)
            for s in torch.broadcast_shapes(
                tuple(int(s) for s in attn_mask.shape), score_shape
            )
        )
        if bc_mask != score_shape:
            raise RuntimeError(
                f"SDPA attn_mask shape {tuple(attn_mask.shape)} expands score shape {score_shape} to {bc_mask}"
            )
    out_shape = (*out_lead, n_q, d_v)
    return out_lead, out_shape


def _windowed_valid_pairs(
    n_q: int,
    n_kv: int,
    *,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    alignment: str = "bottom_right",
) -> int:
    """Count the active band; the causal condition clips its right edge."""
    return band_size(
        int(n_q),
        int(n_kv),
        int(window_size[0]),
        0 if causal else int(window_size[1]),
        alignment == "bottom_right",
    )


def _flash_attn_cost(
    q: torch.Tensor,
    k: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    *rest: Any,
    out: Any = None,
    _policy: CustomPolicy | None = None,
    **kwargs: Any,
) -> CustomOpCost:
    policy: CustomPolicy = _policy or CUSTOM_OPERATORS["flash_attn_func"]
    if q.dim() == 5 and not torch.is_tensor(k):
        tail = [arg for arg in (k, v, *rest)]
        k_t: torch.Tensor | None = None
        v_t: torch.Tensor | None = None
    else:
        tail = list(rest)
        k_t = k if torch.is_tensor(k) else None
        v_t = v if torch.is_tensor(v) else None

    dropout_raw = kwargs.get(
        "dropout_p",
        tail[0]
        if len(tail) >= 1
        and isinstance(tail[0], (int, float))
        and not isinstance(tail[0], bool)
        else 0.0,
    )
    dropout_p = float(dropout_raw) if dropout_raw is not None else 0.0
    scale_raw = kwargs.get(
        "softmax_scale",
        tail[1]
        if len(tail) >= 2
        and isinstance(tail[1], (int, float))
        and not isinstance(tail[1], bool)
        else None,
    )
    scale = float(scale_raw) if scale_raw is not None else None
    causal = bool(
        kwargs.get(
            "causal", tail[2] if len(tail) >= 3 and isinstance(tail[2], bool) else False
        )
    )
    ws_raw = kwargs.get(
        "window_size",
        tail[3]
        if len(tail) >= 4 and isinstance(tail[3], (tuple, list)) and len(tail[3]) == 2
        else (-1, -1),
    )
    if isinstance(ws_raw, (tuple, list)) and len(ws_raw) == 2:
        w_left, w_right = int(ws_raw[0]), int(ws_raw[1])
    else:
        w_left, w_right = -1, -1
    softcap_raw = kwargs.get(
        "softcap",
        tail[4]
        if len(tail) >= 5
        and isinstance(tail[4], (int, float))
        and not isinstance(tail[4], bool)
        else 0.0,
    )
    softcap = float(softcap_raw) if softcap_raw is not None else 0.0
    has_softcap = bool(softcap > 0.0)
    has_window = bool(w_left >= 0 or (w_right >= 0 and not causal))

    if q.dim() == 5:
        # qkvpacked: (B, N, 3, H, D)
        b_sz, n_q, _, heads, d_head = (int(s) for s in q.shape)
        n_kv = n_q
        h_k = heads
        h_v = heads
        h_kv = heads
        d_v = d_head
        layout = "qkvpacked"
        q_sh = tuple(int(s) for s in q.shape)
        k_sh = (b_sz, n_kv, h_k, d_head)
        v_sh = (b_sz, n_kv, h_v, d_v)
        o_sh = (b_sz, n_q, heads, d_v)
    else:
        # q: (B, N_q, H_q, D)
        b_sz, n_q, heads, d_head = (int(s) for s in q.shape)
        n_kv = int(k_t.shape[1]) if k_t is not None else n_q
        h_k = int(k_t.shape[2]) if (k_t is not None and k_t.dim() >= 3) else heads
        h_v = int(v_t.shape[2]) if (v_t is not None and v_t.dim() >= 3) else h_k
        h_kv = h_k if h_k == h_v else heads
        d_v = int(v_t.shape[-1]) if v_t is not None else d_head
        layout = "bshd"
        q_sh = (b_sz, n_q, heads, d_head)
        k_sh = (b_sz, n_kv, h_k, d_head)
        v_sh = (b_sz, n_kv, h_v, d_v)
        o_sh = (b_sz, n_q, heads, d_v)
    valid_pairs = _windowed_valid_pairs(
        n_q,
        n_kv,
        causal=causal,
        window_size=(w_left, w_right),
        alignment=policy.alignment,
    )
    pairs: int = b_sz * heads * valid_pairs
    cost: AttentionWork = attention_work(
        pairs,
        d_head,
        d_v,
        softcap=has_softcap,
        dropout=dropout_p > 0.0,
    )
    in_ts = list(_iter_tensors((q, k_t, v_t)))
    out_ts = list(_iter_tensors(out))
    return modeled_cost(
        policy,
        kind="sdpa",
        flops_fwd=cost.total,
        bytes_read=_dedup_tensor_bytes(in_ts),
        bytes_write=sum(_tensor_nbytes(t) for t in out_ts[:1]),
        unit_flops=cost.units,
        extra_attrs={
            "batch": b_sz,
            "b_heads": b_sz * heads,
            "kv_heads_total": b_sz * h_kv,
            "k_heads_total": b_sz * h_k,
            "v_heads_total": b_sz * h_v,
            "h_q": heads,
            "h_k": h_k,
            "h_v": h_v,
            "h_kv": h_kv,
            "m": n_q,
            "n": n_kv,
            "n_q": n_q,
            "n_kv": n_kv,
            "d": d_head,
            "d_head": d_head,
            "d_qk": d_head,
            "d_v": d_v,
            "has_attn_mask": False,
            "attn_mask_bytes": 0,
            "attn_mask_is_float": False,
            "attn_mask_is_bool": False,
            "is_causal": causal,
            "causal_alignment": policy.alignment,
            "window_size": (w_left, w_right),
            "has_window_mask": has_window,
            "has_softcap": has_softcap,
            "softcap": softcap if has_softcap else None,
            "valid_pairs": int(valid_pairs),
            "dropout_p": dropout_p,
            "scale": scale,
            "layout": layout,
            "q_shape": q_sh,
            "k_shape": k_sh,
            "v_shape": v_sh,
            "out_shape": o_sh,
        },
    )


def _sdpa_meta(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> torch.Tensor:
    del dropout_p, scale
    _, out_shape = _sdpa_validate_and_broadcast_shape(
        query,
        key,
        value,
        attn_mask=attn_mask,
        is_causal=bool(is_causal),
        enable_gqa=bool(enable_gqa),
    )
    return torch.empty(out_shape, device=query.device, dtype=query.dtype)


def _sdpa_cost(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
    *,
    out: Any = None,
    _policy: CustomPolicy | None = None,
) -> CustomOpCost:
    policy: CustomPolicy = _policy or CUSTOM_OPERATORS["scaled_dot_product_attention"]
    out_lead, out_shape = _sdpa_validate_and_broadcast_shape(
        query,
        key,
        value,
        attn_mask=attn_mask,
        is_causal=bool(is_causal),
        enable_gqa=bool(enable_gqa),
    )
    b_heads = 1
    for s in out_lead:
        b_heads *= int(s)
    k_heads_total = 1
    for s in key.shape[:-2]:
        k_heads_total *= int(s)
    v_heads_total = 1
    for s in value.shape[:-2]:
        v_heads_total *= int(s)
    batch_prod = 1
    if len(out_lead) >= 2:
        for s in out_lead[:-1]:
            batch_prod *= int(s)
    h_q = int(out_lead[-1]) if len(out_lead) >= 2 else int(b_heads)
    h_k = int(key.shape[-3]) if key.dim() >= 3 else 1
    h_v = int(value.shape[-3]) if value.dim() >= 3 else 1
    h_kv = h_k if h_k == h_v else h_q
    kv_heads_total = (
        k_heads_total if (h_k == h_v and k_heads_total == v_heads_total) else b_heads
    )
    n_q = int(query.shape[-2])
    d_qk = int(query.shape[-1])
    n_kv = int(key.shape[-2])
    d_v = int(value.shape[-1])
    causal = bool(is_causal)
    mask_is_tensor = torch.is_tensor(attn_mask)
    mask_bytes = int(_tensor_nbytes(attn_mask)) if mask_is_tensor else 0

    valid_pairs = (
        _causal_valid_pairs(n_q, n_kv, alignment=policy.alignment)
        if causal
        else max(0, n_q) * max(0, n_kv)
    )
    pairs: int = b_heads * valid_pairs
    cost: AttentionWork = attention_work(pairs, d_qk, d_v, masked=attn_mask is not None)
    in_ts = [t for t in (query, key, value, attn_mask) if torch.is_tensor(t)]
    out_ts = list(_iter_tensors(out))
    return modeled_cost(
        policy,
        kind="sdpa",
        flops_fwd=cost.total,
        bytes_read=_dedup_tensor_bytes(in_ts),
        bytes_write=sum(_tensor_nbytes(t) for t in out_ts),
        unit_flops=cost.units,
        is_builtin_aten=True,
        extra_attrs={
            "batch": batch_prod,
            "b_heads": b_heads,
            "kv_heads_total": kv_heads_total,
            "k_heads_total": k_heads_total,
            "v_heads_total": v_heads_total,
            "h_q": h_q,
            "h_k": h_k,
            "h_v": h_v,
            "h_kv": h_kv,
            "m": n_q,
            "n": n_kv,
            "n_q": n_q,
            "n_kv": n_kv,
            "d": d_qk,
            "d_head": d_qk,
            "d_qk": d_qk,
            "d_v": d_v,
            "has_attn_mask": bool(attn_mask is not None),
            "attn_mask_bytes": mask_bytes,
            "attn_mask_is_float": bool(
                mask_is_tensor and attn_mask.is_floating_point()
            ),
            "attn_mask_is_bool": bool(mask_is_tensor and attn_mask.dtype == torch.bool),
            "attn_mask_shape": tuple(int(s) for s in attn_mask.shape)
            if mask_is_tensor
            else (),
            "is_causal": causal,
            "causal_alignment": policy.alignment,
            "dropout_p": float(dropout_p),
            "scale": float(scale) if scale is not None else None,
            "enable_gqa": bool(enable_gqa),
            "layout": "bhsd",
            "q_shape": tuple(int(s) for s in query.shape),
            "k_shape": tuple(int(s) for s in key.shape),
            "v_shape": tuple(int(s) for s in value.shape),
            "out_shape": out_shape,
        },
    )
