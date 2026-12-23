"""Shape and work adapters for scan operators."""

from __future__ import annotations

from typing import Any

import torch

from ..aten import _iter_tensors, _tensor_nbytes
from ..operator_policy import CUSTOM_OPERATORS, CustomPolicy, work
from .base import (
    CustomOpCost,
    _dedup_tensor_bytes,
    modeled_cost,
)


def _selective_scan_meta(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None = None,
    *rest: Any,
    **kwargs: Any,
) -> Any:
    return_last_state = bool(kwargs.get("return_last_state", False))
    oflex = kwargs.get("oflex", None)
    # Disambiguate mamba_ssm signature `(..., D, z, delta_bias, delta_softplus, return_last_state)`
    # vs VMamba csms6s signature `(..., D, delta_bias, delta_softplus, oflex, backend)`
    # vs _SelectiveScanOflex.apply `(u, delta, A, B, C, D, delta_bias, delta_softplus, nrows, backnrows, oflex)`
    if oflex is None:
        if len(rest) >= 5 and isinstance(rest[4], bool):
            oflex = rest[4]
        elif (
            len(rest) >= 3
            and isinstance(rest[2], bool)
            and (not torch.is_tensor(rest[0]) or rest[0].dim() == 1)
        ):
            # In csms6s: rest = (delta_bias, delta_softplus, oflex, backend)
            oflex = rest[2]
    if (
        not return_last_state
        and len(rest) >= 4
        and isinstance(rest[3], bool)
        and (rest[0] is None or (torch.is_tensor(rest[0]) and rest[0].dim() == u.dim()))
    ):
        return_last_state = rest[3]

    out_dtype = u.dtype
    if oflex is True and u.dtype in (torch.float16, torch.bfloat16):
        out_dtype = torch.float32

    out = torch.empty(u.shape, device=u.device, dtype=out_dtype)
    if return_last_state:
        d_state = int(A.shape[-1])
        state_dtype = torch.complex64 if A.is_complex() else torch.float32
        last_state = torch.empty(
            (u.shape[0], u.shape[1], d_state), device=u.device, dtype=state_dtype
        )
        return out, last_state
    return out


def _selective_scan_cost(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None = None,
    *rest: Any,
    out: Any = None,
    _policy: CustomPolicy | None = None,
    **kwargs: Any,
) -> CustomOpCost:
    policy: CustomPolicy = _policy or CUSTOM_OPERATORS["selective_scan_fn"]
    batch = int(u.shape[0])
    d_inner = int(u.shape[1])
    seqlen = int(u.shape[-1])
    d_state = int(A.shape[-1])
    is_cplx = A.is_complex() or B.is_complex() or C.is_complex()

    z = kwargs.get("z", None)
    if (
        z is None
        and len(rest) >= 1
        and torch.is_tensor(rest[0])
        and rest[0].dim() == u.dim()
    ):
        z = rest[0]
    delta_softplus = bool(kwargs.get("delta_softplus", False))
    if not delta_softplus:
        for r in rest[:3]:
            if isinstance(r, bool):
                delta_softplus = r
                break

    flops: float = work(
        "scan",
        elements=batch * d_inner * seqlen,
        state=d_state,
        complex_state=int(is_cplx),
        skip=int(D is not None),
        softplus=int(delta_softplus),
        gate=int(z is not None),
    )

    in_ts = [t for t in _iter_tensors((u, delta, A, B, C, D, rest, kwargs))]
    out_ts = list(_iter_tensors(out))
    q_read = _dedup_tensor_bytes(in_ts)
    q_write = sum(_tensor_nbytes(t) for t in out_ts)

    w_sfu: float = work("scan_sfu", work=flops)
    if w_sfu > flops:
        raise ValueError("scan_sfu exceeds total scan work")
    w_alu: float = flops - w_sfu

    return modeled_cost(
        policy,
        kind="ssm_scan",
        flops_fwd=flops,
        bytes_read=q_read,
        bytes_write=q_write,
        unit_flops={"tensor": 0.0, "alu": w_alu, "sfu": w_sfu},
    )


def _selective_scan_chunk_meta(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int = 64,
    *rest: Any,
    _policy: CustomPolicy | None = None,
    **kwargs: Any,
) -> Any:
    policy: CustomPolicy = _policy or CUSTOM_OPERATORS["mamba_chunk_scan"]
    del dt, B, C, chunk_size, rest
    return_final = bool(kwargs.get("return_final_states", False))
    out = torch.empty_like(x)
    if return_final:
        # x: (B, L, H, P) or (B, H, L, P), A: (H,) or (H, N)
        b_sz = int(x.shape[0])
        h_heads = int(A.shape[0])
        p_dim = int(x.shape[-1])
        d_state = int(A.shape[-1]) if A.dim() > 1 else policy.shape["fallback_state"]
        final_st = torch.empty(
            (b_sz, h_heads, p_dim, d_state), device=x.device, dtype=torch.float32
        )
        return out, final_st
    return out


def _selective_scan_chunk_cost(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int = 64,
    *rest: Any,
    out: Any = None,
    _policy: CustomPolicy | None = None,
    **kwargs: Any,
) -> CustomOpCost:
    policy: CustomPolicy = _policy or CUSTOM_OPERATORS["mamba_chunk_scan"]
    b_sz = int(x.shape[0])
    seqlen = int(x.shape[1]) if x.dim() == 4 else int(x.shape[-1])
    d_inner = int(x.numel() // max(1, b_sz * seqlen))
    d_state = int(B.shape[-1]) if B.dim() >= 3 else policy.shape["fallback_state"]
    flops_tc: float = work(
        "scan_chunk_tc", elements=b_sz * seqlen * d_inner, state=d_state
    )
    flops_alu: float = work(
        "scan_chunk_alu", elements=b_sz * seqlen * d_inner, state=d_state
    )
    flops: float = flops_tc + flops_alu
    sfu: float = work("scan_chunk_sfu", scalar=flops_alu)
    if sfu > flops_alu:
        raise ValueError("scan_chunk_sfu exceeds scalar work")

    in_ts = list(_iter_tensors((x, dt, A, B, C, rest, kwargs)))
    out_ts = list(_iter_tensors(out))
    return modeled_cost(
        policy,
        kind="ssm_scan",
        flops_fwd=flops,
        bytes_read=_dedup_tensor_bytes(in_ts),
        bytes_write=sum(_tensor_nbytes(t) for t in out_ts),
        unit_flops={"tensor": flops_tc, "alu": flops_alu - sfu, "sfu": sfu},
    )


def _cross_scan_meta(
    x: torch.Tensor,
    in_channel_first: bool = True,
    out_channel_first: bool = True,
    one_by_one: bool = False,
    scans: int = 0,
    *rest: Any,
    _policy: CustomPolicy | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    policy: CustomPolicy = _policy or CUSTOM_OPERATORS["cross_scan_fn"]
    del scans, rest, kwargs
    if one_by_one:
        if in_channel_first:
            b, k, c, h, w = x.shape
        else:
            b, h, w, k, c = x.shape
    else:
        k = policy.shape["directions"]
        if in_channel_first:
            b, c, h, w = x.shape
        else:
            b, h, w, c = x.shape
    l_seq = int(h) * int(w)
    shape = (b, k, c, l_seq) if out_channel_first else (b, l_seq, k, c)
    return torch.empty(shape, device=x.device, dtype=x.dtype)


def _cross_scan_cost(
    x: torch.Tensor,
    *rest: Any,
    out: Any = None,
    _policy: CustomPolicy | None = None,
    **kwargs: Any,
) -> CustomOpCost:
    policy: CustomPolicy = _policy or CUSTOM_OPERATORS["cross_scan_fn"]
    del rest, kwargs
    q_read = _tensor_nbytes(x)
    q_write = (
        _tensor_nbytes(out)
        if torch.is_tensor(out)
        else policy.shape["directions"] * q_read
    )
    return modeled_cost(
        policy,
        kind="spatial_mem",
        flops_fwd=0.0,
        bytes_read=q_read,
        bytes_write=q_write,
    )


def _cross_merge_meta(
    y: torch.Tensor,
    in_channel_first: bool = True,
    out_channel_first: bool = True,
    one_by_one: bool = False,
    scans: int = 0,
    *rest: Any,
    **kwargs: Any,
) -> torch.Tensor:
    del scans, rest, kwargs
    if y.dim() == 5:
        if out_channel_first:
            b, k, c, h, w = y.shape
        else:
            b, h, w, k, c = y.shape
        l_seq = int(h) * int(w)
    else:
        if out_channel_first:
            b, k, c, l_seq = y.shape
        else:
            b, l_seq, k, c = y.shape
    if one_by_one:
        shape = (b, k, c, l_seq) if in_channel_first else (b, l_seq, k, c)
    else:
        shape = (b, c, l_seq) if in_channel_first else (b, l_seq, c)
    return torch.empty(shape, device=y.device, dtype=y.dtype)


def _cross_merge_cost(
    y: torch.Tensor,
    in_channel_first: bool = True,
    out_channel_first: bool = True,
    one_by_one: bool = False,
    *rest: Any,
    out: Any = None,
    _policy: CustomPolicy | None = None,
    **kwargs: Any,
) -> CustomOpCost:
    policy: CustomPolicy = _policy or CUSTOM_OPERATORS["cross_merge_fn"]
    del rest, kwargs
    directions: int = int(y.shape[1 if out_channel_first else -2])
    if not torch.is_tensor(out):
        out = _cross_merge_meta(y, in_channel_first, out_channel_first, one_by_one)
    out_el: int = int(out.numel())
    flops: float = (
        0.0
        if one_by_one
        else work("cross_merge", outputs=out_el, directions=directions)
    )
    return modeled_cost(
        policy,
        kind="spatial_mem",
        flops_fwd=flops,
        bytes_read=_tensor_nbytes(y),
        bytes_write=_tensor_nbytes(out),
        unit_flops={"tensor": 0.0, "alu": flops, "sfu": 0.0},
    )
