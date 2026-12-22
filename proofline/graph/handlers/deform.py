"""Shape and work adapters for deform operators."""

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


def _dcn_output_hw(
    h_in: int,
    w_in: int,
    kernel_h: int,
    kernel_w: int,
    stride_h: int,
    stride_w: int,
    pad_h: int,
    pad_w: int,
    dilation_h: int,
    dilation_w: int,
) -> tuple[int, int]:
    h_out: float = work(
        "deform_extent",
        size=h_in,
        kernel=kernel_h,
        stride=stride_h,
        pad=pad_h,
        dilation=dilation_h,
    )
    w_out: float = work(
        "deform_extent",
        size=w_in,
        kernel=kernel_w,
        stride=stride_w,
        pad=pad_w,
        dilation=dilation_w,
    )
    shape: tuple[int, int] = (int(h_out), int(w_out))
    if shape != (h_out, w_out):
        raise ValueError("deform_extent must produce integer sizes")
    return shape


def _dcnv4_meta(
    input_t: torch.Tensor,
    offset_mask: torch.Tensor,
    kernel_h: int | None = None,
    kernel_w: int | None = None,
    stride_h: int | None = None,
    stride_w: int | None = None,
    pad_h: int | None = None,
    pad_w: int | None = None,
    dilation_h: int | None = None,
    dilation_w: int | None = None,
    group: int | None = None,
    group_channels: int | None = None,
    offset_scale: float = 1.0,
    im2col_step: int = 256,
    remove_center: int | bool = 0,
    *rest: Any,
    _policy: CustomPolicy | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    policy: CustomPolicy = _policy or CUSTOM_OPERATORS["dcnv4_func"]
    del group, group_channels, offset_scale, im2col_step, remove_center, rest, kwargs
    b_sz = int(input_t.shape[0])
    c_dim = int(input_t.shape[-1])
    if input_t.dim() == 4:
        h_out, w_out = _dcn_output_hw(
            int(input_t.shape[1]),
            int(input_t.shape[2]),
            policy.shape["kernel_h"] if kernel_h is None else int(kernel_h),
            policy.shape["kernel_w"] if kernel_w is None else int(kernel_w),
            policy.shape["stride_h"] if stride_h is None else int(stride_h),
            policy.shape["stride_w"] if stride_w is None else int(stride_w),
            policy.shape["pad_h"] if pad_h is None else int(pad_h),
            policy.shape["pad_w"] if pad_w is None else int(pad_w),
            policy.shape["dilation_h"] if dilation_h is None else int(dilation_h),
            policy.shape["dilation_w"] if dilation_w is None else int(dilation_w),
        )
        return torch.empty(
            (b_sz, h_out, w_out, c_dim), device=input_t.device, dtype=input_t.dtype
        )
    l_out = (
        int(offset_mask.shape[1])
        if offset_mask.dim() == 3
        else int(offset_mask.shape[1] * offset_mask.shape[2])
    )
    return torch.empty((b_sz, l_out, c_dim), device=input_t.device, dtype=input_t.dtype)


def _dcnv4_cost(
    input_t: torch.Tensor,
    offset_mask: torch.Tensor,
    kernel_h: int | None = None,
    kernel_w: int | None = None,
    stride_h: int | None = None,
    stride_w: int | None = None,
    pad_h: int | None = None,
    pad_w: int | None = None,
    dilation_h: int | None = None,
    dilation_w: int | None = None,
    group: int | None = None,
    group_channels: int | None = None,
    offset_scale: float = 1.0,
    im2col_step: int = 256,
    remove_center: int | bool = 0,
    *rest: Any,
    out: Any = None,
    _policy: CustomPolicy | None = None,
    _mask: torch.Tensor | None = None,
    **kwargs: Any,
) -> CustomOpCost:
    policy: CustomPolicy = _policy or CUSTOM_OPERATORS["dcnv4_func"]
    del (
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dilation_h,
        dilation_w,
        group_channels,
        offset_scale,
        im2col_step,
        rest,
        kwargs,
    )
    b_sz = int(input_t.shape[0])
    c_dim = int(input_t.shape[-1])
    out_t = out if torch.is_tensor(out) else input_t
    l_out = int(out_t.numel() // max(1, b_sz * c_dim))
    g = max(1, policy.shape["group"] if group is None else int(group))
    k_pts: float = work(
        "deform_points",
        kernel_h=policy.shape["kernel_h"] if kernel_h is None else int(kernel_h),
        kernel_w=policy.shape["kernel_w"] if kernel_w is None else int(kernel_w),
        remove_center=int(bool(remove_center)),
    )
    flops = work("deform", samples=b_sz * l_out * k_pts, channels=c_dim, groups=g)
    q_read: int = _dedup_tensor_bytes(
        list(_iter_tensors((input_t, offset_mask, _mask)))
    )
    q_write = _tensor_nbytes(out_t)
    return modeled_cost(
        policy,
        kind="deform_conv",
        flops_fwd=flops,
        bytes_read=q_read,
        bytes_write=q_write,
        unit_flops={"tensor": 0.0, "alu": flops, "sfu": 0.0},
    )


def _dcnv3_meta(
    input_t: torch.Tensor,
    offset: torch.Tensor,
    mask: torch.Tensor,
    *args: Any,
    _policy: CustomPolicy | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """DCNv3 supplies offset and mask separately, with the same spatial transform."""
    policy: CustomPolicy = _policy or CUSTOM_OPERATORS["dcnv3_func"]
    return _dcnv4_meta(input_t, offset, *args, _policy=policy, **kwargs)


def _dcnv3_cost(
    input_t: torch.Tensor,
    offset: torch.Tensor,
    mask: torch.Tensor,
    *args: Any,
    _policy: CustomPolicy | None = None,
    **kwargs: Any,
) -> CustomOpCost:
    policy: CustomPolicy = _policy or CUSTOM_OPERATORS["dcnv3_func"]
    return _dcnv4_cost(input_t, offset, *args, _policy=policy, _mask=mask, **kwargs)


def _ms_deform_attn_meta(
    value: torch.Tensor,
    value_spatial_shapes: Any,
    value_level_start_index: Any = None,
    sampling_loc_or_packed: torch.Tensor | None = None,
    attn_weight: torch.Tensor | None = None,
    *rest: Any,
    **kwargs: Any,
) -> torch.Tensor:
    del value_spatial_shapes, value_level_start_index, attn_weight, rest, kwargs
    # value: (B, S_in, M_heads, D_head), sampling_loc_or_packed: (B, L_q, M_heads, ...)
    b_sz = int(value.shape[0])
    m_heads = int(value.shape[2])
    d_head = int(value.shape[3])
    l_q = (
        int(sampling_loc_or_packed.shape[1])
        if torch.is_tensor(sampling_loc_or_packed)
        else int(value.shape[1])
    )
    # Packed and separate attention weights produce the same output layout.
    return torch.empty(
        (b_sz, l_q, m_heads * d_head), device=value.device, dtype=value.dtype
    )


def _ms_deform_attn_cost(
    value: torch.Tensor,
    value_spatial_shapes: Any,
    value_level_start_index: Any = None,
    sampling_loc_or_packed: torch.Tensor | None = None,
    attn_weight: torch.Tensor | None = None,
    *rest: Any,
    out: Any = None,
    _policy: CustomPolicy | None = None,
    **kwargs: Any,
) -> CustomOpCost:
    policy: CustomPolicy = _policy or CUSTOM_OPERATORS["ms_deform_attn_func"]
    del rest, kwargs
    b_sz, _, m_heads, d_head = (int(s) for s in value.shape)
    c_dim = m_heads * d_head
    l_q = (
        int(sampling_loc_or_packed.shape[1])
        if torch.is_tensor(sampling_loc_or_packed)
        else int(value.shape[1])
    )
    if torch.is_tensor(attn_weight) and attn_weight.dim() >= 5:
        total_pts = int(attn_weight.shape[3]) * int(attn_weight.shape[4])
    elif torch.is_tensor(sampling_loc_or_packed) and sampling_loc_or_packed.dim() == 6:
        total_pts = int(sampling_loc_or_packed.shape[3]) * int(
            sampling_loc_or_packed.shape[4]
        )
    elif torch.is_tensor(sampling_loc_or_packed) and sampling_loc_or_packed.dim() == 4:
        # FlashDeformAttn packed (B, L_q, M, L * K * 3)
        total_pts = max(1, int(sampling_loc_or_packed.shape[-1]) // 3)
    else:
        total_pts = policy.shape["fallback_points"]
    flops = work(
        "deform", samples=b_sz * l_q * total_pts, channels=c_dim, groups=m_heads
    )
    in_ts = [
        t
        for t in _iter_tensors(
            (
                value,
                value_spatial_shapes,
                value_level_start_index,
                sampling_loc_or_packed,
                attn_weight,
            )
        )
    ]
    out_ts = list(_iter_tensors(out))
    return modeled_cost(
        policy,
        kind="deform_conv",
        flops_fwd=flops,
        bytes_read=_dedup_tensor_bytes(in_ts),
        bytes_write=sum(_tensor_nbytes(t) for t in out_ts),
        unit_flops={"tensor": 0.0, "alu": flops, "sfu": 0.0},
    )
