"""Prepack square CUDA GEMMs for block-scaled format calibration."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import torch
from torch.nn import functional as F


def prepare_scaled_mm(device: torch.device, n: int, fmt: str) -> Callable[[], torch.Tensor] | None:
    # Full MX blocks and 16-byte row alignment even with two FP4 values per byte.
    if n <= 0 or n % 32 or fmt not in ("mxfp8", "mxfp4", "nvfp4"):
        return None

    fp8 = fmt == "mxfp8"
    nv = fmt == "nvfp4"
    try:
        scaled_mm = F.scaled_mm
        swizzle = F.SwizzleType.SWIZZLE_32_4_4
        recipe = F.ScalingType.BlockWise1x16 if nv else F.ScalingType.BlockWise1x32
        dtype = torch.float8_e4m3fn if fp8 else torch.float4_e2m1fn_x2
        scale_dtype = torch.float8_e4m3fn if nv else torch.float8_e8m0fnu
    except AttributeError:  # Older PyTorch builds lack these APIs or dtypes.
        return None

    data = torch.randint(256, (2, n, n if fp8 else n // 2), dtype=torch.uint8, device=device)
    if fp8:
        data.bitwise_and_(0xBF)  # Clear the high exponent bit to exclude E4M3 NaNs.
    a, b = data.view(dtype).unbind()

    # cuBLASLt swizzles 128 rows by 4 scales. Unit scales are permutation-invariant;
    # pad only the scale tiles, never the GEMM dimensions.
    blocks = n // (16 if nv else 32)
    tiles = ((n + 127) // 128) * ((blocks + 3) // 4)
    scale = torch.full((tiles * 512,), 0x38 if nv else 0x7F, dtype=torch.uint8, device=device)
    scale = scale.view(scale_dtype)
    return partial(
        scaled_mm,
        a,
        b.T,
        scale,
        recipe,
        scale,
        recipe,
        swizzle,
        swizzle,
        output_dtype=torch.bfloat16,
    )
