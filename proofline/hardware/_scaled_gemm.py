from collections.abc import Callable
from functools import partial

import torch
from torch.nn import functional as F


def prepare_scaled_mm(device: torch.device, n: int, fmt: str) -> Callable[[], torch.Tensor] | None:
    if n <= 0 or n % 32 or fmt not in ("mxfp8", "mxfp4", "nvfp4"):
        return None

    fp8 = fmt == "mxfp8"
    try:
        scaled_mm = F.scaled_mm
        swizzle = F.SwizzleType.SWIZZLE_32_4_4
        dtype = torch.float8_e4m3fn if fp8 else torch.float4_e2m1fn_x2
        if fmt == "nvfp4":
            recipe, block = F.ScalingType.BlockWise1x16, 16
            scale_dtype, one = torch.float8_e4m3fn, 0x38
        else:
            recipe, block = F.ScalingType.BlockWise1x32, 32
            scale_dtype, one = torch.float8_e8m0fnu, 0x7F
    except AttributeError:
        return None

    data = torch.randint(256, (2, n, n if fp8 else n // 2), dtype=torch.uint8, device=device)
    if fp8:
        data.bitwise_and_(0xBF)  # Exclude E4M3 NaNs.
    a, b = data.view(dtype).unbind()

    # Unit scales need padding to 128x4 tiles but no swizzle.
    tiles = ((n + 127) // 128) * ((n // block + 3) // 4)
    scale = torch.full((tiles * 512,), one, dtype=torch.uint8, device=device).view(scale_dtype)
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
