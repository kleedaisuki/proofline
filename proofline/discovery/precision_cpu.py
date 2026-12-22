"""Lazy CPU calibration, fake quantization and empirical parity probes."""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping

from proofline._utils import strict_int as _strict_int
from proofline.discovery.accuracy_model import _sqnr_db_from_rel_err
from proofline.discovery.precision_policy import AccuracyRecipe, noise_policy
from proofline.discovery.precision_probes import (
    Limits,
    ProbeFormats,
    Sampling,
    limits,
    probe_formats,
    sampling,
)
from proofline.evidence.formats import ALIASES, FORMATS


def _hadamard(flat: Any, block: int) -> Any:
    """Normalized Walsh-Hadamard on each aligned power-of-two block; self-inverse."""
    import torch

    h: torch.Tensor = flat.view(-1, block)
    stride: int = 1
    while stride < block:
        pairs: torch.Tensor = h.view(-1, block // (2 * stride), 2, stride)
        a: torch.Tensor = pairs[:, :, 0, :]
        b: torch.Tensor = pairs[:, :, 1, :]
        h = torch.cat([a + b, a - b], dim=-1).view(-1, block)
        stride *= 2
    return (h * (1.0 / math.sqrt(block))).reshape(-1)


def _round_grid(values: Any, maximum: float, min_exp: int, fraction_bits: int) -> Any:
    """Round a real tensor to a signed binary grid including subnormals."""
    import torch

    clipped: torch.Tensor = torch.clamp(values, -maximum, maximum)
    magnitude: torch.Tensor = clipped.abs()
    minimum: float = math.ldexp(1.0, min_exp - fraction_bits)
    exponent: torch.Tensor = torch.floor(torch.log2(torch.clamp(magnitude, min=minimum)))
    step: torch.Tensor = torch.pow(2.0, torch.clamp(exponent, min=min_exp) - fraction_bits)
    rounded: torch.Tensor = torch.round(clipped / step) * step
    return torch.where(magnitude == 0.0, torch.zeros_like(rounded), torch.clamp(rounded, -maximum, maximum))


def _binary_grid(values: Any, key: str) -> Any:
    layout: Mapping[str, float | int] = FORMATS[key]
    return _round_grid(
        values, float(layout["max_val"]), int(layout["min_normal_exp"]), int(layout["sig_bits"]) - 1
    )


def _fake_quant_tensor_torch(
    x: Any,
    fmt: str,
    *,
    block_size: int = 0,
    scale_dtype: str | None = None,
    hadamard_rotation: bool = False,
) -> Any:
    """Pure-PyTorch CPU fake-quantizer matching IEEE/OCP bit grids (zero NumPy, zero GPU)."""
    import torch

    fmt = ALIASES.get(fmt, fmt)
    xf = x.detach().to(dtype=torch.float32)
    if fmt in ("fp32", "fp64"):
        # The reference observations are already rounded to FP32.
        return xf
    if fmt == "bf16":
        return xf.to(torch.bfloat16).to(torch.float32)
    if fmt == "fp16":
        return xf.to(torch.float16).to(torch.float32)
    if fmt == "tf32":
        # Round-to-nearest-even truncation of bottom 13 mantissa bits of IEEE binary32
        bits = xf.contiguous().view(torch.int32)
        lsb = (bits >> 13) & 1
        rounded = bits + (0xFFF + lsb)
        tf32_bits = rounded & (~0x1FFF)
        out = tf32_bits.view(torch.float32)
        # Preserve Inf/NaN
        non_fin = ~torch.isfinite(xf)
        return torch.where(non_fin, xf, out)

    orig_shape = xf.shape
    flat = xf.reshape(-1)
    n_el = flat.numel()
    if n_el == 0:
        return xf

    settings: Sampling = sampling()
    formats: ProbeFormats = probe_formats()
    rot_pad: int = 0
    if hadamard_rotation:
        rot_pad = (-n_el) % settings.hadamard_block
        if rot_pad:
            flat = torch.cat([flat, torch.zeros(rot_pad, dtype=torch.float32)])
        flat = _hadamard(flat, settings.hadamard_block)

    blk = n_el if block_size <= 0 else int(block_size)
    blk_pad = (-flat.numel()) % blk
    if blk_pad:
        flat_blk = torch.cat([flat, torch.zeros(blk_pad, dtype=torch.float32)])
    else:
        flat_blk = flat
    groups = flat_blk.view(-1, blk)

    def _quant_scale(raw_scale: Any) -> Any:
        scale: torch.Tensor = torch.clamp(raw_scale, min=settings.scale_floor)
        if scale_dtype == "e8m0":
            return torch.pow(2.0, torch.ceil(torch.log2(scale)))
        if scale_dtype == "e4m3":
            minimum: float = math.ldexp(1.0, int(FORMATS["fp8_e4m3"]["sub_step_exp"]))
            return torch.clamp(_binary_grid(scale, "fp8_e4m3"), min=minimum)
        if scale_dtype == "fp16":
            return torch.clamp(scale.to(torch.float16).to(torch.float32), min=settings.fp16_scale_floor)
        return scale

    amax: torch.Tensor = groups.abs().amax(dim=-1, keepdim=True)
    maximum: float
    q_groups: torch.Tensor
    if fmt == "mxfp6":
        maximum = formats.mxfp6_max
        sc = _quant_scale(amax / maximum)
        q_groups = (
            _round_grid(groups / sc, maximum, formats.mxfp6_min_exp, formats.mxfp6_fraction_bits) * sc
        )
    elif fmt == "fp4":
        maximum = formats.e2m1_levels[-1]
        sc = _quant_scale(amax / maximum)
        values: torch.Tensor = groups / sc
        levels: torch.Tensor = torch.tensor(formats.e2m1_levels, dtype=torch.float32)
        # Ordered midpoints avoid a (numel × codebook_size) distance matrix.
        # Lower-bound lookup matches argmin's first-index rule at exact ties.
        midpoints: torch.Tensor = (levels[:-1] + levels[1:]) * 0.5
        index: torch.Tensor = torch.bucketize(values.abs(), midpoints, right=False)
        q_groups = torch.sign(values) * levels[index] * sc
    elif fmt in formats.integral_maxima:
        maximum = float(formats.integral_maxima[fmt])
        sc = _quant_scale(amax / maximum)
        q_groups = torch.clamp(torch.round(groups / sc), -maximum, maximum) * sc
    elif fmt in FORMATS:
        maximum = float(FORMATS[fmt]["max_val"])
        if block_size <= 0 and float(amax.max()) > maximum:
            q_groups = _binary_grid(groups, fmt)
        else:
            sc = _quant_scale(amax / maximum)
            q_groups = _binary_grid(groups / sc, fmt) * sc
    else:
        raise ValueError(f"CPU quantization model unavailable for {fmt!r}")

    out_flat = q_groups.reshape(-1)
    if blk_pad:
        out_flat = out_flat[:-blk_pad]

    if hadamard_rotation:
        out_flat = _hadamard(out_flat, settings.hadamard_block)
        if rot_pad:
            out_flat = out_flat[:-rot_pad]

    return out_flat.view(orig_shape)


def _apply_sparse_24_torch(w: Any) -> Any:
    """Exact 2:4 magnitude pruning on the last dimension (keeps top-2 of every 4 elements)."""
    import torch

    wf = w.detach().to(torch.float32)
    flat = wf.reshape(-1)
    pad = (-flat.numel()) % 4
    if pad:
        flat = torch.cat([flat, torch.zeros(pad, dtype=torch.float32)])
    g = flat.view(-1, 4)
    _, top_idx = torch.topk(g.abs(), k=2, dim=-1, largest=True, sorted=False)
    mask = torch.zeros_like(g)
    mask.scatter_(1, top_idx, 1.0)
    pruned = (g * mask).reshape(-1)
    if pad:
        pruned = pruned[:-pad]
    return pruned.view(wf.shape)


def _apply_low_rank_svd_torch(w: Any, rank_ratio: float) -> Any:
    import torch

    wf = w.detach().to(torch.float32)
    if wf.ndim != 2:
        return wf
    r = max(1, int(round(min(wf.shape[0], wf.shape[1]) * float(rank_ratio))))
    u, s, vh = torch.linalg.svd(wf, full_matrices=False)
    return (u[:, :r] * s[:r]) @ vh[:r, :]


def _matmul_fp16_accum_torch(a: Any, b: Any, chunk_k: int | None = None) -> Any:
    """Simulate FP16-accumulated GEMM on CPU in K-chunks to capture real FP16 drift & overflow."""
    import torch

    chunk_k = sampling().accumulation_chunk if chunk_k is None else chunk_k
    k = a.shape[-1]
    acc = torch.zeros((*a.shape[:-1], b.shape[-1]), dtype=torch.float16)
    a16 = a.to(torch.float16)
    b16 = b.to(torch.float16)
    for k0 in range(0, k, chunk_k):
        k1 = min(k, k0 + chunk_k)
        # Compute chunk partial in float32 then cast + add in float16 (matches Tensor Core MMA FP16 accum)
        partial = torch.matmul(a16[..., k0:k1].to(torch.float32), b16[..., k0:k1, :].to(torch.float32)).to(
            torch.float16
        )
        acc = (acc + partial).to(torch.float16)
    return acc.to(torch.float32)


def _compute_empirical_metrics_torch(y_ref: Any, y_cand: Any) -> dict[str, Any]:
    import torch

    def _ovf_result() -> dict[str, Any]:
        return {
            "provenance": "MEASURED_CPU_REF",
            "overflow_detected": True,
            "max_abs_err": None,
            "max_rel_err": None,
            "rms_rel_err": None,
            "p99_rel_err": None,
            "sqnr_db": None,
            "cosine_sim": None,
        }

    ref_raw = y_ref.detach().reshape(-1)
    cand_raw = y_cand.detach().reshape(-1)
    if not bool(torch.isfinite(cand_raw).all().item()) or not bool(torch.isfinite(ref_raw).all().item()):
        return _ovf_result()
    # Compute norms and dot products in float64 to avoid spurious float32 squaring overflow on large finite tensors (~1e20..1e38)
    ref = ref_raw.to(torch.float64)
    cand = cand_raw.to(torch.float64)
    diff = (cand - ref).abs()
    ref_norm = float(torch.linalg.vector_norm(ref).item())
    diff_norm = float(torch.linalg.vector_norm(diff).item())
    cand_norm = float(torch.linalg.vector_norm(cand).item())
    rms_rel = diff_norm / max(ref_norm, 1e-12)
    policy: Sampling = sampling()
    rms_ref: float = ref_norm / math.sqrt(max(ref.numel(), 1))
    denom = torch.clamp(ref.abs(), min=max(policy.relative_floor, rms_ref * policy.relative_rms_fraction))
    rel_vec = diff / denom
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    max_rel = float(rel_vec.max().item()) if rel_vec.numel() else 0.0
    p99_rel = float(torch.quantile(rel_vec, 0.99).item()) if rel_vec.numel() else 0.0
    cos_denom = max(ref_norm * cand_norm, 1e-12)
    cos = float(torch.dot(ref, cand).item()) / cos_denom
    if not all(
        math.isfinite(v) for v in (ref_norm, diff_norm, cand_norm, rms_rel, max_abs, max_rel, p99_rel, cos)
    ):
        return _ovf_result()
    cos = max(-1.0, min(1.0, cos))
    return {
        "provenance": "MEASURED_CPU_REF",
        "overflow_detected": False,
        "max_abs_err": float(f"{max_abs:.6g}"),
        "max_rel_err": float(f"{max_rel:.6g}"),
        "rms_rel_err": float(f"{rms_rel:.6g}"),
        "p99_rel_err": float(f"{p99_rel:.6g}"),
        "sqnr_db": _sqnr_db_from_rel_err(rms_rel),
        "cosine_sim": round(cos, 6),
    }


def _winograd_conv2d_3x3_torch(
    x: Any,
    w: Any,
    *,
    tile_m: int,
    recipe: AccuracyRecipe,
) -> Any:
    """Exact Winograd F(2x2,3x3) or F(4x4,3x3) 2D convolution on CPU with transform-domain fake-quant."""
    import torch
    import torch.nn.functional as F

    if tile_m == 2:
        bt = torch.tensor(
            [[1.0, 0.0, -1.0, 0.0], [0.0, 1.0, 1.0, 0.0], [0.0, -1.0, 1.0, 0.0], [0.0, 1.0, 0.0, -1.0]],
            dtype=torch.float32,
        )
        gm = torch.tensor(
            [[1.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
        )
        at = torch.tensor(
            [[1.0, 1.0, 1.0, 0.0], [0.0, 1.0, -1.0, -1.0]],
            dtype=torch.float32,
        )
    else:
        bt = torch.tensor(
            [
                [4.0, 0.0, -5.0, 0.0, 1.0, 0.0],
                [0.0, -4.0, -4.0, 1.0, 1.0, 0.0],
                [0.0, 4.0, -4.0, -1.0, 1.0, 0.0],
                [0.0, -2.0, -1.0, 2.0, 1.0, 0.0],
                [0.0, 2.0, -1.0, -2.0, 1.0, 0.0],
                [0.0, 4.0, 0.0, -5.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
        )
        gm = torch.tensor(
            [
                [0.25, 0.0, 0.0],
                [-1.0 / 6.0, -1.0 / 6.0, -1.0 / 6.0],
                [-1.0 / 6.0, 1.0 / 6.0, -1.0 / 6.0],
                [1.0 / 24.0, 1.0 / 12.0, 1.0 / 6.0],
                [1.0 / 24.0, -1.0 / 12.0, 1.0 / 6.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
        )
        at = torch.tensor(
            [
                [1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
                [0.0, 1.0, -1.0, 2.0, -2.0, 0.0],
                [0.0, 1.0, 1.0, 4.0, 4.0, 0.0],
                [0.0, 1.0, -1.0, 8.0, -8.0, 1.0],
            ],
            dtype=torch.float32,
        )

    alpha = tile_m + 2
    n_b, _c_in, h, w_sp = x.shape
    c_out = w.shape[0]
    pad_h = (-h) % tile_m
    pad_w = (-w_sp) % tile_m
    xp = F.pad(x, (1, 1 + pad_w, 1, 1 + pad_h))
    hp, wp = h + pad_h, w_sp + pad_w
    tiles = xp.unfold(2, alpha, tile_m).unfold(3, alpha, tile_m)  # (N, Cin, th, tw, alpha, alpha)

    u_tr = torch.einsum("ia,ocab,jb->ocij", gm, w, gm)
    v_tr = torch.einsum("ia,nchwab,jb->nchwij", bt, tiles, bt)
    u_q = _fake_quant_tensor_torch(
        u_tr, recipe.weight_dtype, block_size=recipe.block_size, scale_dtype=recipe.scale_dtype
    )
    v_q = _fake_quant_tensor_torch(
        v_tr, recipe.act_dtype, block_size=recipe.block_size, scale_dtype=recipe.scale_dtype
    )
    if recipe.accum_dtype == "fp16":
        m_tr = torch.einsum(
            "ocij,nchwij->nohwij",
            u_q.to(torch.float16).to(torch.float32),
            v_q.to(torch.float16).to(torch.float32),
        )
        m_tr = m_tr.to(torch.float16).to(torch.float32)
    else:
        m_tr = torch.einsum("ocij,nchwij->nohwij", u_q, v_q)
    y_tiles = torch.einsum("ia,nohwab,jb->nohwij", at, m_tr, at)
    return y_tiles.permute(0, 1, 2, 4, 3, 5).reshape(n_b, c_out, hp, wp)[:, :, :h, :w_sp]


def _simulate_operator_cpu(
    recipe: AccuracyRecipe,
    op_family: str,
    spec: Mapping[str, Any],
    *,
    input_bound: float,
    outlier_ratio: float,
    seed: int = 0,
) -> dict[str, Any]:
    """Run a fast, capped-size CPU FP32-vs-recipe empirical calibration probe (0 GPU)."""
    import torch
    import torch.nn.functional as F

    fam = op_family.strip().lower()
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))

    cap: Limits = limits()
    policy: Sampling = sampling()
    sfu_error: float = policy.sfu_error_units * FORMATS["fp32"]["u"]

    def _make_act(shape: tuple[int, ...]) -> Any:
        # Scale Gaussian so max magnitude tracks input_bound; inject evenly-spaced outlier channels above the configured threshold
        sigma = max(
            policy.minimum_sigma, float(input_bound) / max(noise_policy().crest, float(outlier_ratio))
        )
        t = torch.randn(shape, generator=g, dtype=torch.float32) * sigma
        if outlier_ratio > policy.outlier_threshold and t.shape[-1] >= policy.outlier_min_channels:
            stride = min(policy.outlier_stride, t.shape[-1])
            t[..., ::stride] *= float(outlier_ratio) / noise_policy().crest
        return t

    if fam in ("gemm", "mlp", "moe"):
        m = min(int(spec["total_tokens" if fam == "moe" else "m"]), cap.matrix_m)
        n = min(int(spec["ffn_dim" if fam == "moe" else "n"]), cap.matrix_n)
        k = min(int(spec["hidden_dim" if fam == "moe" else "k"]), cap.matrix_k)
        x = _make_act((m, k))
        w = torch.randn((k, n), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(float(k)))
        y_ref = x @ w

        xq = _fake_quant_tensor_torch(
            x,
            recipe.act_dtype,
            block_size=recipe.block_size,
            scale_dtype=recipe.scale_dtype,
            hadamard_rotation=recipe.hadamard_rotation,
        )
        wq = w
        if recipe.sparse_24:
            wq = _apply_sparse_24_torch(wq.T).T
        if recipe.approx_alg == "low_rank_svd" and recipe.rank_ratio is not None:
            wq = _apply_low_rank_svd_torch(wq, recipe.rank_ratio)
        # Block-quantize and/or Hadamard-rotate weights along contraction axis K (last dim of w.T)
        wq = _fake_quant_tensor_torch(
            wq.T,
            recipe.weight_dtype,
            block_size=recipe.block_size,
            scale_dtype=recipe.scale_dtype,
            hadamard_rotation=recipe.hadamard_rotation,
        ).T

        if recipe.accum_dtype == "fp16":
            y_cand = _matmul_fp16_accum_torch(xq, wq)
        else:
            y_cand = xq @ wq
        return _compute_empirical_metrics_torch(y_ref, y_cand)

    if fam == "conv2d":
        groups_req = int(spec["groups"])
        c_in_req = int(spec["c_in"])
        c_out_req = int(spec["c_out"])
        groups = min(groups_req, cap.conv_channels)
        c_in_per_g = max(1, min(c_in_req // max(1, groups_req), max(1, cap.conv_channels // groups)))
        c_out_per_g = max(1, min(c_out_req // max(1, groups_req), max(1, cap.conv_channels // groups)))
        c_in = c_in_per_g * groups
        c_out = c_out_per_g * groups
        h = min(int(spec["h"]), cap.conv_height)
        w_sp = min(int(spec["w"]), cap.conv_width)
        kh = min(int(spec["kernel_size"]), cap.conv_kernel)
        pad = kh // 2
        # Place outlier channels along feature channel dim C (NHWC -> NCHW)
        x = _make_act((1, h, w_sp, c_in)).permute(0, 3, 1, 2).contiguous()
        wt = torch.randn((c_out, c_in_per_g, kh, kh), generator=g, dtype=torch.float32) * (
            1.0 / math.sqrt(float(c_in_per_g * kh * kh))
        )
        y_ref = F.conv2d(x, wt, padding=pad, groups=groups)

        if recipe.approx_alg in ("winograd_f2x2_3x3", "winograd_f4x4_3x3") and kh == 3 and groups == 1:
            tile_m = 2 if recipe.approx_alg == "winograd_f2x2_3x3" else 4
            y_cand = _winograd_conv2d_3x3_torch(x, wt, tile_m=tile_m, recipe=recipe)
            return _compute_empirical_metrics_torch(y_ref, y_cand)

        xq = (
            _fake_quant_tensor_torch(
                x.permute(0, 2, 3, 1).contiguous(),
                recipe.act_dtype,
                block_size=recipe.block_size,
                scale_dtype=recipe.scale_dtype,
                hadamard_rotation=recipe.hadamard_rotation,
            )
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        wq_2d = wt.reshape(c_out, -1)
        if recipe.sparse_24:
            wq_2d = _apply_sparse_24_torch(wq_2d)
        if recipe.approx_alg == "low_rank_svd" and recipe.rank_ratio is not None:
            wq_2d = _apply_low_rank_svd_torch(wq_2d, recipe.rank_ratio)
        wq = _fake_quant_tensor_torch(
            wq_2d,
            recipe.weight_dtype,
            block_size=recipe.block_size,
            scale_dtype=recipe.scale_dtype,
            hadamard_rotation=recipe.hadamard_rotation,
        ).reshape_as(wt)

        if recipe.accum_dtype == "fp16" and groups == 1:
            cols = F.unfold(xq, kernel_size=kh, padding=pad).transpose(1, 2)  # (1, H_out*W_out, Cin*kh*kh)
            y_flat = _matmul_fp16_accum_torch(cols, wq.reshape(c_out, -1).T)
            y_cand = y_flat.transpose(1, 2).reshape_as(y_ref)
        else:
            y_cand = F.conv2d(xq, wq, padding=pad, groups=groups)
            if recipe.accum_dtype == "fp16":
                y_cand = y_cand.to(torch.float16).to(torch.float32)
        return _compute_empirical_metrics_torch(y_ref, y_cand)

    if fam == "attention":
        q_l = min(int(spec["q_len"]), cap.query_length)
        kv_l = min(int(spec["kv_len"]), cap.kv_length)
        hd = min(int(spec["head_dim"]), cap.head_dim)
        scale = 1.0 / math.sqrt(float(hd))
        q = _make_act((q_l, hd))
        k = _make_act((kv_l, hd))
        v = _make_act((kv_l, hd))
        scores_ref = (q @ k.T) * scale
        p_ref = torch.softmax(scores_ref, dim=-1)
        y_ref = p_ref @ v

        qq = _fake_quant_tensor_torch(
            q, recipe.act_dtype, block_size=recipe.block_size, scale_dtype=recipe.scale_dtype
        )
        kq = _fake_quant_tensor_torch(
            k, recipe.weight_dtype, block_size=recipe.block_size, scale_dtype=recipe.scale_dtype
        )
        vq = _fake_quant_tensor_torch(
            v, recipe.weight_dtype, block_size=recipe.block_size, scale_dtype=recipe.scale_dtype
        )
        if recipe.accum_dtype == "fp16":
            sc = _matmul_fp16_accum_torch(qq, kq.T) * scale
        else:
            sc = (qq @ kq.T) * scale
        sc_shift = sc - sc.amax(dim=-1, keepdim=True)
        ex = torch.exp(sc_shift)
        if recipe.fast_math_sfu:
            # Model the configured exp2 perturbation in FP32 roundoff units.
            ex = ex * (1.0 + (torch.rand(ex.shape, generator=g) * 2.0 - 1.0) * sfu_error)
        p_cand = ex / torch.clamp(ex.sum(dim=-1, keepdim=True), min=1e-12)
        y_cand = _matmul_fp16_accum_torch(p_cand, vq) if recipe.accum_dtype == "fp16" else (p_cand @ vq)
        return _compute_empirical_metrics_torch(y_ref, y_cand)

    # reduction / rmsnorm / layernorm / softmax
    rows = min(int(spec["num_rows"]), cap.reduction_rows)
    dim = min(int(spec["hidden_dim"]), cap.reduction_width)
    x = _make_act((rows, dim))
    if fam == "softmax":
        y_ref = torch.softmax(x, dim=-1)
    elif fam == "layernorm":
        mu = x.mean(dim=-1, keepdim=True)
        var = ((x - mu) ** 2).mean(dim=-1, keepdim=True)
        y_ref = (x - mu) * torch.rsqrt(var + policy.norm_epsilon)
    elif fam == "reduction":
        y_ref = x.sum(dim=-1, keepdim=True)
    else:
        rms = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + policy.norm_epsilon)
        y_ref = x * rms

    xq = _fake_quant_tensor_torch(
        x, recipe.act_dtype, block_size=recipe.block_size, scale_dtype=recipe.scale_dtype
    )
    if fam == "softmax":
        s_in = xq.to(torch.float16) if recipe.accum_dtype == "fp16" else xq
        sh = s_in - s_in.amax(dim=-1, keepdim=True)
        ex = torch.exp(sh.to(torch.float32))
        if recipe.fast_math_sfu:
            ex = ex * (1.0 + (torch.rand(ex.shape, generator=g) * 2.0 - 1.0) * sfu_error)
        y_c = ex / torch.clamp(ex.sum(dim=-1, keepdim=True), min=1e-12)
    elif fam == "layernorm":
        acc = xq.to(torch.float16) if recipe.accum_dtype == "fp16" else xq
        mu = acc.mean(dim=-1, keepdim=True)
        var = ((acc - mu) * (acc - mu)).mean(dim=-1, keepdim=True)
        inv = torch.rsqrt(var.to(torch.float32) + policy.norm_epsilon)
        if recipe.fast_math_sfu:
            inv = inv * (1.0 + (torch.rand(inv.shape, generator=g) * 2.0 - 1.0) * sfu_error)
        y_c = (acc.to(torch.float32) - mu.to(torch.float32)) * inv
    elif fam == "reduction":
        if recipe.accum_dtype == "fp16":
            y_c = xq.to(torch.float16).sum(dim=-1, keepdim=True, dtype=torch.float16).to(torch.float32)
        else:
            y_c = xq.sum(dim=-1, keepdim=True)
    else:
        acc = xq.to(torch.float16) if recipe.accum_dtype == "fp16" else xq
        sq_m = (acc * acc).mean(dim=-1, keepdim=True)
        inv = torch.rsqrt(sq_m.to(torch.float32) + policy.norm_epsilon)
        if recipe.fast_math_sfu:
            inv = inv * (1.0 + (torch.rand(inv.shape, generator=g) * 2.0 - 1.0) * sfu_error)
        y_c = acc.to(torch.float32) * inv

    y_c = _fake_quant_tensor_torch(
        y_c, recipe.act_dtype, block_size=recipe.block_size, scale_dtype=recipe.scale_dtype
    )
    return _compute_empirical_metrics_torch(y_ref, y_c)


def evaluate_layer(mod: Any, x: Any, rec: AccuracyRecipe) -> Any:
    """One fake-quant implementation for isolated layer probes and composed models."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def quantize(tensor: Any, dtype: str) -> Any:
        return _fake_quant_tensor_torch(
            tensor,
            dtype,
            block_size=rec.block_size,
            scale_dtype=rec.scale_dtype,
            hadamard_rotation=rec.hadamard_rotation,
        )

    xq: torch.Tensor = quantize(x, rec.act_dtype)
    weights: torch.Tensor = mod.weight.detach().to(torch.float32)
    if rec.sparse_24:
        weights = _apply_sparse_24_torch(weights)
    wq: torch.Tensor = quantize(weights, rec.weight_dtype)
    bias: torch.Tensor | None = mod.bias.detach().to(torch.float32) if mod.bias is not None else None
    if isinstance(mod, nn.Linear):
        y: torch.Tensor = (
            _matmul_fp16_accum_torch(xq, wq.T) if rec.accum_dtype == "fp16" else F.linear(xq, wq, None)
        )
        return y + bias if bias is not None else y
    if isinstance(mod, nn.Conv2d):
        y = F.conv2d(
            xq, wq, bias, stride=mod.stride, padding=mod.padding, dilation=mod.dilation, groups=mod.groups
        )
        return y.to(torch.float16).to(torch.float32) if rec.accum_dtype == "fp16" else y
    raise TypeError(f"Unknown layer probe {type(mod).__name__}")


def _run_module_with_layer_recipes_cpu(
    model: Any,
    sample_input: Any,
    layer_recipe_map: Mapping[str, AccuracyRecipe],
) -> Any:
    """Execute `model(sample_input)` on CPU with temporary fake-quant hooks (never mutates model weights)."""
    import torch

    handles: list[Any] = []
    name_to_mod: dict[str, Any] = dict(model.named_modules())

    def _make_hook(rec: AccuracyRecipe) -> Callable[..., Any]:
        def _hook(mod: Any, inputs: tuple[Any, ...], output: Any) -> Any:
            if not inputs or not torch.is_tensor(inputs[0]):
                return output
            y: torch.Tensor = evaluate_layer(mod, inputs[0].detach(), rec)
            return y.to(dtype=output.dtype) if torch.is_tensor(output) else y

        return _hook

    try:
        for lname, rec in layer_recipe_map.items():
            if rec.recipe_id == "fp32":
                continue
            mod = name_to_mod.get(lname)
            if mod is not None:
                handles.append(mod.register_forward_hook(_make_hook(rec)))
        with torch.no_grad():
            if isinstance(sample_input, tuple):
                return model(*sample_input)
            return model(sample_input)
    finally:
        for h in handles:
            h.remove()


def _extract_primary_tensor(out: Any) -> Any:
    import torch

    if torch.is_tensor(out):
        return out
    if isinstance(out, (tuple, list)):
        for item in out:
            if torch.is_tensor(item):
                return item
    if isinstance(out, Mapping):
        for item in out.values():
            if torch.is_tensor(item):
                return item
    raise ValueError(f"Model forward output contains no Tensor (got {type(out).__name__})")


def _materialize_sample_input_cpu(sample_input: Any, seed: int) -> Any:
    """Accept a Tensor, tuple of Tensors, shape tuple of ints, or tuple of shape tuples on CPU."""
    import torch

    if torch.is_tensor(sample_input):
        return sample_input
    if isinstance(sample_input, (tuple, list)) and len(sample_input) > 0:
        if all(not isinstance(d, bool) and isinstance(d, int) for d in sample_input):
            dims = tuple(_strict_int(d, "sample_input_dim", min_val=1) for d in sample_input)
            g_in = torch.Generator(device="cpu")
            g_in.manual_seed(int(seed))
            return torch.randn(dims, generator=g_in, dtype=torch.float32)
        if all(
            isinstance(item, (tuple, list))
            and len(item) > 0
            and all(not isinstance(d, bool) and isinstance(d, int) for d in item)
            for item in sample_input
        ):
            g_in = torch.Generator(device="cpu")
            g_in.manual_seed(int(seed))
            return tuple(
                torch.randn(
                    tuple(_strict_int(d, "sample_input_dim", min_val=1) for d in item),
                    generator=g_in,
                    dtype=torch.float32,
                )
                for item in sample_input
            )
    return sample_input
