"""Fusion planning: roles."""
from __future__ import annotations

from proofline.graph.autodiff_bounds import (
    OpNode,
)

_RESAMPLE_UP_NAMES = (
    "upsample_bilinear2d",
    "upsample_nearest2d",
    "upsample_bicubic2d",
    "upsample_linear1d",
    "upsample_trilinear3d",
    "interpolate",
)
_POOL_NAMES = (
    "avg_pool2d",
    "max_pool2d",
    "adaptive_avg_pool2d",
    "adaptive_max_pool2d",
    "avg_pool1d",
    "max_pool1d",
)
_FFT_TOKENS = ("fft", "rfft", "irfft", "ifft")
_GLOBAL_BARRIER_TOKENS = ("fft", "rfft", "irfft", "ifft", "adaptive_avg_pool", "adaptive_max_pool")
_NORM_TOKENS = ("layer_norm", "group_norm", "rms_norm", "batch_norm", "instance_norm")
_REDUCE_NAMES = {
    "sum", "mean", "amax", "amin", "prod", "var", "std", "var_mean", "std_mean",
    "norm", "linalg_vector_norm", "argmax", "argmin", "cumsum", "cumprod",
}

# Strict allowlist of pure, deterministic, side-effect-free ops safe for eval-time hoisting
# and on-the-fly recomputation. Never includes RNG / dropout / host-sync / in-place ops.
_PURE_EVAL_HOIST_OPS = {
    # Deterministic constant/grid constructors
    "ones", "zeros", "full", "arange", "triu", "tril", "linspace", "eye",
    "ones_like", "zeros_like", "full_like",
    # Pure casts, copies, padding, layout
    "to", "_to_copy", "type_as", "clone", "contiguous",
    "cat", "stack", "flip", "roll", "repeat", "repeat_interleave", "index_select",
    "constant_pad_nd", "reflection_pad1d", "reflection_pad2d", "reflection_pad3d",
    "replication_pad1d", "replication_pad2d", "replication_pad3d",
    # Pure unary / binary / ternary math
    "abs", "neg", "exp", "exp2", "expm1", "log", "log2", "log10", "log1p",
    "sqrt", "rsqrt", "reciprocal", "sin", "cos", "tan", "tanh", "sigmoid",
    "gelu", "silu", "relu", "leaky_relu", "erf", "square", "pow", "softplus",
    "clamp", "clamp_min", "clamp_max", "hardtanh",
    "add", "sub", "mul", "div", "true_divide", "floor_divide", "rsub",
    "lerp", "addcmul", "addcdiv", "maximum", "minimum", "where", "masked_fill",
    "eq", "ne", "lt", "le", "gt", "ge",
    "logical_and", "logical_or", "logical_not",
    "bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_not",
    "conj_physical", "sgn", "polar", "angle", "atan2", "complex",
    # Pure deterministic linear / conv / FFT / reduce / norm
    "mm", "mv", "bmm", "addmm", "baddbmm", "matmul", "linear",
    "convolution", "conv1d", "conv2d", "conv3d",
    "sum", "mean", "amax", "amin", "prod", "softmax", "_softmax", "_safe_softmax", "_log_softmax",
    "native_layer_norm", "rms_norm", "linalg_vector_norm", "norm",
    "_fft_r2c", "_fft_c2r", "_fft_c2c",
    "fft_fft", "fft_ifft", "fft_rfft", "fft_irfft",
    "fft_fft2", "fft_ifft2", "fft_rfft2", "fft_irfft2",
    "fft_fftn", "fft_ifftn", "fft_rfftn", "fft_irfftn",
}
_IMPURE_OPS = {
    "rand", "randn", "rand_like", "randn_like", "randint", "randint_like", "randperm",
    "bernoulli", "normal", "uniform", "exponential", "geometric", "cauchy", "log_normal",
    "multinomial", "poisson", "dropout", "native_dropout", "_fused_dropout",
    "feature_dropout", "alpha_dropout", "_local_scalar_dense", "item",
    "nonzero", "nonzero_numpy", "empty", "empty_like", "empty_strided",
}


def _is_pure_deterministic_op(n: OpNode) -> bool:
    nm = n.name.lower()
    if nm.endswith("_") or nm in _IMPURE_OPS:
        return False
    if n.attrs.get("is_inplace", False) or n.attrs.get("is_host_sync", False):
        return False
    return nm in _PURE_EVAL_HOIST_OPS


def _detect_eval_invariant_nodes(
    nodes: list[OpNode],
    *,
    exclude_trainable_params: bool = False,
) -> set[int]:
    """Identify pure, deterministic parameter/constant-only subgraphs hoistable once under `eval, no_grad`.

    When `exclude_trainable_params=True` (used for `eval_mode=True, include_backward=True` such as
    frozen-BN finetuning), any node touching a trainable parameter (`requires_grad_param=True`) or
    depending transitively on one is strictly excluded from eval hoisting.
    """
    inv: set[int] = set()
    by_id = {n.id: n for n in nodes}
    const_gen_names = {"ones", "zeros", "full", "arange", "triu", "tril", "linspace", "eye"}
    for n in nodes:
        if not _is_pure_deterministic_op(n):
            continue
        if exclude_trainable_params and (n.requires_grad_param or n.attrs.get("has_trainable_param", False)):
            continue
        if n.attrs.get("eval_param_only", False) and not n.attrs.get("has_external_input", False):
            inv.add(n.id)
            continue
        if not n.parents and not n.attrs.get("has_external_input", True) and n.name.lower() in const_gen_names:
            inv.add(n.id)
            continue
        if n.parents and not n.attrs.get("has_external_input", False) and all(p in inv for p in n.parents):
            inv.add(n.id)
    changed = True
    while changed:
        changed = False
        for nid in list(inv):
            nd = by_id[nid]
            if (
                not _is_pure_deterministic_op(nd)
                or (exclude_trainable_params and (nd.requires_grad_param or nd.attrs.get("has_trainable_param", False)))
                or nd.attrs.get("has_external_input", False)
                or any(p not in inv for p in nd.parents)
            ):
                inv.discard(nid)
                changed = True
    return inv


def _conv_effective_radius(n: OpNode) -> tuple[int, int]:
    kh = int(n.attrs.get("kh", 1))
    kw = int(n.attrs.get("kw", 1))
    dh = int(n.attrs.get("dilation_h", 1))
    dw = int(n.attrs.get("dilation_w", 1))
    eff_kh = (kh - 1) * max(1, dh) + 1
    eff_kw = (kw - 1) * max(1, dw) + 1
    return eff_kh // 2, eff_kw // 2


def _node_role(n: OpNode) -> tuple[str, int]:
    """Return `(role, spatial_radius)` for general DAG partitioning."""
    nm = n.name.lower()
    if n.attrs.get("is_host_sync", False) or nm == "_local_scalar_dense":
        return "global_barrier", 0
    if any(tok in nm for tok in _GLOBAL_BARRIER_TOKENS) or n.kind == "linalg_decomp":
        return "global_barrier", 0
    if "batch_norm" in nm or "group_norm" in nm or "instance_norm" in nm:
        return "global_barrier", 0
    if any(tok in nm for tok in _RESAMPLE_UP_NAMES):
        in_sh = n.attrs.get("in_shapes", ())
        out_sh = n.attrs.get("out_shape", ())
        if in_sh and out_sh and len(in_sh[0]) >= 3 and len(out_sh) >= 3:
            in_area = 1
            out_area = 1
            for d in in_sh[0][2:]:
                in_area *= max(1, int(d))
            for d in out_sh[2:]:
                out_area *= max(1, int(d))
            if out_area > in_area:
                return "resample_up", 1
            if out_area < in_area:
                return "downsample_pool", 1
        return "pointwise", 0
    if any(tok in nm for tok in _POOL_NAMES):
        return "downsample_pool", 1
    if n.kind == "sdpa":
        return "sdpa_native", 0
    if n.kind == "conv":
        transposed = bool(n.attrs.get("transposed", False))
        sp_ndim = int(n.attrs.get("spatial_ndim", 2))
        if transposed:
            return "gemm_cublas", 0
        if n.attrs.get("is_pointwise_1x1", False):
            return "gemm_cublas", 0
        if sp_ndim == 2 and (
            n.attrs.get("is_depthwise", False)
            or (int(n.attrs.get("groups", 1)) > 1 and int(n.attrs.get("groups", 1)) == int(n.attrs.get("c_in", 0)))
        ):
            rh, rw = _conv_effective_radius(n)
            return "spatial_stencil", max(rh, rw)
        if sp_ndim != 2 and n.attrs.get("is_depthwise", False):
            # Depthwise Conv1d/Conv3d: do NOT misclassify as dense cuBLAS or 2D NCHW tile
            return "pointwise", 0
        kh = int(n.attrs.get("kh", 3))
        kw = int(n.attrs.get("kw", 3))
        if sp_ndim == 2 and kh == 1 and kw == 1 and int(n.attrs.get("groups", 1)) == 1:
            return "gemm_cublas", 0
        return "gemm_cublas", 0
    if n.kind == "gemm":
        return "gemm_cublas", 0
    if "softmax" in nm:
        sm_ndim = int(n.attrs.get("softmax_ndim", 0))
        sm_axis = int(n.attrs.get("softmax_axis", -1))
        # Spatial softmax over 4D H/W (or non-last axis) requires global spatial reduction
        if sm_ndim == 4 and sm_axis in (2, 3):
            return "global_barrier", 0
        return "global_barrier", 0
    if "layer_norm" in nm or "rms_norm" in nm:
        in_sh = n.attrs.get("in_shapes", ())
        nsh_len = int(n.attrs.get("normalized_shape_len", 1))
        if in_sh and len(in_sh[0]) >= 4 and nsh_len >= 2:
            return "global_barrier", 0
        return "norm", 0
    if nm in _REDUCE_NAMES or n.kind == "reduce":
        in_sh = n.attrs.get("in_shapes", ())
        r_dims = n.attrs.get("reduce_dims")
        r_ndim = int(n.attrs.get("reduce_ndim", len(in_sh[0]) if in_sh else 0))
        if r_dims is None or len(r_dims) == 0 or (r_ndim > 0 and len(r_dims) >= r_ndim):
            return "global_barrier", 0
        if 0 in r_dims:
            return "global_barrier", 0
        if r_ndim >= 3 and any(d >= 2 for d in r_dims):
            return "global_barrier", 0
        # Per-pixel channel reduction (e.g. mean(dim=1) on NCHW or mean(dim=-1) on 2D)
        return "norm", 0
    if n.kind in ("pointwise", "embedding"):
        return "pointwise", 0
    return "pointwise", 0


def _is_fft_op(n: OpNode) -> bool:
    nm = n.name.lower()
    return n.kind == "fft" or any(tok in nm for tok in _FFT_TOKENS)


def _compatible_cublas_siblings(a: OpNode, b: OpNode) -> bool:
    """Return True iff `a` and `b` are compatible horizontal cuBLAS sibling projections on the exact same input view."""
    sig_a = a.attrs.get("input_root_sig")
    sig_b = b.attrs.get("input_root_sig")
    if sig_a is None or sig_b is None or sig_a != sig_b:
        return False
    # Both must be linear or 1x1 conv projections with matching reduction/batch dimensions
    is_lin_a = bool(a.attrs.get("is_linear"))
    is_lin_b = bool(b.attrs.get("is_linear"))
    is_1x1_a = bool(a.attrs.get("is_pointwise_1x1"))
    is_1x1_b = bool(b.attrs.get("is_pointwise_1x1"))
    if is_lin_a and is_lin_b:
        return (
            a.attrs.get("batch") == b.attrs.get("batch")
            and a.attrs.get("m") == b.attrs.get("m")
            and a.attrs.get("k") == b.attrs.get("k")
        )
    if is_1x1_a and is_1x1_b:
        return (
            a.attrs.get("batch") == b.attrs.get("batch")
            and a.attrs.get("c_in") == b.attrs.get("c_in")
            and a.attrs.get("h_out") == b.attrs.get("h_out")
            and a.attrs.get("w_out") == b.attrs.get("w_out")
        )
    return False
