"""Classify operator semantics, reduction axes and streaming eligibility."""

from __future__ import annotations

import re
from collections.abc import Mapping
from fractions import Fraction
from typing import Any, TypeGuard

from proofline._native import pipeline
from proofline.compiler.plans.policy import current_policy
from proofline.compiler.plans.quantities import (
    _prod_shape_strict,
)
from proofline.graph.autodiff_bounds import OpNode


def _name_tokens(text: str) -> set[str]:
    return {tok for tok in re.split(r"[^a-z0-9]+", text.lower()) if tok}


_GEMM_NAME_TOKENS = frozenset({"mm", "bmm", "addmm", "baddbmm", "matmul", "linear", "einsum", "gemm"})
_CONV_NAME_TOKENS = frozenset(
    {
        "conv",
        "conv1d",
        "conv2d",
        "conv3d",
        "convnd",
        "convolution",
        "conv_transpose1d",
        "conv_transpose2d",
        "conv_transpose3d",
    }
)
_NON_AFFINE_REDUCTION_TOKENS = frozenset(
    {"softmax", "logsoftmax", "sum", "mean", "prod", "logsumexp", "var", "std", "amax", "amin", "nansum", "nanmean"}
)
_CHANNEL_FIRST_NORM_TOKENS = frozenset(
    {
        "batchnorm",
        "batchnorm1d",
        "batchnorm2d",
        "batchnorm3d",
        "groupnorm",
        "instancenorm",
        "instancenorm1d",
        "instancenorm2d",
        "instancenorm3d",
        "batch",
        "group",
        "instance",
    }
)


_CONTEXT_DEPENDENT_OP_TOKENS = frozenset(
    {
        "cumsum",
        "cumprod",
        "cummax",
        "cummin",
        "logcumsumexp",
        "scan",
        "sort",
        "argsort",
        "topk",
        "kthvalue",
        "median",
        "mode",
        "histc",
        "bincount",
        "unique",
        "nonzero",
        "cdist",
        "pdist",
        "cross",
        "det",
        "slogdet",
        "inverse",
        "linalg",
        "solve",
        "cholesky",
        "qr",
        "svd",
        "eig",
        "eigh",
    }
)
_FFT_OP_TOKENS = frozenset(
    {
        "fft",
        "ifft",
        "rfft",
        "irfft",
        "hfft",
        "ihfft",
        "fft2",
        "ifft2",
        "rfft2",
        "irfft2",
        "fftn",
        "ifftn",
        "stft",
        "istft",
    }
)
_NORM_KIND_NAMES = frozenset(
    {
        "norm",
        "reduce",
        "softmax",
        "logsoftmax",
        "prod",
        "logsumexp",
        "sum",
        "mean",
        "var",
        "std",
        "amax",
        "amin",
        "layernorm",
        "rmsnorm",
        "batchnorm",
        "batchnorm1d",
        "batchnorm2d",
        "batchnorm3d",
        "groupnorm",
        "instancenorm",
        "instancenorm1d",
        "instancenorm2d",
        "instancenorm3d",
    }
)
_INDEPENDENT_ELEMENTWISE_TOKENS = frozenset(
    {
        "relu",
        "relu6",
        "leaky",
        "prelu",
        "elu",
        "celu",
        "selu",
        "gelu",
        "silu",
        "swish",
        "mish",
        "hardswish",
        "hardsigmoid",
        "hardtanh",
        "sigmoid",
        "tanh",
        "softplus",
        "softsign",
        "threshold",
        "rrelu",
        "neg",
        "abs",
        "sign",
        "exp",
        "exp2",
        "expm1",
        "log",
        "log2",
        "log10",
        "log1p",
        "sqrt",
        "rsqrt",
        "square",
        "pow",
        "reciprocal",
        "sin",
        "cos",
        "tan",
        "sinh",
        "cosh",
        "asin",
        "acos",
        "atan",
        "erf",
        "erfc",
        "erfinv",
        "lgamma",
        "digamma",
        "floor",
        "ceil",
        "round",
        "trunc",
        "frac",
        "clamp",
        "clip",
        "isnan",
        "isinf",
        "isfinite",
        "not",
        "add",
        "sub",
        "mul",
        "div",
        "truediv",
        "floordiv",
        "remainder",
        "fmod",
        "rsub",
        "lerp",
        "addcmul",
        "addcdiv",
        "maximum",
        "minimum",
        "fmax",
        "fmin",
        "where",
        "eq",
        "ne",
        "lt",
        "le",
        "gt",
        "ge",
        "and",
        "or",
        "xor",
        "atan2",
        "hypot",
        "xlogy",
        "identity",
        "cast",
        "to",
        "half",
        "float",
        "bfloat16",
        "bf16",
        "fp16",
        "fp32",
        "int",
        "bool",
        "dropout",
        "clone",
        "copy",
        "detach",
        "residual",
        "bias",
        "scale",
        "fma",
    }
)


_INSTANCENORM_WORD_RE = re.compile(r"^instancenorm(?:[123]d)?$")
_BATCHNORM_WORD_RE = re.compile(r"^batchnorm(?:[123]d)?$")


def _op_family(node: OpNode) -> str:
    k = str(node.kind or "").strip().lower()
    nm = str(node.name or "").strip().lower()
    toks = _name_tokens(nm)
    k_toks = _name_tokens(k)
    all_toks = toks | k_toks
    if k in ("gemm", "einsum") or bool(all_toks & _GEMM_NAME_TOKENS):
        return "gemm"
    if k == "conv" or bool(all_toks & _CONV_NAME_TOKENS):
        return "conv"
    if k in ("sdpa", "attention") or "scaled_dot_product_attention" in nm or "scaled_dot_product_attention" in k:
        return "sdpa"
    if (
        k in ("fft",)
        or bool(all_toks & _FFT_OP_TOKENS)
        or any(t.startswith(("fft", "rfft", "irfft", "ifft")) for t in all_toks)
    ):
        return "fft"
    _ctx_toks = (
        _CONTEXT_DEPENDENT_OP_TOKENS - {"linalg"}
        if ("norm" in all_toks and not (all_toks & (_CONTEXT_DEPENDENT_OP_TOKENS - {"linalg"})))
        else _CONTEXT_DEPENDENT_OP_TOKENS
    )
    if bool(all_toks & _ctx_toks) or k in _ctx_toks:
        return "context_dependent"
    if (
        k in _NORM_KIND_NAMES
        or _norm_family_matches(all_toks, f"{nm} {k}") is not None
        or "norm" in all_toks
        or bool(all_toks & _NON_AFFINE_REDUCTION_TOKENS)
        or bool(all_toks & _NON_AFFINE_MATH_NORM_TOKENS)
    ):
        return "reduction"
    return "pointwise"


_NON_AFFINE_MATH_NORM_TOKENS = frozenset({"vector", "matrix", "frobenius", "linalg", "nuclear", "spectral", "pnorm"})
# PyTorch InstanceNorm1d/2d/3d defaults to affine=False (only count affine params when attrs explicitly sets affine=True)
_LEARNED_NORM_TOKENS = frozenset(
    {
        "layernorm",
        "rmsnorm",
        "batchnorm",
        "batchnorm1d",
        "batchnorm2d",
        "batchnorm3d",
        "groupnorm",
        "layer",
        "rms",
        "batch",
        "group",
    }
)
_LEARNED_NORM_EXACT_COMPOUND = frozenset(
    {
        "layernorm",
        "rmsnorm",
        "batchnorm",
        "batchnorm1d",
        "batchnorm2d",
        "batchnorm3d",
        "groupnorm",
    }
)


def _has_affine_norm_weights(node: OpNode) -> bool:
    """Return True only for normalization layers carrying learned affine parameters (never softmax/sum/vector_norm)."""
    k = str(node.kind or "").strip().lower()
    nm = str(node.name or "").strip().lower()
    all_toks = _name_tokens(nm) | _name_tokens(k)
    attrs = node.attrs if isinstance(node.attrs, dict) else {}
    if attrs.get("elementwise_affine") is False or attrs.get("affine") is False:
        return False
    if all_toks & _NON_AFFINE_MATH_NORM_TOKENS or all_toks & _NON_AFFINE_REDUCTION_TOKENS:
        return False
    if attrs.get("elementwise_affine") is True or attrs.get("affine") is True:
        return True
    if ("norm" in all_toks and bool(all_toks & _LEARNED_NORM_TOKENS)) or bool(all_toks & _LEARNED_NORM_EXACT_COMPOUND):
        return True
    return k == "norm" and (not nm or nm == "norm")


_LAYOUT_CHANGING_POINTWISE_TOKENS = frozenset(
    {
        "transpose",
        "permute",
        "reshape",
        "view",
        "flatten",
        "unflatten",
        "contiguous",
        "cat",
        "concat",
        "stack",
        "split",
        "chunk",
        "slice",
        "glu",
        "glu_backward",
        "swiglu",
        "geglu",
        "reglu",
        "gather",
        "scatter",
        "index",
        "embedding",
        "roll",
        "flip",
        "rot90",
        "pad",
        "squeeze",
        "unsqueeze",
        "narrow",
        "select",
        "movedim",
        "swapaxes",
        "swapdims",
        "unbind",
        "masked_select",
        "take",
        "diag",
        "tril",
        "triu",
        "diagonal",
        "expand",
        "repeat",
        "broadcast",
        "interpolate",
        "upsample",
        "pool",
        "t",
        "mt",
        "mh",
        "adjoint",
        "tile",
        "meshgrid",
        "cartesian_prod",
        "channel_shuffle",
        "shuffle",
        "pixel_shuffle",
        "pixel_unshuffle",
        "unshuffle",
    }
)


def _norm_family_matches(all_toks: set[str], raw_low: str = "") -> str | None:
    """Canonical normalization/reduction-family identifier using exact token/word-boundary checks."""
    if ("softmax" in all_toks) or ("logsoftmax" in all_toks) or ("log" in all_toks and "softmax" in all_toks):
        return "softmax"
    if any(_INSTANCENORM_WORD_RE.fullmatch(t) for t in all_toks) or ("instance" in all_toks and "norm" in all_toks):
        return "instancenorm"
    if any(_BATCHNORM_WORD_RE.fullmatch(t) for t in all_toks) or ("batch" in all_toks and "norm" in all_toks):
        return "batchnorm"
    if ("groupnorm" in all_toks) or ("group" in all_toks and "norm" in all_toks):
        return "groupnorm"
    if ("layernorm" in all_toks) or ("layer" in all_toks and "norm" in all_toks):
        return "layernorm"
    if ("rmsnorm" in all_toks) or ("rms" in all_toks and "norm" in all_toks):
        return "rmsnorm"
    return None


def _resolve_instancenorm_channel_axis(all_toks: set[str], ndim: int, attrs: dict[str, Any]) -> int:
    """Resolve InstanceNorm1d/2d/3d channel axis preferring explicit instancenorm{1,2,3}d tokens over unrelated suffixes."""
    if ndim <= 1:
        return 0
    if attrs.get("has_batch") is False:
        return 0
    if attrs.get("has_batch") is True:
        return 1
    # Check explicit instancenorm3d/2d/1d tokens first so unrelated `encoder_2d` cannot override `instancenorm3d`.
    if "instancenorm3d" in all_toks:
        return 1 if ndim >= 5 else 0
    if "instancenorm2d" in all_toks:
        return 1 if ndim >= 4 else 0
    if "instancenorm1d" in all_toks:
        return 1 if ndim >= 3 else 0
    if any(("norm" in t or "instance" in t) and t.endswith("3d") for t in all_toks) or (
        "instance" in all_toks and "norm" in all_toks and "3d" in all_toks
    ):
        return 1 if ndim >= 5 else 0
    if any(("norm" in t or "instance" in t) and t.endswith("2d") for t in all_toks) or (
        "instance" in all_toks and "norm" in all_toks and "2d" in all_toks
    ):
        return 1 if ndim >= 4 else 0
    if any(("norm" in t or "instance" in t) and t.endswith("1d") for t in all_toks) or (
        "instance" in all_toks and "norm" in all_toks and "1d" in all_toks
    ):
        return 1 if ndim >= 3 else 0
    return 1 if ndim >= 3 else 0


def _is_shape_preserving_reduction(node: OpNode) -> bool:
    nm_low_r = str(node.name or "").strip().lower()
    nm_toks_r = _name_tokens(nm_low_r)
    kind_low_r = str(node.kind or "").strip().lower()
    kind_toks_r = _name_tokens(kind_low_r)
    all_toks = nm_toks_r | kind_toks_r
    if all_toks & _NON_AFFINE_MATH_NORM_TOKENS:
        return False
    if all_toks & (_NON_AFFINE_REDUCTION_TOKENS - {"softmax", "logsoftmax"}):
        return False
    if _norm_family_matches(all_toks, f"{nm_low_r} {kind_low_r}") is not None:
        return True
    if all_toks & _SHAPE_PRESERVING_REDUCTION_TOKENS:
        return True
    if kind_low_r == "norm" and (not nm_low_r or nm_low_r == "norm"):
        return True
    return False


def _resolve_reduction_axis(attrs: dict[str, Any], ndim: int) -> int | None:
    if ndim <= 0:
        return None
    resolved: int | None = None
    for key in ("dim", "axis"):
        if key in attrs:
            raw = attrs.get(key)
            if not isinstance(raw, int) or isinstance(raw, bool) or not (-ndim <= raw < ndim):
                return None
            ax_norm = raw % ndim
            if resolved is not None and resolved != ax_norm:
                return None
            resolved = ax_norm
    return (ndim - 1) if resolved is None else resolved


def _resolve_reduction_spec(node: OpNode, out_shape: Any) -> dict[str, Any]:
    """Single canonical reduction-axes + CTA + contiguity resolver shared by CTA estimation & streaming readiness."""
    sh_status, out_elems = _prod_shape_strict(out_shape)
    if sh_status != "valid" or out_elems is None or not isinstance(out_shape, (list, tuple)) or len(out_shape) == 0:
        return {
            "valid": False,
            "out_elems": out_elems,
            "n_ctas": None,
            "axes": None,
            "signature": None,
            "contiguous_slice": False,
            "slice_elems": None,
        }
    ndim = len(out_shape)
    sh = [int(d) for d in out_shape]
    if out_elems == 0:
        return {
            "valid": True,
            "out_elems": 0,
            "n_ctas": 0,
            "axes": None,
            "signature": None,
            "contiguous_slice": False,
            "slice_elems": 0,
        }
    attrs = node.attrs if isinstance(node.attrs, dict) else {}
    nm_low = str(node.name or "").strip().lower()
    kind_low = str(node.kind or "").strip().lower()
    all_toks = _name_tokens(nm_low) | _name_tokens(kind_low)

    norm_fam = _norm_family_matches(all_toks, f"{nm_low} {kind_low}")
    is_explicit_softmax = bool(all_toks & {"softmax", "logsoftmax"})
    has_explicit_axis = ("dim" in attrs) or ("axis" in attrs)

    # 1. Explicit `normalized_shape` (only shape-preserving LayerNorm/RMSNorm/generic norm without conflicting dim/axis)
    if (
        not is_explicit_softmax
        and norm_fam not in ("groupnorm", "instancenorm", "batchnorm")
        and _is_shape_preserving_reduction(node)
    ):
        lead_dims, norm_prod = _parse_valid_normalized_shape(attrs, sh)
        if lead_dims is not None and norm_prod is not None:
            red_axes = tuple(range(len(lead_dims), ndim))
            if has_explicit_axis:
                explicit_ax = _resolve_reduction_axis(attrs, ndim)
                if explicit_ax is None or red_axes != (explicit_ax,):
                    return {
                        "valid": True,
                        "out_elems": out_elems,
                        "n_ctas": max(1, sh[0]) if ndim >= 2 else 1,
                        "axes": None,
                        "signature": None,
                        "contiguous_slice": False,
                        "slice_elems": None,
                    }
            rows = 1
            for d in lead_dims:
                rows *= max(1, d)
            return {
                "valid": True,
                "out_elems": out_elems,
                "n_ctas": max(1, rows),
                "axes": red_axes,
                "signature": ("axes", red_axes),
                "contiguous_slice": True,
                "slice_elems": max(1, norm_prod),
            }
        elif "normalized_shape" in attrs and attrs.get("normalized_shape") is not None:
            # Explicit invalid normalized_shape MUST fail closed even when dim/axis is also supplied.
            return {
                "valid": True,
                "out_elems": out_elems,
                "n_ctas": max(1, sh[0]) if ndim >= 2 else 1,
                "axes": None,
                "signature": None,
                "contiguous_slice": False,
                "slice_elems": None,
            }

    # 2. GroupNorm: independent CTAs = N * num_groups (contiguous channel groups along dims 1..ndim-1)
    if norm_fam == "groupnorm":
        raw_g = attrs.get("num_groups", attrs.get("groups", attrs.get("group")))
        if isinstance(raw_g, int) and not isinstance(raw_g, bool) and raw_g >= 1:
            if ndim >= 2 and sh[1] > 0 and (sh[1] % raw_g == 0):
                n_ctas_gn = max(1, sh[0] * raw_g)
                red_axes_gn = tuple(range(1, ndim))
                slice_el_gn = max(1, out_elems // n_ctas_gn)
                return {
                    "valid": True,
                    "out_elems": out_elems,
                    "n_ctas": n_ctas_gn,
                    "axes": red_axes_gn,
                    "signature": ("groupnorm", int(raw_g), red_axes_gn),
                    "contiguous_slice": True,
                    "slice_elems": slice_el_gn,
                }
        return {
            "valid": True,
            "out_elems": out_elems,
            "n_ctas": max(1, sh[0]) if ndim >= 2 else 1,
            "axes": None,
            "signature": None,
            "contiguous_slice": False,
            "slice_elems": None,
        }

    # 3. InstanceNorm: handle batched NCHW/NCDHW/NCL (ch_axis=1) AND unbatched CHW/CDHW/CL (ch_axis=0) uniformly!
    if norm_fam == "instancenorm":
        ch_ax_in = _resolve_instancenorm_channel_axis(all_toks, ndim, attrs)
        if ndim >= 2:
            red_axes_in = tuple(range(ch_ax_in + 1, ndim))
            n_ctas_in = 1
            for ax_i in range(ch_ax_in + 1):
                n_ctas_in *= max(1, sh[ax_i])
        else:
            red_axes_in = (0,)
            n_ctas_in = 1
        return {
            "valid": True,
            "out_elems": out_elems,
            "n_ctas": n_ctas_in,
            "axes": red_axes_in,
            "signature": ("axes", red_axes_in),
            "contiguous_slice": True,
            "slice_elems": max(1, out_elems // n_ctas_in),
        }

    # 4. BatchNorm: reduces batch + spatial dims `(0, 2, ..., ndim-1)` leaving channel axis 1 (non-contiguous when N > 1)
    if norm_fam == "batchnorm":
        if ndim >= 2:
            red_axes_bn = tuple(ax for ax in range(ndim) if ax != 1)
            n_ctas_bn = max(1, sh[1])
            contig_bn = sh[0] == 1
        else:
            red_axes_bn = (0,)
            n_ctas_bn = 1
            contig_bn = True
        return {
            "valid": True,
            "out_elems": out_elems,
            "n_ctas": n_ctas_bn,
            "axes": red_axes_bn,
            "signature": ("axes", red_axes_bn),
            "contiguous_slice": contig_bn,
            "slice_elems": max(1, out_elems // n_ctas_bn) if contig_bn else None,
        }

    # 5. Shape-preserving single-axis reductions (Softmax, LogSoftmax, default LayerNorm/RMSNorm)
    if _is_shape_preserving_reduction(node):
        red_ax = _resolve_reduction_axis(attrs, ndim)
        if red_ax is None:
            rows_fallback = 1
            for d in sh[:-1]:
                rows_fallback *= max(1, d)
            return {
                "valid": True,
                "out_elems": out_elems,
                "n_ctas": max(1, rows_fallback),
                "axes": None,
                "signature": None,
                "contiguous_slice": False,
                "slice_elems": None,
            }
        rows = 1
        for ax_i, d in enumerate(sh):
            if ax_i != red_ax:
                rows *= max(1, d)
        is_contig = (red_ax == ndim - 1) or all(
            sh[ax_j] == 1 for ax_j in range(ndim) if ax_j != red_ax and ax_j > red_ax
        )
        return {
            "valid": True,
            "out_elems": out_elems,
            "n_ctas": max(1, rows),
            "axes": (red_ax,),
            "signature": ("axes", (red_ax,)),
            "contiguous_slice": is_contig,
            "slice_elems": max(1, out_elems // max(1, rows)) if is_contig else None,
        }

    # 6. Plain shape-reducing reduction (`sum`/`mean`/`max`/`vector_norm`): each output element is an independent reduction CTA
    return {
        "valid": True,
        "out_elems": out_elems,
        "n_ctas": max(1, int(out_elems)),
        "axes": None,
        "signature": None,
        "contiguous_slice": False,
        "slice_elems": None,
    }


def _edge_streaming_tile_ready_frac_exact(prod_st: Mapping[str, Any], cons_st: Mapping[str, Any]) -> Fraction:
    """Exact rational fraction of consumer work ready before producer's final CTA finishes."""
    p_ctas = int(prod_st["n_ctas"])
    c_ctas = int(cons_st["n_ctas"])
    if p_ctas <= 1 or c_ctas <= 1:
        return Fraction(0)
    p_sh = prod_st.get("out_shape")
    c_sh = cons_st.get("out_shape")
    if p_sh is None or c_sh is None or p_sh != c_sh:
        return Fraction(0)
    pfam = prod_st["family"]
    cfam = cons_st["family"]
    if pfam not in ("pointwise", "reduction"):
        # Unmapped tile geometries (GEMM, Conv, SDPA, FFT, context-dependent) conservatively yield 0 unless verified
        return Fraction(0)

    def _stage_toks_and_unsafe(st_rec: Mapping[str, Any]) -> tuple[set[str], bool]:
        r_kind = str(st_rec.get("raw_kind", st_rec.get("kind")) or "").strip().lower()
        r_toks = (
            set(st_rec.get("name_tokens") or ())
            | _name_tokens(r_kind)
            | (_name_tokens(str(st_rec.get("op") or "")) if st_rec.get("op") else set())
        )
        unsafe = bool(
            (r_toks & _LAYOUT_CHANGING_POINTWISE_TOKENS)
            or (r_kind in _LAYOUT_CHANGING_POINTWISE_TOKENS)
            or (r_toks & _CONTEXT_DEPENDENT_OP_TOKENS)
            or (r_kind in _CONTEXT_DEPENDENT_OP_TOKENS)
        )
        return r_toks, unsafe

    p_toks, p_unsafe = _stage_toks_and_unsafe(prod_st)
    c_toks, c_unsafe = _stage_toks_and_unsafe(cons_st)
    if p_unsafe or c_unsafe:
        return Fraction(0)

    if pfam == "pointwise":
        if not (bool(p_toks & _INDEPENDENT_ELEMENTWISE_TOKENS) or bool(prod_st.get("tile_independent"))):
            return Fraction(0)
        p_slice_elems = prod_st.get("elementwise_elements") or current_policy().tiles.elementwise_elements
        p_contig = True
    else:
        if not bool(prod_st.get("is_shape_preserving_reduction")):
            return Fraction(0)
        p_contig = bool(prod_st.get("reduction_contiguous_slice"))
        p_slice_elems = prod_st.get("reduction_slice_elems")

    if cfam == "pointwise":
        # Explicit independent-elementwise allowlist (or explicit tile_independent opt-in): never let unmapped ops stream!
        if not (bool(c_toks & _INDEPENDENT_ELEMENTWISE_TOKENS) or bool(cons_st.get("tile_independent"))):
            return Fraction(0)
        if not p_contig or not isinstance(p_slice_elems, int) or p_slice_elems < 1:
            return Fraction(0)
        c_tile_elems: int = cons_st.get("elementwise_elements") or current_policy().tiles.elementwise_elements
        max_blocked_c: int = pipeline.max_intersections(p_ctas, p_slice_elems, c_tile_elems)
        ready_c = max(0, c_ctas - max_blocked_c)
        return min(Fraction(p_ctas - 1, p_ctas), Fraction(ready_c, c_ctas))

    if (
        cfam == "reduction"
        and pfam == "reduction"
        and p_ctas == c_ctas
        and bool(cons_st.get("is_shape_preserving_reduction"))
        and bool(prod_st.get("is_shape_preserving_reduction"))
        and prod_st.get("reduction_signature") is not None
        and prod_st.get("reduction_signature") == cons_st.get("reduction_signature")
    ):
        return Fraction(p_ctas - 1, p_ctas)
    return Fraction(0)


def _edge_streaming_tile_ready_frac(prod_st: Mapping[str, Any], cons_st: Mapping[str, Any]) -> float:
    return float(_edge_streaming_tile_ready_frac_exact(prod_st, cons_st))


def _valid_gemm_dim(v: object, *, allow_zero: bool = False) -> TypeGuard[int]:
    """Shared GEMM dimension validator (`<= 10**18`, non-bool int) across CTA & weight-byte inference."""
    lo = 0 if allow_zero else 1
    return isinstance(v, int) and not isinstance(v, bool) and lo <= v <= 10**18


_SHAPE_PRESERVING_REDUCTION_TOKENS = frozenset(
    {
        "softmax",
        "log_softmax",
        "layernorm",
        "layer_norm",
        "native_layer_norm",
        "rmsnorm",
        "rms_norm",
        "groupnorm",
        "group_norm",
        "native_group_norm",
        "batchnorm",
        "batch_norm",
        "native_batch_norm",
        "instancenorm",
        "instance_norm",
    }
)


def _parse_valid_normalized_shape(attrs: dict[str, Any], out_shape: Any) -> tuple[list[int] | None, int | None]:
    """Unified validated `normalized_shape` parser shared by CTA & affine-weight inference (checks <=10**18 & trailing-axis match against `out_shape`)."""
    norm_sh = attrs.get("normalized_shape")
    if norm_sh is None:
        return None, None
    norm_t: tuple[int, ...] | None = None
    if _valid_gemm_dim(norm_sh, allow_zero=False):
        norm_t = (int(norm_sh),)
    elif (
        isinstance(norm_sh, (list, tuple))
        and len(norm_sh) >= 1
        and all(_valid_gemm_dim(d, allow_zero=False) for d in norm_sh)
    ):
        norm_t = tuple(int(d) for d in norm_sh)
    if norm_t is None:
        return None, None
    norm_prod = 1
    for d in norm_t:
        norm_prod *= d
        if norm_prod > 10**18:
            return None, None
    sh_st, _ = _prod_shape_strict(out_shape)
    if sh_st == "valid" and isinstance(out_shape, (list, tuple)):
        if len(norm_t) > len(out_shape):
            return None, None
        tail_t = tuple(int(d) for d in out_shape[-len(norm_t) :])
        if tail_t != norm_t:
            return None, None
        lead_dims = [int(d) for d in out_shape[: len(out_shape) - len(norm_t)]]
        return lead_dims, norm_prod
    return None, norm_prod
