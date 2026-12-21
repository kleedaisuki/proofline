"""
fx_triton_codegen -- General PyTorch FX Fused-Subgraph to Runnable Triton Code Generator (Zero-GPU).

Traces an arbitrary FX-traceable `torch.nn.Module` on CPU (without mutating model weights),
partitions its graph into acyclic fused executable kernel groups across 4 concrete lowering
families, applies optional per-layer mixed-precision schedules from `accuracy_pareto`,
emits AST-verified `@triton.jit` kernels + launchers + CUDA Graph runner + full stitched
`run_fused_module(...)`, estimates unfused vs fused HBM traffic and launch reductions, and
verifies end-to-end FP32 semantic parity on CPU.

Zero-NumPy and lazy-`torch` safe: importing this module does not import `torch` or `numpy`.
"""

from __future__ import annotations

import ast
import copy
import keyword
import math
import operator
import re
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any

from ._utils import (
    resolve_gpu as _resolve_gpu_shared,
    sanitize_json as _sanitize_json,
    strict_bool as _strict_bool,
    strict_float as _strict_float,
)
from .arch_specs import get_arch_capability
from .devices import GPU, _dtype_key, dtype_bytes

LOWERING_PATTERNS: tuple[str, ...] = (
    "fused_gemm_epilogue",
    "fused_rowwise_reduction",
    "fused_pointwise_dag",
    "unfused_fallback",
)

_VIEW_METHOD_NAMES: frozenset[str] = frozenset(
    {
        "view",
        "reshape",
        "transpose",
        "permute",
        "unsqueeze",
        "squeeze",
        "flatten",
        "chunk",
        "split",
        "expand",
        "narrow",
        "select",
        "slice",
        "t",
        "detach",
    }
)

_VALID_DTYPE_KEYS: frozenset[str] = frozenset(
    {
        "fp64",
        "fp32",
        "tf32",
        "bf16",
        "fp16",
        "fp16_accum",
        "fp8",
        "fp8_block",
        "mxfp8",
        "mxfp6",
        "nvfp4",
        "mxfp4",
        "int8",
        "int4",
        "w8a16",
        "w4a16",
        "w4a8",
    }
)


# ---------------------------------------------------------------------------
# 1. Validation, Formatting & Precision Plan Helpers (Zero-Torch, Zero-NumPy)
# ---------------------------------------------------------------------------


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _prod(dims: Sequence[int]) -> int:
    out = 1
    for d in dims:
        out *= int(d)
    return out


def _safe_ident(name: str, prefix: str = "v_") -> str:
    cleaned = re.sub(r"[^0-9a-zA-Z_]", "_", str(name))
    if not cleaned:
        cleaned = "x"
    cand = f"{prefix}{cleaned}" if prefix else cleaned
    if cand[0].isdigit() or keyword.iskeyword(cand):
        cand = f"_{cand}"
    return cand


def _resolve_dtype(dtype: Any) -> str:
    if isinstance(dtype, bool) or not isinstance(dtype, str) or not dtype.strip():
        raise ValueError(f"dtype must be a non-empty string, got {dtype!r}")
    key = _dtype_key(dtype)
    if key not in _VALID_DTYPE_KEYS:
        raise ValueError(f"unsupported dtype {dtype!r} (normalized={key!r})")
    return key


def _check_ast_valid(code: str) -> tuple[bool, str | None]:
    try:
        ast.parse(code)
        return True, None
    except SyntaxError as exc:
        return False, f"SyntaxError at line {exc.lineno}: {exc.msg}"


def _infer_quant_mode(cfg: Mapping[str, Any], dtype_key: str, fuse_fp8: bool) -> str:
    qm = cfg.get("quant_mode")
    if isinstance(qm, str) and qm.strip():
        return qm.strip().lower()
    rid = str(cfg.get("recipe_id") or "").strip().lower()
    if "fp8_e4m3_block" in rid or "fp8_block" in rid or dtype_key == "fp8_block":
        return "fp8_block128"
    if "mxfp8" in rid or dtype_key == "mxfp8":
        return "mxfp8_b32"
    if "fp8" in rid or dtype_key == "fp8":
        return "fp8_block128" if fuse_fp8 else "fp8_tensor"
    if "nvfp4" in rid or dtype_key == "nvfp4":
        return "nvfp4_b16"
    if "mxfp4" in rid or dtype_key == "mxfp4":
        return "mxfp4_b32"
    if "mxfp6" in rid or dtype_key == "mxfp6":
        return "mxfp6_b32"
    if "w4a8" in rid or dtype_key == "w4a8":
        return "w4a8_g128"
    if "w4a16" in rid or dtype_key == "w4a16":
        return "w4a16_g128"
    if "w8a16" in rid or dtype_key == "w8a16":
        return "w8a16_g128"
    if "int8" in rid or dtype_key == "int8":
        return "int8_w8a8"
    if fuse_fp8:
        return "fp8_block128"
    return "none"


def _is_fp8_precision(dtype_key: str, quant_mode: str, recipe_id: str | None) -> bool:
    rid = str(recipe_id or "").lower()
    qm = str(quant_mode or "").lower()
    return (
        dtype_key in ("fp8", "fp8_block", "mxfp8", "w4a8")
        or "fp8" in qm
        or "fp8" in rid
        or "w4a8" in qm
    )


def _extract_layer_precision_map(
    mixed_precision_plan: Mapping[str, Any] | None,
    max_rel_error: float | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None]:
    """Extract per-layer precision overrides from a `solve_mixed_precision_pareto` plan or direct map."""
    if mixed_precision_plan is None:
        return {}, None
    if not isinstance(mixed_precision_plan, Mapping):
        raise ValueError(
            f"mixed_precision_plan must be a mapping or None, got {type(mixed_precision_plan).__name__}"
        )

    def _from_assignments(assigns: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for item in assigns:
            if not isinstance(item, Mapping):
                continue
            lname = str(item.get("layer") or item.get("name") or "").strip()
            if not lname:
                continue
            ov = item.get("autoopt_override")
            merged: dict[str, Any] = {}
            if isinstance(ov, Mapping):
                merged.update(ov)
            for k in (
                "recipe_id",
                "label",
                "dtype",
                "weight_dtype",
                "act_dtype",
                "fp32_accum",
                "allow_tf32",
                "fast_math_sfu",
                "quant_mode",
                "block_size",
            ):
                if k in item and item[k] is not None and k not in merged:
                    merged[k] = item[k]
            out[lname] = merged
        return out

    # Case 1: Full report from `solve_mixed_precision_pareto`
    if "mixed_precision_solutions" in mixed_precision_plan or mixed_precision_plan.get("kind") == "mixed_precision_pareto":
        chosen: Mapping[str, Any] | None = None
        req = mixed_precision_plan.get("requested_budget")
        if isinstance(req, Mapping) and req.get("feasible"):
            chosen = req
        else:
            sols = [
                s
                for s in (mixed_precision_plan.get("mixed_precision_solutions") or [])
                if isinstance(s, Mapping) and s.get("feasible") and s.get("layer_assignments")
            ]
            if sols:
                if max_rel_error is not None:
                    elig = [s for s in sols if float(s.get("max_rel_error", math.inf)) <= max_rel_error + 1e-15]
                    chosen = min(elig, key=lambda s: float(s.get("t_total_us", math.inf))) if elig else sols[0]
                else:
                    chosen = min(sols, key=lambda s: float(s.get("t_total_us", math.inf)))
        if chosen is not None:
            lmap = _from_assignments(chosen.get("layer_assignments") or [])
            meta = {
                "source": "mixed_precision_pareto",
                "selected_max_rel_error": chosen.get("max_rel_error"),
                "n_layers_assigned": len(lmap),
                "t_total_us": chosen.get("t_total_us"),
                "speedup_vs_fp32_x": chosen.get("speedup_vs_fp32_x"),
            }
            return lmap, meta
        return {}, {"source": "mixed_precision_pareto", "selected_max_rel_error": None, "n_layers_assigned": 0}

    # Case 2: Single solution dict with `layer_assignments`
    if "layer_assignments" in mixed_precision_plan and isinstance(mixed_precision_plan["layer_assignments"], Sequence):
        lmap = _from_assignments(mixed_precision_plan["layer_assignments"])
        meta = {
            "source": "layer_assignments",
            "selected_max_rel_error": mixed_precision_plan.get("max_rel_error"),
            "n_layers_assigned": len(lmap),
        }
        return lmap, meta

    # Case 3: Direct mapping `{layer_name: {dtype, fp32_accum, allow_tf32, fast_math_sfu, quant_mode, ...}}`
    lmap = {}
    for k, v in mixed_precision_plan.items():
        if isinstance(v, Mapping):
            lmap[str(k)] = dict(v)
    meta = {"source": "direct_layer_map", "n_layers_assigned": len(lmap)}
    return lmap, meta


def _resolve_group_precision(
    module_names: Sequence[str],
    fx_node_names: Sequence[str],
    base_dtype: str,
    layer_prec_map: Mapping[str, Mapping[str, Any]],
    *,
    fuse_fp8_epilogue: bool,
    is_gemm: bool,
    is_reduction: bool,
    max_rel_error: float | None,
) -> dict[str, Any]:
    raw: dict[str, Any] = {}
    matched_key: str | None = None
    for cand in (*module_names, *fx_node_names, "*"):
        if cand in layer_prec_map:
            raw = dict(layer_prec_map[cand])
            matched_key = cand
            break

    eff_dtype = _dtype_key(raw["dtype"]) if isinstance(raw.get("dtype"), str) and raw["dtype"].strip() else base_dtype
    if eff_dtype not in _VALID_DTYPE_KEYS:
        eff_dtype = base_dtype

    recipe_id = str(raw["recipe_id"]) if raw.get("recipe_id") is not None else None
    if "fp32_accum" in raw and raw["fp32_accum"] is not None:
        fp32_accum = bool(raw["fp32_accum"])
    else:
        fp32_accum = eff_dtype != "fp16_accum"

    if "allow_tf32" in raw and raw["allow_tf32"] is not None:
        allow_tf32: bool | None = bool(raw["allow_tf32"])
    elif eff_dtype == "tf32":
        allow_tf32 = True
    elif eff_dtype == "fp32":
        allow_tf32 = False
    else:
        allow_tf32 = None

    if "fast_math_sfu" in raw and raw["fast_math_sfu"] is not None:
        fast_math_sfu = bool(raw["fast_math_sfu"])
    elif "*" in layer_prec_map and "fast_math_sfu" in layer_prec_map["*"]:
        fast_math_sfu = bool(layer_prec_map["*"]["fast_math_sfu"])
    else:
        fast_math_sfu = bool(is_reduction and max_rel_error is not None and max_rel_error >= 1e-4)

    quant_mode = _infer_quant_mode(raw, eff_dtype, fuse_fp8_epilogue and is_gemm)
    fp8_ep = bool(is_gemm and (fuse_fp8_epilogue or _is_fp8_precision(eff_dtype, quant_mode, recipe_id)))

    weight_dtype = str(raw.get("weight_dtype") or eff_dtype)
    act_dtype = str(raw.get("act_dtype") or eff_dtype)

    return {
        "dtype": eff_dtype,
        "weight_dtype": weight_dtype,
        "act_dtype": act_dtype,
        "fp32_accum": fp32_accum,
        "allow_tf32": allow_tf32,
        "fast_math_sfu": fast_math_sfu,
        "quant_mode": quant_mode,
        "fuse_fp8_epilogue": fp8_ep,
        "recipe_id": recipe_id,
        "matched_layer": matched_key,
        "source": "mixed_precision_plan" if matched_key is not None else "default",
    }


def _elem_bytes_for_role(prec: Mapping[str, Any], role: str) -> float:
    dt = str(prec.get("dtype", "bf16"))
    if role == "weight":
        wdt = _dtype_key(prec.get("weight_dtype") or dt)
        if dt in ("w4a16", "w4a8"):
            return 0.515625
        if dt == "w8a16":
            return 1.015625
        if dt in ("fp8_block", "mxfp8", "mxfp6", "nvfp4", "mxfp4"):
            return float(dtype_bytes(dt))
        return float(dtype_bytes(wdt if wdt in _VALID_DTYPE_KEYS else dt))
    if role == "act":
        if dt in ("w4a16", "w8a16"):
            return 2.0
        if dt == "w4a8":
            return 1.03125
        if dt in ("fp8_block", "mxfp8", "mxfp6", "nvfp4", "mxfp4"):
            return float(dtype_bytes(dt))
        adt = _dtype_key(prec.get("act_dtype") or dt)
        return float(dtype_bytes(adt if adt in _VALID_DTYPE_KEYS else dt))
    # output tensor (standard high-precision activation output unless FP8 epilogue writes FP8+scales)
    if dt in ("fp32", "tf32", "fp64"):
        return float(dtype_bytes(dt))
    return 2.0


def _broadcast_kind(ext_shape: tuple[int, ...], target_shape: tuple[int, ...]) -> str | None:
    if not target_shape:
        return None
    if ext_shape == target_shape:
        return "same"
    if len(ext_shape) == 0 or _prod(ext_shape) == 1:
        return "scalar"
    last_dim = int(target_shape[-1])
    if ext_shape == (last_dim,) or (
        len(ext_shape) <= len(target_shape)
        and int(ext_shape[-1]) == last_dim
        and all(int(d) == 1 for d in ext_shape[:-1])
    ):
        return "last_dim"
    if (
        len(ext_shape) == len(target_shape)
        and int(ext_shape[-1]) == 1
        and tuple(int(d) for d in ext_shape[:-1]) == tuple(int(d) for d in target_shape[:-1])
    ):
        return "row"
    return None


def _is_scalar_number(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _format_py_literal(val: Any) -> str:
    if val is None or isinstance(val, (bool, int, str)):
        return repr(val)
    if isinstance(val, float):
        if math.isfinite(val):
            return repr(val)
        if val > 0:
            return "float('inf')"
        if val < 0:
            return "float('-inf')"
        return "float('nan')"
    if isinstance(val, tuple):
        if len(val) == 1:
            return f"({_format_py_literal(val[0])},)"
        return "(" + ", ".join(_format_py_literal(v) for v in val) + ")"
    if isinstance(val, list):
        return "[" + ", ".join(_format_py_literal(v) for v in val) + "]"
    if isinstance(val, slice):
        return f"slice({_format_py_literal(val.start)}, {_format_py_literal(val.stop)}, {_format_py_literal(val.step)})"
    s = str(val)
    if s.startswith("torch."):
        return s
    return repr(val)


# ---------------------------------------------------------------------------
# 2. FX Graph Inspection & Op Classification (Lazy-Torch Inside Functions)
# ---------------------------------------------------------------------------


def _extract_sample_args(sample_input: Any) -> tuple[Any, ...]:
    import torch

    if torch.is_tensor(sample_input):
        return (sample_input,)
    if isinstance(sample_input, (tuple, list)) and len(sample_input) > 0:
        if all(torch.is_tensor(t) for t in sample_input):
            return tuple(sample_input)
        if all(not isinstance(d, bool) and isinstance(d, int) and d > 0 for d in sample_input):
            g = torch.Generator(device="cpu")
            g.manual_seed(0)
            return (torch.randn(tuple(int(d) for d in sample_input), generator=g, dtype=torch.float32),)
    raise ValueError(
        "sample_input must be a torch.Tensor, a non-empty tuple/list of torch.Tensors, "
        f"or a positive integer shape tuple; got {type(sample_input).__name__}"
    )


def _node_tensor_meta(node: Any) -> tuple[tuple[int, ...] | None, Any]:
    tm = node.meta.get("tensor_meta")
    if tm is None:
        return None, None
    if hasattr(tm, "shape") and hasattr(tm, "dtype"):
        return tuple(int(d) for d in tm.shape), tm.dtype
    return None, None


def _is_view_or_meta_node(node: Any) -> bool:
    import torch

    if node.op == "call_function" and node.target in (
        operator.getitem,
        getattr,
        torch.chunk,
        torch.split,
        torch.reshape,
        torch.transpose,
        torch.permute,
        torch.unsqueeze,
        torch.squeeze,
        torch.flatten,
    ):
        return True
    if node.op == "call_method" and str(node.target) in _VIEW_METHOD_NAMES:
        return True
    return False


def _classify_pointwise_node(node: Any, modules: Mapping[str, Any]) -> dict[str, Any] | None:
    import torch
    import torch.fx as fx
    import torch.nn as nn
    import torch.nn.functional as F

    shape, _ = _node_tensor_meta(node)
    if shape is None:
        return None

    def _is_node_or_scalar(arg: Any) -> bool:
        return isinstance(arg, fx.Node) or _is_scalar_number(arg)

    # Module-form activations / no-op dropout
    if node.op == "call_module" and len(node.args) == 1 and isinstance(node.args[0], fx.Node):
        mod = modules.get(str(node.target))
        if isinstance(mod, nn.SiLU):
            return {"op": "silu", "kind": "unary", "x": node.args[0], "module_name": str(node.target)}
        if isinstance(mod, nn.GELU):
            return {
                "op": "gelu",
                "kind": "unary",
                "x": node.args[0],
                "approximate": str(getattr(mod, "approximate", "none")),
                "module_name": str(node.target),
            }
        if isinstance(mod, nn.ReLU):
            return {"op": "relu", "kind": "unary", "x": node.args[0], "module_name": str(node.target)}
        if isinstance(mod, nn.ReLU6):
            return {
                "op": "clamp",
                "kind": "clamp",
                "x": node.args[0],
                "min_val": 0.0,
                "max_val": 6.0,
                "module_name": str(node.target),
            }
        if isinstance(mod, nn.Hardtanh):
            return {
                "op": "clamp",
                "kind": "clamp",
                "x": node.args[0],
                "min_val": float(mod.min_val),
                "max_val": float(mod.max_val),
                "module_name": str(node.target),
            }
        if isinstance(mod, nn.Sigmoid):
            return {"op": "sigmoid", "kind": "unary", "x": node.args[0], "module_name": str(node.target)}
        if isinstance(mod, nn.Tanh):
            return {"op": "tanh", "kind": "unary", "x": node.args[0], "module_name": str(node.target)}
        if isinstance(mod, nn.Dropout) and ((not mod.training) or float(mod.p) == 0.0):
            return {"op": "identity", "kind": "unary", "x": node.args[0], "module_name": str(node.target)}
        return None

    # Functional unary ops
    if node.op == "call_function":
        tgt = node.target
        if tgt is F.silu and len(node.args) >= 1 and isinstance(node.args[0], fx.Node):
            return {"op": "silu", "kind": "unary", "x": node.args[0]}
        if tgt is F.gelu and len(node.args) >= 1 and isinstance(node.args[0], fx.Node):
            approx = str(node.kwargs.get("approximate", "none"))
            return {"op": "gelu", "kind": "unary", "x": node.args[0], "approximate": approx}
        if tgt in (F.relu, torch.relu) and len(node.args) >= 1 and isinstance(node.args[0], fx.Node):
            return {"op": "relu", "kind": "unary", "x": node.args[0]}
        if tgt is F.relu6 and len(node.args) >= 1 and isinstance(node.args[0], fx.Node):
            return {"op": "clamp", "kind": "clamp", "x": node.args[0], "min_val": 0.0, "max_val": 6.0}
        if tgt is F.hardtanh and len(node.args) >= 1 and isinstance(node.args[0], fx.Node):
            mn = float(node.kwargs.get("min_val", node.args[1] if len(node.args) > 1 else -1.0))
            mx = float(node.kwargs.get("max_val", node.args[2] if len(node.args) > 2 else 1.0))
            return {"op": "clamp", "kind": "clamp", "x": node.args[0], "min_val": mn, "max_val": mx}
        if tgt in (F.sigmoid, torch.sigmoid) and len(node.args) == 1 and isinstance(node.args[0], fx.Node):
            return {"op": "sigmoid", "kind": "unary", "x": node.args[0]}
        if tgt in (F.tanh, torch.tanh) and len(node.args) == 1 and isinstance(node.args[0], fx.Node):
            return {"op": "tanh", "kind": "unary", "x": node.args[0]}
        if tgt is torch.exp and len(node.args) == 1 and isinstance(node.args[0], fx.Node):
            return {"op": "exp", "kind": "unary", "x": node.args[0]}
        if tgt is torch.log and len(node.args) == 1 and isinstance(node.args[0], fx.Node):
            return {"op": "log", "kind": "unary", "x": node.args[0]}
        if tgt is torch.sqrt and len(node.args) == 1 and isinstance(node.args[0], fx.Node):
            return {"op": "sqrt", "kind": "unary", "x": node.args[0]}
        if tgt is torch.rsqrt and len(node.args) == 1 and isinstance(node.args[0], fx.Node):
            return {"op": "rsqrt", "kind": "unary", "x": node.args[0]}
        if tgt is torch.square and len(node.args) == 1 and isinstance(node.args[0], fx.Node):
            return {"op": "square", "kind": "unary", "x": node.args[0]}
        if tgt in (operator.neg, torch.neg) and len(node.args) == 1 and isinstance(node.args[0], fx.Node):
            return {"op": "neg", "kind": "unary", "x": node.args[0]}
        if tgt in (operator.abs, abs, torch.abs) and len(node.args) == 1 and isinstance(node.args[0], fx.Node):
            return {"op": "abs", "kind": "unary", "x": node.args[0]}
        if tgt is F.dropout and len(node.args) >= 1 and isinstance(node.args[0], fx.Node):
            p_val = float(node.kwargs.get("p", node.args[1] if len(node.args) > 1 else 0.5))
            train_val = bool(node.kwargs.get("training", node.args[2] if len(node.args) > 2 else True))
            if (not train_val) or p_val == 0.0:
                return {"op": "identity", "kind": "unary", "x": node.args[0]}
            return None
        if tgt in (torch.clamp, torch.clip) and len(node.args) >= 1 and isinstance(node.args[0], fx.Node):
            mn = node.kwargs.get("min", node.args[1] if len(node.args) > 1 else None)
            mx = node.kwargs.get("max", node.args[2] if len(node.args) > 2 else None)
            if (mn is None or _is_scalar_number(mn)) and (mx is None or _is_scalar_number(mx)):
                return {
                    "op": "clamp",
                    "kind": "clamp",
                    "x": node.args[0],
                    "min_val": float(mn) if mn is not None else None,
                    "max_val": float(mx) if mx is not None else None,
                }
            return None
        if tgt in (operator.pow, torch.pow) and len(node.args) == 2 and isinstance(node.args[0], fx.Node) and _is_scalar_number(node.args[1]):
            return {"op": "pow", "kind": "unary", "x": node.args[0], "exponent": float(node.args[1])}
        if tgt in (operator.add, torch.add) and len(node.args) == 2 and _is_node_or_scalar(node.args[0]) and _is_node_or_scalar(node.args[1]):
            alpha = node.kwargs.get("alpha", 1.0)
            if not _is_scalar_number(alpha):
                return None
            return {"op": "add", "kind": "binary", "lhs": node.args[0], "rhs": node.args[1], "alpha": float(alpha)}
        if tgt in (operator.sub, torch.sub) and len(node.args) == 2 and _is_node_or_scalar(node.args[0]) and _is_node_or_scalar(node.args[1]):
            alpha = node.kwargs.get("alpha", 1.0)
            if not _is_scalar_number(alpha):
                return None
            return {"op": "sub", "kind": "binary", "lhs": node.args[0], "rhs": node.args[1], "alpha": float(alpha)}
        if tgt in (operator.mul, torch.mul) and len(node.args) == 2 and _is_node_or_scalar(node.args[0]) and _is_node_or_scalar(node.args[1]):
            return {"op": "mul", "kind": "binary", "lhs": node.args[0], "rhs": node.args[1], "alpha": 1.0}
        if tgt in (operator.truediv, torch.div, torch.true_divide) and len(node.args) == 2 and _is_node_or_scalar(node.args[0]) and _is_node_or_scalar(node.args[1]):
            if node.kwargs.get("rounding_mode") is not None:
                return None
            return {"op": "div", "kind": "binary", "lhs": node.args[0], "rhs": node.args[1], "alpha": 1.0}
        if tgt is torch.maximum and len(node.args) == 2 and _is_node_or_scalar(node.args[0]) and _is_node_or_scalar(node.args[1]):
            return {"op": "maximum", "kind": "binary", "lhs": node.args[0], "rhs": node.args[1], "alpha": 1.0}
        if tgt is torch.minimum and len(node.args) == 2 and _is_node_or_scalar(node.args[0]) and _is_node_or_scalar(node.args[1]):
            return {"op": "minimum", "kind": "binary", "lhs": node.args[0], "rhs": node.args[1], "alpha": 1.0}
        return None

    # Tensor method pointwise ops
    if node.op == "call_method" and len(node.args) >= 1 and isinstance(node.args[0], fx.Node):
        mname = str(node.target)
        if mname in ("relu", "sigmoid", "tanh", "exp", "log", "sqrt", "rsqrt", "neg", "abs", "square") and len(node.args) == 1:
            return {"op": mname, "kind": "unary", "x": node.args[0]}
        if mname in ("clamp", "clip"):
            mn = node.kwargs.get("min", node.args[1] if len(node.args) > 1 else None)
            mx = node.kwargs.get("max", node.args[2] if len(node.args) > 2 else None)
            if (mn is None or _is_scalar_number(mn)) and (mx is None or _is_scalar_number(mx)):
                return {
                    "op": "clamp",
                    "kind": "clamp",
                    "x": node.args[0],
                    "min_val": float(mn) if mn is not None else None,
                    "max_val": float(mx) if mx is not None else None,
                }
            return None
        if mname == "pow" and len(node.args) == 2 and _is_scalar_number(node.args[1]):
            return {"op": "pow", "kind": "unary", "x": node.args[0], "exponent": float(node.args[1])}
        if mname in ("add", "sub", "mul", "div") and len(node.args) == 2 and _is_node_or_scalar(node.args[1]):
            alpha = node.kwargs.get("alpha", 1.0)
            if not _is_scalar_number(alpha):
                return None
            if mname == "div" and node.kwargs.get("rounding_mode") is not None:
                return None
            return {"op": mname, "kind": "binary", "lhs": node.args[0], "rhs": node.args[1], "alpha": float(alpha)}
    return None


def _classify_gemm_node(node: Any, modules: Mapping[str, Any]) -> dict[str, Any] | None:
    import torch
    import torch.fx as fx
    import torch.nn as nn
    import torch.nn.functional as F

    out_shape, _ = _node_tensor_meta(node)
    if out_shape is None or len(out_shape) < 2:
        return None

    if node.op == "call_module" and len(node.args) == 1 and isinstance(node.args[0], fx.Node):
        mod = modules.get(str(node.target))
        if isinstance(mod, nn.Linear):
            a_shape, _ = _node_tensor_meta(node.args[0])
            if a_shape is None or len(a_shape) < 2:
                return None
            k = int(mod.in_features)
            n = int(mod.out_features)
            m = _prod(a_shape[:-1])
            return {
                "kind": "linear",
                "node": node,
                "a_node": node.args[0],
                "b_kind": "module_weight",
                "b_target": f"{node.target}.weight",
                "b_node": None,
                "transpose_b": True,
                "bias_kind": "module_bias" if mod.bias is not None else None,
                "bias_target": f"{node.target}.bias" if mod.bias is not None else None,
                "bias_node": None,
                "m": m,
                "n": n,
                "k": k,
                "batch_shape": tuple(int(d) for d in a_shape[:-1]),
                "out_shape": out_shape,
                "module_name": str(node.target),
            }

    if node.op == "call_function" and node.target is F.linear and len(node.args) >= 2:
        a_node, w_node = node.args[0], node.args[1]
        if not (isinstance(a_node, fx.Node) and isinstance(w_node, fx.Node)):
            return None
        a_shape, _ = _node_tensor_meta(a_node)
        w_shape, _ = _node_tensor_meta(w_node)
        if a_shape is None or w_shape is None or len(a_shape) < 2 or len(w_shape) != 2:
            return None
        b_node = node.args[2] if len(node.args) > 2 else node.kwargs.get("bias")
        if b_node is not None and not isinstance(b_node, fx.Node):
            return None
        n, k = int(w_shape[0]), int(w_shape[1])
        if int(a_shape[-1]) != k:
            return None
        return {
            "kind": "f_linear",
            "node": node,
            "a_node": a_node,
            "b_kind": "node",
            "b_target": None,
            "b_node": w_node,
            "transpose_b": True,
            "bias_kind": "node" if b_node is not None else None,
            "bias_target": None,
            "bias_node": b_node,
            "m": _prod(a_shape[:-1]),
            "n": n,
            "k": k,
            "batch_shape": tuple(int(d) for d in a_shape[:-1]),
            "out_shape": out_shape,
            "module_name": None,
        }

    is_mm = (
        (node.op == "call_function" and node.target in (torch.matmul, operator.matmul, torch.mm))
        or (node.op == "call_method" and str(node.target) in ("matmul", "mm"))
    )
    if is_mm and len(node.args) == 2 and isinstance(node.args[0], fx.Node) and isinstance(node.args[1], fx.Node):
        a_node, b_node = node.args[0], node.args[1]
        a_shape, _ = _node_tensor_meta(a_node)
        b_shape, _ = _node_tensor_meta(b_node)
        if a_shape is None or b_shape is None or len(a_shape) < 2 or len(b_shape) != 2:
            return None
        k, n = int(b_shape[0]), int(b_shape[1])
        if int(a_shape[-1]) != k:
            return None
        return {
            "kind": "matmul",
            "node": node,
            "a_node": a_node,
            "b_kind": "node",
            "b_target": None,
            "b_node": b_node,
            "transpose_b": False,
            "bias_kind": None,
            "bias_target": None,
            "bias_node": None,
            "m": _prod(a_shape[:-1]),
            "n": n,
            "k": k,
            "batch_shape": tuple(int(d) for d in a_shape[:-1]),
            "out_shape": out_shape,
            "module_name": None,
        }

    is_addmm = (
        (node.op == "call_function" and node.target is torch.addmm)
        or (node.op == "call_method" and str(node.target) == "addmm")
    )
    if is_addmm and len(node.args) == 3 and all(isinstance(a, fx.Node) for a in node.args):
        bias_node, a_node, b_node = node.args[0], node.args[1], node.args[2]
        beta = float(node.kwargs.get("beta", 1.0))
        alpha = float(node.kwargs.get("alpha", 1.0))
        if abs(beta - 1.0) > 1e-12 or abs(alpha - 1.0) > 1e-12:
            return None
        a_shape, _ = _node_tensor_meta(a_node)
        b_shape, _ = _node_tensor_meta(b_node)
        bias_shape, _ = _node_tensor_meta(bias_node)
        if a_shape is None or b_shape is None or bias_shape is None or len(a_shape) != 2 or len(b_shape) != 2:
            return None
        if bias_shape != (int(b_shape[1]),):
            return None
        return {
            "kind": "addmm",
            "node": node,
            "a_node": a_node,
            "b_kind": "node",
            "b_target": None,
            "b_node": b_node,
            "transpose_b": False,
            "bias_kind": "node",
            "bias_target": None,
            "bias_node": bias_node,
            "m": int(a_shape[0]),
            "n": int(b_shape[1]),
            "k": int(b_shape[0]),
            "batch_shape": (int(a_shape[0]),),
            "out_shape": out_shape,
            "module_name": None,
        }

    return None


def _classify_native_reduction_node(node: Any, modules: Mapping[str, Any]) -> dict[str, Any] | None:
    import torch
    import torch.fx as fx
    import torch.nn as nn
    import torch.nn.functional as F

    out_shape, out_dtype = _node_tensor_meta(node)
    if out_shape is None or len(out_shape) < 1:
        return None
    hidden_dim = int(out_shape[-1])
    rows = _prod(out_shape[:-1]) if len(out_shape) > 1 else 1
    finfo_eps = float(torch.finfo(out_dtype).eps) if out_dtype is not None and out_dtype.is_floating_point else 1.1920928955078125e-07

    # nn.LayerNorm / nn.RMSNorm / nn.Softmax
    if node.op == "call_module" and len(node.args) == 1 and isinstance(node.args[0], fx.Node):
        mod = modules.get(str(node.target))
        if isinstance(mod, nn.LayerNorm):
            norm_shape = tuple(int(d) for d in mod.normalized_shape)
            if len(norm_shape) == 1 and norm_shape[0] == hidden_dim:
                return {
                    "red_kind": "layernorm",
                    "core_nodes": [node],
                    "x_node": node.args[0],
                    "out_node": node,
                    "weight_kind": "module_attr" if getattr(mod, "weight", None) is not None else None,
                    "weight_target": f"{node.target}.weight" if getattr(mod, "weight", None) is not None else None,
                    "weight_node": None,
                    "bias_kind": "module_attr" if getattr(mod, "bias", None) is not None else None,
                    "bias_target": f"{node.target}.bias" if getattr(mod, "bias", None) is not None else None,
                    "bias_node": None,
                    "eps": float(mod.eps),
                    "rows": rows,
                    "hidden_dim": hidden_dim,
                    "shape": out_shape,
                    "module_name": str(node.target),
                    "decomposed": False,
                }
        rms_cls = getattr(nn, "RMSNorm", None)
        if rms_cls is not None and isinstance(mod, rms_cls):
            norm_shape = tuple(int(d) for d in mod.normalized_shape)
            if len(norm_shape) == 1 and norm_shape[0] == hidden_dim:
                eps_val = float(mod.eps) if mod.eps is not None else finfo_eps
                return {
                    "red_kind": "rmsnorm",
                    "core_nodes": [node],
                    "x_node": node.args[0],
                    "out_node": node,
                    "weight_kind": "module_attr" if getattr(mod, "weight", None) is not None else None,
                    "weight_target": f"{node.target}.weight" if getattr(mod, "weight", None) is not None else None,
                    "weight_node": None,
                    "bias_kind": None,
                    "bias_target": None,
                    "bias_node": None,
                    "eps": eps_val,
                    "rows": rows,
                    "hidden_dim": hidden_dim,
                    "shape": out_shape,
                    "module_name": str(node.target),
                    "decomposed": False,
                }
        if isinstance(mod, nn.Softmax):
            dim = mod.dim
            if dim is not None:
                norm_dim = int(dim) % len(out_shape)
                if norm_dim == len(out_shape) - 1:
                    return {
                        "red_kind": "softmax",
                        "core_nodes": [node],
                        "x_node": node.args[0],
                        "out_node": node,
                        "weight_kind": None,
                        "weight_target": None,
                        "weight_node": None,
                        "bias_kind": None,
                        "bias_target": None,
                        "bias_node": None,
                        "eps": 0.0,
                        "rows": rows,
                        "hidden_dim": hidden_dim,
                        "shape": out_shape,
                        "module_name": str(node.target),
                        "decomposed": False,
                    }

    # F.layer_norm / F.rms_norm / F.softmax / torch.softmax
    if node.op == "call_function" and len(node.args) >= 1 and isinstance(node.args[0], fx.Node):
        tgt = node.target
        if tgt is F.layer_norm and len(node.args) >= 2:
            ns = node.args[1]
            norm_shape = (int(ns),) if isinstance(ns, int) else tuple(int(d) for d in ns)
            if len(norm_shape) == 1 and norm_shape[0] == hidden_dim:
                w_node = node.args[2] if len(node.args) > 2 else node.kwargs.get("weight")
                b_node = node.args[3] if len(node.args) > 3 else node.kwargs.get("bias")
                eps_v = float(node.args[4] if len(node.args) > 4 else node.kwargs.get("eps", 1e-5))
                if (w_node is None or isinstance(w_node, fx.Node)) and (b_node is None or isinstance(b_node, fx.Node)):
                    return {
                        "red_kind": "layernorm",
                        "core_nodes": [node],
                        "x_node": node.args[0],
                        "out_node": node,
                        "weight_kind": "node" if w_node is not None else None,
                        "weight_target": None,
                        "weight_node": w_node,
                        "bias_kind": "node" if b_node is not None else None,
                        "bias_target": None,
                        "bias_node": b_node,
                        "eps": eps_v,
                        "rows": rows,
                        "hidden_dim": hidden_dim,
                        "shape": out_shape,
                        "module_name": None,
                        "decomposed": False,
                    }
        f_rms = getattr(F, "rms_norm", None)
        if f_rms is not None and tgt is f_rms and len(node.args) >= 2:
            ns = node.args[1]
            norm_shape = (int(ns),) if isinstance(ns, int) else tuple(int(d) for d in ns)
            if len(norm_shape) == 1 and norm_shape[0] == hidden_dim:
                w_node = node.args[2] if len(node.args) > 2 else node.kwargs.get("weight")
                eps_raw = node.args[3] if len(node.args) > 3 else node.kwargs.get("eps", None)
                eps_v = float(eps_raw) if eps_raw is not None else finfo_eps
                if w_node is None or isinstance(w_node, fx.Node):
                    return {
                        "red_kind": "rmsnorm",
                        "core_nodes": [node],
                        "x_node": node.args[0],
                        "out_node": node,
                        "weight_kind": "node" if w_node is not None else None,
                        "weight_target": None,
                        "weight_node": w_node,
                        "bias_kind": None,
                        "bias_target": None,
                        "bias_node": None,
                        "eps": eps_v,
                        "rows": rows,
                        "hidden_dim": hidden_dim,
                        "shape": out_shape,
                        "module_name": None,
                        "decomposed": False,
                    }
        if tgt in (F.softmax, torch.softmax):
            dim = node.kwargs.get("dim", node.args[1] if len(node.args) > 1 else None)
            if isinstance(dim, int) and not isinstance(dim, bool):
                if (dim % len(out_shape)) == len(out_shape) - 1:
                    return {
                        "red_kind": "softmax",
                        "core_nodes": [node],
                        "x_node": node.args[0],
                        "out_node": node,
                        "weight_kind": None,
                        "weight_target": None,
                        "weight_node": None,
                        "bias_kind": None,
                        "bias_target": None,
                        "bias_node": None,
                        "eps": 0.0,
                        "rows": rows,
                        "hidden_dim": hidden_dim,
                        "shape": out_shape,
                        "module_name": None,
                        "decomposed": False,
                    }

    if node.op == "call_method" and str(node.target) == "softmax" and len(node.args) >= 1 and isinstance(node.args[0], fx.Node):
        dim = node.kwargs.get("dim", node.args[1] if len(node.args) > 1 else None)
        if isinstance(dim, int) and not isinstance(dim, bool) and (dim % len(out_shape)) == len(out_shape) - 1:
            return {
                "red_kind": "softmax",
                "core_nodes": [node],
                "x_node": node.args[0],
                "out_node": node,
                "weight_kind": None,
                "weight_target": None,
                "weight_node": None,
                "bias_kind": None,
                "bias_target": None,
                "bias_node": None,
                "eps": 0.0,
                "rows": rows,
                "hidden_dim": hidden_dim,
                "shape": out_shape,
                "module_name": None,
                "decomposed": False,
            }
    return None


def _match_decomposed_rmsnorm_cores(nodes: Sequence[Any]) -> list[dict[str, Any]]:
    """Detect decomposed RMSNorm subgraphs `x * rsqrt(mean(x^2) + eps) [* w]` or `x / sqrt(...)`."""
    import torch
    import torch.fx as fx

    matched: list[dict[str, Any]] = []
    used_nodes: set[Any] = set()

    def _is_last_dim_mean(n: Any) -> Any | None:
        is_m = (n.op == "call_method" and str(n.target) == "mean") or (
            n.op == "call_function" and n.target is torch.mean
        )
        if not is_m or len(n.args) < 1 or not isinstance(n.args[0], fx.Node):
            return None
        in_shape, _ = _node_tensor_meta(n.args[0])
        if in_shape is None or len(in_shape) < 1:
            return None
        dim = n.kwargs.get("dim", n.args[1] if len(n.args) > 1 else None)
        keepdim = n.kwargs.get("keepdim", n.args[2] if len(n.args) > 2 else False)
        if isinstance(dim, (tuple, list)):
            if len(dim) != 1:
                return None
            dim = dim[0]
        if not isinstance(dim, int) or isinstance(dim, bool):
            return None
        if (dim % len(in_shape)) != len(in_shape) - 1:
            return None
        if not keepdim:
            return None
        return n.args[0]

    def _match_square_input(sq_n: Any) -> Any | None:
        if sq_n.op == "call_method" and str(sq_n.target) == "pow" and len(sq_n.args) == 2:
            if isinstance(sq_n.args[0], fx.Node) and _is_scalar_number(sq_n.args[1]) and abs(float(sq_n.args[1]) - 2.0) < 1e-12:
                return sq_n.args[0]
        if sq_n.op == "call_function" and sq_n.target in (operator.pow, torch.pow) and len(sq_n.args) == 2:
            if isinstance(sq_n.args[0], fx.Node) and _is_scalar_number(sq_n.args[1]) and abs(float(sq_n.args[1]) - 2.0) < 1e-12:
                return sq_n.args[0]
        if sq_n.op == "call_function" and sq_n.target in (operator.mul, torch.mul) and len(sq_n.args) == 2:
            if isinstance(sq_n.args[0], fx.Node) and sq_n.args[0] is sq_n.args[1]:
                return sq_n.args[0]
        if (sq_n.op == "call_function" and sq_n.target is torch.square) or (sq_n.op == "call_method" and str(sq_n.target) == "square"):
            if len(sq_n.args) == 1 and isinstance(sq_n.args[0], fx.Node):
                return sq_n.args[0]
        return None

    def _is_mul(n: Any) -> bool:
        return (n.op == "call_function" and n.target in (operator.mul, torch.mul)) or (
            n.op == "call_method" and str(n.target) == "mul"
        )

    def _is_div(n: Any) -> bool:
        return (n.op == "call_function" and n.target in (operator.truediv, torch.div, torch.true_divide)) or (
            n.op == "call_method" and str(n.target) == "div"
        )

    def _is_add(n: Any) -> bool:
        return (n.op == "call_function" and n.target in (operator.add, torch.add)) or (
            n.op == "call_method" and str(n.target) == "add"
        )

    for mean_node in nodes:
        if mean_node in used_nodes:
            continue
        sq_node = _is_last_dim_mean(mean_node)
        if sq_node is None or sq_node in used_nodes or len(sq_node.users) != 1:
            continue
        x_node = _match_square_input(sq_node)
        if x_node is None:
            continue
        x_shape, _ = _node_tensor_meta(x_node)
        if x_shape is None or len(x_shape) < 1:
            continue

        # Follow mean_node -> optional add(eps) -> rsqrt / sqrt
        if len(mean_node.users) != 1:
            continue
        cur = next(iter(mean_node.users))
        eps_val = 0.0
        core: list[Any] = [sq_node, mean_node]
        if _is_add(cur) and len(cur.args) == 2:
            a0, a1 = cur.args[0], cur.args[1]
            if a0 is mean_node and _is_scalar_number(a1) and float(a1) >= 0.0:
                eps_val = float(a1)
            elif a1 is mean_node and _is_scalar_number(a0) and float(a0) >= 0.0:
                eps_val = float(a0)
            else:
                continue
            if len(cur.users) != 1:
                continue
            core.append(cur)
            cur = next(iter(cur.users))

        is_rsqrt = (cur.op == "call_function" and cur.target is torch.rsqrt) or (
            cur.op == "call_method" and str(cur.target) == "rsqrt"
        )
        is_sqrt = (cur.op == "call_function" and cur.target is torch.sqrt) or (
            cur.op == "call_method" and str(cur.target) == "sqrt"
        )
        if not (is_rsqrt or is_sqrt) or len(cur.users) != 1:
            continue
        inv_node = cur
        core.append(inv_node)
        norm_node = next(iter(inv_node.users))

        if is_rsqrt:
            if not (_is_mul(norm_node) and len(norm_node.args) == 2):
                continue
            if not ((norm_node.args[0] is x_node and norm_node.args[1] is inv_node) or (norm_node.args[1] is x_node and norm_node.args[0] is inv_node)):
                continue
        else:
            if not (_is_div(norm_node) and len(norm_node.args) == 2):
                continue
            if not (norm_node.args[0] is x_node and norm_node.args[1] is inv_node):
                continue
        core.append(norm_node)
        out_node = norm_node

        # Optional unwrap of `.float()` -> `norm_node.type_as(orig_x)` / `.to(orig_x.dtype)`
        orig_x = x_node
        if x_node.op == "call_method" and str(x_node.target) == "float" and len(x_node.args) == 1 and isinstance(x_node.args[0], fx.Node):
            # Check that x_node is only used by sq_node and norm_node
            if set(x_node.users.keys()) <= {sq_node, norm_node} and len(out_node.users) == 1:
                cast_u = next(iter(out_node.users))
                if cast_u.op == "call_method" and str(cast_u.target) == "type_as" and len(cast_u.args) == 2 and cast_u.args[1] is x_node.args[0]:
                    core.insert(0, x_node)
                    core.append(cast_u)
                    orig_x = x_node.args[0]
                    out_node = cast_u

        # Optional trailing 1D affine weight multiply `out_node * w`
        w_node: Any = None
        if len(out_node.users) == 1:
            cand_w = next(iter(out_node.users))
            if _is_mul(cand_w) and len(cand_w.args) == 2:
                other = cand_w.args[1] if cand_w.args[0] is out_node else (cand_w.args[0] if cand_w.args[1] is out_node else None)
                if isinstance(other, fx.Node) and other not in core:
                    w_shape, _ = _node_tensor_meta(other)
                    if w_shape is not None and _broadcast_kind(w_shape, x_shape) == "last_dim":
                        w_node = other
                        core.append(cand_w)
                        out_node = cand_w

        if any(n in used_nodes for n in core):
            continue
        used_nodes.update(core)
        hidden_dim = int(x_shape[-1])
        rows = _prod(x_shape[:-1]) if len(x_shape) > 1 else 1
        matched.append(
            {
                "red_kind": "rmsnorm",
                "core_nodes": core,
                "x_node": orig_x,
                "out_node": out_node,
                "weight_kind": "node" if w_node is not None else None,
                "weight_target": None,
                "weight_node": w_node,
                "bias_kind": None,
                "bias_target": None,
                "bias_node": None,
                "eps": eps_val,
                "rows": rows,
                "hidden_dim": hidden_dim,
                "shape": x_shape,
                "module_name": None,
                "decomposed": True,
            }
        )
    return matched


# ---------------------------------------------------------------------------
# 3. Acyclic FX Graph Partitioner (4 Lowering Families + Topological Sort)
# ---------------------------------------------------------------------------


def _node_fx_inputs(node: Any) -> list[Any]:
    import torch.fx as fx

    deps: list[Any] = []
    seen: set[Any] = set()

    def _walk(obj: Any) -> None:
        if isinstance(obj, fx.Node):
            if obj not in seen:
                seen.add(obj)
                deps.append(obj)
        elif isinstance(obj, (tuple, list)):
            for item in obj:
                _walk(item)
        elif isinstance(obj, dict):
            for item in obj.values():
                _walk(item)

    _walk(node.args)
    _walk(node.kwargs)
    return deps


def _would_create_cycle(
    candidate_group_nodes: set[Any],
    existing_groups: Sequence[set[Any]],
    node_to_group_idx: Mapping[Any, int],
) -> bool:
    """Exact cycle test on the contracted graph when `candidate_group_nodes` is contracted into one super-node."""
    # Map every node to a super-node id: -1 for candidate_group_nodes, existing group id, or singleton node id
    def _sid(n: Any) -> Any:
        if n in candidate_group_nodes:
            return ("CAND",)
        gi = node_to_group_idx.get(n)
        if gi is not None:
            return ("G", gi)
        return ("N", n.name)

    # Collect member nodes for every existing group touched during BFS
    def _members(sid: Any) -> set[Any]:
        tag = sid[0]
        if tag == "CAND":
            return candidate_group_nodes
        if tag == "G":
            return existing_groups[sid[1]]
        return set()

    # Forward BFS starting from all external successors of `candidate_group_nodes`
    queue: deque[Any] = deque()
    visited: set[Any] = set()
    for n in candidate_group_nodes:
        for u in n.users:
            if u in candidate_group_nodes:
                continue
            su = _sid(u)
            if su not in visited:
                visited.add(su)
                queue.append((su, u))

    while queue:
        sid, rep_node = queue.popleft()
        members = _members(sid) if sid[0] != "N" else {rep_node}
        for m in members:
            for u in m.users:
                su = _sid(u)
                if su == ("CAND",):
                    return True
                if su not in visited:
                    visited.add(su)
                    queue.append((su, u))
    return False


def _extract_epilogue_chain(
    tail_node: Any,
    target_shape: tuple[int, ...],
    group_nodes: set[Any],
    claimed: set[Any],
    existing_groups: Sequence[set[Any]],
    node_to_group_idx: Mapping[Any, int],
    modules: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], Any]:
    """Greedily absorb a cycle-free linear chain of fusible pointwise epilogue ops after `tail_node`."""
    import torch.fx as fx

    epilogue_steps: list[dict[str, Any]] = []
    cur = tail_node
    while len(cur.users) == 1:
        u = next(iter(cur.users))
        if u in claimed or u in group_nodes or u.op in ("output", "placeholder", "get_attr"):
            break
        pw = _classify_pointwise_node(u, modules)
        if pw is None:
            break
        u_shape, _ = _node_tensor_meta(u)
        if u_shape != target_shape:
            break

        # Validate external operand shapes for binary ops
        ext_node: Any = None
        ext_bcast: str | None = None
        cur_side = "only"
        scalar_val: float | None = None
        if pw["kind"] == "binary":
            lhs, rhs = pw["lhs"], pw["rhs"]
            if lhs is cur and rhs is cur:
                cur_side = "both"
            elif lhs is cur:
                cur_side = "lhs"
                if isinstance(rhs, fx.Node):
                    ext_node = rhs
                else:
                    scalar_val = float(rhs)
            elif rhs is cur:
                cur_side = "rhs"
                if isinstance(lhs, fx.Node):
                    ext_node = lhs
                else:
                    scalar_val = float(lhs)
            else:
                break
            if ext_node is not None:
                ext_shape, _ = _node_tensor_meta(ext_node)
                if ext_shape is None:
                    break
                ext_bcast = _broadcast_kind(ext_shape, target_shape)
                if ext_bcast is None:
                    break
        elif pw["x"] is not cur:
            break

        trial = group_nodes | {u}
        if _would_create_cycle(trial, existing_groups, node_to_group_idx):
            break

        group_nodes.add(u)
        epilogue_steps.append(
            {
                "node": u,
                "desc": pw,
                "cur_side": cur_side,
                "ext_node": ext_node,
                "ext_bcast": ext_bcast,
                "scalar_val": scalar_val,
            }
        )
        cur = u
    return epilogue_steps, cur


def _partition_fx_graph(gm: Any) -> list[dict[str, Any]]:
    """Partition an FX GraphModule into topologically sorted acyclic lowered groups."""
    import torch.fx as fx

    modules = dict(gm.named_modules())
    all_nodes = list(gm.graph.nodes)
    topo_idx = {n: i for i, n in enumerate(all_nodes)}

    compute_nodes = [n for n in all_nodes if n.op not in ("placeholder", "get_attr", "output")]
    claimed: set[Any] = set()
    groups: list[dict[str, Any]] = []
    group_sets: list[set[Any]] = []
    node_to_gidx: dict[Any, int] = {}

    def _register_group(gdict: dict[str, Any], gnodes: set[Any]) -> int:
        gidx = len(groups)
        gdict["node_set"] = gnodes
        gdict["nodes"] = sorted(gnodes, key=lambda x: topo_idx[x])
        groups.append(gdict)
        group_sets.append(gnodes)
        for n in gnodes:
            claimed.add(n)
            node_to_gidx[n] = gidx
        return gidx

    # Pass 1: Pre-identify decomposed RMSNorm cores (reserve internal nodes so GEMM/pointwise don't tear them apart)
    decomposed_rms = _match_decomposed_rmsnorm_cores(compute_nodes)
    rms_reserved: set[Any] = set()
    for info in decomposed_rms:
        rms_reserved.update(info["core_nodes"])

    # Pass 2: `fused_gemm_epilogue`
    for node in compute_nodes:
        if node in claimed or node in rms_reserved:
            continue
        ginfo = _classify_gemm_node(node, modules)
        if ginfo is None:
            continue
        gnodes: set[Any] = {node}
        ep_steps, out_node = _extract_epilogue_chain(
            node,
            ginfo["out_shape"],
            gnodes,
            claimed | rms_reserved,
            group_sets,
            node_to_gidx,
            modules,
        )
        mod_names = [ginfo["module_name"]] if ginfo["module_name"] else []
        for st in ep_steps:
            mn = st["desc"].get("module_name")
            if mn:
                mod_names.append(mn)
        _register_group(
            {
                "pattern": "fused_gemm_epilogue",
                "gemm": ginfo,
                "epilogue": ep_steps,
                "out_node": out_node,
                "out_nodes": [out_node],
                "module_names": mod_names,
            },
            gnodes,
        )

    # Pass 3: `fused_rowwise_reduction` (both native LayerNorm/RMSNorm/Softmax and decomposed RMSNorm)
    red_candidates: list[dict[str, Any]] = []
    decomp_by_out = {info["out_node"]: info for info in decomposed_rms}
    for node in compute_nodes:
        if node in claimed:
            continue
        if node in decomp_by_out:
            red_candidates.append(decomp_by_out[node])
            continue
        if node in rms_reserved:
            continue
        rinfo = _classify_native_reduction_node(node, modules)
        if rinfo is not None:
            red_candidates.append(rinfo)

    for rinfo in red_candidates:
        core_set = set(rinfo["core_nodes"])
        if any(n in claimed for n in core_set):
            continue
        gnodes = set(core_set)

        # Optional preceding residual add `h = a + b`
        x_node = rinfo["x_node"]
        res_add_node = None
        res_lhs = None
        res_rhs = None
        save_residual = False
        if (
            isinstance(x_node, fx.Node)
            and x_node not in claimed
            and x_node not in rms_reserved
            and x_node.op not in ("placeholder", "get_attr", "output")
        ):
            pw_prev = _classify_pointwise_node(x_node, modules)
            if (
                pw_prev is not None
                and pw_prev["op"] == "add"
                and abs(float(pw_prev.get("alpha", 1.0)) - 1.0) < 1e-12
                and isinstance(pw_prev["lhs"], fx.Node)
                and isinstance(pw_prev["rhs"], fx.Node)
            ):
                ls, _ = _node_tensor_meta(pw_prev["lhs"])
                rs, _ = _node_tensor_meta(pw_prev["rhs"])
                if ls == rinfo["shape"] and rs == rinfo["shape"]:
                    trial = gnodes | {x_node}
                    if not _would_create_cycle(trial, group_sets, node_to_gidx):
                        gnodes.add(x_node)
                        res_add_node = x_node
                        res_lhs = pw_prev["lhs"]
                        res_rhs = pw_prev["rhs"]
                        # Check whether any external consumer outside this reduction also uses `x_node`
                        save_residual = any(u not in gnodes for u in x_node.users)

        # Optional following linear pointwise epilogue chain
        ep_steps, out_node = _extract_epilogue_chain(
            rinfo["out_node"],
            rinfo["shape"],
            gnodes,
            claimed | (rms_reserved - core_set),
            group_sets,
            node_to_gidx,
            modules,
        )
        # Re-check save_residual after epilogue absorption (maybe epilogue consumed res_add_node too)
        if res_add_node is not None:
            save_residual = any(u not in gnodes for u in res_add_node.users)

        out_nodes = [out_node]
        if res_add_node is not None and save_residual:
            out_nodes.append(res_add_node)

        mod_names = [rinfo["module_name"]] if rinfo["module_name"] else []
        for st in ep_steps:
            mn = st["desc"].get("module_name")
            if mn:
                mod_names.append(mn)

        _register_group(
            {
                "pattern": "fused_rowwise_reduction",
                "reduction": rinfo,
                "residual_node": res_add_node,
                "residual_lhs": res_lhs,
                "residual_rhs": res_rhs,
                "save_residual": save_residual,
                "epilogue": ep_steps,
                "out_node": out_node,
                "out_nodes": out_nodes,
                "module_names": mod_names,
            },
            gnodes,
        )

    # Pass 4: `fused_pointwise_dag` (arbitrary cycle-free DAGs of elementwise ops sharing output shape)
    pw_clusters: list[dict[str, Any]] = []
    pw_node_to_cid: dict[Any, int] = {}
    pw_descs: dict[Any, dict[str, Any]] = {}

    for node in compute_nodes:
        if node in claimed:
            continue
        pw = _classify_pointwise_node(node, modules)
        if pw is None:
            continue
        n_shape, _ = _node_tensor_meta(node)
        if n_shape is None:
            continue
        # Verify all tensor inputs are broadcast-compatible with n_shape
        in_nodes = _node_fx_inputs(node)
        bcast_ok = True
        for inp in in_nodes:
            ish, _ = _node_tensor_meta(inp)
            if ish is None or _broadcast_kind(ish, n_shape) is None:
                bcast_ok = False
                break
        if not bcast_ok:
            continue

        pw_descs[node] = pw
        # Find parent pointwise clusters with matching output shape
        parent_cids: list[int] = []
        for inp in in_nodes:
            cid = pw_node_to_cid.get(inp)
            if cid is not None and cid not in parent_cids and pw_clusters[cid]["shape"] == n_shape:
                parent_cids.append(cid)

        # Build snapshot of all groups (already-registered + active pw_clusters excluding parent_cids)
        merged_nodes: set[Any] = {node}
        for cid in parent_cids:
            merged_nodes.update(pw_clusters[cid]["nodes"])

        other_sets = list(group_sets)
        other_map = dict(node_to_gidx)
        for cid, cl in enumerate(pw_clusters):
            if cl["alive"] and cid not in parent_cids:
                gi = len(other_sets)
                other_sets.append(cl["nodes"])
                for m in cl["nodes"]:
                    other_map[m] = gi

        if parent_cids and not _would_create_cycle(merged_nodes, other_sets, other_map):
            keep_cid = parent_cids[0]
            pw_clusters[keep_cid]["nodes"] = merged_nodes
            for cid in parent_cids[1:]:
                pw_clusters[cid]["alive"] = False
            for m in merged_nodes:
                pw_node_to_cid[m] = keep_cid
        else:
            # Try merging with individual parent cluster if multi-parent merge had a cycle
            merged_one = False
            for cid in parent_cids:
                trial = pw_clusters[cid]["nodes"] | {node}
                o_sets = list(group_sets)
                o_map = dict(node_to_gidx)
                for ocid, cl in enumerate(pw_clusters):
                    if cl["alive"] and ocid != cid:
                        gi = len(o_sets)
                        o_sets.append(cl["nodes"])
                        for m in cl["nodes"]:
                            o_map[m] = gi
                if not _would_create_cycle(trial, o_sets, o_map):
                    pw_clusters[cid]["nodes"] = trial
                    pw_node_to_cid[node] = cid
                    merged_one = True
                    break
            if not merged_one:
                new_cid = len(pw_clusters)
                pw_clusters.append({"nodes": {node}, "shape": n_shape, "alive": True})
                pw_node_to_cid[node] = new_cid

    for cl in pw_clusters:
        if not cl["alive"]:
            continue
        gnodes = cl["nodes"]
        ordered = sorted(gnodes, key=lambda x: topo_idx[x])
        out_nodes = [n for n in ordered if any(u not in gnodes for u in n.users)]
        if not out_nodes:
            out_nodes = [ordered[-1]]
        ext_inputs: list[tuple[Any, str]] = []
        seen_ext: set[Any] = set()
        for n in ordered:
            for inp in _node_fx_inputs(n):
                if inp not in gnodes and inp not in seen_ext:
                    seen_ext.add(inp)
                    ish, _ = _node_tensor_meta(inp)
                    ext_inputs.append((inp, _broadcast_kind(ish, cl["shape"]) or "same"))
        mod_names = [pw_descs[n]["module_name"] for n in ordered if pw_descs[n].get("module_name")]
        _register_group(
            {
                "pattern": "fused_pointwise_dag",
                "shape": cl["shape"],
                "pw_descs": {n: pw_descs[n] for n in ordered},
                "ext_inputs": ext_inputs,
                "out_node": out_nodes[-1],
                "out_nodes": out_nodes,
                "module_names": mod_names,
            },
            gnodes,
        )

    # Pass 5: `unfused_fallback` for every remaining node
    for node in compute_nodes:
        if node in claimed:
            continue
        mod_names = [str(node.target)] if node.op == "call_module" else []
        _register_group(
            {
                "pattern": "unfused_fallback",
                "node": node,
                "is_view": _is_view_or_meta_node(node),
                "out_node": node,
                "out_nodes": [node],
                "module_names": mod_names,
            },
            {node},
        )

    # Kahn's topological sort over the group DAG (deterministic tie-break by earliest FX node index)
    n_g = len(groups)
    adj: list[set[int]] = [set() for _ in range(n_g)]
    indeg: list[int] = [0] * n_g
    for gi, g in enumerate(groups):
        for n in g["nodes"]:
            for u in n.users:
                ugi = node_to_gidx.get(u)
                if ugi is not None and ugi != gi and ugi not in adj[gi]:
                    adj[gi].add(ugi)
                    indeg[ugi] += 1

    min_topo = [min(topo_idx[n] for n in g["nodes"]) for g in groups]
    ready = sorted([i for i in range(n_g) if indeg[i] == 0], key=lambda i: min_topo[i])
    sorted_indices: list[int] = []
    while ready:
        cur_i = ready.pop(0)
        sorted_indices.append(cur_i)
        for nxt in adj[cur_i]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
                ready.sort(key=lambda i: min_topo[i])

    if len(sorted_indices) != n_g:
        raise RuntimeError("Internal FX graph partitioning error: cycle detected in group DAG")

    return [groups[i] for i in sorted_indices]


# ---------------------------------------------------------------------------
# 4. Triton Code Emitters + CUDA Graph Wrapper + Stitched Module
# ---------------------------------------------------------------------------


def _emit_cuda_graph_runner(class_name: str = "FusedModuleGraphRunner") -> str:
    return (
        f"class {class_name}:\n"
        '    """CUDA Graph replay runner with static I/O buffer cache (zero eager launch tax)."""\n'
        "    def __init__(self, fn, warmup: int = 3):\n"
        "        self.fn = fn\n"
        "        self.warmup = warmup\n"
        "        self._graphs = {}\n\n"
        "    def __call__(self, *inputs):\n"
        "        if not inputs or not all(torch.is_tensor(t) and t.is_cuda for t in inputs):\n"
        "            return self.fn(*inputs)\n"
        "        key = tuple((tuple(t.shape), t.dtype, t.device) for t in inputs)\n"
        "        entry = self._graphs.get(key)\n"
        "        if entry is None:\n"
        "            static_in = tuple(t.clone() for t in inputs)\n"
        "            s = torch.cuda.Stream()\n"
        "            s.wait_stream(torch.cuda.current_stream())\n"
        "            with torch.cuda.stream(s):\n"
        "                for _ in range(self.warmup):\n"
        "                    static_out = self.fn(*static_in)\n"
        "            torch.cuda.current_stream().wait_stream(s)\n"
        "            g = torch.cuda.CUDAGraph()\n"
        "            with torch.cuda.graph(g):\n"
        "                static_out = self.fn(*static_in)\n"
        "            entry = (g, static_in, static_out)\n"
        "            self._graphs[key] = entry\n"
        "        g, static_in, static_out = entry\n"
        "        for dst, src in zip(static_in, inputs):\n"
        "            dst.copy_(src)\n"
        "        g.replay()\n"
        "        return static_out\n"
    )


def _triton_pointwise_expr(
    desc: Mapping[str, Any],
    a_expr: str,
    b_expr: str | None = None,
    *,
    fast_math_sfu: bool = False,
) -> str:
    op = str(desc["op"])
    if op == "identity":
        return a_expr
    if op == "silu":
        if fast_math_sfu:
            return f"({a_expr}) / (1.0 + tl.math.exp2(-({a_expr}) * 1.4426950408889634))"
        return f"({a_expr}) * tl.sigmoid({a_expr})"
    if op == "gelu":
        if str(desc.get("approximate", "none")) == "tanh":
            return (
                f"0.5 * ({a_expr}) * (1.0 + tl.extra.cuda.libdevice.tanh("
                f"0.7978845608028654 * (({a_expr}) + 0.044715 * ({a_expr}) * ({a_expr}) * ({a_expr}))))"
            )
        return f"0.5 * ({a_expr}) * (1.0 + tl.extra.cuda.libdevice.erf(({a_expr}) * 0.7071067811865476))"
    if op == "relu":
        return f"tl.maximum({a_expr}, 0.0)"
    if op == "sigmoid":
        if fast_math_sfu:
            return f"1.0 / (1.0 + tl.math.exp2(-({a_expr}) * 1.4426950408889634))"
        return f"tl.sigmoid({a_expr})"
    if op == "tanh":
        return f"tl.extra.cuda.libdevice.tanh({a_expr})"
    if op == "exp":
        if fast_math_sfu:
            return f"tl.math.exp2(({a_expr}) * 1.4426950408889634)"
        return f"tl.exp({a_expr})"
    if op == "log":
        return f"tl.log({a_expr})"
    if op == "sqrt":
        return f"tl.sqrt({a_expr})"
    if op == "rsqrt":
        if fast_math_sfu:
            return f"tl.extra.cuda.libdevice.rsqrt({a_expr})"
        return f"1.0 / tl.sqrt({a_expr})"
    if op == "square":
        return f"({a_expr}) * ({a_expr})"
    if op == "neg":
        return f"-({a_expr})"
    if op == "abs":
        return f"tl.abs({a_expr})"
    if op == "pow":
        exp_v = float(desc.get("exponent", 2.0))
        if abs(exp_v - 2.0) < 1e-12:
            return f"({a_expr}) * ({a_expr})"
        if abs(exp_v - 0.5) < 1e-12:
            return f"tl.sqrt({a_expr})"
        return f"tl.extra.cuda.libdevice.pow({a_expr}, {exp_v!r})"
    if op == "clamp":
        mn = desc.get("min_val")
        mx = desc.get("max_val")
        if mn is not None and mx is not None:
            return f"tl.clamp({a_expr}, {float(mn)!r}, {float(mx)!r})"
        if mn is not None:
            return f"tl.maximum({a_expr}, {float(mn)!r})"
        if mx is not None:
            return f"tl.minimum({a_expr}, {float(mx)!r})"
        return a_expr
    # Binary ops
    assert b_expr is not None
    alpha = float(desc.get("alpha", 1.0))
    rhs_scaled = f"({alpha!r} * ({b_expr}))" if abs(alpha - 1.0) > 1e-12 else f"({b_expr})"
    if op == "add":
        return f"({a_expr}) + {rhs_scaled}"
    if op == "sub":
        return f"({a_expr}) - {rhs_scaled}"
    if op == "mul":
        return f"({a_expr}) * ({b_expr})"
    if op == "div":
        return f"({a_expr}) / ({b_expr})"
    if op == "maximum":
        return f"tl.maximum({a_expr}, {b_expr})"
    if op == "minimum":
        return f"tl.minimum({a_expr}, {b_expr})"
    raise ValueError(f"Unsupported pointwise op {op!r}")


def _choose_gemm_tile(m: int, n: int, k: int, dtype: str, dev: GPU, fp8_epilogue: bool) -> dict[str, int]:
    try:
        from .schedule_solver import solve_gemm_schedule

        sched = solve_gemm_schedule(
            max(1, int(m)),
            max(1, int(n)),
            max(1, int(k)),
            dtype=dtype,
            device=dev,
        )
        bs = sched.get("best_schedule") or {}
        bm = max(16, int(bs.get("BLOCK_M", 64)))
        bn = max(16, int(bs.get("BLOCK_N", 64)))
        bk = max(16, int(bs.get("BLOCK_K", 32)))
        nw = max(2, min(8, int(bs.get("num_warps", 4))))
        ns = max(2, min(5, int(bs.get("num_stages", 3))))
    except Exception:
        bm = 64 if m >= 64 else 32
        bn = 64 if n >= 64 else 32
        bk = 32
        nw = 4
        ns = 3
    if fp8_epilogue:
        # Lock BLOCK_N to exact 1x128 block width (or single covering pow2 tile when N < 128)
        # so every pid_n owns a disjoint scale column with zero inter-CTA race.
        bn = 128 if n >= 128 else max(16, _next_pow2(n))
    return {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_M": 8, "num_warps": nw, "num_stages": ns}


def _emit_gemm_epilogue_kernel(
    group: Mapping[str, Any],
    kernel_id: str,
    dev: GPU,
    prec: Mapping[str, Any],
) -> dict[str, Any]:
    g = group["gemm"]
    ep_steps: Sequence[Mapping[str, Any]] = group["epilogue"]
    cap = get_arch_capability(dev)
    fp32_accum = bool(prec["fp32_accum"])
    allow_tf32 = prec["allow_tf32"]
    fast_sfu = bool(prec["fast_math_sfu"])
    fp8_ep = bool(prec["fuse_fp8_epilogue"])
    eff_dtype = str(prec["dtype"])
    qmode = str(prec["quant_mode"])

    tile = _choose_gemm_tile(g["m"], g["n"], g["k"], eff_dtype, dev, fp8_ep)
    acc_tl = "tl.float32" if fp32_accum else "tl.float16"
    dot_prec = ""
    if allow_tf32 is True:
        dot_prec = ", input_precision='tf32'"
    elif allow_tf32 is False:
        dot_prec = ", input_precision='ieee'"

    has_bias = g["bias_kind"] is not None
    # Deduplicate external epilogue tensor inputs
    ext_tensors: list[tuple[Any, str, str]] = []  # (fx_node, bcast_kind, param_name)
    ext_node_to_param: dict[Any, tuple[str, str]] = {}
    for st in ep_steps:
        en = st["ext_node"]
        if en is not None and en not in ext_node_to_param:
            pname = f"ep{len(ext_tensors)}"
            ext_tensors.append((en, st["ext_bcast"], pname))
            ext_node_to_param[en] = (pname, st["ext_bcast"])

    # Build kernel signature
    sig_ptrs = ["a_ptr", "b_ptr"]
    if has_bias:
        sig_ptrs.append("bias_ptr")
    for _, _, pname in ext_tensors:
        sig_ptrs.append(f"{pname}_ptr")
    sig_ptrs.append("c_ptr")
    if fp8_ep:
        sig_ptrs.append("scale_ptr")

    sig_strides = ["stride_am", "stride_ak", "stride_bk", "stride_bn", "stride_cm", "stride_cn"]
    if fp8_ep:
        sig_strides.extend(["stride_sm", "stride_sn"])
    for _, bcast, pname in ext_tensors:
        if bcast == "same":
            sig_strides.extend([f"stride_{pname}_m", f"stride_{pname}_n"])

    ep_names = [st["desc"]["op"] for st in ep_steps]
    if fp8_ep:
        ep_names.append("fp8_quant_1x128")

    # Build epilogue body in registers
    ep_body: list[str] = []
    if has_bias:
        ep_body.append("    bias_val = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)")
        ep_body.append("    acc = acc.to(tl.float32) + bias_val[None, :]")
    elif ep_steps or fp8_ep:
        if not fp32_accum:
            ep_body.append("    acc = acc.to(tl.float32)")

    loaded_ext: set[str] = set()
    for st in ep_steps:
        en = st["ext_node"]
        ext_var = None
        if en is not None:
            pname, bcast = ext_node_to_param[en]
            ext_var = f"v_{pname}"
            if pname not in loaded_ext:
                loaded_ext.add(pname)
                if bcast == "same":
                    ep_body.append(
                        f"    {ext_var} = tl.load({pname}_ptr + offs_m[:, None] * stride_{pname}_m "
                        f"+ offs_n[None, :] * stride_{pname}_n, mask=c_mask, other=0.0).to(tl.float32)"
                    )
                elif bcast == "last_dim":
                    ep_body.append(
                        f"    {ext_var} = tl.load({pname}_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)[None, :]"
                    )
                elif bcast == "row":
                    ep_body.append(
                        f"    {ext_var} = tl.load({pname}_ptr + offs_m, mask=m_mask, other=0.0).to(tl.float32)[:, None]"
                    )
                else:
                    ep_body.append(f"    {ext_var} = tl.load({pname}_ptr).to(tl.float32)")

        desc = st["desc"]
        if desc["kind"] == "binary":
            if st["cur_side"] == "both":
                expr = _triton_pointwise_expr(desc, "acc", "acc", fast_math_sfu=fast_sfu)
            elif st["cur_side"] == "lhs":
                rhs_e = ext_var if ext_var is not None else repr(float(st["scalar_val"]))
                expr = _triton_pointwise_expr(desc, "acc", rhs_e, fast_math_sfu=fast_sfu)
            else:
                lhs_e = ext_var if ext_var is not None else repr(float(st["scalar_val"]))
                expr = _triton_pointwise_expr(desc, lhs_e, "acc", fast_math_sfu=fast_sfu)
        else:
            expr = _triton_pointwise_expr(desc, "acc", fast_math_sfu=fast_sfu)
        ep_body.append(f"    acc = {expr}  # fused {desc['op']}")

    # Store block (standard vs fused blockwise 1x128 FP8 scale+clamp+cast)
    store_lines: list[str] = []
    if fp8_ep:
        store_lines.extend(
            [
                "    # Fused blockwise 1x128 FP8 E4M3 quantization epilogue (scale + clamp + cast in registers)",
                "    acc_f32 = acc.to(tl.float32)",
                "    tile_amax = tl.maximum(tl.max(tl.where(c_mask, tl.abs(acc_f32), 0.0), axis=1, keep_dims=True), 1e-12)",
                "    fp8_scale = tile_amax / 448.0",
                "    acc_fp8 = tl.clamp(acc_f32 / fp8_scale, -448.0, 448.0).to(tl.float8e4nv)",
                "    tl.store(c_ptrs, acc_fp8, mask=c_mask)",
                "    scale_mask = m_mask & (pid_n < tl.cdiv(N, BLOCK_N))",
                "    tl.store(scale_ptr + offs_m * stride_sm + pid_n * stride_sn, tl.reshape(fp8_scale, (BLOCK_M,)), mask=scale_mask)",
            ]
        )
    else:
        store_lines.append("    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=c_mask)")

    kfn = f"{kernel_id}_kernel"
    lfn = f"launch_{kernel_id}"
    runner_cls = f"{kernel_id.title().replace('_', '')}GraphRunner"

    # Launcher signature
    l_args = ["a: torch.Tensor", "b: torch.Tensor"]
    if has_bias:
        l_args.append("bias: torch.Tensor")
    for _, _, pname in ext_tensors:
        l_args.append(f"{pname}: torch.Tensor")
    if fp8_ep:
        l_args.append("return_fp8: bool = False")

    # Launcher body
    l_body: list[str] = [
        "    orig_batch = a.shape[:-1]",
        "    K = a.shape[-1]",
        "    a_2d = a.reshape(-1, K).contiguous()",
        "    M = a_2d.shape[0]",
    ]
    if g["transpose_b"]:
        l_body.extend(
            [
                "    N = b.shape[0]",
                "    b_contig = b.contiguous()",
                "    stride_bk, stride_bn = b_contig.stride(1), b_contig.stride(0)",
            ]
        )
    else:
        l_body.extend(
            [
                "    N = b.shape[1]",
                "    b_contig = b.contiguous()",
                "    stride_bk, stride_bn = b_contig.stride(0), b_contig.stride(1)",
            ]
        )
    if has_bias:
        l_body.append("    bias_c = bias.contiguous()")

    call_args = ["a_2d", "b_contig"]
    if has_bias:
        call_args.append("bias_c")
    extra_stride_args: list[str] = []
    for _, bcast, pname in ext_tensors:
        if bcast == "same":
            l_body.append(f"    {pname}_c = {pname}.reshape(M, N).contiguous()")
            extra_stride_args.extend([f"{pname}_c.stride(0)", f"{pname}_c.stride(1)"])
        elif bcast == "last_dim":
            l_body.append(f"    {pname}_c = {pname}.reshape(N).contiguous()")
        elif bcast == "row":
            l_body.append(f"    {pname}_c = {pname}.reshape(M).contiguous()")
        else:
            l_body.append(f"    {pname}_c = {pname}.reshape(1).contiguous()")
        call_args.append(f"{pname}_c")

    if fp8_ep:
        l_body.extend(
            [
                "    c_fp8 = torch.empty((M, N), device=a.device, dtype=torch.float8_e4m3fn)",
                f"    n_scale_cols = triton.cdiv(N, {tile['BLOCK_N']})",
                "    scales = torch.empty((M, n_scale_cols), device=a.device, dtype=torch.float32)",
            ]
        )
        call_args.extend(["c_fp8", "scales"])
        stride_call = [
            "a_2d.stride(0)",
            "a_2d.stride(1)",
            "stride_bk",
            "stride_bn",
            "c_fp8.stride(0)",
            "c_fp8.stride(1)",
            "scales.stride(0)",
            "scales.stride(1)",
            *extra_stride_args,
        ]
    else:
        l_body.append("    c = torch.empty((M, N), device=a.device, dtype=a.dtype)")
        call_args.append("c")
        stride_call = [
            "a_2d.stride(0)",
            "a_2d.stride(1)",
            "stride_bk",
            "stride_bn",
            "c.stride(0)",
            "c.stride(1)",
            *extra_stride_args,
        ]

    l_body.extend(
        [
            f"    grid = (triton.cdiv(M, {tile['BLOCK_M']}) * triton.cdiv(N, {tile['BLOCK_N']}),)",
            f"    {kfn}[grid](",
            f"        {', '.join(call_args)},",
            "        M, N, K,",
            f"        {', '.join(stride_call)},",
            f"        BLOCK_M={tile['BLOCK_M']}, BLOCK_N={tile['BLOCK_N']}, BLOCK_K={tile['BLOCK_K']}, GROUP_M={tile['GROUP_M']},",
            f"        num_warps={tile['num_warps']}, num_stages={tile['num_stages']},",
            "    )",
        ]
    )
    if fp8_ep:
        l_body.extend(
            [
                "    if return_fp8:",
                "        return c_fp8.reshape(*orig_batch, N), scales.reshape(*orig_batch, n_scale_cols)",
                f"    scale_exp = scales.repeat_interleave({tile['BLOCK_N']}, dim=1)[:, :N]",
                "    return (c_fp8.to(torch.float32) * scale_exp).to(a.dtype).reshape(*orig_batch, N)",
            ]
        )
    else:
        l_body.append("    return c.reshape(*orig_batch, N)")

    quant_comment = f"    # quant_mode={qmode} | arch={cap.arch} | dtype={eff_dtype} | fp32_accum={fp32_accum} | allow_tf32={allow_tf32}"
    kernel_body_str = (
        f"@triton.jit\n"
        f"def {kfn}(\n"
        f"    {', '.join(sig_ptrs)},\n"
        f"    M, N, K,\n"
        f"    {', '.join(sig_strides)},\n"
        f"    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,\n"
        f"):\n"
        f"{quant_comment}\n"
        "    pid = tl.program_id(0)\n"
        "    num_pid_m = tl.cdiv(M, BLOCK_M)\n"
        "    num_pid_n = tl.cdiv(N, BLOCK_N)\n"
        "    num_pid_in_group = GROUP_M * num_pid_n\n"
        "    group_id = pid // num_pid_in_group\n"
        "    first_pid_m = group_id * GROUP_M\n"
        "    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)\n"
        "    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)\n"
        "    pid_n = (pid % num_pid_in_group) // group_size_m\n"
        "    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)\n"
        "    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)\n"
        "    offs_k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K)\n"
        "    m_mask = offs_m < M\n"
        "    n_mask = offs_n < N\n"
        "    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak\n"
        "    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn\n"
        f"    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype={acc_tl})\n"
        "    for kt in range(0, tl.cdiv(K, BLOCK_K)):\n"
        "        k_mask = (kt * BLOCK_K + offs_k) < K\n"
        "        a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)\n"
        "        b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)\n"
        f"        acc = tl.dot(a, b, acc=acc, out_dtype={acc_tl}{dot_prec})\n"
        "        a_ptrs += BLOCK_K * stride_ak\n"
        "        b_ptrs += BLOCK_K * stride_bk\n"
        "    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn\n"
        "    c_mask = m_mask[:, None] & n_mask[None, :]\n"
        + ("\n".join(ep_body) + "\n" if ep_body else "")
        + "\n".join(store_lines)
        + "\n"
    )

    launcher_str = f"def {lfn}({', '.join(l_args)}):\n" + "\n".join(l_body) + "\n"
    header = (
        f'"""Proofline FX->Triton Fused GEMM+Epilogue ({kernel_id} | {g["m"]}x{g["n"]}x{g["k"]} | '
        f'arch={cap.arch} | dtype={eff_dtype} | quant={qmode} | epilogue={ep_names})."""\n'
        "import torch\n"
        "import triton\n"
        "import triton.language as tl\n\n"
    )
    standalone_code = header + kernel_body_str + "\n" + launcher_str + "\n" + _emit_cuda_graph_runner(runner_cls)
    return {
        "standalone_code": standalone_code,
        "kernel_and_launcher_code": kernel_body_str + "\n" + launcher_str,
        "launcher_name": lfn,
        "ext_tensors": ext_tensors,
        "has_bias": has_bias,
        "fp8_epilogue": fp8_ep,
    }


def _emit_rowwise_reduction_kernel(
    group: Mapping[str, Any],
    kernel_id: str,
    dev: GPU,
    prec: Mapping[str, Any],
) -> dict[str, Any]:
    r = group["reduction"]
    red_kind = str(r["red_kind"])
    hidden_dim = int(r["hidden_dim"])
    eps_val = float(r["eps"])
    has_res = group["residual_node"] is not None
    save_res = bool(group["save_residual"])
    has_w = r["weight_kind"] is not None
    has_b = r["bias_kind"] is not None
    ep_steps: Sequence[Mapping[str, Any]] = group["epilogue"]
    cap = get_arch_capability(dev)
    fast_sfu = bool(prec["fast_math_sfu"])
    eff_dtype = str(prec["dtype"])

    block_n = min(4096, max(16, _next_pow2(hidden_dim)))
    num_warps = 4 if block_n <= 1024 else 8

    ext_tensors: list[tuple[Any, str, str]] = []
    ext_node_to_param: dict[Any, tuple[str, str]] = {}
    for st in ep_steps:
        en = st["ext_node"]
        if en is not None and en not in ext_node_to_param:
            pname = f"ep{len(ext_tensors)}"
            ext_tensors.append((en, st["ext_bcast"], pname))
            ext_node_to_param[en] = (pname, st["ext_bcast"])

    sig_ptrs = ["x_ptr"]
    if has_res:
        sig_ptrs.append("res_ptr")
    if has_w:
        sig_ptrs.append("w_ptr")
    if has_b:
        sig_ptrs.append("b_ptr")
    for _, _, pname in ext_tensors:
        sig_ptrs.append(f"{pname}_ptr")
    sig_ptrs.append("y_ptr")
    if save_res:
        sig_ptrs.append("res_out_ptr")

    sig_strides = ["stride_x"]
    if has_res:
        sig_strides.append("stride_res")
    sig_strides.append("stride_y")
    if save_res:
        sig_strides.append("stride_res_out")
    for _, bcast, pname in ext_tensors:
        if bcast == "same":
            sig_strides.append(f"stride_{pname}")

    def _rsqrt_expr(arg: str) -> str:
        return f"tl.extra.cuda.libdevice.rsqrt({arg})" if fast_sfu else f"1.0 / tl.sqrt({arg})"

    def _exp_expr(arg: str) -> str:
        return f"tl.math.exp2(({arg}) * 1.4426950408889634)" if fast_sfu else f"tl.exp({arg})"

    def _emit_post_epilogue(indent: str, col_expr: str) -> list[str]:
        lines: list[str] = []
        loaded: set[str] = set()
        for st in ep_steps:
            en = st["ext_node"]
            ext_var = None
            if en is not None:
                pname, bcast = ext_node_to_param[en]
                ext_var = f"v_{pname}"
                if pname not in loaded:
                    loaded.add(pname)
                    if bcast == "same":
                        lines.append(
                            f"{indent}{ext_var} = tl.load({pname}_ptr + row * stride_{pname} + {col_expr}, mask=mask, other=0.0).to(tl.float32)"
                        )
                    elif bcast == "last_dim":
                        lines.append(
                            f"{indent}{ext_var} = tl.load({pname}_ptr + {col_expr}, mask=mask, other=0.0).to(tl.float32)"
                        )
                    elif bcast == "row":
                        lines.append(f"{indent}{ext_var} = tl.load({pname}_ptr + row).to(tl.float32)")
                    else:
                        lines.append(f"{indent}{ext_var} = tl.load({pname}_ptr).to(tl.float32)")
            desc = st["desc"]
            if desc["kind"] == "binary":
                if st["cur_side"] == "both":
                    ex = _triton_pointwise_expr(desc, "y", "y", fast_math_sfu=fast_sfu)
                elif st["cur_side"] == "lhs":
                    re_ = ext_var if ext_var is not None else repr(float(st["scalar_val"]))
                    ex = _triton_pointwise_expr(desc, "y", re_, fast_math_sfu=fast_sfu)
                else:
                    le_ = ext_var if ext_var is not None else repr(float(st["scalar_val"]))
                    ex = _triton_pointwise_expr(desc, le_, "y", fast_math_sfu=fast_sfu)
            else:
                ex = _triton_pointwise_expr(desc, "y", fast_math_sfu=fast_sfu)
            lines.append(f"{indent}y = {ex}  # fused {desc['op']}")
        return lines

    # Single-pass (N <= BLOCK_N) + Two-pass tiled (N > BLOCK_N) body
    body: list[str] = [
        f"    # reduction={red_kind} | residual={has_res} (save={save_res}) | fast_math_sfu={fast_sfu} | arch={cap.arch} | dtype={eff_dtype}",
        "    row = tl.program_id(0)",
        "    if N <= BLOCK_N:",
        "        cols = tl.arange(0, BLOCK_N)",
        "        mask = cols < N",
    ]

    if red_kind == "softmax":
        if has_res:
            body.append("        x_raw = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)")
            body.append("        r_raw = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)")
            body.append("        u = x_raw + r_raw")
            if save_res:
                body.append("        tl.store(res_out_ptr + row * stride_res_out + cols, u.to(res_out_ptr.dtype.element_ty), mask=mask)")
            body.append("        x = tl.where(mask, u, float('-inf'))")
        else:
            body.append("        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=float('-inf')).to(tl.float32)")
        body.append("        m_i = tl.max(x, axis=0)")
        body.append(f"        e_i = tl.where(mask, {_exp_expr('x - m_i')}, 0.0)")
        body.append("        y = e_i / tl.maximum(tl.sum(e_i, axis=0), 1e-12)")
        body.extend(_emit_post_epilogue("        ", "cols"))
        body.append("        tl.store(y_ptr + row * stride_y + cols, y.to(y_ptr.dtype.element_ty), mask=mask)")
        body.append("    else:")
        body.append("        m_i = float('-inf')")
        body.append("        l_i = 0.0")
        body.append("        for col0 in range(0, N, BLOCK_N):")
        body.append("            cols = col0 + tl.arange(0, BLOCK_N)")
        body.append("            mask = cols < N")
        if has_res:
            body.append("            u = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32) + tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)")
            if save_res:
                body.append("            tl.store(res_out_ptr + row * stride_res_out + cols, u.to(res_out_ptr.dtype.element_ty), mask=mask)")
            body.append("            x = tl.where(mask, u, float('-inf'))")
        else:
            body.append("            x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=float('-inf')).to(tl.float32)")
        body.append("            m_new = tl.maximum(m_i, tl.max(x, axis=0))")
        body.append("            valid_m = m_new > float('-inf')")
        body.append("            safe_m_new = tl.where(valid_m, m_new, 0.0)")
        body.append(f"            alpha_m = tl.where(m_i > float('-inf'), {_exp_expr('m_i - safe_m_new')}, 0.0)")
        body.append(f"            l_i = l_i * alpha_m + tl.sum(tl.where(mask & valid_m, {_exp_expr('x - safe_m_new')}, 0.0), axis=0)")
        body.append("            m_i = m_new")
        body.append("        inv_l = 1.0 / tl.maximum(l_i, 1e-12)")
        body.append("        for col0 in range(0, N, BLOCK_N):")
        body.append("            cols = col0 + tl.arange(0, BLOCK_N)")
        body.append("            mask = cols < N")
        if has_res:
            body.append("            u = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32) + tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)")
            body.append("            x = tl.where(mask, u, float('-inf'))")
        else:
            body.append("            x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=float('-inf')).to(tl.float32)")
        body.append(f"            y = tl.where(mask, {_exp_expr('x - m_i')} * inv_l, 0.0)")
        body.extend(_emit_post_epilogue("            ", "cols"))
        body.append("            tl.store(y_ptr + row * stride_y + cols, y.to(y_ptr.dtype.element_ty), mask=mask)")
    else:
        # RMSNorm or LayerNorm
        body.append("        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)")
        if has_res:
            body.append("        r = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)")
            body.append("        x = x + r")
            if save_res:
                body.append("        tl.store(res_out_ptr + row * stride_res_out + cols, x.to(res_out_ptr.dtype.element_ty), mask=mask)")
        if red_kind == "rmsnorm":
            body.append("        ms = tl.sum(x * x, axis=0) / float(N)")
            body.append(f"        rstd = {_rsqrt_expr('ms + eps')}")
            body.append("        y = x * rstd")
        else:
            body.append("        mean = tl.sum(x, axis=0) / float(N)")
            body.append("        diff = tl.where(mask, x - mean, 0.0)")
            body.append("        var = tl.sum(diff * diff, axis=0) / float(N)")
            body.append(f"        rstd = {_rsqrt_expr('var + eps')}")
            body.append("        y = (x - mean) * rstd")
        if has_w:
            body.append("        w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)")
            body.append("        y = y * w")
        if has_b:
            body.append("        b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)")
            body.append("        y = y + b")
        body.extend(_emit_post_epilogue("        ", "cols"))
        body.append("        tl.store(y_ptr + row * stride_y + cols, y.to(y_ptr.dtype.element_ty), mask=mask)")

        # Two-pass tiled fallback for N > BLOCK_N
        body.append("    else:")
        if red_kind == "rmsnorm":
            body.append("        ss = 0.0")
            body.append("        for col0 in range(0, N, BLOCK_N):")
            body.append("            cols = col0 + tl.arange(0, BLOCK_N)")
            body.append("            mask = cols < N")
            body.append("            x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)")
            if has_res:
                body.append("            x = x + tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)")
                if save_res:
                    body.append("            tl.store(res_out_ptr + row * stride_res_out + cols, x.to(res_out_ptr.dtype.element_ty), mask=mask)")
            body.append("            ss += tl.sum(x * x, axis=0)")
            body.append(f"        rstd = {_rsqrt_expr('ss / float(N) + eps')}")
        else:
            body.append("        s1 = 0.0")
            body.append("        s2 = 0.0")
            body.append("        for col0 in range(0, N, BLOCK_N):")
            body.append("            cols = col0 + tl.arange(0, BLOCK_N)")
            body.append("            mask = cols < N")
            body.append("            x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)")
            if has_res:
                body.append("            x = x + tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)")
                if save_res:
                    body.append("            tl.store(res_out_ptr + row * stride_res_out + cols, x.to(res_out_ptr.dtype.element_ty), mask=mask)")
            body.append("            s1 += tl.sum(x, axis=0)")
            body.append("            s2 += tl.sum(x * x, axis=0)")
            body.append("        mean = s1 / float(N)")
            body.append("        var = tl.maximum(0.0, s2 / float(N) - mean * mean)")
            body.append(f"        rstd = {_rsqrt_expr('var + eps')}")

        body.append("        for col0 in range(0, N, BLOCK_N):")
        body.append("            cols = col0 + tl.arange(0, BLOCK_N)")
        body.append("            mask = cols < N")
        body.append("            x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)")
        if has_res:
            body.append("            x = x + tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)")
        body.append("            y = x * rstd" if red_kind == "rmsnorm" else "            y = (x - mean) * rstd")
        if has_w:
            body.append("            y = y * tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)")
        if has_b:
            body.append("            y = y + tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)")
        body.extend(_emit_post_epilogue("            ", "cols"))
        body.append("            tl.store(y_ptr + row * stride_y + cols, y.to(y_ptr.dtype.element_ty), mask=mask)")

    kfn = f"{kernel_id}_kernel"
    lfn = f"launch_{kernel_id}"
    eps_param = ", eps" if red_kind != "softmax" else ""
    kernel_str = (
        f"@triton.jit\n"
        f"def {kfn}(\n"
        f"    {', '.join(sig_ptrs)},\n"
        f"    {', '.join(sig_strides)}, N{eps_param},\n"
        f"    BLOCK_N: tl.constexpr,\n"
        f"):\n"
        + "\n".join(body)
        + "\n"
    )

    # Launcher
    l_args = ["x: torch.Tensor"]
    if has_res:
        l_args.append("residual: torch.Tensor")
    if has_w:
        l_args.append("weight: torch.Tensor")
    if has_b:
        l_args.append("bias: torch.Tensor")
    for _, _, pname in ext_tensors:
        l_args.append(f"{pname}: torch.Tensor")
    if red_kind != "softmax":
        l_args.append(f"eps: float = {eps_val!r}")

    l_body = [
        "    orig_shape = x.shape",
        "    N = orig_shape[-1]",
        "    x_2d = x.reshape(-1, N).contiguous()",
        "    rows = x_2d.shape[0]",
        "    y = torch.empty_like(x_2d)",
    ]
    call_ptrs = ["x_2d"]
    call_strides = ["x_2d.stride(0)"]
    if has_res:
        l_body.append("    res_2d = residual.reshape(rows, N).contiguous()")
        call_ptrs.append("res_2d")
        call_strides.append("res_2d.stride(0)")
    if has_w:
        l_body.append("    w_c = weight.reshape(N).contiguous()")
        call_ptrs.append("w_c")
    if has_b:
        l_body.append("    b_c = bias.reshape(N).contiguous()")
        call_ptrs.append("b_c")
    extra_s: list[str] = []
    for _, bcast, pname in ext_tensors:
        if bcast == "same":
            l_body.append(f"    {pname}_c = {pname}.reshape(rows, N).contiguous()")
            extra_s.append(f"{pname}_c.stride(0)")
        elif bcast == "last_dim":
            l_body.append(f"    {pname}_c = {pname}.reshape(N).contiguous()")
        elif bcast == "row":
            l_body.append(f"    {pname}_c = {pname}.reshape(rows).contiguous()")
        else:
            l_body.append(f"    {pname}_c = {pname}.reshape(1).contiguous()")
        call_ptrs.append(f"{pname}_c")
    call_ptrs.append("y")
    call_strides.append("y.stride(0)")
    if save_res:
        l_body.append("    res_out = torch.empty_like(x_2d)")
        call_ptrs.append("res_out")
        call_strides.append("res_out.stride(0)")
    call_strides.extend(extra_s)
    eps_call = ", eps" if red_kind != "softmax" else ""
    l_body.extend(
        [
            f"    {kfn}[(rows,)](",
            f"        {', '.join(call_ptrs)},",
            f"        {', '.join(call_strides)}, N{eps_call},",
            f"        BLOCK_N={block_n}, num_warps={num_warps},",
            "    )",
        ]
    )
    if save_res:
        l_body.append("    return y.reshape(orig_shape), res_out.reshape(orig_shape)")
    else:
        l_body.append("    return y.reshape(orig_shape)")

    launcher_str = f"def {lfn}({', '.join(l_args)}):\n" + "\n".join(l_body) + "\n"
    header = (
        f'"""Proofline FX->Triton Fused Rowwise Reduction ({kernel_id} | {red_kind} | '
        f'N={hidden_dim} | residual={has_res} | fast_math_sfu={fast_sfu} | arch={cap.arch})."""\n'
        "import torch\n"
        "import triton\n"
        "import triton.language as tl\n\n"
    )
    return {
        "standalone_code": header + kernel_str + "\n" + launcher_str,
        "kernel_and_launcher_code": kernel_str + "\n" + launcher_str,
        "launcher_name": lfn,
        "ext_tensors": ext_tensors,
        "has_res": has_res,
        "save_res": save_res,
        "has_w": has_w,
        "has_b": has_b,
    }


def _emit_pointwise_dag_kernel(
    group: Mapping[str, Any],
    kernel_id: str,
    dev: GPU,
    prec: Mapping[str, Any],
) -> dict[str, Any]:
    import torch.fx as fx

    shape = tuple(int(d) for d in group["shape"])
    last_dim = int(shape[-1]) if shape else 1
    n_elem = _prod(shape) if shape else 1
    block_size = min(1024, max(64, _next_pow2(min(n_elem, 1024))))
    num_warps = 4 if block_size <= 512 else 8
    fast_sfu = bool(prec["fast_math_sfu"])
    eff_dtype = str(prec["dtype"])
    cap = get_arch_capability(dev)

    ext_inputs: list[tuple[Any, str]] = list(group["ext_inputs"])
    out_nodes: list[Any] = list(group["out_nodes"])
    ordered: list[Any] = list(group["nodes"])
    pw_descs: Mapping[Any, Mapping[str, Any]] = group["pw_descs"]

    in_var_map: dict[Any, str] = {}
    sig_in_ptrs: list[str] = []
    l_in_args: list[str] = []
    load_lines: list[str] = []

    for i, (inp, bcast) in enumerate(ext_inputs):
        pname = f"in{i}"
        vname = f"v_{pname}"
        in_var_map[inp] = vname
        sig_in_ptrs.append(f"{pname}_ptr")
        l_in_args.append(f"{pname}: torch.Tensor")
        if bcast == "same":
            load_lines.append(f"    {vname} = tl.load({pname}_ptr + offs, mask=mask, other=0.0).to(tl.float32)")
        elif bcast == "last_dim":
            load_lines.append(f"    {vname} = tl.load({pname}_ptr + (offs % LAST_DIM), mask=mask, other=0.0).to(tl.float32)")
        elif bcast == "row":
            load_lines.append(f"    {vname} = tl.load({pname}_ptr + (offs // LAST_DIM), mask=mask, other=0.0).to(tl.float32)")
        else:
            load_lines.append(f"    {vname} = tl.load({pname}_ptr).to(tl.float32)")

    sig_out_ptrs = [f"out{i}_ptr" for i in range(len(out_nodes))]

    def _ref(arg: Any) -> str:
        if isinstance(arg, fx.Node):
            return in_var_map[arg]
        return repr(float(arg))

    compute_lines: list[str] = []
    for n in ordered:
        desc = pw_descs[n]
        vout = _safe_ident(n.name, prefix="t_")
        if desc["kind"] == "binary":
            expr = _triton_pointwise_expr(desc, _ref(desc["lhs"]), _ref(desc["rhs"]), fast_math_sfu=fast_sfu)
        else:
            expr = _triton_pointwise_expr(desc, _ref(desc["x"]), fast_math_sfu=fast_sfu)
        compute_lines.append(f"    {vout} = {expr}  # {desc['op']}")
        in_var_map[n] = vout

    store_lines = [
        f"    tl.store(out{i}_ptr + offs, {in_var_map[on]}.to(out{i}_ptr.dtype.element_ty), mask=mask)"
        for i, on in enumerate(out_nodes)
    ]

    kfn = f"{kernel_id}_kernel"
    lfn = f"launch_{kernel_id}"
    all_ptrs = sig_in_ptrs + sig_out_ptrs
    kernel_str = (
        f"@triton.jit\n"
        f"def {kfn}(\n"
        f"    {', '.join(all_ptrs)},\n"
        f"    n_elements,\n"
        f"    LAST_DIM: tl.constexpr, BLOCK_SIZE: tl.constexpr,\n"
        f"):\n"
        f"    # Fused pointwise DAG ({len(ordered)} ops -> 1 kernel, 0 intermediate HBM | fast_math_sfu={fast_sfu} | arch={cap.arch} | dtype={eff_dtype})\n"
        "    pid = tl.program_id(0)\n"
        "    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)\n"
        "    mask = offs < n_elements\n"
        + "\n".join(load_lines)
        + "\n"
        + "\n".join(compute_lines)
        + "\n"
        + "\n".join(store_lines)
        + "\n"
    )

    # Launcher
    same_ref = next((f"in{i}" for i, (_, b) in enumerate(ext_inputs) if b == "same"), None)
    meta_ref = same_ref if same_ref is not None else ("in0" if ext_inputs else None)
    l_body: list[str] = []
    call_in: list[str] = []
    for i, (_, _) in enumerate(ext_inputs):
        l_body.append(f"    in{i}_c = in{i}.reshape(-1).contiguous()")
        call_in.append(f"in{i}_c")
    if same_ref is not None:
        l_body.append(f"    out_shape = {same_ref}.shape")
    else:
        l_body.append(f"    out_shape = {shape!r}")
    if meta_ref is not None:
        l_body.append(f"    out_dtype = {meta_ref}.dtype")
        l_body.append(f"    out_dev = {meta_ref}.device")
    else:
        l_body.append("    out_dtype = torch.float32")
        l_body.append("    out_dev = 'cuda'")
    l_body.append("    n_elements = 1")
    l_body.append("    for _d in out_shape:")
    l_body.append("        n_elements *= int(_d)")
    call_out: list[str] = []
    for i in range(len(out_nodes)):
        l_body.append(f"    out{i} = torch.empty(out_shape, device=out_dev, dtype=out_dtype)")
        call_out.append(f"out{i}")
    l_body.extend(
        [
            f"    grid = (triton.cdiv(n_elements, {block_size}),)",
            f"    {kfn}[grid](",
            f"        {', '.join(call_in + call_out)},",
            "        n_elements,",
            f"        LAST_DIM={last_dim}, BLOCK_SIZE={block_size}, num_warps={num_warps},",
            "    )",
        ]
    )
    if len(out_nodes) == 1:
        l_body.append("    return out0")
    else:
        l_body.append("    return (" + ", ".join(call_out) + ")")

    launcher_str = f"def {lfn}({', '.join(l_in_args)}):\n" + "\n".join(l_body) + "\n"
    header = (
        f'"""Proofline FX->Triton Fused Pointwise DAG ({kernel_id} | ops={len(ordered)} | shape={shape} | arch={cap.arch})."""\n'
        "import torch\n"
        "import triton\n"
        "import triton.language as tl\n\n"
    )
    return {
        "standalone_code": header + kernel_str + "\n" + launcher_str,
        "kernel_and_launcher_code": kernel_str + "\n" + launcher_str,
        "launcher_name": lfn,
        "ext_inputs": ext_inputs,
        "out_nodes": out_nodes,
    }


def _emit_fx_expr_for_node(node: Any, var_map: Mapping[Any, str]) -> str:
    """Render a valid Python expression reproducing a single FX `unfused_fallback` node."""
    import torch
    import torch.fx as fx
    import torch.nn.functional as F

    def _fmt(obj: Any) -> str:
        if isinstance(obj, fx.Node):
            return var_map[obj]
        if isinstance(obj, tuple):
            if len(obj) == 1:
                return f"({_fmt(obj[0])},)"
            return "(" + ", ".join(_fmt(x) for x in obj) + ")"
        if isinstance(obj, list):
            return "[" + ", ".join(_fmt(x) for x in obj) + "]"
        if isinstance(obj, dict):
            return "{" + ", ".join(f"{_format_py_literal(k)}: {_fmt(v)}" for k, v in obj.items()) + "}"
        return _format_py_literal(obj)

    def _fmt_call_args(args: Sequence[Any], kwargs: Mapping[str, Any]) -> str:
        parts = [_fmt(a) for a in args]
        parts.extend(f"{k}={_fmt(v)}" for k, v in kwargs.items())
        return ", ".join(parts)

    if node.op == "call_module":
        return f"_get_attr(model, {str(node.target)!r})({_fmt_call_args(node.args, node.kwargs)})"
    if node.op == "call_method":
        recv = _fmt(node.args[0])
        return f"{recv}.{node.target}({_fmt_call_args(node.args[1:], node.kwargs)})"
    if node.op == "call_function":
        tgt = node.target
        if tgt is operator.getitem and len(node.args) == 2:
            return f"{_fmt(node.args[0])}[{_fmt(node.args[1])}]"
        if tgt is getattr and len(node.args) == 2:
            return f"getattr({_fmt(node.args[0])}, {_fmt(node.args[1])})"
        op_bin = {
            operator.add: "+",
            operator.sub: "-",
            operator.mul: "*",
            operator.truediv: "/",
            operator.floordiv: "//",
            operator.matmul: "@",
            operator.pow: "**",
            operator.and_: "&",
            operator.or_: "|",
            operator.lt: "<",
            operator.le: "<=",
            operator.gt: ">",
            operator.ge: ">=",
            operator.eq: "==",
            operator.ne: "!=",
        }
        if tgt in op_bin and len(node.args) == 2:
            return f"({_fmt(node.args[0])} {op_bin[tgt]} {_fmt(node.args[1])})"
        if tgt is operator.neg and len(node.args) == 1:
            return f"(-{_fmt(node.args[0])})"
        fn_name = getattr(tgt, "__name__", None)
        fn_mod = getattr(tgt, "__module__", "") or ""
        if fn_name:
            if "nn.functional" in fn_mod or getattr(F, fn_name, None) is tgt:
                return f"F.{fn_name}({_fmt_call_args(node.args, node.kwargs)})"
            if getattr(torch, fn_name, None) is tgt:
                return f"torch.{fn_name}({_fmt_call_args(node.args, node.kwargs)})"
            if fn_mod == "builtins":
                return f"{fn_name}({_fmt_call_args(node.args, node.kwargs)})"
            if fn_mod:
                return f"getattr(__import__({fn_mod!r}, fromlist=[{fn_name!r}]), {fn_name!r})({_fmt_call_args(node.args, node.kwargs)})"
        return f"None  # unsupported callable {tgt!r}"
    return "None"


def _emit_combined_module(
    gm: Any,
    groups: Sequence[Mapping[str, Any]],
    emitted: Sequence[Mapping[str, Any]],
    dev: GPU,
    dtype: str,
    summary: Mapping[str, Any],
) -> str:
    import torch.fx as fx

    all_nodes = list(gm.graph.nodes)
    placeholders = [n for n in all_nodes if n.op == "placeholder"]
    get_attrs = [n for n in all_nodes if n.op == "get_attr"]
    out_fx = next((n for n in all_nodes if n.op == "output"), None)

    var_map: dict[Any, str] = {}
    arg_names: list[str] = []
    for ph in placeholders:
        vn = _safe_ident(ph.name, prefix="arg_")
        var_map[ph] = vn
        arg_names.append(vn)

    orchestrator_lines: list[str] = [
        f"def run_fused_module(model: torch.nn.Module, {', '.join(arg_names)}):" if arg_names else "def run_fused_module(model: torch.nn.Module):",
        '    """Execute the full FX module through Proofline fused Triton kernels + preserved fallbacks."""',
    ]
    for ga in get_attrs:
        vn = _safe_ident(ga.name, prefix="attr_")
        var_map[ga] = vn
        orchestrator_lines.append(f"    {vn} = _get_attr(model, {str(ga.target)!r})")

    kernel_sections: list[str] = []

    for g, em in zip(groups, emitted):
        pat = g["pattern"]
        if pat == "fused_gemm_epilogue":
            kernel_sections.append(em["kernel_and_launcher_code"])
            gi = g["gemm"]
            a_var = var_map[gi["a_node"]]
            if gi["b_kind"] == "module_weight":
                b_expr = f"_get_attr(model, {gi['b_target']!r})"
            else:
                b_expr = var_map[gi["b_node"]]
            call_args = [a_var, b_expr]
            if gi["bias_kind"] == "module_bias":
                call_args.append(f"_get_attr(model, {gi['bias_target']!r})")
            elif gi["bias_kind"] == "node":
                call_args.append(var_map[gi["bias_node"]])
            for en, _, _ in em["ext_tensors"]:
                call_args.append(var_map[en])
            out_v = _safe_ident(g["out_node"].name, prefix="v_")
            var_map[g["out_node"]] = out_v
            orchestrator_lines.append(f"    {out_v} = {em['launcher_name']}({', '.join(call_args)})")

        elif pat == "fused_rowwise_reduction":
            kernel_sections.append(em["kernel_and_launcher_code"])
            r = g["reduction"]
            if em["has_res"]:
                call_args = [var_map[g["residual_lhs"]], var_map[g["residual_rhs"]]]
            else:
                call_args = [var_map[r["x_node"]]]
            if em["has_w"]:
                call_args.append(
                    f"_get_attr(model, {r['weight_target']!r})" if r["weight_kind"] == "module_attr" else var_map[r["weight_node"]]
                )
            if em["has_b"]:
                call_args.append(
                    f"_get_attr(model, {r['bias_target']!r})" if r["bias_kind"] == "module_attr" else var_map[r["bias_node"]]
                )
            for en, _, _ in em["ext_tensors"]:
                call_args.append(var_map[en])
            if r["red_kind"] != "softmax":
                call_args.append(f"eps={float(r['eps'])!r}")
            out_v = _safe_ident(g["out_node"].name, prefix="v_")
            var_map[g["out_node"]] = out_v
            if em["save_res"]:
                res_v = _safe_ident(g["residual_node"].name, prefix="v_")
                var_map[g["residual_node"]] = res_v
                orchestrator_lines.append(f"    {out_v}, {res_v} = {em['launcher_name']}({', '.join(call_args)})")
            else:
                orchestrator_lines.append(f"    {out_v} = {em['launcher_name']}({', '.join(call_args)})")

        elif pat == "fused_pointwise_dag":
            kernel_sections.append(em["kernel_and_launcher_code"])
            call_args = [var_map[inp] for inp, _ in em["ext_inputs"]]
            out_vars: list[str] = []
            for on in em["out_nodes"]:
                ov = _safe_ident(on.name, prefix="v_")
                var_map[on] = ov
                out_vars.append(ov)
            lhs = out_vars[0] if len(out_vars) == 1 else ", ".join(out_vars)
            orchestrator_lines.append(f"    {lhs} = {em['launcher_name']}({', '.join(call_args)})")

        else:
            node = g["node"]
            ov = _safe_ident(node.name, prefix="v_")
            var_map[node] = ov
            expr = _emit_fx_expr_for_node(node, var_map)
            orchestrator_lines.append(f"    {ov} = {expr}  # unfused_fallback")

    def _fmt_out(obj: Any) -> str:
        if isinstance(obj, fx.Node):
            return var_map[obj]
        if isinstance(obj, tuple):
            if len(obj) == 1:
                return f"({_fmt_out(obj[0])},)"
            return "(" + ", ".join(_fmt_out(x) for x in obj) + ")"
        if isinstance(obj, list):
            return "[" + ", ".join(_fmt_out(x) for x in obj) + "]"
        if isinstance(obj, dict):
            return "{" + ", ".join(f"{_format_py_literal(k)}: {_fmt_out(v)}" for k, v in obj.items()) + "}"
        return _format_py_literal(obj)

    if out_fx is not None and len(out_fx.args) > 0:
        orchestrator_lines.append(f"    return {_fmt_out(out_fx.args[0])}")
    else:
        orchestrator_lines.append("    return None")

    header = (
        f'"""Proofline FX->Triton Stitched Module | gpu={dev.name} ({dev.arch}) | dtype={dtype} | '
        f'kernels={summary["unfused_kernels"]}->{summary["fused_kernels"]} ({summary["launch_reduction_x"]:.2f}x) | '
        f'HBM={summary["unfused_hbm_mb"]:.4f}->{summary["fused_hbm_mb"]:.4f} MB ({summary["hbm_reduction_x"]:.2f}x)."""\n'
        "from __future__ import annotations\n\n"
        "import torch\n"
        "import torch.nn.functional as F\n"
        "import triton\n"
        "import triton.language as tl\n\n"
        "def _get_attr(mod: torch.nn.Module, target: str):\n"
        "    obj = mod\n"
        "    for atom in target.split('.'):\n"
        "        obj = getattr(obj, atom)\n"
        "    return obj\n\n"
        + _emit_cuda_graph_runner("FusedModuleGraphRunner")
        + "\n"
    )
    builder = (
        "\ndef build_cuda_graph_runner(model: torch.nn.Module, warmup: int = 3) -> FusedModuleGraphRunner:\n"
        "    return FusedModuleGraphRunner(lambda *xs: run_fused_module(model, *xs), warmup=warmup)\n"
    )
    return header + "\n".join(kernel_sections) + "\n" + "\n".join(orchestrator_lines) + "\n" + builder


# ---------------------------------------------------------------------------
# 5. HBM & Kernel Launch Accounting
# ---------------------------------------------------------------------------


def _estimate_group_hbm_and_launches(
    group: Mapping[str, Any],
    prec: Mapping[str, Any],
) -> tuple[float, float, int, int]:
    """Return `(unfused_bytes, fused_bytes, unfused_kernels, fused_kernels)` for one lowered group."""
    pat = group["pattern"]
    act_b = _elem_bytes_for_role(prec, "act")
    w_b = _elem_bytes_for_role(prec, "weight")
    out_b = _elem_bytes_for_role(prec, "out")
    fp8_out_b = float(dtype_bytes("fp8_block"))  # 1.03125 B/elem (1B FP8 + 4B/128 scale)

    def _node_numel(n: Any) -> int:
        sh, _ = _node_tensor_meta(n)
        return _prod(sh) if sh is not None else 0

    if pat == "fused_gemm_epilogue":
        g = group["gemm"]
        m, n, k = int(g["m"]), int(g["n"]), int(g["k"])
        a_bytes = float(m * k) * act_b
        w_bytes = float(k * n) * w_b
        bias_bytes = float(n) * out_b if g["bias_kind"] is not None else 0.0
        y_bytes = float(m * n) * out_b
        ep_steps = group["epilogue"]
        fp8_ep = bool(prec["fuse_fp8_epilogue"])

        # Unfused: base GEMM + each epilogue op + (separate FP8 quant pass if enabled)
        unfused_b = a_bytes + w_bytes + bias_bytes + y_bytes
        unfused_k = 1
        seen_ext: set[Any] = set()
        ext_unique_b = 0.0
        for st in ep_steps:
            ext_b = float(_node_numel(st["ext_node"])) * out_b if st["ext_node"] is not None else 0.0
            unfused_b += y_bytes + ext_b + y_bytes
            unfused_k += 1
            if st["ext_node"] is not None and st["ext_node"] not in seen_ext:
                seen_ext.add(st["ext_node"])
                ext_unique_b += ext_b
        if fp8_ep:
            # Separate unfused blockwise FP8 quant kernel reads full output & writes FP8 + 1x128 scales
            unfused_b += y_bytes + float(m * n) * fp8_out_b
            unfused_k += 1

        final_write_b = float(m * n) * fp8_out_b if fp8_ep else y_bytes
        fused_b = a_bytes + w_bytes + bias_bytes + ext_unique_b + final_write_b
        return unfused_b, min(unfused_b, fused_b), unfused_k, 1

    if pat == "fused_rowwise_reduction":
        r = group["reduction"]
        rows, hidden = int(r["rows"]), int(r["hidden_dim"])
        row_elems = float(rows * hidden)
        x_bytes = row_elems * out_b
        w_bytes = float(hidden) * out_b if r["weight_kind"] is not None else 0.0
        b_bytes = float(hidden) * out_b if r["bias_kind"] is not None else 0.0
        has_res = group["residual_node"] is not None
        save_res = bool(group["save_residual"])
        ep_steps = group["epilogue"]

        # Unfused cost of every FX op inside the group
        unfused_b = 0.0
        unfused_k = 0
        if has_res:
            # Residual add: read x + read res + write h
            unfused_b += 3.0 * x_bytes
            unfused_k += 1
        if r["decomposed"]:
            # Decomposed RMSNorm executes each core FX op separately (pow/mul, mean, add, rsqrt, mul, optional mul w)
            for cn in r["core_nodes"]:
                in_b = sum(float(_node_numel(inp)) * out_b for inp in _node_fx_inputs(cn))
                o_b = float(_node_numel(cn)) * out_b
                unfused_b += in_b + o_b
                unfused_k += 1
        else:
            unfused_b += x_bytes + w_bytes + b_bytes + x_bytes
            unfused_k += 1

        seen_ext: set[Any] = set()
        ext_unique_b = 0.0
        for st in ep_steps:
            eb = float(_node_numel(st["ext_node"])) * out_b if st["ext_node"] is not None else 0.0
            unfused_b += x_bytes + eb + x_bytes
            unfused_k += 1
            if st["ext_node"] is not None and st["ext_node"] not in seen_ext:
                seen_ext.add(st["ext_node"])
                ext_unique_b += eb

        # Fused: read x (+ res if fused) + w + b + unique epilogue inputs ONCE; write y (+ res_out if needed externally) ONCE
        fused_b = (2.0 * x_bytes if has_res else x_bytes) + w_bytes + b_bytes + ext_unique_b + (2.0 * x_bytes if save_res else x_bytes)
        return unfused_b, min(unfused_b, fused_b), unfused_k, 1

    if pat == "fused_pointwise_dag":
        unfused_b = 0.0
        for n in group["nodes"]:
            in_b = sum(float(_node_numel(inp)) * out_b for inp in _node_fx_inputs(n))
            o_b = float(_node_numel(n)) * out_b
            unfused_b += in_b + o_b
        fused_in_b = sum(float(_node_numel(inp)) * out_b for inp, _ in group["ext_inputs"])
        fused_out_b = sum(float(_node_numel(on)) * out_b for on in group["out_nodes"])
        fused_b = fused_in_b + fused_out_b
        return unfused_b, min(unfused_b, fused_b), len(group["nodes"]), 1

    # unfused_fallback
    if group.get("is_view"):
        return 0.0, 0.0, 0, 0
    node = group["node"]
    in_b = sum(float(_node_numel(inp)) * out_b for inp in _node_fx_inputs(node))
    o_b = float(_node_numel(node)) * out_b
    tot = in_b + o_b
    return tot, tot, 1, 1


# ---------------------------------------------------------------------------
# 6. CPU Semantic Reference Verifier (Exact Lowered Group Execution in FP32)
# ---------------------------------------------------------------------------


def _eval_pointwise_cpu(desc: Mapping[str, Any], a: Any, b: Any = None) -> Any:
    import torch
    import torch.nn.functional as F

    op = str(desc["op"])
    if op == "identity":
        return a
    if op == "silu":
        return F.silu(a)
    if op == "gelu":
        return F.gelu(a, approximate=str(desc.get("approximate", "none")))
    if op == "relu":
        return F.relu(a)
    if op == "sigmoid":
        return torch.sigmoid(a)
    if op == "tanh":
        return torch.tanh(a)
    if op == "exp":
        return torch.exp(a)
    if op == "log":
        return torch.log(a)
    if op == "sqrt":
        return torch.sqrt(a)
    if op == "rsqrt":
        return torch.rsqrt(a)
    if op == "square":
        return a * a
    if op == "neg":
        return -a
    if op == "abs":
        return torch.abs(a)
    if op == "pow":
        return torch.pow(a, float(desc.get("exponent", 2.0)))
    if op == "clamp":
        return torch.clamp(a, min=desc.get("min_val"), max=desc.get("max_val"))
    alpha = float(desc.get("alpha", 1.0))
    b_eff = b * alpha if abs(alpha - 1.0) > 1e-12 else b
    if op == "add":
        return a + b_eff
    if op == "sub":
        return a - b_eff
    if op == "mul":
        return a * b
    if op == "div":
        return a / b
    if op == "maximum":
        return torch.maximum(a, b)
    if op == "minimum":
        return torch.minimum(a, b)
    raise ValueError(f"Unsupported CPU pointwise op {op!r}")


def _resolve_module_attr(mod: Any, target: str) -> Any:
    obj = mod
    for atom in str(target).split("."):
        obj = getattr(obj, atom)
    return obj


def _flatten_tensors(obj: Any) -> list[Any]:
    import torch

    out: list[Any] = []
    if torch.is_tensor(obj):
        out.append(obj)
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            out.extend(_flatten_tensors(item))
    elif isinstance(obj, Mapping):
        for item in obj.values():
            out.extend(_flatten_tensors(item))
    return out


def _verify_cpu_semantic_parity(
    model_ref: Any,
    gm: Any,
    cpu_args: tuple[Any, ...],
    groups: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Execute the exact lowered group sequence in PyTorch FP32 on CPU vs original `model(sample_input)`."""
    import torch
    import torch.fx as fx

    # Check if inputs & model params are already float32; if mixed/bf16/fp16, compare in FP32 consistently
    has_lowp = any(t.is_floating_point() and t.dtype != torch.float32 for t in cpu_args) or any(
        p.is_floating_point() and p.dtype != torch.float32 for p in model_ref.parameters()
    )
    ref_mod = copy.deepcopy(model_ref).cpu()
    if has_lowp:
        ref_mod = ref_mod.float()
    fp32_args = tuple(t.detach().cpu().float() if (torch.is_tensor(t) and t.is_floating_point()) else t.detach().cpu() for t in cpu_args)

    rng_before = torch.random.get_rng_state()
    with torch.no_grad():
        ref_out = ref_mod(*fp32_args)
    rng_after_ref = torch.random.get_rng_state()
    torch.random.set_rng_state(rng_before)

    # Seed execution environment with placeholders & get_attr parameters/buffers in FP32
    env: dict[Any, Any] = {}
    ph_idx = 0
    for n in gm.graph.nodes:
        if n.op == "placeholder":
            env[n] = fp32_args[ph_idx]
            ph_idx += 1
        elif n.op == "get_attr":
            val = _resolve_module_attr(ref_mod, str(n.target))
            if torch.is_tensor(val):
                val = val.detach().cpu().float() if val.is_floating_point() else val.detach().cpu()
            env[n] = val

    def _to_fp32_tensor(x: Any) -> Any:
        if torch.is_tensor(x) and x.is_floating_point():
            return x.to(torch.float32)
        return x

    def _reshape_bcast_2d(t: Any, bcast: str, m: int, n: int) -> Any:
        t32 = _to_fp32_tensor(t)
        if bcast == "same":
            return t32.reshape(m, n)
        if bcast == "last_dim":
            return t32.reshape(1, n)
        if bcast == "row":
            return t32.reshape(m, 1)
        return t32.reshape(1, 1)

    n_verified = 0
    with torch.no_grad():
        for g in groups:
            pat = g["pattern"]
            if pat == "fused_gemm_epilogue":
                gi = g["gemm"]
                a = _to_fp32_tensor(env[gi["a_node"]])
                a_2d = a.reshape(-1, int(gi["k"]))
                if gi["b_kind"] == "module_weight":
                    b_t = _to_fp32_tensor(_resolve_module_attr(ref_mod, gi["b_target"]).detach())
                else:
                    b_t = _to_fp32_tensor(env[gi["b_node"]])
                acc = a_2d @ b_t.t() if gi["transpose_b"] else a_2d @ b_t
                if gi["bias_kind"] == "module_bias":
                    bias_t = _to_fp32_tensor(_resolve_module_attr(ref_mod, gi["bias_target"]).detach())
                    acc = acc + bias_t.reshape(1, -1)
                elif gi["bias_kind"] == "node":
                    acc = acc + _to_fp32_tensor(env[gi["bias_node"]]).reshape(1, -1)
                m_rows, n_cols = acc.shape[0], acc.shape[1]
                for st in g["epilogue"]:
                    desc = st["desc"]
                    if desc["kind"] == "binary":
                        if st["cur_side"] == "both":
                            acc = _eval_pointwise_cpu(desc, acc, acc)
                        elif st["cur_side"] == "lhs":
                            rhs = (
                                _reshape_bcast_2d(env[st["ext_node"]], st["ext_bcast"], m_rows, n_cols)
                                if st["ext_node"] is not None
                                else float(st["scalar_val"])
                            )
                            acc = _eval_pointwise_cpu(desc, acc, rhs)
                        else:
                            lhs = (
                                _reshape_bcast_2d(env[st["ext_node"]], st["ext_bcast"], m_rows, n_cols)
                                if st["ext_node"] is not None
                                else float(st["scalar_val"])
                            )
                            acc = _eval_pointwise_cpu(desc, lhs, acc)
                    else:
                        acc = _eval_pointwise_cpu(desc, acc)
                env[g["out_node"]] = acc.reshape(*a.shape[:-1], n_cols)
                n_verified += 1

            elif pat == "fused_rowwise_reduction":
                r = g["reduction"]
                if g["residual_node"] is not None:
                    x_t = _to_fp32_tensor(env[g["residual_lhs"]]) + _to_fp32_tensor(env[g["residual_rhs"]])
                    if g["save_residual"]:
                        env[g["residual_node"]] = x_t
                else:
                    x_t = _to_fp32_tensor(env[r["x_node"]])
                orig_shape = x_t.shape
                n_cols = int(orig_shape[-1])
                x_2d = x_t.reshape(-1, n_cols)
                rows = x_2d.shape[0]
                if r["red_kind"] == "rmsnorm":
                    ms = (x_2d * x_2d).mean(dim=-1, keepdim=True)
                    y_2d = x_2d * torch.rsqrt(ms + float(r["eps"]))
                elif r["red_kind"] == "layernorm":
                    mean = x_2d.mean(dim=-1, keepdim=True)
                    var = ((x_2d - mean) ** 2).mean(dim=-1, keepdim=True)
                    y_2d = (x_2d - mean) * torch.rsqrt(var + float(r["eps"]))
                else:
                    m_i = x_2d.max(dim=-1, keepdim=True).values
                    e_i = torch.exp(x_2d - m_i)
                    y_2d = e_i / e_i.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                if r["weight_kind"] == "module_attr":
                    w_t = _to_fp32_tensor(_resolve_module_attr(ref_mod, r["weight_target"]).detach()).reshape(1, n_cols)
                    y_2d = y_2d * w_t
                elif r["weight_kind"] == "node":
                    w_t = _to_fp32_tensor(env[r["weight_node"]]).reshape(1, n_cols)
                    y_2d = y_2d * w_t
                if r["bias_kind"] == "module_attr":
                    b_t = _to_fp32_tensor(_resolve_module_attr(ref_mod, r["bias_target"]).detach()).reshape(1, n_cols)
                    y_2d = y_2d + b_t
                elif r["bias_kind"] == "node":
                    b_t = _to_fp32_tensor(env[r["bias_node"]]).reshape(1, n_cols)
                    y_2d = y_2d + b_t
                for st in g["epilogue"]:
                    desc = st["desc"]
                    if desc["kind"] == "binary":
                        if st["cur_side"] == "both":
                            y_2d = _eval_pointwise_cpu(desc, y_2d, y_2d)
                        elif st["cur_side"] == "lhs":
                            rhs = (
                                _reshape_bcast_2d(env[st["ext_node"]], st["ext_bcast"], rows, n_cols)
                                if st["ext_node"] is not None
                                else float(st["scalar_val"])
                            )
                            y_2d = _eval_pointwise_cpu(desc, y_2d, rhs)
                        else:
                            lhs = (
                                _reshape_bcast_2d(env[st["ext_node"]], st["ext_bcast"], rows, n_cols)
                                if st["ext_node"] is not None
                                else float(st["scalar_val"])
                            )
                            y_2d = _eval_pointwise_cpu(desc, lhs, y_2d)
                    else:
                        y_2d = _eval_pointwise_cpu(desc, y_2d)
                env[g["out_node"]] = y_2d.reshape(orig_shape)
                n_verified += 1

            elif pat == "fused_pointwise_dag":
                local_env: dict[Any, Any] = {inp: _to_fp32_tensor(env[inp]) for inp, _ in g["ext_inputs"]}
                for n in g["nodes"]:
                    desc = g["pw_descs"][n]
                    if desc["kind"] == "binary":
                        lv = local_env[desc["lhs"]] if isinstance(desc["lhs"], fx.Node) else float(desc["lhs"])
                        rv = local_env[desc["rhs"]] if isinstance(desc["rhs"], fx.Node) else float(desc["rhs"])
                        local_env[n] = _eval_pointwise_cpu(desc, lv, rv)
                    else:
                        local_env[n] = _eval_pointwise_cpu(desc, local_env[desc["x"]])
                for on in g["out_nodes"]:
                    env[on] = local_env[on]
                n_verified += 1

            else:
                node = g["node"]

                def _subst(obj: Any) -> Any:
                    if isinstance(obj, fx.Node):
                        return env[obj]
                    if isinstance(obj, tuple):
                        return tuple(_subst(x) for x in obj)
                    if isinstance(obj, list):
                        return [_subst(x) for x in obj]
                    if isinstance(obj, dict):
                        return {k: _subst(v) for k, v in obj.items()}
                    return obj

                s_args = _subst(node.args)
                s_kwargs = _subst(node.kwargs)
                if node.op == "call_module":
                    subm = _resolve_module_attr(ref_mod, str(node.target))
                    env[node] = subm(*s_args, **s_kwargs)
                elif node.op == "call_method":
                    env[node] = getattr(s_args[0], str(node.target))(*s_args[1:], **s_kwargs)
                elif node.op == "call_function":
                    env[node] = node.target(*s_args, **s_kwargs)
                if not g.get("is_view"):
                    n_verified += 1

    torch.random.set_rng_state(rng_after_ref)
    out_fx = next((n for n in gm.graph.nodes if n.op == "output"), None)

    def _subst_out(obj: Any) -> Any:
        if isinstance(obj, fx.Node):
            return env[obj]
        if isinstance(obj, tuple):
            return tuple(_subst_out(x) for x in obj)
        if isinstance(obj, list):
            return [_subst_out(x) for x in obj]
        if isinstance(obj, dict):
            return {k: _subst_out(v) for k, v in obj.items()}
        return obj

    lowered_out = _subst_out(out_fx.args[0]) if (out_fx is not None and out_fx.args) else None
    ref_tensors = _flatten_tensors(ref_out)
    low_tensors = _flatten_tensors(lowered_out)
    if not ref_tensors or len(ref_tensors) != len(low_tensors):
        return {
            "verified": False,
            "max_abs_diff": None,
            "rms_rel_err": None,
            "n_groups_verified": n_verified,
            "error": f"output tensor count mismatch ({len(low_tensors)} vs {len(ref_tensors)})",
        }

    max_abs = 0.0
    sq_diff_sum = 0.0
    sq_ref_sum = 0.0
    for rt, lt in zip(ref_tensors, low_tensors):
        rt32 = rt.detach().cpu().to(torch.float32).reshape(-1)
        lt32 = lt.detach().cpu().to(torch.float32).reshape(-1)
        if rt32.shape != lt32.shape:
            return {
                "verified": False,
                "max_abs_diff": None,
                "rms_rel_err": None,
                "n_groups_verified": n_verified,
                "error": f"output shape mismatch ({tuple(lt.shape)} vs {tuple(rt.shape)})",
            }
        diff = (lt32 - rt32).abs()
        if diff.numel() > 0:
            cur_max = float(diff.max().item())
            if not math.isfinite(cur_max):
                return {
                    "verified": False,
                    "max_abs_diff": None,
                    "rms_rel_err": None,
                    "n_groups_verified": n_verified,
                    "error": "non-finite output encountered during CPU verification",
                }
            max_abs = max(max_abs, cur_max)
            sq_diff_sum += float((diff * diff).sum().item())
            sq_ref_sum += float((rt32 * rt32).sum().item())

    rms_rel = math.sqrt(sq_diff_sum) / max(math.sqrt(sq_ref_sum), 1e-12)
    return {
        "verified": bool(math.isfinite(max_abs) and max_abs <= 1e-5),
        "max_abs_diff": float(f"{max_abs:.6e}"),
        "rms_rel_err": float(f"{rms_rel:.6e}"),
        "n_groups_verified": int(n_verified),
    }


# ---------------------------------------------------------------------------
# 7. Public API: `lower_fx_module_to_triton` & `format_fx_codegen_report`
# ---------------------------------------------------------------------------


def _describe_group_ops(group: Mapping[str, Any], prec: Mapping[str, Any]) -> list[str]:
    pat = group["pattern"]
    if pat == "fused_gemm_epilogue":
        g = group["gemm"]
        ops = [f"{g['kind']}:{g['module_name']}" if g["module_name"] else str(g["kind"])]
        if g["bias_kind"] is not None:
            ops.append("bias_add")
        ops.extend(str(st["desc"]["op"]) for st in group["epilogue"])
        if prec.get("fuse_fp8_epilogue"):
            ops.append("fp8_quant_1x128")
        return ops
    if pat == "fused_rowwise_reduction":
        r = group["reduction"]
        ops: list[str] = []
        if group["residual_node"] is not None:
            ops.append("residual_add")
        base = f"{r['red_kind']}:{r['module_name']}" if r["module_name"] else f"{r['red_kind']}{'_decomposed' if r['decomposed'] else ''}"
        ops.append(base)
        ops.extend(str(st["desc"]["op"]) for st in group["epilogue"])
        return ops
    if pat == "fused_pointwise_dag":
        return [str(group["pw_descs"][n]["op"]) for n in group["nodes"]]
    node = group["node"]
    tgt = getattr(node.target, "__name__", str(node.target))
    return [f"{node.op}:{tgt}"]


def lower_fx_module_to_triton(
    model: Any,
    sample_input: Any,
    gpu: GPU | str = "h100",
    *,
    dtype: str = "bf16",
    mixed_precision_plan: Mapping[str, Any] | None = None,
    max_rel_error: float | None = None,
    fuse_fp8_epilogue: bool = False,
    verify_cpu: bool = True,
) -> dict[str, Any]:
    """Trace an FX-compatible PyTorch `nn.Module`, partition into fused Triton kernels, and verify on CPU.

    Parameters
    ----------
    model : torch.nn.Module
        FX-traceable PyTorch module (weights are never mutated).
    sample_input : torch.Tensor | Sequence[torch.Tensor]
        Sample CPU input tensor(s) (or positive integer shape tuple) for ShapeProp & CPU parity check.
    gpu : GPU | str
        Target single-GPU preset name or `GPU` specification (default: `"h100"`).
    dtype : str
        Default activation/compute precision (`"bf16"`, `"fp16"`, `"fp32"`, `"fp8_block"`, etc.).
    mixed_precision_plan : Mapping[str, Any] | None
        Optional output of `solve_mixed_precision_pareto(...)`, a single solution dict, or a
        direct `{layer_name: precision_override}` mapping applied per lowered kernel.
    max_rel_error : float | None
        Optional relative error budget; when provided and `mixed_precision_plan` is None,
        automatically invokes `solve_mixed_precision_pareto` when Linear/Conv layers exist.
    fuse_fp8_epilogue : bool
        If True, emits a fused blockwise 1x128 FP8 E4M3 scale+clamp+cast epilogue on GEMM kernels.
    verify_cpu : bool
        If True, executes the exact lowered fused-group execution sequence in FP32 on CPU against
        `model(sample_input)` and reports `cpu_semantic_parity`.
    """
    import torch
    import torch.fx as fx
    import torch.nn as nn
    from torch.fx.passes.shape_prop import ShapeProp

    # Strict validation (reject bool-as-int, NaN/Inf, <=0, multi-GPU)
    dev = _resolve_gpu_shared(gpu, default="h100", single_only=True, caller="fx_triton_codegen")
    cap = get_arch_capability(dev)
    base_dtype = _resolve_dtype(dtype)
    _strict_bool(fuse_fp8_epilogue, "fuse_fp8_epilogue")
    _strict_bool(verify_cpu, "verify_cpu")
    eps_budget: float | None = None
    if max_rel_error is not None:
        eps_budget = _strict_float(max_rel_error, "max_rel_error", min_val=0.0, exclusive_min=True)
    if not isinstance(model, nn.Module):
        raise ValueError(f"model must be a torch.nn.Module, got {type(model).__name__}")
    raw_args = _extract_sample_args(sample_input)
    cpu_args = tuple(t.detach().cpu() for t in raw_args)

    # Optionally solve mixed precision automatically when `max_rel_error` is given
    active_mp_plan = mixed_precision_plan
    if active_mp_plan is None and eps_budget is not None:
        try:
            from .accuracy_pareto import solve_mixed_precision_pareto

            mp_in: Any = cpu_args[0] if len(cpu_args) == 1 else cpu_args
            active_mp_plan = solve_mixed_precision_pareto(
                model,
                mp_in,
                gpu=dev,
                error_budgets=[eps_budget],
                max_rel_error=eps_budget,
                verify_end_to_end_cpu=True,
            )
        except ValueError:
            # Module has no Linear/Conv2d (e.g., pure RMSNorm or pointwise SwiGLU) -> keep default precision + SFU flag
            active_mp_plan = None

    layer_prec_map, mp_summary = _extract_layer_precision_map(active_mp_plan, eps_budget)

    # Trace a deep copy on CPU without mutating original model weights or buffers
    try:
        model_copy = copy.deepcopy(model).cpu()
    except Exception:
        model_copy = model
    try:
        gm = fx.symbolic_trace(model_copy)
    except Exception as exc:
        raise ValueError(f"torch.fx.symbolic_trace failed on {type(model).__name__}: {exc}") from exc

    with torch.no_grad():
        ShapeProp(gm).propagate(*cpu_args)

    groups = _partition_fx_graph(gm)

    # Emit kernels, validate ASTs, and account HBM/launches
    kernel_entries: list[dict[str, Any]] = []
    emitted_records: list[dict[str, Any]] = []
    total_unfused_b = 0.0
    total_fused_b = 0.0
    total_unfused_k = 0
    total_fused_k = 0
    pattern_counts: dict[str, int] = {p: 0 for p in LOWERING_PATTERNS}
    any_mp_applied = False
    any_fp8_fused = False

    for idx, g in enumerate(groups):
        pat = g["pattern"]
        pattern_counts[pat] = pattern_counts.get(pat, 0) + 1
        kid = f"k{idx}_{pat}"
        fx_node_names = [n.name for n in g["nodes"]]
        prec = _resolve_group_precision(
            g.get("module_names") or (),
            fx_node_names,
            base_dtype,
            layer_prec_map,
            fuse_fp8_epilogue=fuse_fp8_epilogue,
            is_gemm=(pat == "fused_gemm_epilogue"),
            is_reduction=(pat == "fused_rowwise_reduction"),
            max_rel_error=eps_budget,
        )
        if prec["source"] == "mixed_precision_plan":
            any_mp_applied = True
        if prec["fuse_fp8_epilogue"]:
            any_fp8_fused = True

        if pat == "fused_gemm_epilogue":
            em = _emit_gemm_epilogue_kernel(g, kid, dev, prec)
            code_str = em["standalone_code"]
        elif pat == "fused_rowwise_reduction":
            em = _emit_rowwise_reduction_kernel(g, kid, dev, prec)
            code_str = em["standalone_code"]
        elif pat == "fused_pointwise_dag":
            em = _emit_pointwise_dag_kernel(g, kid, dev, prec)
            code_str = em["standalone_code"]
        else:
            node = g["node"]
            vmap = {inp: _safe_ident(inp.name, prefix="v_") for inp in _node_fx_inputs(node)}
            fallback_expr = _emit_fx_expr_for_node(node, vmap)
            in_params = ", ".join(["model", *vmap.values()])
            code_str = (
                f'"""Unfused fallback step ({kid} | {node.op}:{node.target})."""\n'
                "import torch\nimport torch.nn.functional as F\n\n"
                "def _get_attr(mod, target):\n"
                "    obj = mod\n"
                "    for atom in target.split('.'):\n"
                "        obj = getattr(obj, atom)\n"
                "    return obj\n\n"
                f"def run_{kid}({in_params}):\n"
                f"    return {fallback_expr}\n"
            )
            em = {"standalone_code": code_str, "kernel_and_launcher_code": "", "launcher_name": f"run_{kid}"}

        ast_ok, ast_err = _check_ast_valid(code_str)
        u_b, f_b, u_k, f_k = _estimate_group_hbm_and_launches(g, prec)
        saved_b = max(0.0, u_b - f_b)
        total_unfused_b += u_b
        total_fused_b += f_b
        total_unfused_k += u_k
        total_fused_k += f_k

        out_sh, _ = _node_tensor_meta(g["out_node"])
        emitted_records.append(em)
        kernel_entries.append(
            {
                "kernel_id": kid,
                "pattern": pat,
                "fused_ops": _describe_group_ops(g, prec),
                "fx_nodes": fx_node_names,
                "module_names": list(g.get("module_names") or ()),
                "output_shape": list(out_sh) if out_sh is not None else [],
                "triton_code": code_str,
                "ast_valid": ast_ok,
                "ast_error": ast_err,
                "precision_config": prec,
                "hbm_unfused_bytes": int(round(u_b)),
                "hbm_fused_bytes": int(round(f_b)),
                "hbm_saved_bytes": int(round(saved_b)),
                "unfused_kernel_count": int(u_k),
                "fused_kernel_count": int(f_k),
            }
        )

    unfused_hbm_mb = total_unfused_b / 1e6
    fused_hbm_mb = total_fused_b / 1e6
    hbm_saved_mb = max(0.0, unfused_hbm_mb - fused_hbm_mb)
    hbm_red_x = (total_unfused_b / total_fused_b) if total_fused_b > 0.0 else 1.0
    launch_red_x = (float(total_unfused_k) / float(total_fused_k)) if total_fused_k > 0 else 1.0

    summary: dict[str, Any] = {
        "n_fx_nodes": len([n for n in gm.graph.nodes if n.op not in ("placeholder", "get_attr", "output")]),
        "n_groups": len(groups),
        "n_triton_kernels": sum(1 for k in kernel_entries if k["pattern"] != "unfused_fallback"),
        "n_fallback_ops": pattern_counts.get("unfused_fallback", 0),
        "pattern_counts": pattern_counts,
        "unfused_kernels": int(total_unfused_k),
        "fused_kernels": int(total_fused_k),
        "launch_reduction_x": round(launch_red_x, 4),
        "unfused_hbm_mb": round(unfused_hbm_mb, 6),
        "fused_hbm_mb": round(fused_hbm_mb, 6),
        "hbm_saved_mb": round(hbm_saved_mb, 6),
        "hbm_reduction_x": round(hbm_red_x, 4),
        "all_kernels_ast_valid": all(k["ast_valid"] for k in kernel_entries),
        "combined_ast_valid": True,
        "mixed_precision_applied": any_mp_applied,
        "fp8_epilogue_fused": any_fp8_fused,
    }

    combined_code = _emit_combined_module(gm, groups, emitted_records, dev, base_dtype, summary)
    comb_ok, comb_err = _check_ast_valid(combined_code)
    summary["combined_ast_valid"] = comb_ok
    if comb_err is not None:
        summary["combined_ast_error"] = comb_err

    if verify_cpu:
        parity = _verify_cpu_semantic_parity(model_copy, gm, cpu_args, groups)
    else:
        parity = {
            "verified": None,
            "max_abs_diff": None,
            "rms_rel_err": None,
            "n_groups_verified": 0,
            "skipped": True,
        }

    result: dict[str, Any] = {
        "kind": "fx_triton_codegen",
        "device": dev.name,
        "arch": cap.arch,
        "dtype": base_dtype,
        "unfused_kernels": summary["unfused_kernels"],
        "fused_kernels": summary["fused_kernels"],
        "launch_reduction_x": summary["launch_reduction_x"],
        "unfused_hbm_mb": summary["unfused_hbm_mb"],
        "fused_hbm_mb": summary["fused_hbm_mb"],
        "hbm_reduction_x": summary["hbm_reduction_x"],
        "combined_ast_valid": comb_ok,
        "kernels": kernel_entries,
        "combined_code": combined_code,
        "summary": summary,
        "cpu_semantic_parity": parity,
        "mixed_precision_summary": mp_summary,
        "provenance": "FX_TRITON_CODEGEN+CPU_FP32_VERIFIED" if verify_cpu else "FX_TRITON_CODEGEN",
    }
    return _sanitize_json(result)


def format_fx_codegen_report(report: Mapping[str, Any]) -> str:
    """Render a concise human-readable summary of `lower_fx_module_to_triton(...)` output."""
    s = report.get("summary") or {}
    p = report.get("cpu_semantic_parity") or {}
    lines: list[str] = [
        f"Proofline FX->Triton Codegen | gpu={report.get('device')} ({report.get('arch')}) | dtype={report.get('dtype')}",
        (
            f"  Kernels: {s.get('unfused_kernels', 0)} -> {s.get('fused_kernels', 0)} "
            f"({float(s.get('launch_reduction_x', 1.0)):.2f}x launch reduction) | "
            f"HBM: {float(s.get('unfused_hbm_mb', 0.0)):.4f} -> {float(s.get('fused_hbm_mb', 0.0)):.4f} MB "
            f"({float(s.get('hbm_reduction_x', 1.0)):.2f}x reduction, saved {float(s.get('hbm_saved_mb', 0.0)):.4f} MB)"
        ),
        (
            f"  AST Valid: kernels={'PASS' if s.get('all_kernels_ast_valid') else 'FAIL'} | "
            f"combined={'PASS' if s.get('combined_ast_valid') else 'FAIL'} | "
            f"mixed_precision={'yes' if s.get('mixed_precision_applied') else 'no'} | "
            f"fp8_epilogue={'yes' if s.get('fp8_epilogue_fused') else 'no'}"
        ),
    ]
    if p.get("skipped"):
        lines.append("  CPU Semantic Parity: SKIPPED")
    else:
        status = "VERIFIED" if p.get("verified") else "FAILED"
        lines.append(
            f"  CPU Semantic Parity: {status} "
            f"(max_abs_diff={p.get('max_abs_diff')}, rms_rel_err={p.get('rms_rel_err')}, "
            f"groups={p.get('n_groups_verified', 0)})"
        )
    kernels = report.get("kernels") or []
    if kernels:
        lines.append("  Lowered Kernels:")
        for k in kernels:
            pc = k.get("precision_config") or {}
            ops_txt = " -> ".join(k.get("fused_ops") or [])
            saved_kb = float(k.get("hbm_saved_bytes", 0)) / 1e3
            prec_txt = (
                f"{pc.get('dtype', '?')}"
                f"{'/fp16acc' if not pc.get('fp32_accum', True) else ''}"
                f"{'/fastSFU' if pc.get('fast_math_sfu') else ''}"
                f"{'/FP8ep' if pc.get('fuse_fp8_epilogue') else ''}"
            )
            lines.append(
                f"    - {k.get('kernel_id')} [{k.get('pattern')}] | {ops_txt} | "
                f"prec={prec_txt} | saved={saved_kb:.2f} KB | ast={'ok' if k.get('ast_valid') else 'ERR'}"
            )
    return "\n".join(lines)
