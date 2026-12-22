"""Patterns for fx_triton_codegen."""

from __future__ import annotations

import math
import operator
from collections.abc import Mapping, Sequence
from typing import Any

from proofline.compiler.lowering.types import _VIEW_METHOD_NAMES, _prod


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
