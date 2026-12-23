"""Parity for fx_triton_codegen."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from typing import Any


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
