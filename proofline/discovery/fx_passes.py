"""FX rewrite mechanisms loaded only during live PyTorch graph discovery."""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn

from proofline.discovery.policies import FXPass


def _is_transpose_last2(node: fx.Node) -> fx.Node | None:
    transpose: bool = (node.op == "call_method" and node.target == "transpose") or (
        node.op == "call_function" and node.target is torch.transpose
    )
    if not transpose or len(node.args) != 3:
        return None
    src, d0, d1 = node.args
    # Symbolic axes cannot establish that this operation transposes a matrix.
    if not isinstance(src, fx.Node) or not isinstance(d0, int) or not isinstance(d1, int):
        return None
    meta = src.meta.get("tensor_meta")
    if meta is None:
        return None
    rank: int = len(meta.shape)
    axes: set[int] = {d if d >= 0 else rank + d for d in (d0, d1)}
    return src if rank >= 2 and axes == {rank - 1, rank - 2} else None


@dataclass(slots=True)
class RewriteSession:
    """One graph, one sequence of passes; each pass sees the previous pass's live nodes."""

    graph: fx.GraphModule
    absorption_ratio: float
    rewrites: list[dict[str, Any]] = field(default_factory=list)
    n_mla: int = 0
    n_mla_out: int = 0
    n_scale_absorb: int = 0
    n_lora: int = 0
    n_linear_chain: int = 0
    n_res_id: int = 0
    n_norm_absorb: int = 0

    def apply(self, passes: tuple[str, ...]) -> None:
        phase: str
        for phase in passes:
            rewrite = getattr(self, FXPass(phase).value)
            rewrite()
            self.graph.graph.eliminate_dead_code()
        self.graph.recompile()

    def norm_affine(self) -> None:
        gm: fx.GraphModule = self.graph
        modules: dict[str, nn.Module] = dict(gm.named_modules())
        rmsnorm_cls = getattr(nn, "RMSNorm", None)
        for norm_node in list(gm.graph.nodes):
            if norm_node.op != "call_module" or not norm_node.users:
                continue
            norm_mod = modules.get(str(norm_node.target))
            is_ln = (
                isinstance(norm_mod, nn.LayerNorm)
                and norm_mod.elementwise_affine
                and len(norm_mod.normalized_shape) == 1
            )
            is_rn = (
                rmsnorm_cls is not None
                and isinstance(norm_mod, rmsnorm_cls)
                and getattr(norm_mod, "elementwise_affine", True)
                and len(tuple(norm_mod.normalized_shape)) == 1
            )
            if not (is_ln or is_rn):
                continue
            norm_dim = int(tuple(norm_mod.normalized_shape)[0])
            consumers = list(norm_node.users.keys())
            lin_pairs: list[tuple[fx.Node, nn.Linear]] = []
            all_linear = True
            for c_nd in consumers:
                if (
                    c_nd.op != "call_module"
                    or c_nd.kwargs
                    or len(c_nd.args) != 1
                    or c_nd.args[0] is not norm_node
                ):
                    all_linear = False
                    break
                c_mod = modules.get(str(c_nd.target))
                if not isinstance(c_mod, nn.Linear) or int(c_mod.in_features) != norm_dim:
                    all_linear = False
                    break
                lin_pairs.append((c_nd, c_mod))
            if not all_linear or not lin_pairs:
                continue

            if is_ln and (norm_mod.weight is not None or norm_mod.bias is not None):
                w_dtype = lin_pairs[0][1].weight.dtype
                gamma = (
                    norm_mod.weight.detach()
                    if norm_mod.weight is not None
                    else torch.ones(norm_dim, dtype=w_dtype)
                )
                beta = norm_mod.bias.detach() if norm_mod.bias is not None else None
                new_norm: nn.Module = nn.LayerNorm(
                    norm_dim, eps=norm_mod.eps, elementwise_affine=False
                )
                rule_name = "layernorm_affine_absorption"
                unit_attr = f"_proofline_unit_ln_{self.n_norm_absorb}"
            elif is_rn and norm_mod.weight is not None:
                gamma = norm_mod.weight.detach()
                beta = None
                new_norm = rmsnorm_cls((norm_dim,), eps=norm_mod.eps, elementwise_affine=False)
                rule_name = "rmsnorm_gamma_absorption"
                unit_attr = f"_proofline_unit_rn_{self.n_norm_absorb}"
            else:
                continue

            gm.add_submodule(unit_attr, new_norm)
            modules[unit_attr] = new_norm
            with gm.graph.inserting_before(norm_node):
                u_call = gm.graph.call_module(unit_attr, norm_node.args, norm_node.kwargs)
            if "tensor_meta" in norm_node.meta:
                u_call.meta["tensor_meta"] = norm_node.meta["tensor_meta"]
            for idx_c, (c_nd, c_mod) in enumerate(lin_pairs):
                need_b = (c_mod.bias is not None) or (beta is not None)
                new_lin = nn.Linear(
                    c_mod.in_features, c_mod.out_features, bias=need_b, dtype=c_mod.weight.dtype
                )
                with torch.no_grad():
                    new_lin.weight.copy_(c_mod.weight.detach() * gamma.unsqueeze(0))
                    if need_b:
                        bb = (
                            c_mod.bias.detach().clone()
                            if c_mod.bias is not None
                            else torch.zeros(c_mod.out_features, dtype=c_mod.weight.dtype)
                        )
                        if beta is not None:
                            bb = bb + (beta @ c_mod.weight.detach().T)
                        new_lin.bias.copy_(bb)
                lin_attr = f"_proofline_absorbed_lin_{self.n_norm_absorb}_{idx_c}"
                gm.add_submodule(lin_attr, new_lin)
                modules[lin_attr] = new_lin
                with gm.graph.inserting_before(c_nd):
                    l_call = gm.graph.call_module(lin_attr, (u_call,))
                if "tensor_meta" in c_nd.meta:
                    l_call.meta["tensor_meta"] = c_nd.meta["tensor_meta"]
                c_nd.replace_all_uses_with(l_call)
            self.n_norm_absorb += 1
            self.rewrites.append(
                {
                    "rule": rule_name,
                    "target": f"{norm_node.target} -> [{', '.join(str(c.target) for c, _ in lin_pairs)}]",
                    "consumers_absorbed": len(lin_pairs),
                    "dim": norm_dim,
                }
            )

    def mla(self) -> None:
        gm: fx.GraphModule = self.graph
        modules: dict[str, nn.Module] = dict(gm.named_modules())
        # Pass A: MLA / Bilinear Weight Absorption: matmul(Linear_Q(X), Linear_K(C).transpose(-1, -2))
        for node in list(gm.graph.nodes):
            if (
                node.op == "call_function"
                and node.target in (operator.matmul, torch.matmul, torch.bmm)
                and len(node.args) == 2
            ):
                lhs, rhs = node.args
                if not (isinstance(lhs, fx.Node) and isinstance(rhs, fx.Node)):
                    continue
                k_node = _is_transpose_last2(rhs)
                if k_node is None or len(rhs.users) != 1 or len(k_node.users) != 1 or len(lhs.users) != 1:
                    continue
                if lhs.op != "call_module" or k_node.op != "call_module":
                    continue
                mod_q = modules.get(str(lhs.target))
                mod_k = modules.get(str(k_node.target))
                if not (isinstance(mod_q, nn.Linear) and isinstance(mod_k, nn.Linear)):
                    continue
                if mod_k.bias is not None or mod_q.out_features != mod_k.out_features:
                    continue
                x_in, c_in = lhs.args[0], k_node.args[0]
                if not (isinstance(x_in, fx.Node) and isinstance(c_in, fx.Node)):
                    continue
                tm_x = x_in.meta.get("tensor_meta")
                tm_c = c_in.meta.get("tensor_meta")
                if tm_x is None or tm_c is None or len(tm_x.shape) < 2 or len(tm_c.shape) < 2:
                    continue
                m_q = int(tm_x.shape[-2])
                d_in = int(mod_q.in_features)
                d_out = int(mod_q.out_features)
                s_kv = int(tm_c.shape[-2])
                d_c = int(mod_k.in_features)
                batch_prod = math.prod(int(s) for s in tm_x.shape[:-2])
                fl_orig = 2.0 * batch_prod * (m_q * d_in * d_out + s_kv * d_c * d_out + m_q * s_kv * d_out)
                fl_abs = 2.0 * batch_prod * (m_q * d_in * d_c + m_q * s_kv * d_c)
                if fl_abs < fl_orig * self.absorption_ratio:
                    # Q @ K^T = (X @ W_Q^T + b_Q) @ (C @ W_K^T)^T = (X @ W_Q^T @ W_K + b_Q @ W_K) @ C^T
                    # Linear_abs(X) = X @ W_abs^T + b_abs with W_abs = W_K^T @ W_Q : (d_c, d_in)
                    abs_lin = nn.Linear(d_in, d_c, bias=(mod_q.bias is not None), dtype=mod_q.weight.dtype)
                    with torch.no_grad():
                        abs_lin.weight.copy_(mod_k.weight.detach().T @ mod_q.weight.detach())
                        if mod_q.bias is not None:
                            abs_lin.bias.copy_(mod_q.bias.detach() @ mod_k.weight.detach())
                    attr_name = f"_proofline_mla_absorbed_{self.n_mla}"
                    self.n_mla += 1
                    gm.add_submodule(attr_name, abs_lin)
                    with gm.graph.inserting_before(node):
                        q_abs = gm.graph.call_module(attr_name, (x_in,))
                        c_t = gm.graph.call_method("transpose", (c_in, -1, -2))
                        new_mm = gm.graph.call_function(torch.matmul, (q_abs, c_t))
                    node.replace_all_uses_with(new_mm)
                    self.rewrites.append(
                        {
                            "rule": "mla_weight_absorption",
                            "target": f"{lhs.target} + {k_node.target}",
                            "flops_before": fl_orig,
                            "flops_after": fl_abs,
                            "flop_reduction_x": round(fl_orig / max(fl_abs, 1.0), 3),
                        }
                    )

    def mla_output(self) -> None:
        gm: fx.GraphModule = self.graph
        modules: dict[str, nn.Module] = dict(gm.named_modules())
        # Pass A2: MLA Output Weight Absorption: Linear_O(matmul(P, Linear_V(C))) -> Linear_VO(matmul(P, C))
        for node in list(gm.graph.nodes):
            if node.op == "call_module" and len(node.args) == 1 and isinstance(node.args[0], fx.Node):
                mod_o = modules.get(str(node.target))
                mm_nd = node.args[0]
                if not (
                    isinstance(mod_o, nn.Linear)
                    and mm_nd.op == "call_function"
                    and mm_nd.target in (operator.matmul, torch.matmul, torch.bmm)
                    and len(mm_nd.users) == 1
                    and len(mm_nd.args) == 2
                ):
                    continue
                p_nd, v_nd = mm_nd.args
                if not (isinstance(p_nd, fx.Node) and isinstance(v_nd, fx.Node)):
                    continue
                if (
                    v_nd.op != "call_module"
                    or len(v_nd.users) != 1
                    or len(v_nd.args) != 1
                    or not isinstance(v_nd.args[0], fx.Node)
                ):
                    continue
                mod_v = modules.get(str(v_nd.target))
                if (
                    not isinstance(mod_v, nn.Linear)
                    or mod_v.bias is not None
                    or mod_v.out_features != mod_o.in_features
                ):
                    continue
                c_nd = v_nd.args[0]
                tm_p, tm_c = p_nd.meta.get("tensor_meta"), c_nd.meta.get("tensor_meta")
                if tm_p is None or tm_c is None or len(tm_p.shape) < 2 or len(tm_c.shape) < 2:
                    continue
                m_q, s_kv, d_c = int(tm_p.shape[-2]), int(tm_p.shape[-1]), int(mod_v.in_features)
                d_mid, d_out = int(mod_v.out_features), int(mod_o.out_features)
                b_prod = math.prod(int(s) for s in tm_p.shape[:-2])
                fl_orig = 2.0 * b_prod * (s_kv * d_c * d_mid + m_q * s_kv * d_mid + m_q * d_mid * d_out)
                fl_abs = 2.0 * b_prod * (m_q * s_kv * d_c + m_q * d_c * d_out)
                if fl_abs < fl_orig * self.absorption_ratio:
                    # (P @ (C @ W_V^T)) @ W_O^T + b_O = (P @ C) @ (W_O @ W_V)^T + b_O
                    vo_lin = nn.Linear(d_c, d_out, bias=(mod_o.bias is not None), dtype=mod_o.weight.dtype)
                    with torch.no_grad():
                        vo_lin.weight.copy_(mod_o.weight.detach() @ mod_v.weight.detach())
                        if mod_o.bias is not None:
                            vo_lin.bias.copy_(mod_o.bias.detach())
                    attr_vo = f"_proofline_mla_out_absorbed_{self.n_mla_out}"
                    self.n_mla_out += 1
                    gm.add_submodule(attr_vo, vo_lin)
                    with gm.graph.inserting_before(node):
                        pc_mm = gm.graph.call_function(torch.matmul, (p_nd, c_nd))
                        vo_call = gm.graph.call_module(attr_vo, (pc_mm,))
                    node.replace_all_uses_with(vo_call)
                    self.rewrites.append(
                        {
                            "rule": "mla_output_weight_absorption",
                            "target": f"{v_nd.target} + {node.target}",
                            "flops_before": fl_orig,
                            "flops_after": fl_abs,
                            "flop_reduction_x": round(fl_orig / max(fl_abs, 1.0), 3),
                        }
                    )

    def scale(self) -> None:
        gm: fx.GraphModule = self.graph
        modules: dict[str, nn.Module] = dict(gm.named_modules())
        # Pass A3: Attention / Softmax Scalar Scale Absorption into Linear_Q:
        #   (Linear_Q(X) * s) or (Linear_Q(X) / s) or ((Linear_Q(X) @ K^T) * s) -> fold s into Linear_Q
        for node in list(gm.graph.nodes):
            if (
                node.op == "call_function"
                and node.target in (operator.mul, torch.mul, operator.truediv, torch.div)
                and len(node.args) == 2
                and not node.kwargs
            ):
                a0, a1 = node.args
                is_div = node.target in (operator.truediv, torch.div)
                t_nd: fx.Node | None = None
                sc_val: float | None = None
                if isinstance(a0, fx.Node) and isinstance(a1, (int, float)) and not isinstance(a1, bool):
                    t_nd, sc_val = (
                        a0,
                        (1.0 / float(a1) if is_div and float(a1) != 0.0 else (None if is_div else float(a1))),
                    )
                elif (
                    (not is_div)
                    and isinstance(a1, fx.Node)
                    and isinstance(a0, (int, float))
                    and not isinstance(a0, bool)
                ):
                    t_nd, sc_val = a1, float(a0)
                if t_nd is None or sc_val is None or not math.isfinite(sc_val) or sc_val == 0.0:
                    continue
                # Case 1: direct scale on single-use Linear(x)
                lin_nd: fx.Node | None = None
                if (
                    t_nd.op == "call_module"
                    and not t_nd.kwargs
                    and len(t_nd.users) == 1
                    and isinstance(modules.get(str(t_nd.target)), nn.Linear)
                ):
                    lin_nd = t_nd
                # Case 2: scale on single-use matmul(Linear(x), K_t)
                elif (
                    t_nd.op == "call_function"
                    and t_nd.target in (operator.matmul, torch.matmul, torch.bmm)
                    and not t_nd.kwargs
                    and len(t_nd.users) == 1
                    and len(t_nd.args) == 2
                    and isinstance(t_nd.args[0], fx.Node)
                    and t_nd.args[0].op == "call_module"
                    and not t_nd.args[0].kwargs
                    and len(t_nd.args[0].users) == 1
                    and isinstance(modules.get(str(t_nd.args[0].target)), nn.Linear)
                ):
                    lin_nd = t_nd.args[0]
                if lin_nd is not None:
                    orig_lin = modules[str(lin_nd.target)]
                    assert isinstance(orig_lin, nn.Linear)
                    sc_lin = nn.Linear(
                        orig_lin.in_features,
                        orig_lin.out_features,
                        bias=(orig_lin.bias is not None),
                        dtype=orig_lin.weight.dtype,
                    )
                    with torch.no_grad():
                        sc_lin.weight.copy_(orig_lin.weight.detach() * sc_val)
                        if orig_lin.bias is not None:
                            sc_lin.bias.copy_(orig_lin.bias.detach() * sc_val)
                    attr_sc = f"_proofline_scaled_linear_{self.n_scale_absorb}"
                    self.n_scale_absorb += 1
                    gm.add_submodule(attr_sc, sc_lin)
                    modules[attr_sc] = sc_lin
                    with gm.graph.inserting_before(lin_nd):
                        new_l = gm.graph.call_module(attr_sc, lin_nd.args, lin_nd.kwargs)
                    lin_nd.replace_all_uses_with(new_l)
                    node.replace_all_uses_with(new_l if t_nd is lin_nd else t_nd)
                    self.rewrites.append(
                        {"rule": "scalar_scale_absorption", "target": str(lin_nd.target), "scale": sc_val}
                    )

    def merge(self) -> None:
        gm: fx.GraphModule = self.graph
        modules: dict[str, nn.Module] = dict(gm.named_modules())
        # Pass B: LoRA / Additive Linear Branch Merge + Residual Identity Folding (x + Linear(x) -> Linear(W+I))
        for node in list(gm.graph.nodes):
            if (
                node.op == "call_function"
                and node.target in (operator.add, torch.add)
                and len(node.args) == 2
            ):
                a_nd, b_nd = node.args
                if not (isinstance(a_nd, fx.Node) and isinstance(b_nd, fx.Node)):
                    continue
                alpha = node.kwargs.get("alpha", 1)
                if not (isinstance(alpha, (int, float)) and float(alpha) == 1.0):
                    continue

                def _extract_linear_chain(
                    nd: fx.Node,
                ) -> tuple[fx.Node, torch.Tensor, torch.Tensor | None] | None:
                    if nd.op != "call_module" or len(nd.users) != 1 or len(nd.args) != 1:
                        return None
                    m_top = modules.get(str(nd.target))
                    if not isinstance(m_top, nn.Linear):
                        return None
                    arg0 = nd.args[0]
                    if not isinstance(arg0, fx.Node):
                        return None
                    # Check if arg0 is a single-use Linear (2-layer LoRA branch B(A(x)))
                    if (
                        arg0.op == "call_module"
                        and len(arg0.users) == 1
                        and len(arg0.args) == 1
                        and isinstance(arg0.args[0], fx.Node)
                    ):
                        m_bot = modules.get(str(arg0.target))
                        if isinstance(m_bot, nn.Linear):
                            # B(A(x)) = (x @ W_A^T + b_A) @ W_B^T + b_B = x @ (W_B @ W_A)^T + (b_B + b_A @ W_B^T)
                            w_eff = m_top.weight.detach() @ m_bot.weight.detach()
                            b_eff = None
                            if m_top.bias is not None:
                                b_eff = m_top.bias.detach().clone()
                            if m_bot.bias is not None:
                                b_shift = m_bot.bias.detach() @ m_top.weight.detach().T
                                b_eff = b_shift if b_eff is None else (b_eff + b_shift)
                            return arg0.args[0], w_eff, b_eff
                    return (
                        arg0,
                        m_top.weight.detach(),
                        (m_top.bias.detach() if m_top.bias is not None else None),
                    )

                c1 = _extract_linear_chain(a_nd)
                c2 = _extract_linear_chain(b_nd)
                if c1 is not None and c2 is not None and c1[0] is c2[0] and c1[1].shape == c2[1].shape:
                    x_shared, w1, b1 = c1
                    _, w2, b2 = c2
                    has_b = (b1 is not None) or (b2 is not None)
                    merged = nn.Linear(w1.shape[1], w1.shape[0], bias=has_b, dtype=w1.dtype)
                    with torch.no_grad():
                        merged.weight.copy_(w1 + w2)
                        if has_b:
                            bb = torch.zeros(w1.shape[0], dtype=w1.dtype)
                            if b1 is not None:
                                bb = bb + b1
                            if b2 is not None:
                                bb = bb + b2
                            merged.bias.copy_(bb)
                    attr_name = f"_proofline_lora_merged_{self.n_lora}"
                    self.n_lora += 1
                    gm.add_submodule(attr_name, merged)
                    with gm.graph.inserting_before(node):
                        call_m = gm.graph.call_module(attr_name, (x_shared,))
                    node.replace_all_uses_with(call_m)
                    self.rewrites.append(
                        {
                            "rule": "lora_or_distributive_linear_merge",
                            "target": f"{a_nd.target} + {b_nd.target}",
                            "merged_shape": [int(w1.shape[0]), int(w1.shape[1])],
                        }
                    )
                else:
                    # Residual Identity Linear Folding: x + Linear(x) -> Linear(W + I, b) when in == out
                    for lin_cand, x_cand in ((a_nd, b_nd), (b_nd, a_nd)):
                        if (
                            lin_cand.op == "call_module"
                            and len(lin_cand.users) == 1
                            and len(lin_cand.args) == 1
                            and lin_cand.args[0] is x_cand
                        ):
                            m_res = modules.get(str(lin_cand.target))
                            if isinstance(m_res, nn.Linear) and m_res.in_features == m_res.out_features:
                                folded = nn.Linear(
                                    m_res.in_features,
                                    m_res.out_features,
                                    bias=(m_res.bias is not None),
                                    dtype=m_res.weight.dtype,
                                )
                                with torch.no_grad():
                                    eye = torch.eye(m_res.in_features, dtype=m_res.weight.dtype)
                                    folded.weight.copy_(m_res.weight.detach() + eye)
                                    if m_res.bias is not None:
                                        folded.bias.copy_(m_res.bias.detach())
                                attr_r = f"_proofline_res_id_folded_{self.n_res_id}"
                                self.n_res_id += 1
                                gm.add_submodule(attr_r, folded)
                                with gm.graph.inserting_before(node):
                                    call_r = gm.graph.call_module(attr_r, (x_cand,))
                                node.replace_all_uses_with(call_r)
                                self.rewrites.append(
                                    {
                                        "rule": "residual_identity_linear_fold",
                                        "target": str(lin_cand.target),
                                        "dim": int(m_res.in_features),
                                    }
                                )
                                break

    def linear_chain(self) -> None:
        gm: fx.GraphModule = self.graph
        # Pass B2: Consecutive nn.Linear Chain Collapse (with exact bias propagation, only when FLOP-beneficial!)
        # Never collapses a narrow bottleneck where factored low-rank (d_in*d_mid + d_mid*d_out) < (d_in*d_out).
        changed_chain = True
        while changed_chain:
            changed_chain = False
            modules = dict(gm.named_modules())
            for node in list(gm.graph.nodes):
                if node.op == "call_module" and len(node.args) == 1 and isinstance(node.args[0], fx.Node):
                    m2 = modules.get(str(node.target))
                    prev = node.args[0]
                    if not (
                        isinstance(m2, nn.Linear)
                        and prev.op == "call_module"
                        and len(prev.users) == 1
                        and len(prev.args) == 1
                        and isinstance(prev.args[0], fx.Node)
                    ):
                        continue
                    m1 = modules.get(str(prev.target))
                    if not isinstance(m1, nn.Linear) or m1.out_features != m2.in_features:
                        continue
                    d_in, d_mid, d_out = int(m1.in_features), int(m1.out_features), int(m2.out_features)
                    if d_in * d_out < d_in * d_mid + d_mid * d_out:
                        has_b = (m1.bias is not None) or (m2.bias is not None)
                        col = nn.Linear(d_in, d_out, bias=has_b, dtype=m2.weight.dtype)
                        with torch.no_grad():
                            col.weight.copy_(m2.weight.detach() @ m1.weight.detach())
                            if has_b:
                                bb = (
                                    m2.bias.detach().clone()
                                    if m2.bias is not None
                                    else torch.zeros(d_out, dtype=m2.weight.dtype)
                                )
                                if m1.bias is not None:
                                    bb = bb + (m1.bias.detach() @ m2.weight.detach().T)
                                col.bias.copy_(bb)
                        attr_c = f"_proofline_chain_linear_{self.n_linear_chain}"
                        self.n_linear_chain += 1
                        gm.add_submodule(attr_c, col)
                        with gm.graph.inserting_before(node):
                            call_c = gm.graph.call_module(attr_c, (prev.args[0],))
                        node.replace_all_uses_with(call_c)
                        self.rewrites.append(
                            {
                                "rule": "consecutive_linear_chain_collapse",
                                "target": f"{prev.target} -> {node.target}",
                                "dims": [d_in, d_mid, d_out],
                            }
                        )
                        gm.graph.eliminate_dead_code()
                        changed_chain = True
                        break
