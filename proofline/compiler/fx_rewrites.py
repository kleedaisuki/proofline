"""Executable PyTorch FX lowering for the configured rewrite family."""

from __future__ import annotations

import copy
import operator
from typing import Any, cast

import torch
import torch.fx as fx
import torch.nn as nn
from torch.fx.passes.shape_prop import ShapeProp

from proofline._native import compiler
from proofline.compiler.rewrite_policy import RewritePolicy, resolve_rewrite_policy


def _fold_batch_norm(gm: fx.GraphModule, policy: RewritePolicy) -> int:
    modules: dict[str, nn.Module] = dict(gm.named_modules())
    bn_folded: int = 0

    from torch.nn.utils.fusion import fuse_conv_bn_eval, fuse_linear_bn_eval

    for node in list(gm.graph.nodes):
        if node.op == "call_module" and len(node.args) == 1 and isinstance(node.args[0], fx.Node):
            bn_mod = modules.get(str(node.target))
            prev_node = node.args[0]
            if (
                isinstance(bn_mod, nn.modules.batchnorm._BatchNorm)
                and not bn_mod.training
                and bn_mod.track_running_stats
                and prev_node.op == "call_module"
                and len(prev_node.users) == 1
            ):
                p_mod = modules.get(str(prev_node.target))
                if isinstance(p_mod, nn.modules.conv._ConvNd) and not getattr(p_mod, "transposed", False):
                    fused_c = fuse_conv_bn_eval(p_mod, bn_mod)
                    f_name = f"_proofline_folded_conv_bn_{bn_folded}"
                    bn_folded += 1
                    gm.add_submodule(f_name, fused_c)
                    with gm.graph.inserting_before(node):
                        f_call = gm.graph.call_module(f_name, prev_node.args, prev_node.kwargs)
                    node.replace_all_uses_with(f_call)
                elif isinstance(p_mod, nn.Linear) and p_mod.out_features == bn_mod.num_features:
                    fused_l = fuse_linear_bn_eval(p_mod, bn_mod)
                    f_name = f"_proofline_folded_linear_bn_{bn_folded}"
                    bn_folded += 1
                    gm.add_submodule(f_name, fused_l)
                    with gm.graph.inserting_before(node):
                        f_call = gm.graph.call_module(f_name, prev_node.args, prev_node.kwargs)
                    node.replace_all_uses_with(f_call)

    return bn_folded


def _eliminate_identities(gm: fx.GraphModule, policy: RewritePolicy) -> int:
    modules: dict[str, nn.Module] = dict(gm.named_modules())
    zero_nodes: set[fx.Node] = set()
    one_nodes: set[fx.Node] = set()
    zero_elim: int = 0

    def _same_meta(n_out: fx.Node, n_rep: fx.Node) -> bool:
        tm_o = n_out.meta.get("tensor_meta")
        tm_r = n_rep.meta.get("tensor_meta")
        if tm_o is None or tm_r is None:
            return False
        return tuple(tm_o.shape) == tuple(tm_r.shape) and tm_o.dtype == tm_r.dtype

    # Zero / One algebraic identities (preserving broadcast shapes, dtype promotion, and alpha!=1)
    for node in list(gm.graph.nodes):
        if node.op == "call_function":
            if node.target in (torch.zeros, torch.zeros_like):
                zero_nodes.add(node)
            elif node.target in (torch.ones, torch.ones_like):
                one_nodes.add(node)
            elif node.target in (operator.add, torch.add) and len(node.args) >= 2:
                a, b = node.args[0], node.args[1]
                alpha = node.kwargs.get("alpha", 1)
                alpha_is_one = isinstance(alpha, (int, float)) and float(alpha) == 1.0
                if a in zero_nodes and alpha_is_one and isinstance(b, fx.Node) and _same_meta(node, b):
                    node.replace_all_uses_with(b)
                    zero_elim += 1
                elif b in zero_nodes and isinstance(a, fx.Node) and _same_meta(node, a):
                    node.replace_all_uses_with(a)
                    zero_elim += 1
                elif (
                    isinstance(b, (int, float))
                    and float(b) == 0.0
                    and isinstance(a, fx.Node)
                    and _same_meta(node, a)
                ):
                    node.replace_all_uses_with(a)
                    zero_elim += 1
            elif node.target in (operator.sub, torch.sub) and len(node.args) >= 2:
                a, b = node.args[0], node.args[1]
                alpha = node.kwargs.get("alpha", 1)
                alpha_is_one = isinstance(alpha, (int, float)) and float(alpha) == 1.0
                if a is b and alpha_is_one and isinstance(a, fx.Node):
                    with gm.graph.inserting_before(node):
                        z = gm.graph.call_function(torch.zeros_like, (a,))
                    z.meta["tensor_meta"] = node.meta.get("tensor_meta")
                    zero_nodes.add(z)
                    node.replace_all_uses_with(z)
                    zero_elim += 1
                elif b in zero_nodes and isinstance(a, fx.Node) and _same_meta(node, a):
                    node.replace_all_uses_with(a)
                    zero_elim += 1
            elif node.target in (operator.mul, torch.mul) and len(node.args) >= 2:
                a, b = node.args[0], node.args[1]
                if a in zero_nodes and isinstance(a, fx.Node) and _same_meta(node, a):
                    node.replace_all_uses_with(a)
                    zero_elim += 1
                elif b in zero_nodes and isinstance(b, fx.Node) and _same_meta(node, b):
                    node.replace_all_uses_with(b)
                    zero_elim += 1
                elif (a in zero_nodes or b in zero_nodes) and node.meta.get("tensor_meta") is not None:
                    tm_m = node.meta["tensor_meta"]
                    ref_in = a if isinstance(a, fx.Node) else b
                    if isinstance(ref_in, fx.Node):
                        with gm.graph.inserting_before(node):
                            zm = gm.graph.call_method(
                                "new_zeros", (ref_in, tuple(tm_m.shape)), {"dtype": tm_m.dtype}
                            )
                        zm.meta["tensor_meta"] = tm_m
                        zero_nodes.add(zm)
                        node.replace_all_uses_with(zm)
                        zero_elim += 1
                elif a in one_nodes and isinstance(b, fx.Node) and _same_meta(node, b):
                    node.replace_all_uses_with(b)
                    zero_elim += 1
                elif b in one_nodes and isinstance(a, fx.Node) and _same_meta(node, a):
                    node.replace_all_uses_with(a)
                    zero_elim += 1
                elif (
                    isinstance(b, (int, float))
                    and float(b) == 1.0
                    and isinstance(a, fx.Node)
                    and _same_meta(node, a)
                ):
                    node.replace_all_uses_with(a)
                    zero_elim += 1
        elif node.op == "call_module":
            mod = modules.get(str(node.target))
            if isinstance(mod, nn.Linear) and mod.bias is None and node.args and node.args[0] in zero_nodes:
                tm = node.meta.get("tensor_meta")
                if tm is not None:
                    with gm.graph.inserting_before(node):
                        z2 = gm.graph.call_method(
                            "new_zeros", (node.args[0], tuple(tm.shape)), {"dtype": tm.dtype}
                        )
                    z2.meta["tensor_meta"] = tm
                    zero_nodes.add(z2)
                    node.replace_all_uses_with(z2)
                    zero_elim += 1

    return zero_elim


def _eliminate_common_subexpressions(gm: fx.GraphModule, policy: RewritePolicy) -> int:
    modules: dict[str, nn.Module] = dict(gm.named_modules())
    cse_elim: int = 0
    cse_env: dict[Any, fx.Node] = {}
    for node in list(gm.graph.nodes):
        if node.op in ("call_function", "call_method"):
            tname = str(getattr(node.target, "__name__", node.target))
            if tname in policy.impure or tname.endswith("_") or "rand" in tname or "dropout" in tname:
                continue
            key = (
                node.op,
                node.target,
                tuple(a if not isinstance(a, list) else tuple(a) for a in node.args),
                tuple(sorted(node.kwargs.items())),
            )
            existing = cse_env.get(key)
            if existing is not None:
                node.replace_all_uses_with(existing)
                cse_elim += 1
            else:
                cse_env[key] = node
        elif node.op == "call_module":
            mod = modules.get(str(node.target))
            if isinstance(mod, (nn.Linear, nn.Conv2d, nn.LayerNorm, nn.ReLU, nn.GELU, nn.SiLU)):
                key = ("call_module", node.target, node.args, tuple(sorted(node.kwargs.items())))
                existing = cse_env.get(key)
                if existing is not None:
                    node.replace_all_uses_with(existing)
                    cse_elim += 1
                else:
                    cse_env[key] = node

    return cse_elim


def _reassociate_products(gm: fx.GraphModule, policy: RewritePolicy) -> int:
    """Lower single-user product forests to the native plan's straight-line code."""
    nodes: list[fx.Node] = []
    indices: dict[fx.Node, int] = {}
    products: list[compiler.Product] = []
    for node in gm.graph.nodes:
        if node.kwargs or len(node.args) != 2:
            continue
        if not (
            (node.op == "call_function" and node.target in (operator.matmul, torch.matmul, torch.mm))
            or (node.op == "call_method" and node.target in ("mm", "matmul"))
        ):
            continue
        lhs, rhs = node.args
        if not isinstance(lhs, fx.Node) or not isinstance(rhs, fx.Node):
            continue
        left_meta: Any = lhs.meta.get("tensor_meta")
        right_meta: Any = rhs.meta.get("tensor_meta")
        if left_meta is None or right_meta is None or len(left_meta.shape) != 2 or len(right_meta.shape) != 2:
            continue

        left: int | None = indices.get(lhs) if lhs is not rhs and len(lhs.users) == 1 else None
        right: int | None = indices.get(rhs) if lhs is not rhs and len(rhs.users) == 1 else None
        indices[node] = len(nodes)
        nodes.append(node)
        products.append(compiler.Product(*left_meta.shape, right_meta.shape[-1], 1, left, right))

    count: int = 0
    for tree in compiler.plan_products(products, policy.write_cost, policy.contraction):
        plan: compiler.ChainPlan = tree.plan
        old_cost: float = tree.original_work + policy.write_cost * tree.original_written_elements
        if plan.work + policy.write_cost * plan.written_elements >= old_cost:
            continue
        root: fx.Node = nodes[tree.root]
        # Both operands passed the Node check above. Read the live edges because
        # earlier trees may have replaced a shared operand with a new Node.
        slots: list[fx.Node] = cast("list[fx.Node]", [nodes[i].args[side] for i, side in tree.leaves])
        with gm.graph.inserting_before(root):
            for i, j in plan.steps:
                slots.append(gm.graph.call_function(torch.matmul, (slots[i], slots[j])))
        root.replace_all_uses_with(slots[-1])
        count += 1
    return count


def _fuse_sibling_projections(gm: fx.GraphModule, policy: RewritePolicy) -> int:
    modules: dict[str, nn.Module] = dict(gm.named_modules())
    fused_linears: int = 0
    by_in_node: dict[fx.Node, list[tuple[fx.Node, nn.Linear]]] = {}
    for node in list(gm.graph.nodes):
        if (
            node.op == "call_module"
            and len(node.args) == 1
            and not node.kwargs
            and isinstance(node.args[0], fx.Node)
        ):
            mod = modules.get(str(node.target))
            if isinstance(mod, nn.Linear):
                by_in_node.setdefault(node.args[0], []).append((node, mod))

    for x_node, items in by_in_node.items():
        if len(items) < policy.projection_min_count:
            continue
        in_f = items[0][1].in_features
        dt = items[0][1].weight.dtype
        dev = items[0][1].weight.device
        if any(m.in_features != in_f or m.weight.dtype != dt for _, m in items):
            continue
        any_bias = any(m.bias is not None for _, m in items)
        sizes = [m.out_features for _, m in items]
        fused_mod = nn.Linear(in_f, sum(sizes), bias=any_bias, device=dev, dtype=dt)
        with torch.no_grad():
            fused_mod.weight.copy_(torch.cat([m.weight.detach() for _, m in items], dim=0))
            if any_bias:
                biases = [
                    m.bias.detach()
                    if m.bias is not None
                    else torch.zeros(m.out_features, device=dev, dtype=dt)
                    for _, m in items
                ]
                fused_mod.bias.copy_(torch.cat(biases, dim=0))

        mod_attr = f"_proofline_fused_linear_{fused_linears}"
        gm.add_submodule(mod_attr, fused_mod)

        # Insert right after the latest input/preceding dependency before the first sibling consumer
        first_sib = items[0][0]
        with gm.graph.inserting_before(first_sib):
            fused_call = gm.graph.call_module(mod_attr, (x_node,))
            splits = gm.graph.call_function(torch.split, (fused_call, sizes), {"dim": -1})
            for idx, (sib_node, _) in enumerate(items):
                part = gm.graph.call_function(operator.getitem, (splits, idx))
                sib_node.replace_all_uses_with(part)
        fused_linears += 1

    return fused_linears


def optimize_fx_module(
    model: nn.Module,
    example_input: Any,
    *,
    rewrite_policy: str | None = None,
) -> tuple[fx.GraphModule, dict[str, int]]:
    """Return an executable, detached evaluation graph and per-pass rewrite counts.

    Operations with algebraic identities assume ordinary finite tensor values.
    For input-dependent values, choose an explicit policy that excludes identities.
    """
    policy: RewritePolicy = resolve_rewrite_policy(rewrite_policy)
    gm: fx.GraphModule = fx.symbolic_trace(copy.deepcopy(model).eval())
    inputs: torch.Tensor = (
        example_input.detach().clone()
        if torch.is_tensor(example_input)
        else torch.zeros(*example_input, dtype=torch.float32)
    )
    stats: dict[str, int] = {}
    # Recompute metadata only when a previous pass introduced new operations.
    # This avoids running a model twice solely to reassociate its products.
    fresh: bool = False
    for name, result_key, execute in (
        ("eval_batch_norm", "eval_bn_folded", _fold_batch_norm),
        ("identities", "zero_identity_eliminated", _eliminate_identities),
        ("cse", "cse_eliminated", _eliminate_common_subexpressions),
        ("matrix_chain", "reassociated_matmul_chains", _reassociate_products),
        ("shared_input", "fused_shared_input_linear_groups", _fuse_sibling_projections),
    ):
        stats[result_key] = 0
        if name not in policy.enabled:
            continue
        if name in {"identities", "matrix_chain"} and not fresh:
            ShapeProp(gm).propagate(inputs)
            fresh = True
        stats[result_key] = execute(gm, policy)
        if stats[result_key]:
            gm.graph.eliminate_dead_code()
            fresh = False
    gm.graph.eliminate_dead_code()
    gm.graph.lint()
    gm.recompile()
    return gm, stats
