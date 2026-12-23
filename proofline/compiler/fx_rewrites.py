"""Capture FX facts once and materialize an ordered native rewrite plan."""

from __future__ import annotations

import copy
import operator
from dataclasses import dataclass
from typing import Any

import torch
from torch import fx, nn
from torch.fx.passes.shape_prop import ShapeProp
from torch.nn.utils.fusion import fuse_conv_bn_eval, fuse_linear_bn_eval

from proofline._native import rewrites
from proofline._native.rewrites import Action, Kind
from proofline.compiler.rewrite_policy import RewritePolicy, resolve_rewrite_policy
from proofline.compiler.source_plans import native_policy
from proofline.semantics import Region, capture_fx


@dataclass(frozen=True, slots=True)
class RewriteDecision:
    """One edit using source FX node names, including the original root.

    The first member anchors the replacement. Product steps use the same
    append-only slot convention as plan_matrix_chain. Work and writes describe
    matrix products only and use the selected contraction formula.
    """

    action: str
    members: tuple[str, ...]
    operands: tuple[str, ...]
    steps: tuple[tuple[int, int], ...]
    original_work: float
    replacement_work: float
    original_elements: float
    replacement_elements: float
    materialized_outputs: tuple[str, ...]


_FUNCTIONS: dict[Any, Kind] = {
    torch.zeros: Kind.ZEROS,
    torch.zeros_like: Kind.ZEROS,
    torch.ones: Kind.ONES,
    torch.ones_like: Kind.ONES,
    operator.add: Kind.ADD,
    torch.add: Kind.ADD,
    operator.sub: Kind.SUBTRACT,
    torch.sub: Kind.SUBTRACT,
    operator.mul: Kind.MULTIPLY,
    torch.mul: Kind.MULTIPLY,
    operator.truediv: Kind.DIVIDE,
    torch.div: Kind.DIVIDE,
    operator.matmul: Kind.PRODUCT,
    torch.matmul: Kind.PRODUCT,
    torch.mm: Kind.PRODUCT,
}
_METHODS: dict[str, Kind] = {"mm": Kind.PRODUCT, "matmul": Kind.PRODUCT}


def _skeleton(value: Any) -> Any:
    """The Region already carries input occurrences; intern only the call's literal structure."""
    if isinstance(value, fx.Node):
        return fx.Node
    if isinstance(value, (tuple, list)):
        return type(value), tuple(_skeleton(v) for v in value)
    if isinstance(value, dict):
        return type(value), tuple((k, _skeleton(v)) for k, v in value.items())
    if isinstance(value, slice):
        return slice, _skeleton((value.start, value.stop, value.step))
    if isinstance(value, float):
        return float, value.hex()
    return type(value), value


def _facts(
    node: fx.Node,
    gm: fx.GraphModule,
    policy: RewritePolicy,
    signatures: dict[Any, int],
    placements: dict[tuple[torch.device, torch.dtype, bool], int],
) -> rewrites.Traits:
    if node.op not in ("call_module", "call_function", "call_method"):
        return rewrites.Traits(Kind.OTHER)
    name: str = str(getattr(node.target, "__name__", node.target))
    if node.op == "call_method" and name in {"stride", "is_contiguous", "storage_offset"}:
        return rewrites.Traits(Kind.OBSERVE_LAYOUT)
    signature: int = 0
    if name not in policy.impure:
        key: Any = (node.op, node.target, _skeleton(node.args), _skeleton(node.kwargs))
        try:
            signature = signatures.setdefault(key, len(signatures) + 1)
        except TypeError:
            # Unknown literal semantics: preserve the operation as an independent call.
            pass
    if node.op == "call_module" and len(node.args) == 1 and not node.kwargs:
        mod: nn.Module = gm.get_submodule(str(node.target))
        if isinstance(mod, nn.Linear):
            trainable: bool = mod.weight.requires_grad or (
                mod.bias is not None and mod.bias.requires_grad
            )
            placement: int = placements.setdefault(
                (mod.weight.device, mod.weight.dtype, trainable), len(placements)
            )
            return rewrites.Traits(
                Kind.LINEAR,
                signature,
                placement,
                mod.in_features,
                mod.out_features,
                mod.bias is not None,
            )
        if isinstance(mod, nn.modules.conv._ConvNd) and not mod.transposed:
            return rewrites.Traits(Kind.CONVOLUTION, signature, out_features=mod.out_channels)
        if (
            isinstance(mod, nn.modules.batchnorm._BatchNorm)
            and not mod.training
            and mod.track_running_stats
        ):
            return rewrites.Traits(Kind.BATCH_NORM, signature, in_features=mod.num_features)
    kind: Kind = (
        _METHODS.get(name, Kind.OTHER)
        if node.op == "call_method"
        else _FUNCTIONS.get(node.target, Kind.OTHER)
    )
    if kind in (Kind.ZEROS, Kind.ONES):
        return rewrites.Traits(kind, signature)
    if len(node.args) != 2 or node.kwargs.keys() - {"alpha"}:
        return rewrites.Traits(Kind.OTHER, signature)
    alpha: Any = node.kwargs.get("alpha", 1.0)
    if not isinstance(alpha, (float, int)):
        return rewrites.Traits(Kind.OTHER, signature)
    left, right = node.args
    scalar: Any = right if isinstance(left, fx.Node) else left
    if isinstance(scalar, (float, int)):
        return rewrites.Traits(
            kind,
            signature,
            scalar=float(scalar),
            scalar_first=not isinstance(left, fx.Node),
            alpha=float(alpha),
        )
    if isinstance(left, fx.Node) and isinstance(right, fx.Node):
        return rewrites.Traits(kind, signature, alpha=float(alpha))
    return rewrites.Traits(Kind.OTHER, signature)


def _plan(gm: fx.GraphModule, policy: RewritePolicy, semantics: str) -> rewrites.Plan:
    region: Region = capture_fx(gm)
    signatures: dict[Any, int] = {}
    placements: dict[tuple[torch.device, torch.dtype, bool], int] = {}
    traits: list[rewrites.Traits] = [
        _facts(node, gm, policy, signatures, placements) for node in gm.graph.nodes
    ]
    return rewrites.plan(region, traits, native_policy(policy, semantics))


def plan_fx_rewrites(
    gm: fx.GraphModule, *, semantics: str = "exact", rewrite_policy: str | None = None
) -> tuple[RewriteDecision, ...]:
    """Inspect one captured FX graph without running or mutating it.

    Shape-dependent transforms use existing tensor metadata. The default
    exact contract allows only pure, storage-transparent reuse. Algebraic
    mode permits finite-value identities and changes in rounding order.
    """
    plan: rewrites.Plan = _plan(gm, resolve_rewrite_policy(rewrite_policy), semantics)
    names: list[str] = [node.name for node in gm.graph.nodes]
    return tuple(
        RewriteDecision(
            edit.action.name.lower(),
            tuple(names[i] for i in edit.members),
            tuple(names[i] for i in edit.operands),
            tuple(edit.steps),
            edit.original_work,
            edit.replacement_work,
            edit.original_elements,
            edit.replacement_elements,
            tuple(names[i] for i in edit.materialized_outputs),
        )
        for edit in plan.edits
    )


def _module_call(gm: fx.GraphModule, name: str, mod: nn.Module, source: fx.Node) -> fx.Node:
    # Preserve user modules that already occupy a generated helper name.
    while hasattr(gm, name):
        name += "_"
    gm.add_submodule(name, mod)
    with gm.graph.inserting_before(source):
        return gm.graph.call_module(name, source.args, source.kwargs)


def _pack(gm: fx.GraphModule, calls: list[fx.Node], number: int) -> list[fx.Node]:
    layers: list[nn.Linear] = []
    for call in calls:
        layer: nn.Module = gm.get_submodule(str(call.target))
        assert isinstance(layer, nn.Linear)
        layers.append(layer)
    first: nn.Linear = layers[0]
    sizes: list[int] = [layer.out_features for layer in layers]
    bias: bool = any(layer.bias is not None for layer in layers)
    # This API returns a detached evaluation snapshot, whereas source export
    # retains original state and builds a differentiable pack at execution.
    fused: nn.Linear = nn.Linear(
        first.in_features, sum(sizes), bias=bias, device="meta", dtype=first.weight.dtype
    )
    fused.weight = nn.Parameter(
        torch.cat([layer.weight.detach() for layer in layers]),
        requires_grad=any(layer.weight.requires_grad for layer in layers),
    )
    if bias:
        fused.bias = nn.Parameter(
            torch.cat(
                [
                    layer.bias.detach()
                    if layer.bias is not None
                    else layer.weight.new_zeros(layer.out_features)
                    for layer in layers
                ]
            ),
            requires_grad=any(
                layer.bias is not None and layer.bias.requires_grad for layer in layers
            ),
        )
    call: fx.Node = _module_call(gm, f"_proofline_fused_linear_{number}", fused.eval(), calls[0])
    with gm.graph.inserting_before(calls[0]):
        split: fx.Node = gm.graph.call_function(torch.split, (call, sizes), {"dim": -1})
        return [gm.graph.call_function(operator.getitem, (split, i)) for i in range(len(sizes))]


def _materialize(gm: fx.GraphModule, plan: rewrites.Plan) -> dict[str, int]:
    values: list[fx.Node] = list(gm.graph.nodes)
    effects: set[fx.Node] = {values[i] for i in plan.effects}
    counter: dict[Action, str] = {
        Action.FOLD: "eval_bn_folded",
        Action.SUBSTITUTE: "zero_identity_eliminated",
        Action.ZERO: "zero_identity_eliminated",
        Action.REUSE: "cse_eliminated",
        Action.REASSOCIATE: "reassociated_matmul_chains",
        Action.PACK: "fused_shared_input_linear_groups",
    }
    stats: dict[str, int] = dict.fromkeys(counter.values(), 0)
    for edit in plan.edits:
        key: str = counter[edit.action]
        number: int = stats[key]
        stats[key] += 1
        members: list[int] = edit.members
        root: fx.Node = values[members[0]]
        operands: list[fx.Node] = [values[idx] for idx in edit.operands]
        replacement: fx.Node
        if edit.action == Action.FOLD:
            producer: fx.Node = values[members[1]]
            norm: nn.Module = gm.get_submodule(str(root.target))
            affine: nn.Module = gm.get_submodule(str(producer.target))
            assert isinstance(norm, nn.modules.batchnorm._BatchNorm)
            if isinstance(affine, nn.Linear):
                folded: nn.Module = fuse_linear_bn_eval(affine, norm)
                prefix: str = "linear"
            else:
                assert isinstance(affine, nn.modules.conv._ConvNd)
                folded = fuse_conv_bn_eval(affine, norm)
                prefix = "conv"
            replacement = _module_call(
                gm, f"_proofline_folded_{prefix}_bn_{number}", folded, producer
            )
        elif edit.action == Action.PACK:
            outputs: list[fx.Node] = _pack(gm, [values[i] for i in members], number)
            copies: set[int] = set(edit.materialized_outputs)
            for index, output in zip(members, outputs, strict=True):
                if index in copies:
                    with gm.graph.inserting_before(root):
                        output = gm.graph.call_method(
                            "clone", (output,), {"memory_format": torch.contiguous_format}
                        )
                values[index].replace_all_uses_with(output)
                values[index] = output
            continue
        elif edit.action == Action.ZERO:
            meta: Any = root.meta["tensor_meta"]
            with gm.graph.inserting_before(root):
                if len(root.args) == 2 and root.args[0] is root.args[1]:
                    replacement = gm.graph.call_function(
                        torch.zeros_like, (operands[0],), {"dtype": meta.dtype}
                    )
                else:
                    replacement = gm.graph.call_method(
                        "new_zeros", (operands[0], tuple(meta.shape)), {"dtype": meta.dtype}
                    )
        elif edit.action == Action.REASSOCIATE:
            with gm.graph.inserting_before(root):
                for left, right in edit.steps:
                    operands.append(
                        gm.graph.call_function(torch.matmul, (operands[left], operands[right]))
                    )
            replacement = operands[-1]
        else:
            replacement = operands[0]
        root.replace_all_uses_with(replacement)
        values[members[0]] = replacement

    # FX's default DCE lacks a general effect model. Region barriers preserve
    # in-place methods and side effects even with zero explicit data users.
    for node in reversed(list(gm.graph.nodes)):
        if not node.users and node.op not in ("output", "placeholder") and node not in effects:
            gm.graph.erase_node(node)
    gm.graph.lint()
    gm.recompile()
    return stats


def _trace_snapshot(model: nn.Module) -> fx.GraphModule:
    snapshot: nn.Module = copy.deepcopy(model).eval()
    if next(snapshot.buffers(), None) is None:
        return fx.symbolic_trace(snapshot)
    # FX normally reads buffers as constants. Keep buffer operations in
    # the graph: rand_like(buffer) and buffer writes belong to each call.
    tracer: fx.Tracer = fx.Tracer()
    tracer.proxy_buffer_attributes = True
    try:
        graph: fx.Graph = tracer.trace(snapshot)
    except fx.proxy.TraceError:
        # A Python branch on a constant buffer shape can still be handled
        # by the legacy tracer. Restart with an untouched evaluation copy.
        return fx.symbolic_trace(copy.deepcopy(model).eval())
    return fx.GraphModule(snapshot, graph)


def _propagate_shapes(gm: fx.GraphModule, inputs: tuple[torch.Tensor, ...]) -> None:
    # A shape probe must not count as a real model invocation. Keep the
    # original graph's buffers pristine and share read-only parameters.
    if next(gm.buffers(), None) is None:
        ShapeProp(gm).propagate(*inputs)
        return
    probe: fx.GraphModule = copy.deepcopy(gm, {id(p): p for p in gm.parameters()})
    ShapeProp(probe).propagate(*inputs)
    for node, observed in zip(gm.graph.nodes, probe.graph.nodes, strict=True):
        if "tensor_meta" in observed.meta:
            node.meta["tensor_meta"] = observed.meta["tensor_meta"]


def optimize_fx_module(
    model: nn.Module,
    example_input: Any,
    *,
    rewrite_policy: str | None = None,
    semantics: str = "algebraic",
) -> tuple[fx.GraphModule, dict[str, int]]:
    """Return a detached evaluation snapshot and per-pass rewrite counts.

    Algebraic identities assume ordinary finite tensors. Shape-dependent
    choices specialize to the supplied example, as in the original FX API.
    Use semantics="exact" for pure expression reuse alone.
    """
    policy: RewritePolicy = resolve_rewrite_policy(rewrite_policy)
    supplied: tuple[Any, ...] = (
        tuple(example_input) if isinstance(example_input, (tuple, list)) else (example_input,)
    )
    devices: set[int] = {
        tensor.get_device()
        for tensor in (*supplied, *model.parameters(), *model.buffers())
        if isinstance(tensor, torch.Tensor) and tensor.is_cuda
    }
    with torch.random.fork_rng(devices=sorted(devices)):
        gm: fx.GraphModule = _trace_snapshot(model)
        if semantics != "exact" and policy.enabled.intersection(
            {"identities", "matrix_chain", "eval_batch_norm"}
        ):
            inputs: tuple[torch.Tensor, ...]
            if supplied and all(torch.is_tensor(x) for x in supplied):
                inputs = tuple(x.detach().clone() for x in supplied)
            else:
                inputs = (torch.zeros(*example_input, dtype=torch.float32),)
            _propagate_shapes(gm, inputs)
    return gm, _materialize(gm, _plan(gm, policy, semantics))
