"""Translate live FX handles to immutable, host-independent region facts."""

from __future__ import annotations

import inspect
import operator
from functools import lru_cache
from typing import Any

import torch
from torch import fx, nn

from . import Effect, Instruction, Region
from .overload import OverloadEffects, overload_effects


def _names(operators: str) -> frozenset[str]:
    return frozenset(operators.split())


# An alias is a may-share relationship. A reshape or cast can be a no-op;
# use the same storage lineage unless independence is known.
_VIEWS: frozenset[str] = _names(
    """
    t transpose permute moveaxis movedim swapaxes swapdims view view_as
    reshape reshape_as flatten unflatten squeeze unsqueeze detach split split_with_sizes
    chunk unbind expand expand_as narrow select slice as_strided diagonal unfold
    contiguous to type_as float double half bfloat16 long int bool real imag conj
    resolve_conj resolve_neg alias _unsafe_view _reshape_alias view_as_real view_as_complex
    """
)
_PURE: frozenset[str] = _names(
    """
    abs add addmm addcmul addcdiv sub mul div true_divide floor_divide neg clamp clamp_min
    clamp_max clip pow square sqrt rsqrt reciprocal sin cos tan tanh sigmoid exp exp2
    expm1 log log1p log2 log10 erf relu relu6 leaky_relu gelu silu mish hardswish
    hardsigmoid softplus softmax log_softmax _softmax _log_softmax maximum minimum
    where masked_fill logical_not logical_and logical_or eq ne lt le gt ge isfinite
    matmul bmm mm baddbmm mv linear conv1d conv2d conv3d convolution einsum
    layer_norm native_layer_norm group_norm rms_norm sum mean amax amin max min std
    prod var var_mean norm linalg_vector_norm zeros zeros_like ones ones_like full full_like
    new_ones new_zeros arange tril triu clone _to_copy cat stack repeat index_select gather
    size dim numel stride is_contiguous
    """
)
_RANDOM: frozenset[str] = _names(
    "rand rand_like randn randn_like randint randint_like randperm normal bernoulli "
    "multinomial poisson rrelu"
)
_DROPOUT: frozenset[str] = _names(
    "dropout dropout1d dropout2d dropout3d alpha_dropout feature_alpha_dropout"
)
_PURE_OPERATORS: frozenset[Any] = frozenset(
    (
        operator.add,
        operator.sub,
        operator.mul,
        operator.truediv,
        operator.floordiv,
        operator.matmul,
        operator.neg,
        operator.abs,
        operator.pow,
        abs,
    )
)
_PURE_MODULES: frozenset[type[nn.Module]] = frozenset(
    (
        nn.Linear,
        nn.Conv1d,
        nn.Conv2d,
        nn.Conv3d,
        nn.ConvTranspose1d,
        nn.ConvTranspose2d,
        nn.ConvTranspose3d,
        nn.LayerNorm,
        nn.GroupNorm,
        nn.Softmax,
        nn.LogSoftmax,
        nn.SiLU,
        nn.ReLU,
        nn.ReLU6,
        nn.LeakyReLU,
        nn.GELU,
        nn.Tanh,
        nn.Sigmoid,
        nn.Hardsigmoid,
        nn.Hardswish,
        nn.Softplus,
        nn.Mish,
        nn.ELU,
        nn.SELU,
        nn.PReLU,
    )
)


def _module(module: nn.Module, first: int | None) -> tuple[Effect, int | None]:
    # Hooks can observe identity, change a result or mutate state.
    if (
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or getattr(module, "_backward_pre_hooks", None)
        or "forward" in vars(module)
        or nn.modules.module._global_forward_hooks
        or nn.modules.module._global_forward_pre_hooks
        or nn.modules.module._global_backward_hooks
        or getattr(nn.modules.module, "_global_backward_pre_hooks", None)
    ):
        return Effect.OPAQUE, None
    kind: type[nn.Module] = type(module)
    if kind.__module__.startswith("torch.nn.modules."):
        if isinstance(module, nn.modules.dropout._DropoutNd):
            if not module.training or module.p == 0:
                return Effect.PURE, first
            if not module.inplace:
                return Effect.RANDOM, None
        if getattr(module, "inplace", False):
            return Effect.WRITE, first
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            if module.training and module.track_running_stats:
                return Effect.STATE, None
            return Effect.PURE, None
        if kind in (nn.Identity, nn.Flatten, nn.Unflatten):
            return Effect.PURE, first
        if kind in _PURE_MODULES or kind is getattr(nn, "RMSNorm", None):
            return Effect.PURE, None
    return Effect.OPAQUE, None


@lru_cache(maxsize=32)
def _inplace_slot(target: Any) -> int | None:
    try:
        names: list[str] = list(inspect.signature(target).parameters)
    except (TypeError, ValueError):
        return None
    return names.index("inplace") if "inplace" in names else None


def _argument(node: fx.Node, name: str, position: int, default: Any) -> Any:
    return (
        node.args[position]
        if len(node.args) > position
        else node.kwargs.get(name, default)
    )


def _writes(
    targets: list[Any], ids: dict[fx.Node, int], destinations: list[int]
) -> tuple[Effect, int | None]:
    if len(targets) == 1 and isinstance(targets[0], fx.Node):
        return Effect.WRITE, ids[targets[0]]

    def record(target: fx.Node) -> fx.Node:
        destinations.append(ids[target])
        return target

    # A Tensor[] operation may mutate each input and return no tensor.
    # Retain the storage versions without aliasing the aggregate result.
    fx.map_arg(targets, record)
    return (Effect.WRITE if destinations else Effect.OPAQUE), None


def _call(
    node: fx.Node,
    ids: dict[fx.Node, int],
    first: int | None,
    destinations: list[int],
) -> tuple[Effect, int | None]:
    target: Any = node.target
    if node.op == "call_method":
        name: str = str(target)
    elif target is operator.getitem:
        return Effect.PURE, first
    elif target in _PURE_OPERATORS:
        return Effect.PURE, None
    elif target is getattr:
        attr: Any = node.args[1]
        if attr in ("T", "mT", "H", "mH", "real", "imag", "data"):
            return Effect.PURE, first
        if attr in ("dtype", "shape", "device", "ndim", "layout", "requires_grad"):
            return Effect.PURE, None
        return Effect.OPAQUE, None
    elif isinstance(target, torch._ops.OpOverload):
        schema: OverloadEffects = overload_effects(target)
        # A schema identifies the actual write destination, including kw-only
        # out= arguments and mutable Tensor[] lists.
        if schema.mutable:
            writes: list[Any] = [
                _argument(node, arg, i, None) for i, arg in schema.writes
            ]
            return _writes(writes, ids, destinations)
        if schema.seeded:
            return Effect.RANDOM, None
        if not schema.name.startswith("aten::"):
            return Effect.OPAQUE, None
        name = schema.name.removeprefix("aten::")
    elif getattr(target, "__module__", "") in (
        "torch",
        "torch._C._nn",
        "torch.nn.functional",
    ):
        name = target.__name__
        if node.kwargs.get("inplace", False) is not False:
            return Effect.WRITE, first
        slot: int | None = (
            _inplace_slot(target)
            if target.__module__ == "torch.nn.functional"
            else None
        )
        if slot is not None and _argument(node, "inplace", slot, False) is not False:
            return Effect.WRITE, first
    else:
        return Effect.OPAQUE, None

    out: Any = node.kwargs.get("out")
    if out is not None:
        return _writes([out], ids, destinations)
    if name.endswith("_") and not name.endswith("__"):
        if node.args and isinstance(node.args[0], (list, tuple)):
            return _writes([node.args[0]], ids, destinations)
        return Effect.WRITE, first
    if name in _VIEWS:
        return Effect.PURE, first
    if name in _PURE:
        return Effect.PURE, None
    if name in (
        "item",
        "_local_scalar_dense",
        "tolist",
        "numpy",
        "data_ptr",
        "nonzero",
    ):
        return Effect.HOST, None
    if name in _DROPOUT:
        if (
            _argument(node, "training", 2, True) is False
            or _argument(node, "p", 1, 0.5) == 0
        ):
            return Effect.PURE, first
        return Effect.RANDOM, None
    if name in _RANDOM:
        return Effect.RANDOM, None
    return Effect.OPAQUE, None


def _state(gm: fx.GraphModule, node: fx.Node) -> Any:
    if node.op == "get_attr":
        value: Any = gm
        for part in str(node.target).split("."):
            value = getattr(value, part)
        return value
    return node.meta.get("val")


def capture_fx(gm: fx.GraphModule) -> Region:
    """Snapshot an FX graph without running it or retaining Python objects.

    IDs are FX ordinals, including placeholders and the output instruction.
    Unlike Node.all_input_nodes, inputs retain duplicate use sites.
    """
    ids: dict[fx.Node, int] = {node: i for i, node in enumerate(gm.graph.nodes)}
    instructions: list[Instruction] = []
    outputs: list[int] = []
    storage_ids: dict[Any, int] = {}
    for node, index in ids.items():
        inputs: list[int] = []

        def record(value: fx.Node, uses: list[int] = inputs) -> fx.Node:
            uses.append(ids[value])
            return value

        fx.map_arg((node.args, node.kwargs), record)
        operand: Any = node.kwargs.get("self", node.kwargs.get("input"))
        first: int | None = (
            ids[operand]
            if isinstance(operand, fx.Node)
            else (inputs[0] if inputs else None)
        )
        alias: int | None = None
        effect: Effect = Effect.PURE
        destinations: list[int] = []
        if node.op == "output":
            outputs.extend(inputs)
        elif node.op == "call_module":
            effect, alias = _module(gm.get_submodule(str(node.target)), first)
        elif node.op in ("call_function", "call_method"):
            effect, alias = _call(node, ids, first, destinations)

        value: Any = _state(gm, node)
        metadata: Any = node.meta.get("tensor_meta", value)
        dims: Any = getattr(metadata, "shape", None)
        # Symbolic dimensions must not be specialized by calling int(SymInt).
        shape: tuple[int, ...] | None = (
            tuple(dims)
            if dims is not None and all(type(d) is int for d in dims)
            else None
        )
        dtype: str = str(getattr(metadata, "dtype", "")).removeprefix("torch.")
        storage: int | None = None
        if node.op in ("placeholder", "get_attr") and isinstance(value, torch.Tensor):
            try:
                storage = storage_ids.setdefault(value.untyped_storage(), index)
            except (RuntimeError, NotImplementedError):
                # Sparse/wrapper tensors can be storage-less; preserve object ties.
                storage = storage_ids.setdefault(id(value), index)
        target: str = (
            node.target
            if isinstance(node.target, str)
            else getattr(node.target, "__qualname__", node.name)
        )
        origin: str = node.stack_trace or f"{node.op}:{target}"
        instructions.append(
            Instruction(
                index,
                node.name,
                inputs,
                effect,
                alias,
                storage,
                origin,
                shape,
                dtype,
                destinations,
            )
        )
    return Region(instructions, outputs)
