"""Standalone functions inserted selectively into Python source artifacts."""

from typing import Any as _pl_Any

import torch as _pl_torch

from proofline.compiler.specialization._dispatch import _pl_execution_mode, _pl_plain


def _pl_tensor(x: _pl_Any) -> bool:
    return (
        type(x) in (_pl_torch.Tensor, _pl_torch.nn.Parameter)
        and x.layout == _pl_torch.strided
        and not x.is_nested
    )


def _pl_cse_input(x: _pl_Any) -> bool:
    return (
        not _pl_execution_mode()
        and _pl_tensor(x)
        and not (_pl_torch.is_grad_enabled() and x.requires_grad)
    )


def _pl_chain(shapes: tuple[tuple[int, int], ...], *operands: _pl_Any) -> bool:
    return not _pl_execution_mode() and all(
        _pl_tensor(value)
        and value.is_floating_point()
        and value.shape == shape
        and value.dtype == operands[0].dtype
        and value.device == operands[0].device
        for shape, value in zip(shapes, operands)
    )


def _pl_can_pack(
    x: _pl_Any, shape: tuple[int, ...], widths: tuple[int, ...], *layers: _pl_Any
) -> bool:
    return (
        not _pl_execution_mode()
        and _pl_tensor(x)
        and x.shape == shape
        and x.is_floating_point()
        and all(
            _pl_plain(layer, _pl_torch.nn.Linear)
            and _pl_tensor(layer.weight)
            and layer.weight.shape == (width, x.shape[-1])
            and layer.weight.dtype == x.dtype
            and layer.weight.device == x.device
            and (
                layer.bias is None
                or (
                    _pl_tensor(layer.bias)
                    and layer.bias.dtype == x.dtype
                    and layer.bias.device == x.device
                    and layer.bias.shape == (width,)
                )
            )
            for width, layer in zip(widths, layers)
        )
    )


def _pl_project(
    x: _pl_torch.Tensor, layers: tuple[_pl_torch.nn.Linear, ...], copy_outputs: bool
) -> tuple[_pl_torch.Tensor, ...]:
    # The checkpoint's parameters remain the sole source of truth. Cat also
    # routes gradients to the original optimizer slots, including tied weights.
    weight: _pl_torch.Tensor = _pl_torch.cat([layer.weight for layer in layers])
    widths: list[int] = [layer.weight.shape[0] for layer in layers]
    bias: _pl_torch.Tensor | None = None
    if any(layer.bias is not None for layer in layers):
        bias = _pl_torch.cat(
            [
                layer.bias if layer.bias is not None else x.new_zeros(width)
                for layer, width in zip(layers, widths)
            ]
        )
    packed: _pl_torch.Tensor = _pl_torch.nn.functional.linear(x, weight, bias)
    outputs: tuple[_pl_torch.Tensor, ...] = _pl_torch.split(packed, widths, -1)
    if copy_outputs:
        return tuple(
            out.clone(memory_format=_pl_torch.contiguous_format) for out in outputs
        )
    return outputs


def _pl_can_fold(x: _pl_Any, layer: _pl_Any, norm: _pl_Any) -> bool:
    if _pl_execution_mode() or _pl_torch.is_grad_enabled() or not _pl_tensor(x):
        return False
    nn: _pl_Any = _pl_torch.nn
    dimensions: dict[type, tuple[type, int]] = {
        nn.Linear: (nn.BatchNorm1d, 2),
        nn.Conv1d: (nn.BatchNorm1d, 3),
        nn.Conv2d: (nn.BatchNorm2d, 4),
        nn.Conv3d: (nn.BatchNorm3d, 5),
    }
    if type(layer) not in dimensions:
        return False
    bn, rank = dimensions[type(layer)]
    return (
        _pl_plain(layer, type(layer))
        and _pl_plain(norm, bn)
        and not layer.training
        and not norm.training
        and norm.track_running_stats
        and x.ndim == rank
        and norm.running_mean is not None
        and norm.running_var is not None
        and layer.weight.shape[0] == norm.num_features
        and all(
            _pl_tensor(t) and t.dtype == x.dtype and t.device == x.device
            for t in (
                layer.weight,
                layer.bias,
                norm.running_mean,
                norm.running_var,
                norm.weight,
                norm.bias,
            )
            if t is not None
        )
    )


def _pl_fold(
    x: _pl_torch.Tensor,
    layer: _pl_torch.nn.Linear
    | _pl_torch.nn.Conv1d
    | _pl_torch.nn.Conv2d
    | _pl_torch.nn.Conv3d,
    norm: _pl_torch.nn.BatchNorm1d
    | _pl_torch.nn.BatchNorm2d
    | _pl_torch.nn.BatchNorm3d,
) -> _pl_torch.Tensor:
    # Fold the live affine transform, including state loaded after import.
    nn: _pl_Any = _pl_torch.nn
    weight, bias = nn.utils.fusion.fuse_conv_bn_weights(
        layer.weight,
        layer.bias,
        norm.running_mean,
        norm.running_var,
        norm.eps,
        norm.weight,
        norm.bias,
    )
    result: _pl_torch.Tensor
    if isinstance(layer, _pl_torch.nn.Linear):
        result = _pl_torch.nn.functional.linear(x, weight, bias)
    else:
        result = layer._conv_forward(x, weight, bias)
    return result


def _pl_attention_domain(q: _pl_Any, k: _pl_Any, v: _pl_Any) -> bool:
    return (
        not _pl_execution_mode()
        and all(_pl_tensor(t) and t.ndim >= 3 for t in (q, k, v))
        and q.is_floating_point()
        and q.dtype == k.dtype == v.dtype
        and q.device == k.device == v.device
        and q.shape[-1] > 0
        and q.shape[:-2] == k.shape[:-2] == v.shape[:-2]
        and q.shape[-1] == k.shape[-1]
        and k.shape[-2] == v.shape[-2]
        and hasattr(_pl_torch.nn.functional, "scaled_dot_product_attention")
    )
