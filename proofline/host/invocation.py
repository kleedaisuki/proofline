"""Resolve the one invocation used by tracing, source planning and replay metadata."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import chain
from typing import Literal, cast

import torch
from torch import nn
from torch.utils._pytree import tree_leaves

from proofline.config import Configuration, current_config
from proofline.graph.meta_inputs import TensorInputs
from proofline.hardware.formats import _dtype_key

from .models import InputSpec, TensorSpec, call_inputs, parse_signature
from .targets import Target, resolve_target


@dataclass(frozen=True, slots=True)
class ModelCall:
    target: str | nn.Module
    inputs: TensorInputs
    dtype: str
    from_signature: bool

    @classmethod
    def resolve(
        cls,
        target: str | nn.Module,
        inputs: object,
        dtype: str | None,
        *,
        purpose: Literal["compile", "analysis"] = "compile",
    ) -> ModelCall:
        if isinstance(target, str):
            recipe: Target = resolve_target(
                target, inputs if isinstance(inputs, str) else None
            )
            target = recipe.spec
            if inputs is None:
                inputs = recipe.inputs
        signature: tuple[InputSpec, ...] = (
            parse_signature(inputs) if isinstance(inputs, str) else ()
        )
        precision: str = _precision(target, inputs, signature, dtype, purpose)
        # A tensor materialized from a CLI signature is an example of a
        # shape, not an instruction to turn off input gradients at replay.
        values: TensorInputs = (
            call_inputs(signature, precision)
            if signature
            else cast(TensorInputs, () if inputs is None else inputs)
        )
        return cls(target, values, precision, bool(signature))


def _precision(
    target: str | nn.Module,
    inputs: object,
    signature: tuple[InputSpec, ...],
    dtype: str | None,
    purpose: str,
) -> str:
    """An explicit policy wins; a default must not make live FP32 dispatch miss forever."""
    if dtype is not None:
        return dtype if isinstance(dtype, str) else str(_dtype_key(dtype))
    config: Configuration = current_config()
    default: str = config.effective_settings(purpose)["dtype"]
    if config.has_override(purpose, "dtype") or config.has_override(
        "analysis", "dtype"
    ):
        return default
    if signature:
        for spec in signature:
            if (
                isinstance(spec, TensorSpec)
                and spec.dtype
                and getattr(torch, spec.dtype).is_floating_point
            ):
                return str(_dtype_key(spec.dtype))
    else:
        for tensor in tree_leaves(inputs):
            if isinstance(tensor, torch.Tensor) and tensor.is_floating_point():
                return str(_dtype_key(tensor.dtype))
    if isinstance(target, nn.Module):
        for tensor in chain(target.parameters(), target.buffers()):
            if tensor.is_floating_point():
                return str(_dtype_key(tensor.dtype))
        return str(_dtype_key(torch.get_default_dtype()))
    return default
