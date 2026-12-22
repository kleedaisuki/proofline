"""Leading microbatch extraction for shape, positional and keyword input specs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def infer_leading_batch(input_spec: Any) -> int:
    import torch

    if torch.is_tensor(input_spec) and input_spec.dim() >= 1:
        return max(1, int(input_spec.shape[0]))
    if isinstance(input_spec, Mapping) and input_spec:
        return infer_leading_batch(next(iter(input_spec.values())))
    if isinstance(input_spec, (tuple, list)) and input_spec:
        if all(isinstance(x, int) and not isinstance(x, bool) for x in input_spec):
            return max(1, int(input_spec[0]))
        return infer_leading_batch(input_spec[0])
    return 1
