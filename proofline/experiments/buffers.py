"""Borrow PEP 3118 float64 buffers for the lifetime of a native call."""

from __future__ import annotations

import array

import torch


def _double_buffer(flat: torch.Tensor) -> memoryview:
    """Expose flattened native doubles; NumPy is an optional zero-copy bridge."""
    flat = flat.resolve_neg().resolve_conj()
    data: torch.Tensor = torch.view_as_real(flat) if flat.is_complex() else flat
    values: torch.Tensor = data.reshape(-1).contiguous()
    # torch.frombuffer permits odd byte offsets. A contiguous view then still
    # requires aligned storage before C++ may legally read it through double*.
    if values.data_ptr() % values.element_size():
        values = values.clone()
    try:
        return memoryview(values.numpy())
    except (RuntimeError, ImportError):
        return memoryview(array.array("d", values.tolist()))
