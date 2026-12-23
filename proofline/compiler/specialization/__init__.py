"""Region-local specialization for editable standalone Python exports."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from .contract import Lowered

if TYPE_CHECKING:
    from torch import nn

    from proofline.hardware.devices import GPU


def lower_regions(
    source: str,
    class_name: str,
    model: nn.Module | None,
    examples: tuple[Any, ...],
    *,
    target: str | GPU,
    backend: str,
    specialize: str,
    dynamic: bool,
    mode: str,
    semantics: str,
    profile: Mapping[str, Any] | None = None,
    dtype: str = "fp32",
) -> Lowered:
    """Replace supported regions, preserving source control flow and the reference path."""
    from .emit import lower

    return lower(
        source,
        class_name,
        model,
        examples,
        target=target,
        backend=backend,
        specialize=specialize,
        dynamic=dynamic,
        mode=mode,
        semantics=semantics,
        profile=profile,
        dtype=dtype,
    )


__all__ = ["Lowered", "lower_regions"]
