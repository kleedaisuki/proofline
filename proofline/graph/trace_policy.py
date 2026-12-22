"""Assumptions for data-dependent shapes and Python control flow, scoped to a trace."""

from __future__ import annotations

import math
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field

from proofline._compat import publish_records
from proofline.config import current_config, settings


@dataclass(frozen=True)
class DynamicTracePolicy:
    """Selection fraction and scalar proxy used when a tensor has no data."""

    nonzero_ratio: float = field(
        default_factory=lambda: settings("trace")["nonzero_ratio"]
    )
    scalar_default: int | float | bool = field(
        default_factory=lambda: settings("trace")["scalar_default"]
    )

    def __post_init__(self) -> None:
        ratio: float = float(self.nonzero_ratio)
        if not math.isfinite(ratio):
            raise ValueError("trace.nonzero_ratio must be finite")
        # Preserve the public context manager's saturation semantics at both ends.
        object.__setattr__(self, "nonzero_ratio", min(1.0, max(0.0, ratio)))
        value: int | float | bool = self.scalar_default
        if not isinstance(value, (int, float)) or (
            isinstance(value, float) and not math.isfinite(value)
        ):
            raise ValueError("trace.scalar_default must be a finite number or boolean")

    def selected_count(self, elements: int) -> int:
        """A nonzero selectivity retains at least one entry on nonempty inputs."""
        if elements == 0 or self.nonzero_ratio == 0:
            return 0
        return max(1, round(self.nonzero_ratio * elements))


_override: ContextVar[DynamicTracePolicy | None] = ContextVar(
    "proofline_dynamic_policy", default=None
)


def get_dynamic_trace_policy() -> DynamicTracePolicy:
    return _override.get() or current_config().memoize(DynamicTracePolicy)


@contextmanager
def dynamic_trace_context(
    nonzero_ratio: float | None = None,
    scalar_default: float | bool | None = None,
) -> Generator[DynamicTracePolicy, None, None]:
    """Override only the supplied assumptions and restore the outer scope on exit."""
    base: DynamicTracePolicy = get_dynamic_trace_policy()
    policy: DynamicTracePolicy = DynamicTracePolicy(
        base.nonzero_ratio if nonzero_ratio is None else nonzero_ratio,
        base.scalar_default if scalar_default is None else scalar_default,
    )
    token: Token[DynamicTracePolicy | None] = _override.set(policy)
    try:
        yield policy
    finally:
        _override.reset(token)


publish_records("proofline.custom_ops", DynamicTracePolicy)
