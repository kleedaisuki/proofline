"""Structured advice, ordered by estimated savings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from proofline._compat import publish_records


@dataclass(frozen=True)
class GraphPrescription:
    """Single actionable computation-graph optimization ranked by estimated latency savings."""

    rank: int
    category: str
    target: str
    saved_us: float
    share_of_headroom_pct: float
    lossless: bool
    action: str
    details: dict[str, Any]


publish_records("proofline.advisor", GraphPrescription)
