"""Translate candidate identities and memory domains to native point indices."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from proofline._native import calibration
from proofline._utils import opt_finite_nonneg


def classify_candidates(
    items: Sequence[Mapping[str, Any]],
    *,
    lat_key: str = "calibrated_latency_us",
    mem_key: str = "est_mem_mb",
) -> tuple[set[str], set[str]]:
    """Certify both sides of the frontier; indeterminate candidates stay eligible."""
    labels: list[str] = []
    domains: dict[str, int] = {}
    points: list[tuple[int, float, float | None]] = []
    for item in items:
        latency: float | None = opt_finite_nonneg(item.get(lat_key))
        if latency is None or latency <= 0.0:
            continue
        domain: str = str(item.get("mem_domain") or "default")
        index: int = domains.setdefault(domain, len(domains))
        labels.append(str(item["id"]))
        points.append((index, latency, opt_finite_nonneg(item.get(mem_key))))
    optimal: list[int]
    dominated: list[int]
    optimal, dominated = calibration.classify(points)
    return {labels[i] for i in optimal}, {labels[i] for i in dominated}


def _pareto_nondominated_ids(
    items: Sequence[Mapping[str, Any]],
    *,
    lat_key: str = "calibrated_latency_us",
    mem_key: str = "est_mem_mb",
) -> set[str]:
    return classify_candidates(items, lat_key=lat_key, mem_key=mem_key)[0]


def _pareto_provably_dominated_ids(
    items: Sequence[Mapping[str, Any]],
    *,
    lat_key: str = "calibrated_latency_us",
    mem_key: str = "est_mem_mb",
) -> set[str]:
    return classify_candidates(items, lat_key=lat_key, mem_key=mem_key)[1]
