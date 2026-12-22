"""Decode the active counter vocabulary and reconciliation rules once per configuration."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from fractions import Fraction
from math import isfinite
from types import MappingProxyType
from typing import Any, cast

from proofline.config import Catalog
from proofline.config.documents import builtin_rows


@dataclass(frozen=True)
class Thresholds:
    """Compare exact decimals, including when counter display values have been rounded."""

    saturation_pct: Fraction
    dominance_margin_pp: Fraction
    occupancy_tolerance_pp: Fraction
    register_tolerance: int
    vectorized_loads_pct: Fraction
    min_global_loads: int
    sass_recognition_pct: Fraction
    coalescing_pct: Fraction
    sectors_per_request: Fraction
    l2_hit_pct: Fraction

    def vectorized(self, count: int, total: int) -> bool:
        # Keep both operands integral for large counters supplied in pre-parsed evidence.
        return (
            100 * count * self.vectorized_loads_pct.denominator
            >= total * self.vectorized_loads_pct.numerator
        )

    @classmethod
    def from_fields(cls, row: Mapping[str, Any]) -> Thresholds:
        unknown: set[str] = set(row) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown reconciliation thresholds: {sorted(unknown)}")
        decoded: dict[str, Any] = {}
        for field in fields(cls):
            key: str = field.name
            raw: Any = row.get(key)
            if (
                isinstance(raw, bool)
                or not isinstance(raw, (int, float))
                or raw < 0
                or (isinstance(raw, float) and not isfinite(raw))
            ):
                raise ValueError(f"{key} must be a non-negative finite number")
            if key in {"register_tolerance", "min_global_loads"}:
                if int(raw) != raw:
                    raise ValueError(f"{key} must be integral")
                decoded[key] = int(raw)
            else:
                if key.endswith(("_pct", "_pp")) and raw > 100:
                    raise ValueError(f"{key} must be at most 100")
                decoded[key] = Fraction(str(raw))
        return cls(**decoded)


@dataclass(frozen=True)
class ScanBudget:
    """Bound cache discovery independently from per-artifact inspection limits."""

    max_files: int
    max_source_bytes: int
    max_source_files: int
    max_preceding_notes: int
    max_kernel_notes: int
    max_sass_files: int
    max_ptx_audits: int
    max_cubin_disassemblies: int
    max_ptxas_files: int
    cuobjdump_timeout_s: float

    def __post_init__(self) -> None:
        for field in fields(self):
            value: Any = getattr(self, field.name)
            if field.name == "cuobjdump_timeout_s":
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not isfinite(value)
                    or value <= 0
                ):
                    raise ValueError(f"{field.name} must be a positive finite duration")
            elif isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field.name} must be a non-negative integer")


MetricAliases = Mapping[str, str]
TermGroups = Mapping[str, tuple[str, ...]]
PolicyEntry = ScanBudget | Thresholds | MetricAliases | TermGroups


def decode(key: str, row: Mapping[str, Any]) -> PolicyEntry:
    if key == "scan":
        return ScanBudget(**row)
    if key == "thresholds":
        return Thresholds.from_fields(row)
    if key not in {"metrics", "stalls", "bindings"}:
        raise ValueError(f"Unknown reconciliation rule group {key!r}")
    if key in {"metrics", "bindings"}:
        # Aliases are editable; new quantities and categories require new interpretation rules.
        unknown: set[str] = set(row) - builtin_rows("reconciliation")[key].keys()
        if unknown:
            raise ValueError(f"Unknown {key} slots: {sorted(unknown)}")
    reverse: dict[str, str] = {}
    patterns: dict[str, tuple[str, ...]] = {}
    for slot, terms in row.items():
        if not isinstance(terms, (list, tuple)) or not all(
            isinstance(t, str) and t.strip() for t in terms
        ):
            raise ValueError(f"{key}.{slot} requires an array of non-empty aliases")
        patterns[slot] = tuple(t.strip().lower() for t in terms)
        for alias in patterns[slot]:
            previous: str = reverse.setdefault(alias, slot)
            if previous != slot:
                raise ValueError(
                    f"Conflicting {key} alias {alias!r} maps to both {previous} and {slot}"
                )
    return MappingProxyType(reverse) if key == "metrics" else MappingProxyType(patterns)


RECONCILIATION: Catalog[PolicyEntry] = Catalog("reconciliation", decode)


def active_thresholds() -> Thresholds:
    return cast(Thresholds, RECONCILIATION["thresholds"])


@dataclass(frozen=True)
class Vocabulary:
    """Resolve once per CSV; never conflate malformed policy with malformed data."""

    aliases: MetricAliases
    stalls: TermGroups

    @classmethod
    def active(cls) -> Vocabulary:
        return cls(
            cast(MetricAliases, RECONCILIATION["metrics"]),
            cast(TermGroups, RECONCILIATION["stalls"]),
        )

    def classify(self, metric_name: str) -> str | None:
        low: str = metric_name.strip().lower()
        slot: str | None = self.aliases.get(low)
        if slot is not None:
            return slot
        for stall_key, pats in self.stalls.items():
            if any(p in low for p in pats):
                if "per_issue_active" in low or "per_instruction" in low:
                    return f"stall_cpi:{stall_key}"
                if "per_warp_active" in low or low.startswith("stall "):
                    return f"stall_pct:{stall_key}"
        return None


def scan_budget() -> ScanBudget:
    return cast(ScanBudget, RECONCILIATION["scan"])


def binding_categories() -> TermGroups:
    return cast(TermGroups, RECONCILIATION["bindings"])
