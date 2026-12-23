"""Probe selection and attribution policy. Tensor arithmetic is policy-free."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Mapping

from proofline.config import Catalog


@dataclass(frozen=True, slots=True)
class DiagnosisPolicy:
    max_module_probes: int
    causal_probes: int
    causal_reduction_pct: float
    tf32_ops: frozenset[str]


def validate_budgets(max_module_probes: int, causal_probes: int) -> None:
    if type(max_module_probes) is not int or not 1 <= max_module_probes <= 512:
        raise ValueError("max_module_probes must be an integer in [1, 512]")
    if type(causal_probes) is not int or not 0 <= causal_probes <= 20:
        raise ValueError("causal_probes must be an integer in [0, 20]")


def decode(name: str, row: Mapping[str, Any]) -> DiagnosisPolicy:
    unknown: set[str] = set(row) - {field.name for field in fields(DiagnosisPolicy)}
    if unknown:
        raise ValueError(f"{name}: unknown diagnosis options {sorted(unknown)}")
    validate_budgets(row["max_module_probes"], row["causal_probes"])
    reduction: float = row["causal_reduction_pct"]
    if type(reduction) not in (int, float) or not 0 < reduction <= 100:
        raise ValueError("causal_reduction_pct must be in (0, 100]")
    ops: tuple[str, ...] = row["tf32_ops"]
    if not isinstance(ops, (tuple, list)) or not all(isinstance(op, str) and op.strip() for op in ops):
        raise ValueError("tf32_ops must be a list of operator names")
    return DiagnosisPolicy(
        max_module_probes=row["max_module_probes"],
        causal_probes=row["causal_probes"],
        causal_reduction_pct=float(reduction),
        tf32_ops=frozenset(op.strip().lower() for op in ops),
    )


POLICIES: Catalog[DiagnosisPolicy] = Catalog("error_localization", decode)


def policy() -> DiagnosisPolicy:
    return POLICIES["diagnosis"]
