"""Scoped budgets for symbolic queries, fixpoint worklists and floating-point slices."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Mapping

from proofline.config import Catalog


@dataclass(frozen=True)
class AnalysisBudget:
    z3_timeout_ms: int
    reaching_min_steps: int
    reaching_steps_per_block: int
    sync_min_steps: int
    sync_steps_per_block: int
    race_min_steps: int
    race_steps_per_block: int
    fp_slice_instructions: int


def _decode(name: str, row: Mapping[str, Any]) -> AnalysisBudget:
    budget: AnalysisBudget = AnalysisBudget(**row)
    for field in fields(budget):
        value: int = getattr(budget, field.name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"ptx_budgets.{name}.{field.name} must be a positive integer")
    return budget


BUDGETS: Catalog[AnalysisBudget] = Catalog("ptx_budgets", _decode)
