"""Execution scope shared by graph evaluation and proof consumers."""

from __future__ import annotations

from enum import Enum


class Phase(str, Enum):
    FORWARD = "forward"
    TRAIN_STORE = "train_store"
    TRAIN_REMAT = "train_remat"

    @classmethod
    def parse(cls, value: str | Phase) -> Phase:
        """Normalize legacy spellings at the boundary, before choosing any costs."""
        if isinstance(value, cls):
            return value
        token: str = str(value).strip().lower()
        if token == "fwd":
            return cls.FORWARD
        if token in {"train", "both"}:
            return cls.TRAIN_STORE
        try:
            return cls(token)
        except ValueError as exc:
            raise ValueError(
                f"Unknown DAG phase {value!r}; expected forward, train_store or train_remat"
            ) from exc
