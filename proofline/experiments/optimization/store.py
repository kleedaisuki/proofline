"""Mutable experiment checkpoint. Identity traversal excludes these control-plane objects."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Mapping

from proofline.experiments.optimization.residuals import OnlineResidualCalibrator
from proofline.experiments.optimization.runtime import (
    _atomic_write_json,
    _gpu_from_serialized_dict,
    _resolve_gpu_device,
)
from proofline.hardware.devices import GPU


class SessionStore:
    def __init__(self, state_path: str | Path, state: dict[str, Any]) -> None:
        self.state_path = Path(state_path).resolve()
        self.state = state

    def _save(self) -> None:
        self.state["updated_at_epoch_s"] = round(time.time(), 3)
        _atomic_write_json(self.state_path, self.state)

    def _gpu(self, gpu_override: GPU | str | Path | None = None) -> GPU:
        if gpu_override is not None:
            return _resolve_gpu_device(gpu_override)
        cfg = self.state.get("config") or {}
        prof = cfg.get("gpu_profile")
        if not isinstance(prof, Mapping):
            raise ValueError("Corrupted OptimizationSession state: missing persisted config.gpu_profile")
        rebuilt = _gpu_from_serialized_dict(prof)
        if rebuilt is None:
            raise ValueError("Corrupted OptimizationSession state: unparseable persisted config.gpu_profile")
        return rebuilt

    def _calibrator(self) -> OnlineResidualCalibrator:
        return OnlineResidualCalibrator.from_dict(self.state.get("calibrator"))
