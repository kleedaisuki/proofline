"""Translate durable AutoOpt rows to a native snapshot and keyed worker observations."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from proofline._native import tuning
from proofline._utils import strict_bool, strict_float
from proofline.compiler.tuning.calibration import MultiFactorCalibrator
from proofline.compiler.tuning.features import _extract_physical_features


def _digest(value: object) -> str:
    payload: str = json.dumps(
        value, allow_nan=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def key_fields(key: tuning.TrialKey) -> dict[str, str]:
    return {
        "session_id": key.session_id,
        "candidate_id": key.candidate_id,
        "revision": key.revision,
    }


def _key(row: Mapping[str, Any]) -> tuning.TrialKey:
    key: Any = row.get("trial_key")
    if not isinstance(key, Mapping) or any(
        not isinstance(key.get(k), str) or not key[k]
        for k in ("session_id", "candidate_id", "revision")
    ):
        raise ValueError(
            "trial_key requires session_id, candidate_id and revision from the proposal"
        )
    if row.get("candidate_id", key["candidate_id"]) != key["candidate_id"]:
        raise ValueError("candidate_id conflicts with trial_key")
    return tuning.TrialKey(key["session_id"], key["candidate_id"], key["revision"])


@dataclass(frozen=True, slots=True)
class Measurement:
    key: tuning.TrialKey
    measured_us: float
    parity_passed: bool
    max_abs_diff: float | None
    evidence: dict[str, Any]

    @classmethod
    def read(cls, row: Mapping[str, Any]) -> Measurement:
        if not isinstance(row, Mapping):
            raise TypeError("Expected a mapping per observation")
        key: tuning.TrialKey = _key(row)
        measured: float = strict_float(
            row.get("measured_us"), "measured_us", min_val=0.0, exclusive_min=True
        )
        passed: bool = strict_bool(row.get("parity_passed"), "parity_passed")
        diff: Any = row.get("max_abs_diff")
        if diff is not None:
            diff = strict_float(diff, "max_abs_diff", min_val=0.0)
        evidence: dict[str, Any] = {}
        for name in (
            "ptx_source",
            "ptxas_log",
            "sass_dump",
            "ncu_csv",
            "error_report",
            "bench_report",
        ):
            field: Any = row.get(name)
            if field is None:
                continue
            if name in ("error_report", "bench_report"):
                if not isinstance(field, Mapping):
                    raise ValueError(f"{name} must be a mapping")
                field = dict(field)
            elif not isinstance(field, str):
                raise ValueError(f"{name} must be a string")
            evidence[name] = field
        return cls(key, measured, passed, diff, evidence)

    def identity(self) -> str:
        return _digest((self.parity_passed, self.max_abs_diff, self.evidence))


class _Catalog:
    """Bind the identity of emitted code and configuration, independently of timing estimates."""

    def __init__(self, state: dict[str, Any]) -> None:
        self.session_id: str = state["session_id"]
        self.domain: str = _digest(
            (state["spec"], state.get("gpu_dict", state["gpu"]), state["dtype"])
        )
        self.keys: dict[str, tuning.TrialKey] = {}

    def bind(
        self, row: Mapping[str, Any], prior: Mapping[str, Any] | None = None
    ) -> tuning.Candidate:
        cid: str = row["candidate_id"]
        previous: Mapping[str, Any] = prior or {}
        estimate: float = float(
            previous.get("predicted_wall_us", row["predicted_wall_us"])
        )
        features: tuple[float, float, float, float] | None = _extract_physical_features(
            previous
        ) or _extract_physical_features(row)
        revision: str = _digest(
            (self.domain, row.get("backend"), row.get("config"), row.get("code"))
        )
        self.keys[cid] = tuning.TrialKey(self.session_id, cid, revision)
        return tuning.Candidate(cid, revision, estimate, features)


class Pending(_Catalog):
    """Read only the ranked work queue and the committed forecast on proposal."""

    def __init__(self, state: dict[str, Any]) -> None:
        super().__init__(state)
        report: dict[str, Any] = state["calibration"]
        factors: list[float] | None = None
        if report.get("model_type") == "multi_factor_4" and isinstance(
            report.get("factors"), Mapping
        ):
            factors = [
                report["factors"].get(name, 1.0)
                for name in MultiFactorCalibrator.FACTOR_NAMES
            ]
        self.forecast: tuning.Forecast = tuning.Forecast(
            report.get("scale_factor", 1.0), factors
        )
        self.window: tuning.ProposalWindow = tuning.ProposalWindow(
            self.session_id,
            state["round"],
            state["max_rounds"],
            state["stop_status"] == "CONTINUE",
            state.get("best_candidate_id") is not None,
            self.forecast,
        )
        self.candidates: list[tuning.Candidate] = [
            self.bind(row)
            for row in state["candidates"].values()
            if row.get("status") == "pending"
        ]

    def rank(self, size: int, preview: bool) -> tuning.Batch:
        return self.window.rank(self.candidates, size, preview)


class Snapshot(_Catalog):
    """Restore the native decision ledger before accepting a new worker batch."""

    def __init__(self, state: dict[str, Any]) -> None:
        super().__init__(state)
        self.recorded: dict[str, dict[str, Any]] = {
            t["candidate_id"]: t for t in state["trials"]
        }
        candidates: list[tuning.Candidate] = [
            self.bind(row, self.recorded.get(row["candidate_id"]))
            for row in state["candidates"].values()
        ]
        observations: list[tuning.Observation] = [
            tuning.Observation(
                _key(row) if "trial_key" in row else self.keys[row["candidate_id"]],
                float(row["measured_us"]),
                row["parity_passed"],
                bool(row.get("ptx_blocked", False)),
                row.get("evidence_id", ""),
            )
            for row in state["trials"]
        ]
        self.session: tuning.TuningSession = tuning.TuningSession(
            self.session_id,
            state["model_floor_us"],
            state["target_efficiency"],
            state["max_rounds"],
            state["patience"],
            MultiFactorCalibrator()._options(),
            candidates,
            observations,
        )


def calibration_report(fit: tuning.Calibration) -> dict[str, Any]:
    model: str = (
        "multi_factor_4"
        if fit.use_physical
        else ("scalar_median" if fit.ratios else "uncalibrated")
    )
    return {
        "model_type": model,
        "ratios": fit.ratios,
        "scale_factor": fit.scale,
        "factors": dict(
            zip(MultiFactorCalibrator.FACTOR_NAMES, fit.factors, strict=True)
        ),
        "loo_mape_pct": fit.physical_error_pct
        if fit.use_physical
        else fit.scalar_error_pct,
        "loo_mape_4factor_pct": fit.physical_error_pct,
        "loo_mape_scalar_pct": fit.scalar_error_pct,
    }
