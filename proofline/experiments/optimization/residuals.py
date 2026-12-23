"""Portable observations and report formatting for the native residual model."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from proofline._compat import publish_records
from proofline._native import calibration, residual
from proofline.config import load_config
from proofline.experiments.optimization.policy import RESIDUALS, ResidualPolicy
from proofline.experiments.optimization.runtime import (
    _atomic_write_json,
    _finite_nonneg,
    _finite_pos,
    _normalize_bound_label,
    _sanitize_json,
)
from proofline.hardware.profiles import decode_profile


def _legacy_policy() -> Mapping[str, Any]:
    # v2.1 sessions predate policy snapshots. Resolve shipped defaults, even
    # when the active project overrides the policy.
    return load_config(discover=False).catalog("residuals")["online"]


class OnlineResidualCalibrator:
    """Online residual calibrator mapping zero-GPU predicted latency to measured latency.

    Samples are finite positive prediction/measurement pairs. The native
    service compares a median-ratio fit (at least two pairs) and an affine
    fit (at least three), requiring a strict leave-one-out MAPE improvement.
    The winning fit must also improve in-sample MAPE. Otherwise the identity
    is retained. Predictions outside the observed range are extrapolations.
    """

    def __init__(
        self,
        samples: Sequence[Mapping[str, Any]] | None = None,
        *,
        policy: ResidualPolicy | str = "online",
    ) -> None:
        self._policy: ResidualPolicy = (
            RESIDUALS[policy] if isinstance(policy, str) else policy
        )
        self._samples: list[dict[str, Any]] = []
        self._cached_fit: residual.ResidualModel | None = None
        if samples:
            for s in samples:
                if isinstance(s, Mapping):
                    self._append_sample_raw(
                        predicted_us=s.get("predicted_us"),
                        measured_us=s.get("measured_us"),
                        candidate_id=str(s.get("candidate_id") or ""),
                        bound=str(s.get("bound") or "unknown"),
                    )

    def _append_sample_raw(
        self,
        *,
        predicted_us: Any,
        measured_us: Any,
        candidate_id: str = "",
        bound: str = "unknown",
    ) -> None:
        p: float = _finite_pos(predicted_us, "predicted_us")
        m: float = _finite_pos(measured_us, "measured_us")
        raw_ratio: float = m / p
        rec: dict[str, Any] = {
            "candidate_id": str(candidate_id),
            "predicted_us": p,
            "measured_us": m,
            "ratio": raw_ratio if math.isfinite(raw_ratio) else None,
            "bound": _normalize_bound_label(bound),
        }
        self._samples.append(rec)
        self._cached_fit = None

    def add_sample(
        self,
        *,
        predicted_us: Any,
        measured_us: Any,
        candidate_id: str = "",
        bound: str = "unknown",
    ) -> dict[str, Any]:
        self._append_sample_raw(
            predicted_us=predicted_us,
            measured_us=measured_us,
            candidate_id=candidate_id,
            bound=bound,
        )
        return self.summary()

    @property
    def n_samples(self) -> int:
        return len(self._samples)

    def __getstate__(self) -> dict[str, Any]:
        # Derived native state has process-local identity. Store the same
        # empty cache accepted by Python-only readers during a rollback.
        return {**vars(self), "_cached_fit": None}

    def __setstate__(self, state: dict[str, Any]) -> None:
        vars(self).update(state)
        if "_policy" not in state:
            self._policy = ResidualPolicy(**_legacy_policy())
        self._cached_fit = None

    def _model(self) -> residual.ResidualModel:
        cached: residual.ResidualModel | None = self._cached_fit
        if cached is not None and cached.sample_count == self.n_samples:
            return cached
        pairs: list[tuple[float, float]] = [
            (s["predicted_us"], s["measured_us"]) for s in self._samples
        ]
        policy: ResidualPolicy = self._policy
        model: residual.ResidualModel = residual.fit_residual(
            pairs,
            policy.scale_min,
            policy.scale_max,
            policy.affine_min,
            policy.affine_max,
            policy.min_fit_gain_pct,
            policy.min_loo_gain_pct,
        )
        self._cached_fit = model
        return model

    def fit_parameters(self) -> dict[str, Any]:
        model: residual.ResidualModel = self._model()
        fit: calibration.Fit = model.fit
        mode: str = model.mode
        improved: bool = mode != "identity"
        observed: tuple[float, float] | None = model.predicted_range_us
        return {
            "status": "uncalibrated"
            if model.sample_count < 2
            else ("calibrated" if improved else "identity_kept"),
            "mode": mode,
            "n_samples": model.sample_count,
            "alpha": fit.scale,
            "beta_us": fit.offset,
            "raw_mape_pct": round(model.raw_mape, 3),
            "calibrated_mape_pct": round(fit.train_mape, 3),
            "loo_mape_pct": round(fit.loo_mape, 3),
            "observed_predicted_range_us": (
                [round(x, 6) for x in observed] if observed else None
            ),
            "improved": improved,
        }

    def predict_us(self, raw_predicted_us: float) -> float:
        p: float = _finite_nonneg(raw_predicted_us, "raw_predicted_us")
        return self._model().predict_us(p)

    def summary(self) -> dict[str, Any]:
        fit: dict[str, Any] = self.fit_parameters()
        fit["samples"] = [dict(s) for s in self._samples]
        return fit

    def to_dict(self) -> dict[str, Any]:

        return {**self.summary(), "policy": dataclasses.asdict(self._policy)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> OnlineResidualCalibrator:
        if not isinstance(data, Mapping):
            return cls()
        raw_samples: Any = data.get("samples")
        saved_policy: Any = data.get("policy")
        if saved_policy is None:
            saved_policy = _legacy_policy()
        if not isinstance(saved_policy, Mapping):
            raise ValueError("calibrator.policy must be a mapping")  # noqa: TRY004 - saved session protocol
        return cls(
            raw_samples if isinstance(raw_samples, list) else None,
            policy=ResidualPolicy(**saved_policy),
        )


def calibrate_for_autoloop(
    *,
    device: str | None = None,
    out_path: str | Path | None = None,
    gemm_n: int | None = None,
) -> dict[str, Any]:
    """Run hardware microbenchmark calibration via `measure_machine.measure` and return a ready GPU profile."""
    from proofline.hardware.measure_machine import measure as _measure_hw

    raw_prof = _measure_hw(dev=device, n=gemm_n)
    for req_k in ("F", "BW", "t", "tau_eager", "tau_graph"):
        _finite_pos(raw_prof.get(req_k), f"measured.{req_k}")
    measured: dict[str, Any] = _sanitize_json(raw_prof)
    gpu_obj, a0, _ = decode_profile(measured, source="hardware measurement")
    saved_path: str | None = None
    if out_path is not None:
        p: Path = Path(out_path)
        _atomic_write_json(p, measured)
        saved_path = str(p)
    return {
        "ok": True,
        "profile_path": saved_path,
        "gpu": gpu_obj,
        "a0": a0,
        "measured_profile": measured,
    }


publish_records("proofline.autoloop", OnlineResidualCalibrator)
