"""Policy, sample ownership and selection over native cross-validation scores."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from proofline._compat import publish_records
from proofline._native import calibration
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


class OnlineResidualCalibrator:
    """Online residual calibrator mapping zero-GPU predicted latency to measured latency.

    Strict anti-self-deception guarantees (on observed calibration samples):
    - Accepts ONLY verified finite positive `(predicted_us, measured_us)` samples.
    - Leaves predictions untouched (`alpha=1.0, beta_us=0.0`) with `< 2` samples.
    - Evaluates leave-one-out (LOO) MAPE for both affine `(alpha, beta)` and
      median-ratio `(alpha, 0)` fits; automatically falls back to median-ratio
      or identity unless BOTH aggregate in-sample and LOO MAPE on the observed
      samples strictly improve over raw predictions.
    - Note: LOO gating bounds observed-sample aggregate MAPE only; like any
      global linear/scale fit, `predict_us` extrapolates outside
      `observed_predicted_range_us` and cannot guarantee per-point accuracy on
      out-of-distribution workloads.
    """

    def __init__(
        self,
        samples: Sequence[Mapping[str, Any]] | None = None,
        *,
        policy: ResidualPolicy | str = "online",
    ) -> None:
        self._policy: ResidualPolicy = RESIDUALS[policy] if isinstance(policy, str) else policy
        self._samples: list[dict[str, Any]] = []
        self._cached_fit: dict[str, Any] | None = None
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
        p = _finite_pos(predicted_us, "predicted_us")
        m = _finite_pos(measured_us, "measured_us")
        raw_ratio = m / p
        rec = {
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

    @staticmethod
    def _clone_fit_dict(d: Mapping[str, Any]) -> dict[str, Any]:
        out = dict(d)
        rng = out.get("observed_predicted_range_us")
        if isinstance(rng, list):
            out["observed_predicted_range_us"] = list(rng)
        return out

    def fit_parameters(self) -> dict[str, Any]:
        if self._cached_fit is not None:
            return self._clone_fit_dict(self._cached_fit)

        pairs: list[tuple[float, float]] = [
            (s["predicted_us"], s["measured_us"]) for s in self._samples
        ]
        n: int = len(pairs)
        policy: ResidualPolicy = self._policy
        scores: calibration.Scores = calibration.cross_validate(
            pairs,
            policy.scale_min,
            policy.scale_max,
            policy.affine_min,
            policy.affine_max,
        )
        raw_mape: float = scores.raw_mape
        best_mode: str = "identity"
        best_loo: float = raw_mape
        best: calibration.Fit | None = None
        # The selection rule belongs to the application. Under the persisted
        # contract a failed in-sample check reverts to identity, not runner-up.
        for mode, fit, required in (
            ("median_scale", scores.median, 2),
            ("affine", scores.affine, 3),
        ):
            if n >= required and fit.loo_mape + policy.min_loo_gain_pct < best_loo:
                best_mode, best_loo, best = mode, fit.loo_mape, fit
        if best is not None and (
            (best.scale == 1.0 and best.offset == 0.0)
            or best.train_mape + policy.min_fit_gain_pct >= raw_mape
        ):
            best_mode, best_loo, best = "identity", raw_mape, None

        obs_pred_range: list[float] | None = (
            [round(min(pairs)[0], 6), round(max(pairs)[0], 6)] if pairs else None
        )
        res: dict[str, Any] = {
            "status": "uncalibrated" if n < 2 else ("calibrated" if best else "identity_kept"),
            "mode": best_mode,
            "n_samples": n,
            "alpha": best.scale if best else 1.0,
            "beta_us": best.offset if best else 0.0,
            "raw_mape_pct": round(raw_mape, 3),
            "calibrated_mape_pct": round(best.train_mape if best else raw_mape, 3),
            "loo_mape_pct": round(best_loo, 3),
            "observed_predicted_range_us": obs_pred_range,
            "improved": best is not None,
        }
        self._cached_fit = res
        return self._clone_fit_dict(res)

    def predict_us(self, raw_predicted_us: float) -> float:
        p = _finite_nonneg(raw_predicted_us, "raw_predicted_us")
        fit = self.fit_parameters()
        if fit["mode"] == "identity":
            return p
        if p == 0.0 and fit["mode"] != "affine":
            return 0.0
        out = float(fit["alpha"]) * p + float(fit["beta_us"])
        if not math.isfinite(out):
            out = 1e308
        return max(0.0, out)

    def summary(self) -> dict[str, Any]:
        fit = self.fit_parameters()
        fit["samples"] = [dict(s) for s in self._samples]
        return fit

    def to_dict(self) -> dict[str, Any]:

        return {**self.summary(), "policy": dataclasses.asdict(self._policy)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "OnlineResidualCalibrator":
        if not isinstance(data, Mapping):
            return cls()
        raw_samples: Any = data.get("samples")
        saved_policy: Any = data.get("policy")
        if saved_policy is None:
            # v2.1 sessions predate policy snapshots. Keep the historical
            # bounds even if today's project overrides the online policy.
            saved_policy = load_config(discover=False).catalog("residuals")["online"]
        if not isinstance(saved_policy, Mapping):
            raise ValueError("calibrator.policy must be a mapping")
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
