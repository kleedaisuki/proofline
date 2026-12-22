"""Calibration for op_autoopt."""

from __future__ import annotations

import math
import statistics
from typing import Any, Mapping, Sequence

from proofline._compat import publish_records
from proofline._native import launch
from proofline._utils import strict_float as _strict_float
from proofline._utils import strict_int as _strict_int
from proofline.compiler.forge.policy import TUNING
from proofline.compiler.tuning.features import _extract_physical_features


class MultiFactorCalibrator:
    """Native 4-factor physical latency calibrator (zero NumPy).

    Fits bounded non-negative multipliers `(a_compute, a_memory, a_l2, a_launch)` via
    regularized coordinate descent minimizing relative squared error with shrinkage toward `(1, 1, 1, 1)`:

        hat_T = max(a_compute * t_compute, a_memory * t_memory + a_l2 * t_l2) + a_launch * t_launch
    """

    FACTOR_NAMES: tuple[str, ...] = ("a_compute", "a_memory", "a_l2", "a_launch")

    def __init__(
        self,
        *,
        reg_lambda: float | None = None,
        bounds: tuple[float, float] | None = None,
        max_iters: int | None = None,
        tol: float | None = None,
        factors: Mapping[str, float] | Sequence[float] | None = None,
    ) -> None:
        policy = TUNING["default"]
        if reg_lambda is None:
            reg_lambda = policy.regularization
        if bounds is None:
            bounds = policy.factor_bounds
        if max_iters is None:
            max_iters = policy.max_iterations
        if tol is None:
            tol = policy.tolerance
        self.reg_lambda = _strict_float(reg_lambda, "reg_lambda", min_val=0.0)
        if not isinstance(bounds, Sequence) or len(bounds) != 2:
            raise ValueError("bounds must be a 2-tuple (low, high)")
        lo = _strict_float(bounds[0], "bounds[0]", min_val=0.0)
        hi = _strict_float(bounds[1], "bounds[1]", min_val=lo)
        self.bounds: tuple[float, float] = (lo, hi)
        self.max_iters = _strict_int(max_iters, "max_iters", min_val=1, max_val=2000)
        self.tol = _strict_float(tol, "tol", min_val=0.0)
        anchor = max(lo, min(hi, 1.0))
        self._a: list[float] = [anchor, anchor, anchor, anchor]
        if factors is not None:
            self._set_factors(factors)

    def _set_factors(self, factors: Mapping[str, float] | Sequence[float]) -> None:
        lo, hi = self.bounds
        if isinstance(factors, Mapping):
            vals = [float(factors.get(name, 1.0)) for name in self.FACTOR_NAMES]
        elif isinstance(factors, Sequence) and not isinstance(factors, (str, bytes)) and len(factors) == 4:
            vals = [float(v) for v in factors]
        else:
            raise ValueError(
                "factors must be a 4-element sequence or mapping with keys a_compute/a_memory/a_l2/a_launch"
            )
        for idx, v in enumerate(vals):
            if not math.isfinite(v) or v < 0.0:
                raise ValueError(f"factor {self.FACTOR_NAMES[idx]} must be finite >= 0, got {v!r}")
            self._a[idx] = max(lo, min(hi, v))

    @property
    def factors(self) -> dict[str, float]:
        return {name: round(self._a[i], 4) for i, name in enumerate(self.FACTOR_NAMES)}

    @property
    def factors_tuple(self) -> tuple[float, float, float, float]:
        return (self._a[0], self._a[1], self._a[2], self._a[3])

    @staticmethod
    def _eval_vec(a: Sequence[float], tc: float, tm: float, tl2: float, tl: float) -> float:
        return launch.predict(a, (tc, tm, tl2, tl))

    def predict(self, features: Mapping[str, Any] | Sequence[float]) -> float:
        parsed = _extract_physical_features(features)
        if parsed is None:
            raise ValueError(
                "features must provide non-negative finite (t_compute_us, t_memory_us, t_l2_us, t_launch_us)"
            )
        tc, tm, tl2, tl = parsed
        return float(self._eval_vec(self._a, tc, tm, tl2, tl))

    @staticmethod
    def _parse_samples(
        samples: Sequence[Mapping[str, Any] | tuple[Any, float]],
    ) -> list[tuple[float, float, float, float, float]]:
        parsed: list[tuple[float, float, float, float, float]] = []
        for s in samples:
            if isinstance(s, Mapping):
                feats = _extract_physical_features(s)
                y_raw = s.get("measured_us", s.get("y"))
            elif isinstance(s, Sequence) and not isinstance(s, (str, bytes)) and len(s) == 2:
                feats = _extract_physical_features(s[0])
                y_raw = s[1]
            else:
                raise ValueError(f"Unsupported calibration sample format: {s!r}")
            if feats is None:
                raise ValueError(f"Calibration sample missing valid 4-factor physical features: {s!r}")
            y = _strict_float(y_raw, "measured_us", min_val=0.0, exclusive_min=True)
            parsed.append((feats[0], feats[1], feats[2], feats[3], y))
        return parsed

    def _options(self) -> tuple[float, float, float, float, int]:
        return (*self.bounds, self.reg_lambda, self.tol, self.max_iters)

    def fit(self, samples: Sequence[Mapping[str, Any] | tuple[Any, float]]) -> dict[str, Any]:
        data = self._parse_samples(samples)
        lo, hi = self.bounds
        anchor = max(lo, min(hi, 1.0))
        if not data:
            self._a = [anchor, anchor, anchor, anchor]
            return {
                "factors": self.factors,
                "n_samples": 0,
                "train_mape_pct": None,
                "objective": 0.0,
                "converged": True,
                "iters": 0,
            }

        self._a, best_obj, best_iters, best_conv = launch.fit(data, self._options())
        errs = [
            abs(self._eval_vec(self._a, tc, tm, tl2, tl) - y) / max(y, 1e-9) * 100.0
            for tc, tm, tl2, tl, y in data
        ]
        return {
            "factors": self.factors,
            "n_samples": len(data),
            "train_mape_pct": round(float(statistics.mean(errs)), 2),
            "objective": round(float(best_obj), 6),
            "converged": bool(best_conv),
            "iters": int(best_iters),
        }

    def loo_mape(self, samples: Sequence[Mapping[str, Any] | tuple[Any, float]]) -> float | None:
        data = self._parse_samples(samples)
        n = len(data)
        if n < 2:
            return None
        return round(launch.loo_mape(data, self._options()), 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "reg_lambda": self.reg_lambda,
            "bounds": [self.bounds[0], self.bounds[1]],
            "max_iters": self.max_iters,
            "tol": self.tol,
            "factors": self.factors,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MultiFactorCalibrator":
        policy = TUNING["default"]
        b_raw = data.get("bounds", policy.factor_bounds)
        return cls(
            reg_lambda=float(data.get("reg_lambda", policy.regularization)),
            bounds=(float(b_raw[0]), float(b_raw[1])),
            max_iters=int(data.get("max_iters", policy.max_iterations)),
            tol=float(data.get("tol", policy.tolerance)),
            factors=data.get("factors"),
        )


publish_records("proofline.op_autoopt", MultiFactorCalibrator)
