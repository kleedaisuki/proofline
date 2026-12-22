"""Conditioning, storage precision and error-budget policy."""

from __future__ import annotations

from typing import Any, Mapping

from proofline._utils import resolve_gpu as _resolve_gpu_shared
from proofline._utils import strict_float as _strict_float
from proofline._utils import strict_int as _strict_int
from proofline.config import effective_settings, settings
from proofline.discovery.policies import (
    ALGEBRA,
    AMPLIFICATION,
    StabilityModel,
    api_flag,
)
from proofline.evidence.formats import ALIASES, FORMATS
from proofline.hardware.devices import GPU


def _resolve_gpu(gpu: str | GPU | None) -> GPU:
    if gpu is None:
        gpu = effective_settings("discover")["gpu"]
    return _resolve_gpu_shared(gpu, single_only=True, caller="discover")


def _norm_dtype(dtype: str | None) -> str:
    if dtype is None:
        dtype = effective_settings("discover")["dtype"]
    if not isinstance(dtype, str) or not dtype.strip():
        raise ValueError(f"dtype must be a non-empty string, got {dtype!r}")
    d = dtype.strip().lower()
    if d not in ALIASES:
        raise ValueError(f"Unsupported dtype {dtype!r}; choose from {sorted(ALIASES)}")
    return d if d == "fp8" else ALIASES[d]


def check_algebraic_stability(
    algorithm: str,
    dtype: str | None = None,
    *,
    matrix_size: int | None = None,
    condition_number: float | None = None,
    mean_to_std_ratio: float | None = None,
    fp32_accum: bool | None = None,
    max_rel_error_budget: float | None = None,
) -> dict[str, Any]:
    """Price numerical amplification & FP16/BF16 stability risk for an algebraic rewrite.

    Explicitly separates mathematical equivalence over R from floating-point
    safety under finite mantissa precision and dynamic range.
    """
    dk = _norm_dtype(dtype)
    fp: Mapping[str, float] = FORMATS[ALIASES[dk]]
    eps: float = fp["stability_epsilon"]
    max_fin: float = fp["max_val"]
    policy: Mapping[str, Any] = ALGEBRA["egraph"]
    if max_rel_error_budget is None:
        max_rel_error_budget = settings("discover")["max_rel_err"]
    if matrix_size is None:
        matrix_size = settings("discovery_api")["stability_matrix_size"]
    if condition_number is None:
        condition_number = settings("pareto")["condition_number"]
    if mean_to_std_ratio is None:
        mean_to_std_ratio = settings("discovery_api")["stability_ratio"]
    n_sz = _strict_int(matrix_size, "matrix_size", min_val=1)
    kappa = _strict_float(condition_number, "condition_number", min_val=1.0)
    mu_sig = _strict_float(mean_to_std_ratio, "mean_to_std_ratio", min_val=0.0)
    fp32_accum = api_flag("fp32_accum", fp32_accum)
    tol = _strict_float(max_rel_error_budget, "max_rel_error_budget", min_val=1e-15, exclusive_min=True)

    alg = str(algorithm).strip().lower()
    model: StabilityModel = AMPLIFICATION[alg if alg in AMPLIFICATION else "generic"]
    values: tuple[float, ...] = (n_sz, kappa, mu_sig, max_fin, policy["strassen_leaf_size"])
    amp: float = _strict_float(model.formula.evaluate(values), f"amplification for {alg}", min_val=0)
    overflow_risk: bool = dk in model.overflow_formats and bool(model.overflow_when.evaluate(values))
    accum_eps: float = FORMATS["fp32"]["stability_epsilon"] if fp32_accum else eps
    eff_eps: float = eps if model.storage_sensitive else accum_eps
    mechanism: str = model.mechanism
    notes: str = model.notes.replace("{amplification}", f"{amp:.1f}")
    est_rel_err = amp * eff_eps
    passed = (est_rel_err <= tol) and (not overflow_risk)

    return {
        "algorithm": alg,
        "dtype": dk,
        "fp32_accum": fp32_accum,
        "dtype_eps": eps,
        "amplification_factor": round(amp, 4),
        "estimated_rel_error": float(f"{est_rel_err:.6g}"),
        "max_rel_error_budget": tol,
        "overflow_risk": overflow_risk,
        "stable": bool(passed),
        "mechanism": mechanism,
        "notes": notes,
    }
