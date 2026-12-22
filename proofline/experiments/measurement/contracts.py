"""Stable report schema, backend protocol, and shared measurement invariants."""

from __future__ import annotations

import math
import re
from typing import Any

import torch

MIN_INFERENCE_BLOCKS = 6


MIN_INFERENCE_ITERS = (
    MIN_INFERENCE_BLOCKS * 2
)  # >= 6 balanced AB/BA blocks (exact two-sided sign test can achieve p = 2*(1/2)^6 = 0.03125 <= 0.05)


_BENCH_SCHEMA_VERSION = "proofline.bench.v2"


# Seed, replicate count and AB/BA block size are part of the v2 replay protocol.
# Tuning them independently of schema_version would invalidate persisted reports.
_OFFICIAL_BOOTSTRAP_RESAMPLES = 2000


_OFFICIAL_BOOTSTRAP_SEED = 0


_VALID_EVIDENCE_TIERS = frozenset(
    {
        "MEASURED",
        "MEASURED_BASELINE_FP32_DRIFT",
        "MEASURED_BASELINE_ONLY_BOUND",
        "MEASURED_SAME_DTYPE_ONLY",
        "MEASURED_UNBOUND_WORKLOAD",
        "MEASURED_UNISOLATED_CALLABLE",
        "MEASURED_UNVERIFIED_PARITY",
        "MEASURED_PARITY_FAILED",
        "MEASURED_INVALID_TIMING",
        "UNMATCHED_WORKLOAD",
        "UNMEASURED",
        "UNAVAILABLE",
    }
)


_VALID_FP32_STATUSES = frozenset(
    {
        "PASSED",
        "FAILED",
        "IDENTICAL_TO_SAME_DTYPE",
        "SKIPPED_HIGHER_PRECISION_FP64",
        "UNSUPPORTED",
        "INTERNAL_DOWNCAST_UNVERIFIED",
        "ERROR",
        "NOT_RUN",
    }
)


def _require_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a bool, got {val!r}")
    return val


def _require_finite(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a real number, got {val!r}")
    try:
        f = float(val)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows float64: {val!r}") from exc
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return f


def _require_nonneg_finite(val: Any, name: str) -> float:
    f = _require_finite(val, name)
    if f < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
    return f


def _default_tolerances(tdt: torch.dtype) -> tuple[float, float]:
    from proofline.experiments.policy import tolerances

    name: str = str(tdt).removeprefix("torch.")
    return tolerances[name if name in tolerances else "default"]


_VALID_BACKEND_RE = re.compile(r"^(?:cpu(?::0)?|mps(?::0)?|cuda(?::\d+)?)$")


_CUDA_IDLE_OK_RE = re.compile(r"^CUDA:(\d+) idle OK \(util=(\d+)%, used=(\d+) MiB\)$")


_CUDA_IDLE_SKIPPED_RE = re.compile(r"^nvidia-smi check skipped \((.+)\)$")


_REFERENCE_PRECISION_POLICY = "autocast_disabled_tf32_mkldnn_disabled_fp32_highest"


_FP32_REFERENCE_SCOPE = "initial_call_strict_ieee_fp32_output_and_input_side_effect_parity"


_TIMING_PRECISION_SCOPE = "output_leaf_dtype_verified_internal_compute_not_instrumented"


_BOUND_MODULE_IDENTITY_KINDS = frozenset({"nn_module_ordered_tree_with_storage_aliases_and_primitive_attrs"})
