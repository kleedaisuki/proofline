"""Numerical boundaries shared by model studies and explicit operator DAGs."""

from __future__ import annotations

import math
from fractions import Fraction
from itertools import product
from typing import Any

from proofline import infer_fp_error_bound
from proofline._native import roundoff
from proofline.config import use_config


def test_native_coefficients_round_up_even_when_one_plus_u_is_one() -> None:
    for bits, n in product((4, 8, 11, 24, 53, 113, 1074), (1, 2, 3, 32, 127)):
        unit: float = 2.0**-bits
        exact: Fraction = (1 + Fraction(unit)) ** n - 1
        found: float | None = roundoff.accumulation_factor(n, unit)
        assert found is not None
        assert Fraction(math.nextafter(found, 0.0)) < exact <= Fraction(found)
    assert roundoff.accumulation_factor(10**12, 2.0**-11) is None


def test_named_study_uses_the_captured_format_instead_of_storage_width() -> None:
    baseline: dict[str, Any] = infer_fp_error_bound(
        "gemm", dtype="fp32", accum_dtype="fp32", reduction_len=4, input_bound=1.0
    )
    with use_config({"catalogs": {"fp_formats": {"fp32": {"sig_bits": 12}}}}):
        reduced: dict[str, Any] = infer_fp_error_bound(
            "gemm", dtype="fp32", accum_dtype="fp32", reduction_len=4, input_bound=1.0
        )
        assert reduced["trace"][0]["step"] == "gemm_dot_k4"
        assert reduced["max_total_error"] > 1000 * baseline["max_total_error"]
    assert baseline == infer_fp_error_bound(
        "gemm", dtype="fp32", accum_dtype="fp32", reduction_len=4, input_bound=1.0
    )


def test_dag_endpoints_and_tolerance_sign_survive_cancellation() -> None:
    x: float = 1.0 + 2.0**-27
    y: float = 1.0 - 2.0**-27
    point: float = -(2.0**-54)
    assert x * y - 1 == 0
    assert roundoff.product_range(x, x, y, y, -1.0, -1.0) == (point, point)
    small: float = math.ulp(0.0)
    report: dict[str, Any] = infer_fp_error_bound(
        [{"op": "input", "lo": 0.5, "hi": 0.5, "rtol": small}],
        spec_tol={"mode": "allclose", "atol": 0.0, "rtol": 0.0},
    )
    assert report["tol_margin"] == 0.0
    assert math.copysign(1, report["tol_margin"]) == -1
    assert not report["within_tol"] and report["tol_status"] == "unproved"
