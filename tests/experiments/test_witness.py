"""Numerical witness kernel, precision refinement and scoped diagnosis policy."""

from __future__ import annotations

import math
from array import array
from fractions import Fraction
from typing import Any

import pytest
import torch
from proofline.error_locator import (
    _run_causal_substitution_probe,
    _tensor_leaf_witness,
    locate_operator_error,
)

from proofline._native import witness
from proofline.config import ConfigError, use_config
from proofline.experiments.errors.equality import _trees_bit_exact_equal
from proofline.experiments.errors.policy import policy


def test_nonfinite_precedence_and_exact_order_statistics() -> None:
    values: torch.Tensor = torch.arange(200, dtype=torch.float64).view(20, 10).T
    reference: torch.Tensor = torch.zeros_like(values)
    values[0, 0] = reference[0, 0] = float("nan")
    values[0, 15] = float("inf")
    values[9, 15] = -float("inf")
    result: dict[str, Any] = _tensor_leaf_witness(reference, values, path="v", rtol=0.0, atol=0.0)
    assert result["worst_index"] == result["max_abs_index"] == [0, 15]
    assert result["nonfinite_mismatch_count"] == 2
    assert result["n_fail_finite"] == 197
    assert result["ref_finite_cand_nonfinite_count"] == 2
    assert result["median_abs_diff"] == 100
    assert result["p99_abs_diff"] == 199


def test_tolerance_rounding_uses_exact_binary_inputs() -> None:
    # Each subtraction rounds to 1, but only the second exact difference exceeds 1.
    r: torch.Tensor = torch.tensor([2**-54, -(2**-54), 0.0], dtype=torch.float64)
    c: torch.Tensor = torch.ones_like(r)
    result: dict[str, Any] = _tensor_leaf_witness(r, c, path="v", atol=1.0, rtol=0.0)
    assert result["n_fail_finite"] == 1
    assert result["worst_index"] == [1]
    assert result["max_abs_index"] == [0]
    assert result["max_norm_violation"] == math.nextafter(1.0, math.inf)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_failure_mask_matches_rational_oracle(dtype: torch.dtype) -> None:
    rng: torch.Generator = torch.Generator().manual_seed(47)
    r: torch.Tensor = torch.randn(17, 29, dtype=dtype, generator=rng).T
    c: torch.Tensor = r + torch.randn(29, 17, dtype=dtype, generator=rng) / 8
    relative: float = 0.125
    absolute: float = 0.001
    result: dict[str, Any] = _tensor_leaf_witness(r, c, path="v", atol=absolute, rtol=relative)
    exact: int = sum(
        abs(Fraction(a) - Fraction(b)) > Fraction(absolute) + Fraction(relative) * abs(Fraction(a))
        for a, b in zip(r.flatten().tolist(), c.flatten().tolist())
    )
    assert result["n_fail_finite"] == exact
    assert result["passed"] == (exact == 0)


def test_complex_components_conjugation_and_extreme_dynamic_range() -> None:
    r: torch.Tensor = torch.tensor([3 + 4j, complex(1e308, 1e308)], dtype=torch.complex128)
    c: torch.Tensor = r.conj()
    result: dict[str, Any] = _tensor_leaf_witness(r, c, path="z", atol=0.0, rtol=1.5)
    assert result["n_fail_finite"] == 1
    assert result["worst_index"] == [0]
    assert result["max_abs_index"] == [1]
    assert result["max_norm_violation"] == pytest.approx(8 / 7.5)
    assert result["max_rel_diff"] == pytest.approx(1.6)


def test_buffer_ownership_and_layout() -> None:
    def unexpected(*components: float) -> tuple[bool, float, float, float]:
        raise AssertionError(f"unnecessary exact comparison: {components}")

    ref: array[float] = array("d", [1.0, 2.0, 3.0, 4.0])
    cand: array[float] = array("d", [1.0, 2.0, 5.0, 4.0])
    assert witness.compare(ref, cand, False, 0.0, 0.0, 0.0, 3, unexpected).worst_index == 2
    assert list(cand) == [1.0, 2.0, 5.0, 4.0]
    with pytest.raises(ValueError, match="contiguous"):
        witness.compare(memoryview(ref)[::2], cand, False, 0.0, 0.0, 0.0, 1, unexpected)
    with pytest.raises(ValueError, match="length"):
        witness.compare(ref[:3], cand, False, 0.0, 0.0, 0.0, 1, unexpected)


def test_causal_threshold_and_budget_follow_request_scope() -> None:
    def probe() -> bool:
        result: dict[str, Any] | None = _run_causal_substitution_probe(
            lambda: torch.nn.Sequential(torch.nn.Identity()),
            lambda: ((torch.ones(2),), {}),
            torch.zeros(2),
            "0",
            0,
            torch.full((2,), 4.0),
            dev_obj=torch.device("cpu"),
            dev_idx=0,
            seed=0,
            orig_abs_diff=10.0,
            orig_norm_violation=10.0,
            rtol=0.0,
            atol=1.0,
        )
        assert result is not None
        assert result["error_reduction_pct"] == 60.0
        return bool(result["causal_culprit_verified"])

    assert probe()
    with use_config(
        {
            "catalogs": {
                "error_localization": {
                    "diagnosis": {
                        "causal_reduction_pct": 75.0,
                        "max_module_probes": 1,
                    }
                }
            }
        }
    ):
        assert not probe()
        model: torch.nn.Module = torch.nn.Sequential(torch.nn.Identity())
        report: dict[str, Any] = locate_operator_error(model, model, torch.ones(3), backend="cpu")
        assert report["layer_localization"]["trace_truncated"]
        assert report["passed"]
    assert policy().causal_reduction_pct == 50.0
    with pytest.raises(ConfigError, match="causal_reduction_pct"):
        with use_config({"catalogs": {"error_localization": {"diagnosis": {"causal_reduction_pct": -1}}}}):
            policy()


def test_bytearray_subclass_metadata_survives_cycle_check() -> None:
    class Packet(bytearray):
        owner: Packet
        value: int

    a: Packet = Packet(b"x")
    b: Packet = Packet(b"x")
    a.owner, b.owner = a, b
    a.value, b.value = 1, 2
    assert not _trees_bit_exact_equal(a, b)
    b.value = 1
    assert _trees_bit_exact_equal(a, b)


def test_unaligned_cpu_view_uses_legal_native_storage() -> None:
    raw: bytearray = bytearray(1 + 8 * 4)
    reference: torch.Tensor = torch.frombuffer(raw, offset=1, count=4, dtype=torch.float64)
    candidate: torch.Tensor = torch.tensor([0.0, 0.0, 0.25, 0.0], dtype=torch.float64)
    result: dict[str, Any] = _tensor_leaf_witness(reference, candidate, path="v", atol=0.0, rtol=0.0)
    assert result["worst_index"] == [2]
    assert result["max_abs_diff"] == 0.25


def test_preferred_matching_and_second_stage_augmenting_path() -> None:
    preferred: list[list[int]] = [[1], [1, 0], []]
    relaxed: list[list[int]] = [[1, 2], [1, 0], [1]]
    for left_first in (True, False):
        assert witness.match(preferred, left_first=left_first)[0] == [1, 0, -1]
        assert witness.match(preferred, relaxed, left_first=left_first)[0] == [2, 0, 1]
    with pytest.raises(ValueError, match="endpoint"):
        witness.match([[1]])
