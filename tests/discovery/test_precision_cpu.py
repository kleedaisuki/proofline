"""Empirical probes use the active numerical model and leave the target workload intact."""

from __future__ import annotations

from typing import Any

import pytest

from proofline.config import ConfigError, use_config
from proofline.discovery.accuracy_pareto import analyze_operator_pareto
from proofline.discovery.precision_cpu import _fake_quant_tensor_torch, _hadamard
from proofline.discovery.precision_probes import PROBES


def test_probe_limits_are_independent_from_target_dimensions() -> None:
    reference: dict[str, Any] = analyze_operator_pareto(
        "gemm", "h100", m=3, n=5, k=7, seed=5, verify_cpu=True
    )
    with use_config(
        {
            "catalogs": {
                "precision_probes": {
                    "limits": {
                        "matrix_m": 3,
                        "matrix_n": 5,
                        "matrix_k": 7,
                    }
                }
            }
        }
    ):
        report: dict[str, Any] = analyze_operator_pareto(
            "gemm", "h100", m=96, n=128, k=256, seed=5, verify_cpu=True
        )
    assert report["spec"]["m"] == 96
    assert report["all_recipes"][0]["w_gflop"] > reference["all_recipes"][0]["w_gflop"]
    for measured, small in zip(report["all_recipes"], reference["all_recipes"], strict=True):
        assert measured["recipe_id"] == small["recipe_id"]
        assert measured["empirical_cpu"] == small["empirical_cpu"]


def test_alias_grid_rounding_and_rotation_are_scoped() -> None:
    import torch

    values: torch.Tensor = torch.tensor([-64.0, 0.0, 64.0])
    with use_config(
        {
            "catalogs": {
                "fp_formats": {"fp8_e4m3": {"max_val": 16.0}},
                "fp_aliases": {"test_grid": {"format": "fp8_e4m3"}},
                "precision_probes": {"sampling": {"hadamard_block": 8}},
            }
        }
    ):
        assert _fake_quant_tensor_torch(values, "test_grid").tolist() == [-16.0, 0.0, 16.0]
        rotated: torch.Tensor = _fake_quant_tensor_torch(values, "int8", hadamard_rotation=True)
        assert rotated.shape == values.shape
    torch.testing.assert_close(_fake_quant_tensor_torch(values, "e4m3"), values)
    x: torch.Tensor = torch.arange(24, dtype=torch.float32)
    torch.testing.assert_close(_hadamard(_hadamard(x, 8), 8), x)


def test_codebook_midpoint_prefers_smaller_magnitude() -> None:
    import torch

    ties: torch.Tensor = torch.tensor([-0.25, 0.75, 1.25, 1.75, 2.5, 3.5, -5.0, 6.0])
    assert _fake_quant_tensor_torch(ties, "fp4").tolist() == [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, -4.0, 6.0]


@pytest.mark.parametrize(
    ("section", "row"),
    [
        ("limits", {"reduction_width": 0}),
        ("sampling", {"hadamard_block": 6}),
        ("calibration", {"rank_min": 0.8, "rank_max": 0.2}),
        ("formats", {"e2m1_levels": [0.0, 0.5, 0.25]}),
    ],
)
def test_precision_probe_validation(section: str, row: dict[str, Any]) -> None:
    with use_config({"catalogs": {"precision_probes": {section: row}}}):
        with pytest.raises(ConfigError, match="precision_probes." + section):
            PROBES[section]
