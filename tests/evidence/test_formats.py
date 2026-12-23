"""Format definitions are shared without leaking a job's numeric assumptions."""

from __future__ import annotations

from typing import Any

import pytest

from proofline import emit_tensorlean_spec, infer_fp_error_bound
from proofline.config import ConfigError, use_config
from proofline.evidence.formats import ALIASES, FORMATS
from proofline.evidence.triton_launch import launch_parameters


def test_catalog_extends_a_binary_format_across_public_error_bounds() -> None:
    custom: dict[str, Any] = {
        "fp_formats": {
            "mini": {
                "extends": "fp16",
                "sig_bits": 5,
                "min_normal_exp": -4,
                "max_val": 7,
            }
        },
        "fp_aliases": {"fmini": {"format": "mini"}},
    }
    with use_config({"catalogs": custom}):
        spec = FORMATS[ALIASES["fmini"]]
        assert spec["u"] == 2.0**-5
        assert spec["sub_step_exp"] == -8
        assert spec["sub_floor"] == 2.0**-9
        report: dict[str, Any] = infer_fp_error_bound(
            [
                {"op": "input", "name": "x", "dtype": "fmini", "lo": 8, "hi": 8},
                {"op": "fma", "args": [2, "x", 1], "dtype": "fp32"},
            ],
            spec_tol={"mode": "equal"},
        )
        assert report["may_overflow"]
        assert report["trace"][0]["dtype"] == "mini"
        assert report["trace"][1]["dtype"] == "fp32"
        assert report["domain_issue"] == "input range exceeds mini max_val"
        assert report["tol_status"] == "refuted"
        assert report["atol"] is None and report["rtol"] is None
    assert "fmini" not in ALIASES
    assert "mini" not in FORMATS


def test_binary_format_links_are_checked_and_subnormals_round_up() -> None:
    assert FORMATS["fp64"]["sub_floor"] == 2.0**-1074
    with use_config({"catalogs": {"fp_aliases": {"typo": {"format": "missing"}}}}):
        with pytest.raises(ConfigError, match=r"fp_aliases\.typo.*missing"):
            ALIASES["typo"]


def test_fp_model_defaults_and_explicit_certificate_arguments() -> None:
    config: dict[str, Any] = {
        "catalogs": {
            "fp_analysis": {
                "default": {
                    "dtype": "f16",
                    "allclose_atol": 0.2,
                    "allclose_rtol": 0.03,
                    "scaled_floor": 0.001,
                    "reduction_len": 17,
                }
            }
        },
        "defaults": {
            "verify_ptx": {"input_bound": 5.5},
            "lint_triton": {"grid": "3,2", "block": "BLOCK_K=16"},
        },
    }
    with use_config(config):
        bound: dict[str, Any] = infer_fp_error_bound("gemm", spec_tol={})
        assert (bound["dtype"], bound["reduction_len"], bound["input_bound"]) == (
            "fp16",
            17,
            5.5,
        )
        assert bound["spec_tol"] == {"mode": "allclose", "atol": 0.2, "rtol": 0.03}
        assert "Spec.TolSpec.allclose 0.03 0.2" in emit_tensorlean_spec({"name": "K"})
        explicit: dict[str, Any] = infer_fp_error_bound(
            "gemm",
            dtype="fp32",
            reduction_len=4,
            input_bound=1,
            spec_tol={"mode": "scaled", "tol": 0},
        )
        assert (
            explicit["dtype"],
            explicit["reduction_len"],
            explicit["input_bound"],
        ) == ("fp32", 4, 1)
        assert (
            explicit["spec_tol"]["floor"] == 0.001 and explicit["spec_tol"]["tol"] == 0
        )
        assert launch_parameters(None, None) == ((3, 2), {"BLOCK_K": 16})
        assert launch_parameters((1,), {}) == ((1,), {})
    assert infer_fp_error_bound("gemm")["spec_tol"] is None
