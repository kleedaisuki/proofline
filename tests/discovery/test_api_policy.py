"""Use the public Python workload APIs under layered, request-local policies."""

from __future__ import annotations

from typing import Any

import pytest

from proofline.config import ConfigError, use_config, validate_config
from proofline.discovery.accuracy_pareto import analyze_operator_pareto
from proofline.discovery.contractions import solve_einsum_and_hbl_io
from proofline.discovery.egraph import TensorEGraph, discover_egraph_rewrites
from proofline.discovery.precision import (
    PrecisionSpec,
    precision_pareto_sweep,
    precision_sweep,
)
from proofline.discovery.precision_policy import AccuracyRecipe, recipes
from proofline.discovery.recurrence import analyze_semiring_and_recurrence
from proofline.discovery.stability import check_algebraic_stability
from proofline.hardware.devices import GPU_PRESETS


def test_workload_and_stability_inputs_share_the_active_scope() -> None:
    config: dict[str, Any] = {
        "defaults": {
            "analysis": {"dtype": "fp16"},
            "discover": {
                "atomic_dims": " k ",
                "seq_len": 16,
                "state_dim": 4,
                "semiring_hidden": 32,
            },
            "discovery_api": {
                "preset": "lora_linear",
                "recurrence_kind": "ssm",
                "verify_numeric": False,
                "eval_mode": False,
                "emit_scaffold": False,
                "fp32_accum": False,
                "stability_ratio": 4.0,
                "stability_matrix_size": 256,
            },
            "pareto": {"condition_number": 5.0},
        },
        "catalogs": {"algebra": {"egraph": {"max_nodes": 500}}},
    }
    with use_config(config):
        rewrite: dict[str, Any] = discover_egraph_rewrites()
        assert rewrite["preset"] == "lora_linear"
        assert rewrite["eval_mode"] is False
        assert rewrite["numerical_equivalence_witness"]["verified"] is None
        assert TensorEGraph().max_nodes == 500
        assert TensorEGraph(max_nodes=200).max_nodes == 200
        scan: dict[str, Any] = analyze_semiring_and_recurrence()
        assert scan["recurrence_kind"] == "ssm" and scan["code"] is None
        assert scan["shape"] == {
            "batch": 1,
            "seq_len": 16,
            "hidden_dim": 32,
            "state_dim": 4,
        }
        assert analyze_semiring_and_recurrence("mamba2", emit_scaffold=True)["code"]
        variance: dict[str, Any] = check_algebraic_stability("one_pass_variance")
        assert variance["dtype"] == "fp16" and variance["fp32_accum"] is False
        assert variance["amplification_factor"] == 17
        assert check_algebraic_stability("matmul_reassoc")["amplification_factor"] == 4
        assert (
            check_algebraic_stability("matmul_reassoc", matrix_size=4096)[
                "amplification_factor"
            ]
            == 5
        )
        dims: dict[str, int] = {"i": 3, "k": 4, "j": 2}
        default: dict[str, Any] = solve_einsum_and_hbl_io("ik,kj->ij", dims)
        override: dict[str, Any] = solve_einsum_and_hbl_io(
            "ik,kj->ij", dims, atomic_dims=()
        )
        assert default["hbl_multilevel_bound"]["atomic_dims"] == ["k"]
        assert override["hbl_multilevel_bound"]["atomic_dims"] == []


def test_scoped_specs_named_formats_and_mixed_precision() -> None:
    import torch

    model: torch.nn.Module = torch.nn.Sequential(
        torch.nn.Linear(32, 16), torch.nn.Linear(16, 8)
    )
    spec: dict[str, Any] = {
        "group_size": 64,
        "sparse_24": True,
        "norm_dtype": "fp32",
        "keep_norms_high_precision": False,
    }
    config: dict[str, Any] = {
        "defaults": {"analysis": {"dtype": "fp16", "gpu": "h200"}},
        "catalogs": {
            "precision_policy": {
                "spec": spec,
                "search": {"verify_end_to_end_cpu": False},
            },
            "precision_sweep": {
                "named_int": {"fmt": "int4", "group_size": 32, "sparse_24": False}
            },
        },
    }
    baseline: PrecisionSpec = PrecisionSpec()
    with use_config(config):
        inherited: PrecisionSpec = PrecisionSpec()
        assert inherited == PrecisionSpec("fp16", True, 64, False, "fp32")
        explicit: PrecisionSpec = PrecisionSpec("bf16", False, 0, True, "fp16")
        with use_config({"catalogs": {"precision_policy": {"spec": {"fmt": "tf32"}}}}):
            assert PrecisionSpec().fmt == "tf32"
        results: list[dict[str, Any]] = precision_sweep(
            model, (4, 32), formats=["named_int", explicit]
        )
        assert results == precision_sweep(
            model,
            (4, 32),
            GPU_PRESETS["h200"],
            [PrecisionSpec("int4", False, 32), explicit],
        )
        assert results[0]["group_size"] == 32 and results[0]["sparse_24"] is False
        assert results[1]["group_size"] == 0 and results[1]["norm_dtype"] == "fp16"
        plan: dict[str, Any] = precision_pareto_sweep(
            model, (4, 32), error_budgets=[0.1]
        )
        checked: dict[str, Any] = precision_pareto_sweep(
            model, (4, 32), error_budgets=[0.1], verify_end_to_end_cpu=True
        )
        assert plan["mixed_precision_solutions"][0]["measured_e2e_cpu"] is None
        assert checked["mixed_precision_solutions"][0]["measured_e2e_cpu"] is not None
    assert baseline == PrecisionSpec() and inherited.fmt == "fp16"


def test_scoped_operator_selection_and_aliased_operand_precision() -> None:
    search: dict[str, bool] = {
        "include_sparse": False,
        "include_low_rank": False,
        "use_cuda_graph": False,
    }
    recipe: dict[str, str] = {
        "extends": "gemm-fp32",
        "act_dtype": "float16",
        "weight_dtype": "bfloat16",
        "accum_dtype": "float32",
    }
    with use_config(
        {
            "catalogs": {
                "precision_policy": {"search": search},
                "precision_recipes": {"gemm-alias": recipe},
            }
        }
    ):
        alias: AccuracyRecipe = next(
            r for r in recipes("gemm") if r.recipe_id == "alias"
        )
        assert (alias.act_dtype, alias.weight_dtype, alias.accum_dtype) == (
            "fp16",
            "bf16",
            "fp32",
        )
        default: dict[str, Any] = analyze_operator_pareto("gemm", m=8, n=16, k=16)
        assert default["spec"]["use_cuda_graph"] is False
        assert all(
            not row["sparse_24"] and row["approx_alg"] == "direct"
            for row in default["all_recipes"]
        )
        explicit: dict[str, Any] = analyze_operator_pareto(
            "gemm",
            m=8,
            n=16,
            k=16,
            include_sparse=True,
            include_low_rank=True,
            use_cuda_graph=True,
        )
        assert explicit["spec"]["use_cuda_graph"] is True
        assert any(row["sparse_24"] for row in explicit["all_recipes"])
        assert any(
            row["approx_alg"] == "low_rank_svd" for row in explicit["all_recipes"]
        )


def test_invalid_workload_references_are_reported_before_execution() -> None:
    with pytest.raises(ConfigError, match="discovery_api.preset"):
        validate_config({"defaults": {"discovery_api": {"preset": "missing_template"}}})
    with pytest.raises(ConfigError, match="discovery_api.recurrence_kind"):
        validate_config({"defaults": {"discovery_api": {"recurrence_kind": "invalid"}}})
    with pytest.raises(ConfigError, match="include_sparse"):
        validate_config(
            {"catalogs": {"precision_policy": {"search": {"include_sparse": "false"}}}}
        )
