"""Property and configuration tests for native precision planning."""

from __future__ import annotations

from itertools import product
from typing import Any

import pytest
from proofline.accuracy_pareto import analyze_operator_pareto
from proofline.devices import GPU_PRESETS
from proofline.precision import PrecisionSpec, _evaluate_formats

from proofline._native.precision import allocate
from proofline.config import ConfigError, use_config
from proofline.discovery.precision_policy import COSTS, default_formats, recipes
from proofline.graph.ir import ComputeDAG, OpNode
from proofline.graph.trace import IncompleteTraceError


def test_scoped_pareto_workload_and_target_defaults() -> None:
    defaults: dict[str, Any] = {"gpu": "h200", "input_bound": 2.5, "outlier_ratio": 2.0}
    with use_config({"defaults": {"pareto": defaults}}):
        inherited: dict[str, Any] = analyze_operator_pareto("gemm", m=32, k=512, n=512)
        explicit: dict[str, Any] = analyze_operator_pareto("gemm", "h100", m=32, k=512, n=512, input_bound=4)
        assert inherited["device"] == GPU_PRESETS["h200"].name
        assert inherited["input_bound"] == 2.5 and inherited["outlier_ratio"] == 2.0
        assert explicit["device"] == GPU_PRESETS["h100"].name
        assert explicit["input_bound"] == 4 and explicit["outlier_ratio"] == 2.0


def test_native_multiple_choice_matches_exhaustive_search_on_grid() -> None:
    layers: list[list[tuple[float, float]]] = [
        [(0, 7), (0.25, 4), (0.5, 3)],
        [(0.25, 9), (0.5, 1)],
        [(0, 3), (0.5, 2), (0.75, 1)],
    ]
    budgets: list[float] = [0.125, 0.25, 0.5, 1.0, 2.0]
    for budget, solution in zip(budgets, allocate(layers, budgets, 32), strict=True):
        candidates: list[tuple[float, float]] = [
            (sum(costs), sum(errors))
            for options in product(*layers)
            for errors, costs in [zip(*options)]
            if sum(errors) <= budget
        ]
        if not candidates:
            assert solution is None
            continue
        assert solution is not None
        selected: list[tuple[float, float]] = [
            layer[choice] for layer, choice in zip(layers, solution, strict=True)
        ]
        assert (sum(cost for _, cost in selected), sum(err for err, _ in selected)) == min(candidates)
    assert allocate([], budgets, 32) == [[] for _ in budgets]
    assert allocate([[]], [1], 32) == [None]
    assert allocate([[(0.0, 1), (0.0, 1)]], [1], 32) == [[0]]
    with pytest.raises(ValueError, match="nonnegative"):
        allocate([[(-1, 5)]], [1], 32)


def test_native_precision_sweep_uses_guarded_traffic_and_tiled_ratio() -> None:
    graph: ComputeDAG = ComputeDAG(
        "example",
        [
            OpNode(
                0,
                "mm",
                "gemm",
                100,
                0,
                0,
                80,
                0,
                0,
                Q_hk_fwd=160,
                attrs={"act_in_bytes": 8, "out_bytes": 8, "param_bytes": 64},
            ),
            OpNode(1, "layer_norm", "norm", 40, 0, 0, 24, 0, 0),
        ],
    )
    formats: list[PrecisionSpec] = [PrecisionSpec("w4a16", group_size=0)]
    result: dict[str, Any] = _evaluate_formats(graph, formats, GPU_PRESETS["h100"])[0]
    assert result["high_prec_ops"] == result["quantized_ops"] == 1
    assert result["Q_MB"] * 1e6 == pytest.approx((16 * 0.5 + 64 * 0.125) * 2 + 24 * 0.5)
    with use_config(
        {
            "catalogs": {
                "precision_policy": {"guards": {"kinds": ["gemm"]}},
                "precision_sweep": {"w4_small": {"fmt": "w4a16", "group_size": 32}},
            }
        }
    ):
        assert PrecisionSpec("w4a16", group_size=32) in default_formats()
        result = _evaluate_formats(graph, formats, GPU_PRESETS["h100"])[0]
        assert result["high_prec_ops"] == 2 and result["quantized_ops"] == 0
    assert PrecisionSpec("w4a16", group_size=32) not in default_formats()
    graph.notes["trace_error"] = "missing implementation"
    with pytest.raises(IncompleteTraceError, match="missing implementation"):
        _evaluate_formats(graph, formats, GPU_PRESETS["h100"])


def test_recipe_inheritance_expression_and_budget_scope() -> None:
    original: dict[str, Any] = analyze_operator_pareto("gemm")
    with use_config(
        {
            "catalogs": {
                "precision_recipes": {
                    "gemm-calibrated": {
                        "extends": "gemm-fp32",
                        "label": "Calibrated FP32",
                        "quant_overhead_ratio": 0.5,
                    }
                },
                "precision_policy": {"search": {"operator_budgets": [0.02]}},
                "precision_costs": {"gemm": {"shape": {"m": 10}, "work": "3 * m * k * n"}},
            }
        }
    ):
        response: dict[str, Any] = analyze_operator_pareto("gemm", k=200, n=100)
        assert response["spec"]["m"] == 10
        assert len(response["regime_recommendations"]) == 1
        by_id: dict[str, Any] = {point["recipe_id"]: point for point in response["all_recipes"]}
        assert by_id["calibrated"]["w_gflop"] == 0.0006
        assert by_id["calibrated"]["t_total_us"] == pytest.approx(
            by_id["fp32"]["t_total_us"] * 1.5, abs=0.0002
        )
        with use_config({"catalogs": {"precision_recipes": {"gemm-fp32": {"act_bytes": 5}}}}):
            assert next(r for r in recipes("layer") if r.recipe_id == "fp32").act_bytes == 5
    assert analyze_operator_pareto("gemm") == original


def test_precision_config_diagnostics() -> None:
    with use_config({"catalogs": {"precision_costs": {"attention": {"work": "query * typo"}}}}):
        with pytest.raises(ConfigError, match="precision_costs.attention.*typo"):
            COSTS["attention"]
    with use_config({"catalogs": {"precision_recipes": {"gemm-fp32": {"block_size": -10}}}}):
        with pytest.raises(ConfigError, match="precision_recipes.gemm-fp32.*block_size"):
            recipes("gemm")


def test_named_workload_uses_reference_shape_with_new_resource_demand() -> None:
    with use_config(
        {
            "catalogs": {
                "precision_costs": {
                    "decode": {
                        "extends": "gemm",
                        "shape": {"m": 1, "copies": 3},
                        "traffic": "copies * n * k * weight_bytes",
                    }
                }
            }
        }
    ):
        report: dict[str, Any] = analyze_operator_pareto("decode", n=1024, k=2048)
        assert report["op_family"] == "decode" and report["spec"]["m"] == 1
        assert report["reduction_len"] == 2048
        baseline: dict[str, Any] = next(row for row in report["all_recipes"] if row["recipe_id"] == "fp32")
        assert baseline["q_mb"] == 3 * 1024 * 2048 * 4 / 1e6
    with pytest.raises(ValueError, match="op_family"):
        analyze_operator_pareto("decode")


def test_calibration_releases_hooks_and_restores_individual_modes() -> None:
    import torch
    from proofline.accuracy_pareto import solve_mixed_precision_pareto

    model: torch.nn.Sequential = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.ReLU())
    model.train()
    model[0].eval()
    original: dict[str, torch.Tensor] = {k: v.clone() for k, v in model.state_dict().items()}
    report: dict[str, Any] = solve_mixed_precision_pareto(model, torch.ones((2, 8)), error_budgets=[0.1])
    assert report["n_layers"] == 1
    assert [module.training for module in model.modules()] == [True, False, True]
    with pytest.raises(RuntimeError):
        solve_mixed_precision_pareto(model, torch.ones((2, 4)), error_budgets=[0.1])
    assert [module.training for module in model.modules()] == [True, False, True]
    assert all(not module._forward_hooks for module in model.modules())
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, original[name], rtol=0, atol=0)
