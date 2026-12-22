"""Reproduce the user paths linking configuration to native graph search."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

import proofline
from proofline import (
    analyze_semiring_and_recurrence,
    check_algebraic_stability,
    discover_egraph_rewrites,
    discover_fx_rewrites,
    solve_einsum_and_hbl_io,
)
from proofline._native import discovery
from proofline.config import ConfigError, use_config
from proofline.discovery.policies import TEMPLATES


def test_custom_shape_and_cost_language(tmp_path: Path) -> None:
    config: Path = tmp_path / "discovery.toml"
    config.write_text(
        """
        [catalogs.egraphs.projection]
        expr = "Integrate(X) @ W"
        let.inner = "hidden_dim // 2"
        tensors.X.shape = ["batch_tokens", "inner"]
        tensors.W.shape = ["inner", "rank"]
        tensors.W.const = true

        [catalogs.egraph_costs.Integrate]
        elementwise = true
        work = "3 * out"
        traffic = "2 * item * out"
        kernels = 2
        algorithm = "generic"
        """,
        encoding="utf-8",
    )
    with use_config(config):
        assert "projection" in proofline.EGRAPH_PRESETS
        result: dict[str, Any] = discover_egraph_rewrites(
            "projection",
            batch_tokens=8,
            hidden_dim=16,
            rank=4,
        )
        base: dict[str, Any] = result["baseline"]
        assert base["flops"] == 3 * 64 + 2 * 8 * 8 * 4
        assert base["hbm_bytes"] == 2 * (2 * 64 + 64 + 32 + 32)
        assert base["kernels"] == 3
        # A supplied cost, by itself, says nothing about the op's numerical semantics.
        assert result["numerical_equivalence_witness"]["verified"] is None
    assert "projection" not in proofline.EGRAPH_PRESETS


def test_isolated_rewrite_set_and_stability_policy() -> None:
    assert discover_egraph_rewrites("lora_linear")["rewrite_improved"]
    with use_config(
        {
            "catalogs": {
                "algebra": {"egraph": {"enabled_rules": []}, "recurrence": {"chunks": [16]}},
                "amplification": {"custom": {"formula": "n * kappa", "storage_sensitive": True}},
                "egraphs": {"branch": {"extends": "lora_linear"}},
            }
        }
    ):
        assert not discover_egraph_rewrites("branch")["rewrite_improved"]
        assert analyze_semiring_and_recurrence(seq_len=64)["optimal_chunk_size"] == 16
        verdict: dict[str, Any] = check_algebraic_stability("custom", matrix_size=16, condition_number=2)
        assert verdict["amplification_factor"] == 32
        assert not verdict["stable"]
    assert discover_egraph_rewrites("lora_linear")["rewrite_improved"]


def test_fx_pass_program_controls_real_model_lowering() -> None:
    import torch
    from torch import nn

    sample: torch.Tensor = torch.randn(4, 8)
    model: nn.Module = nn.Sequential(nn.Linear(8, 24), nn.Linear(24, 8))
    for passes in ([], ["linear_chain"]):
        with use_config({"catalogs": {"algebra": {"fx": {"passes": passes, "chain_canonical": False}}}}):
            optimized, report = discover_fx_rewrites(model, sample)
        assert report["counts"]["consecutive_linear_chain_collapses"] == len(passes)
        torch.testing.assert_close(optimized(sample), model(sample), rtol=1e-4, atol=1e-4)


def test_projection_lp_uses_exact_wide_integer_prices() -> None:
    triangle: list[list[int]] = [[0, 1], [1, 2], [0, 2]]
    for bound in (1, 2**62):
        primal, dual, total, denominator = discovery.projection_lp(3, triangle, [bound] * 3, 10)
        assert Fraction(total, denominator) == Fraction(3 * bound, 2)
        assert sum(primal) == total == sum(dual) * bound
    with pytest.raises(ValueError, match="Unbounded"):
        discovery.projection_lp(2, [[1]], [3], 10)


def test_budget_selects_subset_or_greedy_plan() -> None:
    equation: str = "td,dh,sc,ch->ts"
    dimensions: dict[str, int] = {"c": 32, "d": 64, "h": 128, "s": 256, "t": 512}
    exact: dict[str, Any] = solve_einsum_and_hbl_io(equation, dimensions)
    with use_config({"catalogs": {"algebra": {"hbl": {"exact_operand_limit": 3}}}}):
        greedy: dict[str, Any] = solve_einsum_and_hbl_io(equation, dimensions)
    assert exact["flop_optimal_tree"]["total_flops"] == 11_010_048
    assert greedy["flop_optimal_tree"]["total_flops"] == 18_350_080
    assert exact["hbl_multilevel_bound"] == greedy["hbl_multilevel_bound"]
    assert greedy["hardware_optimal_tree"]["steps"][-1]["out"] == "ts"


@pytest.mark.parametrize("expr", ["X @ undeclared", "Invalid(X)", "X[X]"])
def test_malformed_template_names_its_catalog_row(expr: str) -> None:
    with use_config({"catalogs": {"egraphs": {"bad": {"expr": expr, "tensors": {"X": {"shape": [4]}}}}}}):
        with pytest.raises(ConfigError, match="catalogs.egraphs.bad"):
            _ = TEMPLATES["bad"]
