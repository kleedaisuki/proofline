"""Reproduce the same multiplication policy in the planner, abstract IR and real FX."""

from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from proofline import (
    GPU_PRESETS,
    ChainPlan,
    canonical_report,
    enumerate_rewrite_candidates,
    evaluate_canonical_bounds,
    optimize_fx_module,
    optimize_module,
    plan_matrix_chain,
    trace_canonical_dag,
)
from proofline.config import ConfigError, use_config, validate_config
from proofline.graph.ir import OpNode
from proofline.graph.trace import IncompleteTraceError


def _possible_costs(dims: tuple[int, ...], write_cost: float) -> list[float]:
    """Exhaustively enumerate parenthesizations independent of the optimizer."""
    if len(dims) == 2:
        return [0.0]
    return [
        lhs + rhs + dims[0] * dims[-1] * (2 * dims[k] + write_cost)
        for k in range(1, len(dims) - 1)
        for lhs, rhs in product(
            _possible_costs(dims[: k + 1], write_cost), _possible_costs(dims[k:], write_cost)
        )
    ]


@pytest.mark.parametrize("dims", [(2, 0), (0, 3, 5), (1, 2, 8, 2), (30, 35, 15, 5, 10, 20, 25)])
@pytest.mark.parametrize("write_cost", [0.0, 10.0])
def test_native_plan_has_a_witness(dims: tuple[int, ...], write_cost: float) -> None:
    with use_config({"catalogs": {"rewrites": {"default": {"write_cost": write_cost}}}}):
        plan: ChainPlan = plan_matrix_chain(dims)
    slots: list[tuple[int, int]] = [(i, i + 1) for i in range(len(dims) - 1)]
    work: float = 0.0
    written: float = 0.0
    for lhs, rhs in plan.steps:
        start, middle = slots[lhs]
        other, end = slots[rhs]
        assert middle == other
        slots.append((start, end))
        work += 2 * dims[start] * dims[middle] * dims[end]
        written += dims[start] * dims[end]
    assert slots[-1] == (0, len(dims) - 1)
    assert (work, written) == (plan.work, plan.written_elements)
    assert work + write_cost * written == min(_possible_costs(dims, write_cost))


class _Adapter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.expand = nn.Parameter(torch.arange(16, dtype=torch.float32).reshape(2, 8))
        self.compress = nn.Parameter(torch.arange(16, dtype=torch.float32).reshape(8, 2))

    def forward(self, x: Tensor) -> Tensor:
        return (x @ self.expand) @ self.compress


def test_profile_changes_both_cost_and_executable_graph(tmp_path: Path) -> None:
    config: Path = tmp_path / "policy.toml"
    config.write_text(
        '[catalogs.rewrites.compact]\nextends="default"\nwrite_cost=10.0\n'
        '[catalogs.rewrites.off]\nextends="default"\nenabled=[]\n',
        encoding="utf-8",
    )
    model: nn.Module = _Adapter().eval()
    x: Tensor = torch.tensor([[2.0, -3.0]])
    with use_config(config):
        arithmetic: ChainPlan = plan_matrix_chain((1, 2, 8, 2))
        compact: ChainPlan = plan_matrix_chain((1, 2, 8, 2), rewrite_policy="compact")
        assert (arithmetic.work, arithmetic.written_elements) == (64, 10)
        assert (compact.work, compact.written_elements) == (72, 6)
        for key, expected, changes in (("default", arithmetic, 0), ("compact", compact, 1)):
            graph, stats = trace_canonical_dag(model, x, rewrite_policy=key)
            assert stats["assoc_chains_canonicalized"] == 1
            assert graph.nodes[0].W_fwd == expected.work
            assert graph.nodes[0].attrs["chain_steps"] == tuple(expected.steps)
            compiled, counts = optimize_fx_module(model, x, rewrite_policy=key)
            assert counts["reassociated_matmul_chains"] == changes
            torch.testing.assert_close(compiled(x), model(x), rtol=0, atol=0)
        unchanged, stats = trace_canonical_dag(model, x, rewrite_policy="off")
        assert stats["assoc_chains_canonicalized"] == 0
        assert not enumerate_rewrite_candidates(unchanged, GPU_PRESETS["h100"], rewrite_policy="off")

    # The named profile was scoped. The default still minimizes arithmetic.
    assert plan_matrix_chain((1, 2, 8, 2)).work == 64


def test_overridden_contraction_tape_is_the_authority() -> None:
    row: dict[str, Any] = {"work": "macs * factor + adds + 1"}
    with use_config({"catalogs": {"work_models": {"contraction": row}}}):
        assert plan_matrix_chain((1, 2, 8, 2)).work == 34
        dag, _ = trace_canonical_dag(_Adapter(), (1, 2))
        assert dag.nodes[0].W_fwd == 34
    assert plan_matrix_chain((1, 2, 8, 2)).work == 64
    with use_config({"catalogs": {"rewrites": {"default": {"enabled": ["typo"]}}}}):
        with pytest.raises(ConfigError, match="typo"):
            plan_matrix_chain((1, 2, 8, 2))


def test_repeated_widths_reuse_only_reached_shape_costs() -> None:
    # There is only one dimension of width 1. The triple (1, 1, 1)
    # cannot occur in any legal interval, so its singular cost is irrelevant.
    dims: tuple[int, ...] = (1,) + (8,) * 12
    formula: dict[str, Any] = {
        "inputs": ["adds", "macs", "factor"],
        "work": "macs / (macs - 1) if macs == 1 else macs * factor + adds",
    }
    with use_config({"catalogs": {"work_models": {"contraction": formula}}}):
        assert plan_matrix_chain(dims).work == 11 * 8 * 8
    assert plan_matrix_chain(dims).work == 2 * 11 * 8 * 8


def test_arbitrary_tree_order_and_multi_output_barrier() -> None:
    class Branching(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w1 = nn.Parameter(torch.ones(8, 32))
            self.w2 = nn.Parameter(torch.ones(32, 16))
            self.w3 = nn.Parameter(torch.ones(16, 2))

        def forward(self, x: Tensor) -> Tensor:
            return (x @ self.w1) @ (self.w2 @ self.w3)

    class Shared(Branching):
        def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
            p: Tensor = x @ self.w1
            return p, p @ self.w2

    x: Tensor = torch.ones(64, 8)
    model: nn.Module = Branching()
    compiled, counts = optimize_fx_module(model, x)
    assert counts["reassociated_matmul_chains"] == 1
    torch.testing.assert_close(compiled(x), model(x))
    graph, _ = trace_canonical_dag(model, x)
    assert graph.nodes[0].attrs["chain_dims"] == (64, 8, 32, 16, 2)
    assert graph.nodes[0].W_fwd == plan_matrix_chain((64, 8, 32, 16, 2)).work
    graph, stats = trace_canonical_dag(Shared(), x)
    assert len(graph.nodes) == 2 and stats["assoc_chains_canonicalized"] == 0


def test_trace_assumptions_and_failed_prefix_are_preserved() -> None:
    class Conditional(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            y: Tensor = x.relu()
            if x.sum().item() > 0:
                raise ValueError("intentionally stopped")
            return y

    with use_config({"defaults": {"trace": {"scalar_default": -1}}}):
        dag, _ = trace_canonical_dag(Conditional(), (4, 4))
        assert dag.notes["trace_assumptions"]["scalar_default"] == -1
    partial, _ = trace_canonical_dag(Conditional(), (4, 4))
    assert partial.nodes and "intentionally stopped" in partial.notes["trace_error"]
    with pytest.raises(IncompleteTraceError, match="intentionally stopped"):
        evaluate_canonical_bounds(partial, GPU_PRESETS["h100"])
    with pytest.raises(IncompleteTraceError, match="intentionally stopped"):
        enumerate_rewrite_candidates(partial, GPU_PRESETS["h100"])


def test_training_report_uses_the_graph_phase_contract() -> None:
    report: dict[str, Any] = canonical_report(_Adapter(), (16, 2), phase="train")
    assert report["phase"] == "train"
    assert report["W_raw_GFLOP"] > report["W_raw_fwd_GFLOP"] > 0.0
    assert report["T_raw_stage_phase_us"] >= report["T_raw_stage_fwd_us"]


def test_pipeline_defaults_reach_python_and_explicit_profiles_win() -> None:
    config: dict[str, Any] = {
        "defaults": {
            "pipeline": {"rewrites": "compact", "canonical_dtype": "fp16"},
            "optimize": {"depth": "graph", "gpu": "h200", "dtype": "fp32", "max_regs": 88},
        },
        "catalogs": {"rewrites": {"compact": {"extends": "default", "write_cost": 10.0}}},
    }
    with use_config(config):
        assert plan_matrix_chain((1, 2, 8, 2)).work == 72
        assert plan_matrix_chain((1, 2, 8, 2), rewrite_policy="default").work == 64
        dag, _ = trace_canonical_dag(_Adapter(), (1, 2))
        assert dag.notes["rewrite_policy"] == "compact" and dag.dtype == "float16"
        report: dict[str, Any] = optimize_module(_Adapter(), (1, 2))
        assert report["depth"] == "graph" and report["device"] == GPU_PRESETS["h200"].name
        assert report["dtype"] == "fp32" and report["execution_contract"]["max_regs_per_thread"] == 88


def test_canonical_dtype_is_validated_against_the_active_format_catalog() -> None:
    settings: dict[str, Any] = {"defaults": {"pipeline": {"canonical_dtype": "simulation"}}}
    with pytest.raises(ConfigError, match="defaults.pipeline.canonical_dtype.*simulation"):
        validate_config(settings)
    settings["catalogs"] = {"formats": {"simulation": {"extends": "fp32", "aliases": []}}}
    validate_config(settings)


def test_reduction_adjoint_uses_the_graph_work_model() -> None:
    class Pool(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            return x.sum(dim=-1)

    models: dict[str, Any] = {"reduce_dx": {"work": "3 * forward + 1"}}
    with use_config({"catalogs": {"work_models": models}}):
        graph, _ = trace_canonical_dag(Pool(), (4, 8), input_requires_grad=True)
    reduction: OpNode = graph.nodes[0]
    assert reduction.W_bwd_dx == 3 * reduction.W_fwd + 1


@pytest.mark.parametrize(
    ("dtype", "weight_width", "activation_width"),
    [("fp8", 1.0, 1.0), ("nvfp4", 0.5625, 0.5625), ("w4a16", 0.5, 2.0), ("w4a8", 0.5, 1.0)],
)
def test_canonical_costs_project_trace_precision_once(
    dtype: str, weight_width: float, activation_width: float
) -> None:
    model: nn.Module = nn.Linear(32, 16, bias=False, device="meta")
    report: dict[str, Any] = canonical_report(model, (1, 32), dtype=dtype)
    compulsory_io: float = 32 * 16 * weight_width + (32 + 16) * activation_width
    assert report["dtype"] == dtype
    assert report["Q_canonical_min_MB"] == pytest.approx(compulsory_io / 1e6)
