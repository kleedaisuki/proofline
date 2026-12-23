"""Executable rewrite plans preserve the owner's graph, effects and editable state."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from torch import Tensor, fx, nn
from torch.fx.passes.shape_prop import ShapeProp

from proofline.compiler import source_plans
from proofline.compiler.fx_rewrites import (
    RewriteDecision,
    optimize_fx_module,
    plan_fx_rewrites,
)
from proofline.config import use_config


class Chain(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.b = nn.Parameter(torch.randn(16, 256))
        self.c = nn.Parameter(torch.randn(256, 16))

    def forward(self, x: Tensor) -> Tensor:
        return (x @ self.b) @ self.c


def test_source_and_executable_use_the_same_product_witness() -> None:
    torch.manual_seed(7)
    model: Chain = Chain()
    x: Tensor = torch.randn(256, 16)
    gm: fx.GraphModule = fx.symbolic_trace(model)
    ShapeProp(gm).propagate(x)
    before: str = gm.code
    assert not plan_fx_rewrites(gm)
    edits: tuple[RewriteDecision, ...] = plan_fx_rewrites(gm, semantics="algebraic")
    assert len(edits) == 1
    edit: RewriteDecision = edits[0]
    assert edit.action == "reassociate"
    assert edit.operands == ("x", "b", "c")
    assert gm.code == before
    site: source_plans.Decision = source_plans.matrix_chain(
        ((256, 16), (16, 256), (256, 16)), ((0, 1), (3, 2)), semantics="algebraic"
    )
    assert site.apply and site.steps == edit.steps == ((1, 2), (0, 3))
    assert site.costs["flops_before"] == edit.original_work == 4194304
    assert site.costs["flops_after"] == edit.replacement_work == 262144
    executable, stats = optimize_fx_module(model, x)
    assert stats["reassociated_matmul_chains"] == 1
    torch.testing.assert_close(executable(x), model(x), atol=1e-4, rtol=1e-4)
    exact, stats = optimize_fx_module(model, x, semantics="exact")
    assert not any(stats.values())
    torch.testing.assert_close(exact(x), model(x), atol=0, rtol=0)


class Mutating(nn.Module):
    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        y: Tensor = torch.sin(x)
        z: Tensor = torch.sin(x)
        z.view(-1).add_(3)
        x.mul_(2)
        return y + z, torch.sin(x), x


@pytest.mark.parametrize("semantics", ["exact", "algebraic"])
def test_writes_through_views_and_unused_inplace_outputs(semantics: str) -> None:
    x: Tensor = torch.randn(8, 16)
    original: Mutating = Mutating()
    compiled, counts = optimize_fx_module(original, x, semantics=semantics)
    assert counts["cse_eliminated"] == 0
    torch.testing.assert_close(compiled(x.clone()), original(x.clone()))


def test_reuse_respects_input_roles_and_literal_signatures() -> None:
    class Expressions(nn.Module):
        def forward(self, x: Tensor, y: Tensor) -> Tensor:
            return (
                (x.add(y, alpha=2) + x.add(y, alpha=2))
                * x.add(y, alpha=3)
                * y.add(x, alpha=2)
            )

    x: Tensor = torch.randn(3, 4)
    y: Tensor = torch.randn(3, 4)
    model: Expressions = Expressions()
    compiled, counts = optimize_fx_module(model, (x, y), semantics="exact")
    assert counts["cse_eliminated"] == 1
    torch.testing.assert_close(compiled(x, y), model(x, y), rtol=0, atol=0)


def test_native_policy_is_shared_by_source_edits() -> None:
    with use_config({"catalogs": {"rewrites": {"default": {"enabled": []}}}}):
        assert not source_plans.cse(
            pure=True, observable=False, crosses_effect=False
        ).apply
        assert not source_plans.batch_norm(
            mode="inference", semantics="numerical"
        ).apply
        assert not source_plans.sdpa(semantics="algebraic").apply
    assert source_plans.sdpa(semantics="algebraic").apply
    assert not source_plans.sdpa(semantics="exact").apply
    assert not source_plans.batch_norm(mode="training", semantics="numerical").apply
    assert not source_plans.cse(pure=True, observable=True, crosses_effect=False).apply
    assert not source_plans.cse(pure=True, observable=False, crosses_effect=True).apply
    assert source_plans.select_edits([(0, 20), (1, 8), (8, 20)], [10, 6, 5]) == (1, 2)


def test_projection_cost_includes_the_actual_pack_and_copy_contract() -> None:
    def choice(copy: bool) -> source_plans.Decision:
        return source_plans.projections(
            [32, 16, 16],
            64,
            8,
            2,
            semantics="algebraic",
            mode="training",
            target="h100",
            copy_outputs=copy,
        )

    internal: source_plans.Decision = choice(False)
    exported: source_plans.Decision = choice(True)
    assert internal.apply and not exported.apply
    assert internal.costs["packing_bytes"] == exported.costs["packing_bytes"] == 16384
    assert exported.costs["copy_bytes"] == 2048


def test_detached_projection_keeps_returned_storage_and_layout() -> None:
    class Projections(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q = nn.Linear(8, 16, bias=False)
            self.k = nn.Linear(8, 4)
            self.v = nn.Linear(8, 4)

        def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
            return self.q(x), self.k(x), self.v(x).view(-1)

    model: Projections = Projections()
    x: Tensor = torch.randn(32, 8)
    expected: tuple[Tensor, ...] = model(x)
    compiled, counters = optimize_fx_module(model, x)
    assert counters["fused_shared_input_linear_groups"] == 1
    outputs: tuple[Tensor, ...] = compiled(x)
    torch.testing.assert_close(outputs, expected)
    assert all(t.is_contiguous() for t in outputs)
    assert len({t.untyped_storage().data_ptr() for t in outputs}) == 3


def test_linear_bn_on_independent_axes_retains_original_semantics() -> None:
    model: nn.Module = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8)).eval()
    with torch.no_grad():
        model[1].running_var.copy_(torch.arange(1, 9))
    x: Tensor = torch.randn(4, 8, 4)
    compiled, counters = optimize_fx_module(model, x)
    assert counters["eval_bn_folded"] == 0
    torch.testing.assert_close(compiled(x), model(x))


def test_frozen_heads_remain_frozen_after_packing() -> None:
    class Mixed(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q = nn.Linear(8, 8).requires_grad_(False)
            self.k = nn.Linear(8, 8).requires_grad_(False)
            self.v = nn.Linear(8, 8)

        def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
            return self.q(x), self.k(x), self.v(x)

    x: Tensor = torch.randn(4, 8)
    graph, counts = optimize_fx_module(Mixed(), x)
    assert counts["fused_shared_input_linear_groups"] == 1
    assert [out.requires_grad for out in graph(x)] == [False, False, True]


def test_fx_probe_preserves_buffer_state_and_rng_across_two_calls() -> None:
    class Accumulator(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("total", torch.zeros(4))

        def forward(self, x: Tensor) -> Tensor:
            self.total.add_(x.sum(0))
            return self.total + torch.rand_like(self.total)

    model: Accumulator = Accumulator()
    x: Tensor = torch.randn(5, 4)
    state: Tensor = torch.get_rng_state()
    optimized, _ = optimize_fx_module(model, x)
    assert torch.equal(state, torch.get_rng_state())
    expected: list[Tensor] = [model(x), model(x)]
    torch.set_rng_state(state)
    actual: list[Tensor] = [optimized(x), optimized(x)]
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(optimized.total, model.total)


@pytest.mark.parametrize(
    ("samples", "budget", "winner", "aggregate"),
    [
        ([(1, 10.0), (256, 1.0)], 1, 256, 1.0),
        ([(128, 1.5), (256, 1.0)], 1, 256, 1.0),
        ([(128, 1.5), (256, 1.0), (128, 1.5)], 1, 128, 3.0),
        ([(256, 0.0), (128, 1.0)], 1, 128, 1.0),
        ([(256, 0.0)], 1, None, 0.0),
        ([(256, 1.0)], 0, None, 0.0),
    ],
)
def test_native_portfolio_spends_budget_on_weighted_gain(
    samples: list[tuple[int, float]], budget: int, winner: int | None, aggregate: float
) -> None:
    from examples.source_export import DynamicProjection
    from proofline import SourcePlan, plan_source

    model: DynamicProjection = DynamicProjection().eval()
    plan: SourcePlan = plan_source(
        model,
        (256, 16),
        gpu="h100",
        backend="python",
        semantics="algebraic",
        profile={
            "max_variants": budget,
            "shapes": [{"shape": [n, 16], "weight": weight} for n, weight in samples],
        },
    )
    decisions: list[dict[str, Any]] = [
        d for d in plan.explain()["decisions"] if d["kind"] == "matrix_chain"
    ]
    assert len(decisions) == len({n for n, _ in samples})
    selected: list[dict[str, Any]] = [d for d in decisions if d["status"] == "applied"]
    assert [d["shapes"][0][0] for d in selected] == ([] if winner is None else [winner])
    for d in decisions:
        rows: int = d["shapes"][0][0]
        if rows == winner:
            assert d["costs"]["profile_weight"] == aggregate
            assert d["costs"]["weighted_score_gain"] == aggregate * (
                d["costs"]["score_before"] - d["costs"]["score_after"]
            )
        elif rows == 1:
            assert "already minimizes" in d["reason"]
        elif d["costs"]["profile_weight"] == 0:
            assert d["reason"] == "zero profile weight"
        else:
            assert "budget" in d["reason"]
    executable: nn.Module = plan.compile()
    with torch.no_grad():
        for n in {n for n, _ in samples} | {3}:
            x: Tensor = -torch.ones(n, 16)
            torch.testing.assert_close(executable(x), model(x), atol=1e-4, rtol=1e-4)


def test_weighted_gain_uses_configured_write_cost() -> None:
    with use_config({"catalogs": {"rewrites": {"default": {"write_cost": 10.0}}}}):
        [(shape, decision)] = source_plans.matrix_chains(
            [None, (2, 8), (8, 2)],
            [(0, 1), (3, 2)],
            [((1, 2), 0.25)],
            max_variants=1,
            semantics="algebraic",
        )
    assert shape == (1, 2) and decision.apply
    assert decision.costs["score_before"] == 164
    assert decision.costs["score_after"] == 132
    assert decision.costs["weighted_score_gain"] == 8
