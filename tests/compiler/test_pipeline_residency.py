"""Pipeline mechanism invariants and integration with request-local policy."""

from __future__ import annotations

import random
from fractions import Fraction
from typing import Any

import pytest
from proofline.advisor import diagnose
from proofline.megakernel import analyze_inter_kernel_boundaries
from proofline.optimizer import optimize_module
from torch import Tensor, nn

from proofline._native import pipeline
from proofline.compiler.plans.operators import _edge_streaming_tile_ready_frac_exact
from proofline.compiler.plans.policy import current_policy
from proofline.config import use_config
from proofline.graph.ir import ComputeDAG, OpNode
from proofline.graph.trace import IncompleteTraceError


def _dense_reference(
    parents: list[list[int]],
    outputs: list[Fraction],
    reads: list[Fraction],
    capacity: Fraction,
    budget: Fraction,
) -> list[tuple[int, int, Fraction]]:
    """Direct occupancy per producer and time slot; independent of the range tree."""
    grants: list[tuple[int, int, Fraction]] = []
    size: int = len(parents)
    held: list[list[Fraction]] = [[Fraction(0)] * size for _ in range(size)]
    for consumer, predecessors in enumerate(parents):
        remaining: Fraction = reads[consumer]
        for producer in predecessors:
            if outputs[producer] > capacity:
                continue
            free: Fraction = min(
                capacity - sum(held[p][t] for p in range(size) if p != producer) for t in range(producer, consumer)
            )
            grant: Fraction = min(free, outputs[producer], remaining, budget)
            if grant > 0:
                for t in range(producer, consumer):
                    held[producer][t] = max(held[producer][t], grant)
                grants.append((producer, consumer, grant))
                budget -= grant
                remaining -= grant
    return grants


@pytest.mark.parametrize("scale", [Fraction(1), Fraction(2, 3), Fraction(2**90)])
def test_native_matches_dense_residency(scale: Fraction) -> None:
    rng: random.Random = random.Random(134)
    for size in range(2, 22):
        parents: list[list[int]] = [rng.sample(range(i), rng.randrange(i + 1)) for i in range(size)]
        outputs: list[Fraction] = [rng.randrange(25) * scale for _ in range(size)]
        reads: list[Fraction] = [rng.randrange(40) * scale for _ in range(size)]
        capacity: Fraction = 19 * scale
        budget: Fraction = rng.randrange(2, 120) * scale
        expected: list[tuple[int, int, Fraction]] = _dense_reference(
            parents, outputs, reads, capacity, budget
        )
        assert pipeline.allocate_exact(parents, outputs, reads, capacity, budget) == expected
        if scale == 1:
            assert pipeline.allocate_bytes(
                parents,
                [int(value) for value in outputs],
                [int(value) for value in reads],
                int(capacity),
                int(budget),
            ) == expected


def test_stable_order_and_diagnostics() -> None:
    assert pipeline.stable_order([[], [0], [], [1]]) == [2, 3, 1, 0]
    with pytest.raises(ValueError, match="cycle"):
        pipeline.stable_order([[1], [0]])
    with pytest.raises(ValueError, match="distinct predecessors"):
        pipeline.allocate_bytes([[], [0, 0]], [1, 1], [1, 1], 100, 100)


def test_streaming_uses_the_configured_tile_and_exact_slice_alignment() -> None:
    producer: dict[str, Any] = {
        "n_ctas": 4,
        "out_shape": (4, 1536),
        "family": "reduction",
        "is_shape_preserving_reduction": True,
        "reduction_contiguous_slice": True,
        "reduction_slice_elems": 1536,
    }
    consumer: dict[str, Any] = {
        "n_ctas": 7,
        "out_shape": (4, 1536),
        "family": "pointwise",
        "op": "relu",
    }
    with use_config({"catalogs": {"pipeline": {"default": {"tiles": {"elementwise_elements": 1000}}}}}):
        # [1536, 3072) intersects tiles 1, 2, 3. Only four of seven are ready.
        assert _edge_streaming_tile_ready_frac_exact(producer, consumer) == Fraction(4, 7)
    assert pipeline.max_intersections(2**62, 2**62, 2**62 - 1) == 2


def test_custom_pipeline_affects_real_ledger_and_restores_defaults() -> None:
    nodes: list[OpNode] = [
        OpNode(i, "add", "elementwise", 64, 0, 0, 256, 0, 0, attrs={"out_shape": (64,)}, parents=(i - 1,) if i else ())
        for i in range(4)
    ]
    graph: ComputeDAG = ComputeDAG("chain", nodes, dtype="bf16", input_bytes=128, output_bytes=128)
    baseline: dict[str, Any] = analyze_inter_kernel_boundaries(graph, "h100")
    assert baseline["l2_handoff_saved_mb"] > 0
    with use_config(
        {
            "defaults": {"pipeline": {"policy": "cacheless"}},
            "catalogs": {
                "pipeline": {
                    "cacheless": {
                        "extends": "default",
                        "launch": {"l2_share": 0.0, "fixed_registers": 17},
                    }
                }
            },
        }
    ):
        changed: dict[str, Any] = analyze_inter_kernel_boundaries(graph, "h100")
        assert changed["l2_handoff_saved_mb"] == 0
        assert changed["hbm_megakernel_mb_raw"] > baseline["hbm_megakernel_mb_raw"]
        assert changed["resource_wall"]["unified_regs_per_thread"] == 49
    assert analyze_inter_kernel_boundaries(graph, "h100") == baseline
    with pytest.raises(ValueError, match="l2_share"):
        with use_config({"catalogs": {"pipeline": {"default": {"launch": {"l2_share": 1.5}}}}}):
            current_policy()


def test_raw_trace_is_shared_and_incomplete_paths_cannot_be_ranked() -> None:
    class Counted(nn.Module):
        calls: int = 0

        def forward(self, x: Tensor) -> Tensor:
            Counted.calls += 1
            return x.relu()

    model: Counted = Counted()
    # One regular and one canonical trace. Neither metering nor microarchitecture
    # should execute another forward, which could take a different control path.
    assert diagnose(model, (16, 16), gpu="h100", quiet=True)["ok"]
    assert Counted.calls == 2
    Counted.calls = 0
    plan: dict[str, Any] = optimize_module(model, (16, 16), gpu="h100", depth="graph")
    assert Counted.calls == 2
    assert plan["bounds_summary_us"]["dag_work_valid"]
    with pytest.raises(IncompleteTraceError):
        optimize_module(nn.Linear(32, 16), (16, 16), gpu="h100", depth="graph")
