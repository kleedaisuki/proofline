"""Contract laws for the native fusion kernel and policy-driven planner."""

from __future__ import annotations

import itertools
from graphlib import CycleError, TopologicalSorter
from typing import Any

import pytest

from proofline._native.fusion import Graph
from proofline.compiler.fusion.policy import attention_search, spatial_search
from proofline.config import use_config


def test_convexity_matches_contraction_across_all_four_node_dags() -> None:
    ids: tuple[int, ...] = (91, 4, 17, 26)
    pairs: list[tuple[int, int]] = list(itertools.combinations(ids, 2))
    edge_bits: int
    members: tuple[int, ...]
    for edge_bits in range(1 << len(pairs)):
        parents: dict[int, list[int]] = {node: [] for node in ids}
        i: int
        u: int
        v: int
        for i, (u, v) in enumerate(pairs):
            if (edge_bits >> i) & 1:
                parents[v].append(u)
        graph: Graph = Graph(ids, list(parents.values()))
        size: int
        for size in range(1, len(ids) + 1):
            for members in itertools.combinations(ids, size):
                # Contract members into a single representative and let graphlib
                # detect paths passing through external nodes independently.
                owner: dict[int, int] = {node: members[0] if node in members else node for node in ids}
                sorter: TopologicalSorter = TopologicalSorter()
                for v in ids:
                    sorter.add(owner[v], *(owner[u] for u in parents[v] if owner[u] != owner[v]))
                try:
                    sorter.prepare()
                except CycleError:
                    assert not graph.convex(members)
                    assert graph.quotient([members]) is None
                else:
                    assert graph.convex(members)
                    assert graph.quotient([members]) == [0]


def test_quotient_preserves_parallel_edges_and_checks_all_groups() -> None:
    graph: Graph = Graph([9, 2, 4, 5], [[-1], [], [9, 9], [2]])
    assert graph.quotient([[9], [2], [4], [5]]) == [1, 3, 0, 2]
    assert graph.convex([9, 5]) and graph.convex([2, 4])
    assert graph.quotient([[9, 5], [2, 4]]) is None
    with pytest.raises(ValueError, match="Overlapping"):
        graph.quotient([[9, 5], [9]])
    with pytest.raises(ValueError, match="topological"):
        Graph([9, 2], [[2], []])


def test_override_drives_real_forward_and_backward_contracts() -> None:
    import torch
    from torch import Tensor, nn

    from proofline import plan_fusion_blueprint

    class Attention(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            return torch.nn.functional.scaled_dot_product_attention(x, x, x)

    def plan() -> dict[str, Any]:
        return plan_fusion_blueprint(Attention(), (1, 2, 256, 64), "h100", include_backward=True)

    def tile(result: dict[str, Any]) -> tuple[int, int]:
        forward: dict[str, Any] = next(
            k["tile_config"] for k in result["kernels"] if k["backend"] == "flash_attention"
        )
        backward: dict[str, Any] = next(
            k["tile_config"] for k in result["backward_kernels"] if k["bwd_role"] == "attn_bwd"
        )
        return forward["B_r"], backward["B_r"]

    original: tuple[int, int] = tile(plan())
    assert min(original) > 16
    with use_config({"catalogs": {"fusion": {"attention": {"rows": [16], "columns": [16]}}}}):
        result: dict[str, Any] = plan()
        assert tile(result) == (16, 16)
        assert result["training_step_summary"]["all_kernels_acyclic"]
    assert tile(plan()) == original


def test_policy_validation() -> None:
    with pytest.raises(ValueError, match="threads"):
        with use_config({"catalogs": {"fusion": {"attention": {"threads": [0]}}}}):
            attention_search(32, 1024)
    with pytest.raises(ValueError, match="tiles"):
        with use_config({"catalogs": {"fusion": {"spatial": {"tiles": [[16]]}}}}):
            spatial_search()


def test_architecture_and_roundoff_assumptions_follow_the_same_snapshot() -> None:
    import torch
    from torch import Tensor, nn

    from proofline import plan_fusion_blueprint

    class Example(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            return torch.nn.functional.scaled_dot_product_attention(x, x, x)

    config: dict[str, Any] = {
        "defaults": {"verify_ptx": {"input_bound": 2.75}},
        "catalogs": {
            "architectures": {"custom_math": {"extends": "sm90", "approximate_exp": False}},
            "devices": {"custom_device": {"extends": "h100", "arch": "custom_math"}},
        },
    }
    with use_config(config):
        plan: dict[str, Any] = plan_fusion_blueprint(Example(), (1, 2, 256, 64), "custom_device")
        kernel: dict[str, Any] = next(k for k in plan["kernels"] if k["backend"] == "flash_attention")
        assert kernel["fp_error_bound"]["input_bound"] == 2.75
        assert kernel["fp_error_bound"]["approx_exp"] is False


def test_tile_preference_is_hardware_scoped() -> None:
    with use_config({"catalogs": {"fusion": {"attention": {"threads": [72, 127, 256]}}}}):
        assert attention_search(32, 1024).policy.threads == (96, 128, 256)
        assert attention_search(64, 128).policy.threads == (128,)
        assert attention_search(16, 64).policy.reduction_threads == 64


def test_paired_timeline_has_independent_floors_and_shared_precedence() -> None:
    from proofline._native.fusion import Timing, timeline

    baseline: Timing
    candidate: Timing
    jobs: list[tuple[tuple[float, ...], tuple[float, ...], bool]] = [
        ((3, 0, 0, 0, 10), (4, 0, 0, 0, 0), True),
        ((1, 0, 0, 0, 2), (7, 0, 0, 0, 0), False),
        ((2, 0, 0, 0, 3), (2, 0, 0, 0, 0), True),
    ]
    baseline, candidate = timeline(jobs, [(1, 2), (0, 2)], (1, 1, 1, 1))
    assert baseline.makespan == baseline.traffic == 15
    assert candidate.makespan == 9
    assert candidate.serialized == 6 and candidate.parallel == 7
    with pytest.raises(ValueError, match="Cyclic"):
        timeline(jobs, [(1, 0), (0, 1)], (1, 1, 1, 1))


def test_python_defaults_and_explicit_parameters_match_the_frontend() -> None:
    from torch import nn

    from proofline import plan_fusion_blueprint

    with use_config({"defaults": {"analysis": {"gpu": "h100", "dtype": "fp32"}}}):
        plan: dict[str, Any] = plan_fusion_blueprint(nn.ReLU(), (2, 16))
        assert plan["device"] == "H100"
        assert plan["dtype"] == "fp32"
        explicit: dict[str, Any] = plan_fusion_blueprint(nn.ReLU(), (2, 16), gpu="h200", dtype="bf16")
        assert explicit["device"] == "H200"
        assert explicit["dtype"] == "bf16"
