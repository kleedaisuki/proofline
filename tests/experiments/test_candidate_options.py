"""Public AutoLoop boundaries accept read-only reports and nested schedule options."""

from __future__ import annotations

from types import MappingProxyType
from typing import Any

import torch
from torch import nn

from proofline.experiments.autoloop import (
    OnlineResidualCalibrator,
    diagnose_optimization_gap,
    prune_and_rank_candidates,
)


def test_readonly_schedule_has_identical_identity_and_solution() -> None:
    problem: dict[str, int] = {
        "num_experts": 2,
        "total_tokens": 32,
        "top_k_experts": 1,
        "hidden_dim": 256,
        "ffn_dim": 512,
    }
    options: dict[str, object] = {"routing_counts": (16, 16), "skew_factor": "1.0"}
    candidate: dict[str, Any] = {
        "id": "balanced",
        "standalone_kernel": True,
        "kind": "moe",
        "problem": problem,
        "config": options,
    }
    frozen: MappingProxyType[str, Any] = MappingProxyType(
        {
            **candidate,
            "problem": MappingProxyType(problem),
            "config": MappingProxyType(options),
        }
    )
    baseline: dict[str, float] = {"T_stage_fwd_us": 1000.0}
    expected: dict[str, Any] = prune_and_rank_candidates(baseline, [candidate], gpu="h100")
    assert expected["kept"][0]["id"] == "balanced"
    assert prune_and_rank_candidates(baseline, [frozen], gpu="h100") == expected


def test_readonly_evidence_and_static_only_dispatch_gap() -> None:
    evidence: dict[str, float] = {"gmem_coalescing_pct": 92.0, "register_spills": 0}
    analysis: dict[str, float] = {"T_stage_fwd_us": 10.0, "T_eager_us": 13.0}
    expected: dict[str, Any] = diagnose_optimization_gap(analysis=analysis, ncu_csv=evidence)
    assert (
        diagnose_optimization_gap(analysis=analysis, ncu_csv=MappingProxyType(evidence)) == expected
    )
    assert any(
        bucket["bucket"] == "launch_and_dispatch_overhead" and bucket["estimated_gap_us"] == 3.0
        for bucket in expected["gap_buckets"]
    )
    for report in (
        diagnose_optimization_gap(analysis=analysis, measured_latency_us=15.0),
        diagnose_optimization_gap(analysis={"T_abs_floor_fwd_us": 9.0, "T_eager_us": 13.0}),
    ):
        assert all(
            bucket["bucket"] != "launch_and_dispatch_overhead" for bucket in report["gap_buckets"]
        )


def test_shortlist_mixed_rejections_and_reloaded_calibrator() -> None:
    model: nn.Module = nn.Linear(8, 8)
    inputs: torch.Tensor = torch.randn(4, 8)
    candidates: list[dict[str, Any]] = [
        {"id": "over", "model": model, "memory_budget_mb": 1e-10},
        {"id": "wrong", "model": model, "example_input": torch.randn(3, 8)},
        {"id": "second", "model": model},
        {"id": "first", "model": model},
    ]
    calibrated: OnlineResidualCalibrator = OnlineResidualCalibrator(
        [{"predicted_us": x, "measured_us": 2 * x} for x in (4.0, 8.0, 12.0)]
    )
    report: dict[str, Any] = prune_and_rank_candidates(
        model, candidates, example_input=inputs, gpu="h100", dtype="fp32",
        top_k=1, min_expected_speedup_x=1.0,
        online_calibrator=OnlineResidualCalibrator.from_dict(calibrated.to_dict()),
    )
    assert [row["id"] for row in report["kept"]] == ["first"]
    assert report["pareto_frontier"] == ["first", "second"]
    assert [(row["id"], row["prune_reason"]) for row in report["pruned"]] == [
        ("over", "PRUNED_EXCEEDS_MEMORY_BUDGET"),
        ("wrong", "PRUNED_WORKLOAD_MISMATCH"),
        ("second", "PRUNED_BELOW_TOP_K"),
    ]
    kept: dict[str, Any] = report["kept"][0]
    assert kept["calibrated_latency_us_raw"] == calibrated.predict_us(kept["est_latency_us_raw"])
    assert kept["est_speedup_vs_baseline_x"] == 1.0
