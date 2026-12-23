"""Serving decisions remain comparable between auto search and pinned layouts."""

from __future__ import annotations

from typing import Any

from proofline.fleet.cluster_serving import (
    analyze_adaptive_depth_batching,
    analyze_cluster_inference,
)
from proofline.serving.models import LLMConfig


def test_asymmetric_placement_matches_fixed_mode_replay() -> None:
    model: LLMConfig = LLMConfig()
    depth: dict[int, float] = {1: 0.75, 4: 0.25}
    workload: dict[str, Any] = {
        "world_size": 17,
        "request_mix": [
            {"weight": 3, "prompt_len": 128, "gen_len": 64},
            {"weight": 1, "prompt_len": 512, "gen_len": 128},
        ],
        "prefill_tp": 2,
        "decode_tp": 3,
        "loop_depth_dist": depth,
    }
    automatic: dict[str, Any] = analyze_cluster_inference(model, "h100", **workload)
    assert automatic["workload"]["prompt_len_mean"] == 224
    assert automatic["workload"]["prompt_len_p99"] == 512
    assert automatic["workload"]["gen_len_mean"] == 80
    assert automatic["selected"] == automatic[automatic["recommended_mode"]]
    split: dict[str, Any] = automatic["pd_disaggregated"]
    assert (
        split["prefill_replicas"] * 2
        + split["decode_replicas"] * 3
        + split["idle_gpus"]
        == 17
    )
    for mode in ("colocated", "pd_disaggregated"):
        fixed: dict[str, Any] = analyze_cluster_inference(
            model, "h100", mode=mode, **workload
        )
        assert fixed["selected"] == automatic[mode]
        row: dict[str, Any] = fixed["selected"]
        batch: int = row.get("batch_per_replica") or row["decode_batch_per_replica"]
        assert fixed["adaptive_depth_comparison"] == analyze_adaptive_depth_batching(
            depth, batch
        )


def test_infeasible_placements_retain_distinct_causes_and_depth_diagnostic() -> None:
    report: dict[str, Any] = analyze_cluster_inference(
        LLMConfig(),
        "h100",
        world_size=1,
        vram_reserve_gib=100,
        loop_depth_dist={2: 1.0},
    )
    assert report["colocated"]["reason"] == "weights_plus_kv_exceed_vram"
    assert report["pd_disaggregated"]["reason"] == "world_size_too_small_for_p_plus_d"
    assert report["adaptive_depth_comparison"] == analyze_adaptive_depth_batching(
        {2: 1.0}, 32
    )
