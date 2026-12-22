"""Public training workflows preserve decision scope across hypothetical interventions."""

from dataclasses import replace
from typing import Any

import pytest

from proofline import GPU_PRESETS, analyze_cluster_training, recommend_cluster_training
from proofline.fleet.profiles import ClusterReliabilitySpec
from proofline.hardware.devices import GPU
from proofline.serving.models import LLMConfig


def test_training_tariff_changes_cost_but_preserves_search_and_goodput() -> None:
    gpu: GPU = GPU_PRESETS["h100"]
    model: LLMConfig = LLMConfig()
    free: dict[str, Any] = recommend_cluster_training(
        model, replace(gpu, hourly_usd=0.0), world_size=64
    )
    paid: dict[str, Any] = recommend_cluster_training(
        model, replace(gpu, hourly_usd=3.0), world_size=64
    )
    assert free["num_candidates_evaluated"] == paid["num_candidates_evaluated"]
    assert free["num_fitting"] == paid["num_fitting"]
    assert [row["strategy"] for row in free["top_candidates"]] == [
        row["strategy"] for row in paid["top_candidates"]
    ]
    assert free["best"]["usd_per_1t_tokens"] == 0
    assert paid["best"]["fleet_hourly_usd"] == 192
    assert paid["best"]["usd_per_1t_tokens"] > 0
    assert free["best"]["step_breakdown_ms"] == paid["best"]["step_breakdown_ms"]


def test_checkpoint_intervention_replays_as_independent_run() -> None:
    model: LLMConfig = LLMConfig()
    sync: ClusterReliabilitySpec = ClusterReliabilitySpec(
        checkpoint_mode="sync_object_store"
    )
    baseline: dict[str, Any] = analyze_cluster_training(
        model, "h100", world_size=64, reliability=sync
    )
    candidate: dict[str, Any] = analyze_cluster_training(
        model,
        "h100",
        world_size=64,
        reliability=replace(sync, checkpoint_mode="async_local_nvme"),
        include_roi_levers=False,
    )
    intervention: dict[str, Any] = next(
        item
        for item in baseline["roi_levers"]
        if item["lever_id"] == "switch_async_nvme_ckpt"
    )
    assert candidate["roi_levers"] == []
    assert candidate["effective_goodput_mfu_pct"] == intervention["new_goodput_mfu_pct"]
    assert intervention["saved_usd_per_1t_tokens"] == pytest.approx(
        baseline["usd_per_1t_tokens"] - candidate["usd_per_1t_tokens"]
    )
