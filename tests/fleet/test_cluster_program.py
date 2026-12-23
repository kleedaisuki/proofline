"""Fleet policy is late-bound; layout search and one-by-one evaluation agree."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from proofline.config import ConfigError, use_config
from proofline.fleet import profiles
from proofline.fleet.cluster_scale import (
    CLUSTER_STORAGE_PRESETS,
    CLUSTER_TOPOLOGY_PRESETS,
    analyze_adaptive_depth_batching,
    analyze_cluster_collective,
    analyze_cluster_inference,
    analyze_cluster_training,
    default_reliability,
    infer_cluster_topology,
    recommend_cluster_training,
)
from proofline.serving.models import LLMConfig, deepseek_v3_config


def test_new_site_and_placement_share_one_snapshot() -> None:
    config: Path = Path(__file__).resolve().parents[2] / "examples" / "fleet.toml"
    cfg: LLMConfig = LLMConfig()
    before: profiles.ClusterTopologySpec = infer_cluster_topology("h100")
    with use_config(config):
        profiles.validate_catalogs()
        assert infer_cluster_topology() is CLUSTER_TOPOLOGY_PRESETS["test_site"]
        assert default_reliability().restart_recovery_min == 6.0
        search: dict[str, Any] = recommend_cluster_training(cfg)
        assert search["num_candidates_evaluated"] == search["num_fitting"] == 1
        best: dict[str, Any] = search["best"]
        assert best["strategy"]["dp"] == 6 and best["reliability"]["num_nodes"] == 4
        assert best["storage"] == CLUSTER_STORAGE_PRESETS["test_fs"].to_dict()
        assert best["reliability"]["checkpoint_mode"] == "sync_parallel_fs"
        assert best == analyze_cluster_training(cfg, **best["strategy"])
        assert best["strategy"]["activation_checkpointing"] == "site"
        assert best["topology"]["name"] == "test_site"
        assert infer_cluster_topology("h100", before) is before
    assert infer_cluster_topology("h100") is before
    assert "test_site" not in CLUSTER_TOPOLOGY_PRESETS


def test_cached_fabric_and_model_respect_nested_overrides() -> None:
    cfg: LLMConfig = LLMConfig()
    topo: profiles.ClusterTopologySpec = infer_cluster_topology("h100")

    def exchange() -> float:
        return analyze_cluster_collective("all_to_all", 1 << 26, 64, topo)["T_collective_us"]

    def optimizer_size() -> float:
        report: dict[str, Any] = analyze_cluster_training(cfg, "h100", include_roi_levers=False)
        return report["vram_breakdown_GiB"]["optimizer"]

    old: float = exchange()
    adamw: float = optimizer_size()
    with use_config({"catalogs": {"fleet": {"wire": {"overlap_residual": 1.0}}}}):
        assert exchange() > old
        with use_config(
            {"catalogs": {"model_formats": {"native": {"mlp_matrices": {"swiglu": 2}}}}}
        ):
            assert optimizer_size() < adamw
        assert optimizer_size() == adamw
    assert exchange() == old
    with use_config({"catalogs": {"optimizers": {"adamw": {"state_bytes": 2.0}}}}):
        assert optimizer_size() == pytest.approx(adamw / 2, abs=0.001)
    assert optimizer_size() == adamw


def test_configured_training_grid_native_roundtrip() -> None:
    cfg: LLMConfig = deepseek_v3_config()
    with use_config(
        {
            "catalogs": {
                "fleet": {
                    "search": {
                        "tp": [1, 2],
                        "pp": [8, 16],
                        "ep": [32, 64],
                        "schedules": ["1f1b", "dualpipe"],
                        "zero": [1, 2, 3],
                        "overlap": [True, False],
                        "micro_batch": 2,
                    }
                }
            }
        }
    ):
        report: dict[str, Any] = recommend_cluster_training(
            cfg, "gb200", world_size=1024, global_batch_seqs=2048, quant="fp8"
        )
        assert report["num_candidates_evaluated"] == 96
        assert len(report["top_candidates"]) == 5
        for row in report["top_candidates"]:
            single: dict[str, Any] = analyze_cluster_training(
                cfg,
                "gb200",
                world_size=1024,
                global_batch_seqs=2048,
                micro_batch_seqs=2,
                quant="fp8",
                include_roi_levers=False,
                **row["strategy"],
            )
            assert row == {key: single[key] for key in row}
        json.dumps(report, allow_nan=False)


def test_service_distribution_uses_support_not_dense_range() -> None:
    # At B=2 both requests draw the short path with probability .25.
    result: dict[str, Any] = analyze_adaptive_depth_batching({1: 0.5, 10**9: 0.5}, 2)
    assert result["synchronous_expected_max_steps"] == 750000000.25
    assert result["synchronous_batch_p50_steps"] == 10**9
    with use_config(
        {
            "catalogs": {
                "fleet": {"serving": {"target_utilization": 0.65, "layerwise_exposure": 0.05}}
            }
        }
    ):
        report: dict[str, Any] = analyze_cluster_inference(
            LLMConfig(), "h100", mode="pd_disaggregated"
        )
        assert report["selected"]["utilization_rho"] == 0.65
        kv: dict[str, Any] = report["selected"]["kv_transfer"]
        assert kv["exposed_ttft_ms"] == pytest.approx(0.05 * kv["raw_transfer_ms"], abs=0.001)


@pytest.mark.parametrize(
    ("section", "setting", "invalid"),
    [
        ("wire", "bandwidth_floor", 0),
        ("search", "tp", [1, 0]),
        ("training", "min_ep_share", 0.9),
        ("serving", "kv_congestion_cap", 1.0),
        ("routing", "rules", [{"topology": "missing", "names": "not a list"}]),
    ],
)
def test_config_errors_identify_fleet_row(section: str, setting: str, invalid: Any) -> None:
    with (
        pytest.raises(ConfigError, match="fleet." + section),
        use_config({"catalogs": {"fleet": {section: {setting: invalid}}}}),
    ):
        profiles._POLICY[section]


def test_context_parallel_layout_can_be_the_only_feasible_workload() -> None:
    model: LLMConfig = LLMConfig()
    search: dict[str, Any] = {
        "tp": [2],
        "pp": [2],
        "cp": [1, 3],
        "schedules": ["interleaved_1f1b"],
        "sequence_parallel": [False],
        "zero": [2],
    }
    with use_config({"catalogs": {"fleet": {"search": search}}}):
        # DP=6 at CP=1 needs more sequences than the global batch; CP=3 admits DP=2.
        result: dict[str, Any] = recommend_cluster_training(
            model, "h100", world_size=24, global_batch_seqs=2
        )
        assert result["num_candidates_evaluated"] == 1
        strategy: dict[str, Any] = result["best"]["strategy"]
        assert (strategy["dp"], strategy["cp"], strategy["sequence_parallel"]) == (2, 3, False)
        assert result["best"] == analyze_cluster_training(
            model, "h100", world_size=24, global_batch_seqs=2, **strategy
        )
