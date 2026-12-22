"""Distributed plans, config boundaries and batched decode against the original model."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from proofline import (
    GPU_PRESETS,
    INTERCONNECT_PRESETS,
    ParallelStrategy,
    analyze_collective,
    analyze_distributed_llm,
    infer_interconnect,
    qwen3_8_flash_next_config,
    recommend_optimal_parallelism,
)
from proofline.config import ConfigError, use_config
from proofline.hardware.devices import GPU


def test_new_interconnect_and_rule_are_scoped() -> None:
    device: GPU = replace(GPU_PRESETS["h100"], arch="research-chip")
    original: str = infer_interconnect(device).name
    custom: dict[str, Any] = {
        "catalogs": {
            "interconnects": {
                "laboratory": {
                    "extends": "nvswitch_nvlink4",
                    "bw_uni_gbs": 200.0,
                    "ranks_per_node": 16,
                }
            },
            "interconnect_rules": {
                "prototype": {
                    "priority": 100,
                    "arch": device.arch,
                    "fabric": "laboratory",
                }
            },
        }
    }
    with use_config(custom):
        assert infer_interconnect(device).name == "laboratory"
        assert infer_interconnect(device, original).name == original
        # A directional bandwidth of 200 GB/s transports 2 MB in 10 us.
        assert (
            analyze_collective("p2p", 2_000_000, 16, device)["T_bandwidth_us"] == 10.0
        )
        with use_config(
            {"catalogs": {"interconnects": {"laboratory": {"bw_uni_gbs": 100.0}}}}
        ):
            assert (
                analyze_collective("p2p", 2_000_000, 16, device)["T_bandwidth_us"]
                == 20.0
            )
        assert (
            analyze_collective("p2p", 2_000_000, 16, device)["T_bandwidth_us"] == 10.0
        )
    assert "laboratory" not in INTERCONNECT_PRESETS
    assert infer_interconnect(device).name == original


@pytest.mark.parametrize(
    ("catalog", "key", "changes"),
    [
        ("interconnects", "nvswitch_nvlink4", {"ranks_per_node": 0}),
        ("interconnects", "nvswitch_nvlink4", {"supports_multicast": "false"}),
        ("interconnect_rules", "hopper", {"fabric": "missing"}),
        ("parallel_policy", "default", {"gradient_overlap": 1.1}),
    ],
)
def test_invalid_catalog_points_to_source(
    catalog: str, key: str, changes: dict[str, Any]
) -> None:
    with (
        use_config({"catalogs": {catalog: {key: changes}}}),
        pytest.raises(ConfigError, match=rf"catalogs\.{catalog}\.{key}"),
    ):
        analyze_collective("all_reduce", 1024, 8, GPU_PRESETS["h100"])


def test_native_mixed_partition_trajectory() -> None:
    # Frozen reference: 29fd769. Sequence-parallel backbone uses two TP primitives;
    # expert TP uses one, so each has a different available overlap window.
    strategy: ParallelStrategy = ParallelStrategy(
        tp=4,
        dp=2,
        ep=4,
        zero_stage=3,
        sequence_parallel=True,
        num_microbatches=4,
        comm_protocol="symmetric_sol",
        async_tp_overlap=True,
    )
    report: dict[str, Any] = analyze_distributed_llm(
        qwen3_8_flash_next_config(),
        GPU_PRESETS["h100"],
        strategy,
        prompt_len=395,
        gen_len=185,
        batch_size=16,
    )
    assert report["TTFT_ms"] == pytest.approx(64.37375058149254)
    assert report["TPOT_mean_ms"] == pytest.approx(9.27984089877101)
    assert report["tp_comm_per_tok_ms"] == pytest.approx(1.0398583466666667)
    assert report["ep_comm_per_tok_ms"] == pytest.approx(0.73216)


def test_search_policy_constrains_candidates_without_changing_layout_mechanism() -> (
    None
):
    kwargs: dict[str, Any] = {
        "world_size": 8,
        "gpu": GPU_PRESETS["h100"],
        "llm_config": qwen3_8_flash_next_config(),
        "phase": "decode",
        "global_batch_size": 8,
        "gen_len": 64,
        "objective": "min_latency",
    }
    all_layouts: dict[str, Any] = recommend_optimal_parallelism(**kwargs)
    assert all_layouts["num_candidates"] == 382
    assert all_layouts["best"]["strategy"]["tp"] == 8
    with use_config(
        {"catalogs": {"parallel_policy": {"default": {"sequence_parallel": [False]}}}}
    ):
        restricted: dict[str, Any] = recommend_optimal_parallelism(**kwargs)
    assert restricted["num_candidates"] < all_layouts["num_candidates"]
    assert restricted["best"] == all_layouts["best"]
    assert not any(
        row["strategy"]["sequence_parallel"] for row in restricted["pareto_frontier"]
    )


def test_module_partition_uses_configured_overlaps_and_optimizer() -> None:
    from torch import nn

    from proofline import analyze_distributed_module

    layer: nn.Module = nn.Linear(128, 128, bias=False, device="meta")
    plan: ParallelStrategy = ParallelStrategy(dp=2)
    with use_config(
        {
            "catalogs": {
                "parallel_policy": {
                    "default": {
                        "gradient_overlap": 0.0,
                        "optimizer": "sgd",
                        "reserve_gib": 3.0,
                    }
                }
            }
        }
    ):
        report: dict[str, Any] = analyze_distributed_module(
            layer, (32, 128), GPU_PRESETS["h100"], plan
        )
        assert report["comm_overlapped_us"] == 0.0
        assert report["opt_work_flops_per_gpu"] == 2 * 128**2
        assert report["usable_vram_per_gpu_GiB"] == 77.0
        explicit: dict[str, Any] = analyze_distributed_module(
            layer,
            (32, 128),
            GPU_PRESETS["h100"],
            plan,
            phase="fwd",
            vram_reserve_gib=1.0,
        )
        assert explicit["phase"] == "forward"
        assert explicit["opt_work_flops_per_gpu"] == 0.0
        assert explicit["usable_vram_per_gpu_GiB"] == 79.0
