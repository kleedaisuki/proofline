"""Replay a measured histogram and change the policy without recompiling."""

import struct
from pathlib import Path
from typing import Any

import pytest
from proofline.devices import GPU_PRESETS

from proofline.config import use_config
from proofline.serving.models import LLMConfig, qwen3_8_flash_next_config
from proofline.serving.routing import (
    MoELayerConfig,
    analyze_moe_offload_placement,
    analyze_moe_routing_bounds,
)


def test_observed_expert_histogram_preserves_assignment_and_rank_costs() -> None:
    cfg: MoELayerConfig = MoELayerConfig(
        d_model=512, d_expert=1024, n_routed_experts=5, top_k=2, ep_degree=2, tile_m=8
    )
    trace: list[int] = [8, 3, 0, 0, 5]
    metrics: dict[str, Any] = analyze_moe_routing_bounds(cfg, 8, loads=trace)
    observed: dict[str, Any] = metrics["observed"]
    assert observed["loads"] == trace
    assert observed["max_rank_tokens"] == 11
    assert observed["active_routed_experts"] == 3
    assert observed["W_exact_GFLOP"] == metrics["W_exact_GFLOP"]
    assert observed["W_tile_padded_GFLOP"] > observed["W_exact_GFLOP"]
    assert observed["Q_weights_MB"] == (3 * 3 * 512 * 1024 + 512 * 5) * 2 / 1e6
    assert "observed" not in analyze_moe_routing_bounds(cfg, 8)


@pytest.mark.parametrize("loads", [[1, 1], [1, 0, 0], [1, 1, 1], [0, 2, 0], [0, -1, 2]])
def test_unrealizable_topk_histogram(loads: list[int]) -> None:
    cfg: MoELayerConfig = MoELayerConfig(n_routed_experts=3, top_k=2)
    with pytest.raises(ValueError, match="loads"):
        analyze_moe_routing_bounds(cfg, 1, loads=loads)


def test_scoped_policy_reaches_both_native_solvers() -> None:
    model: LLMConfig = qwen3_8_flash_next_config()
    common: dict[str, Any] = {
        "gpu": GPU_PRESETS["rtx5090_measured"],
        "prompt_len": 16384,
    }
    base: MoELayerConfig = MoELayerConfig()
    placement: dict[str, Any] = analyze_moe_offload_placement(model, **common)
    overlay: dict[str, Any] = {
        "catalogs": {
            "routing": {
                "default": {
                    "experts": 17,
                    "tile_m": 128,
                    "skew": 1.0,
                    "host_ram_gib": 0.0,
                    "host_bandwidth_gbs": 12.0,
                }
            }
        }
    }
    with use_config(overlay):
        cfg: MoELayerConfig = MoELayerConfig()
        assert cfg.n_routed_experts == 17 and cfg.tile_m == 128
        bounds: dict[str, Any] = analyze_moe_routing_bounds(cfg, 1024)
        assert bounds["parametric"] == bounds["worst_skewed"]
        limited: dict[str, Any] = analyze_moe_offload_placement(model, **common)
        assert limited["fits_tiered_vram_plus_host"] is False
        assert (
            limited["TPOT_cpu_expert_hybrid_ms"]
            > placement["TPOT_cpu_expert_hybrid_ms"]
        )
        assert (
            analyze_moe_offload_placement(
                model, **common, host_ram_gb=128.0, host_bw_gbs=90.0
            )
            == placement
        )
    assert MoELayerConfig() == base
    with use_config({"catalogs": {"formats": {"w4a16": {"storage_bytes": 1.0}}}}):
        larger: dict[str, Any] = analyze_moe_offload_placement(model, **common)
        assert larger["routed_expert_pool_GiB"] == pytest.approx(
            placement["routed_expert_pool_GiB"] * 2, abs=0.002
        )
    assert analyze_moe_offload_placement(model, **common) == placement


def test_gguf_tied_embedding_has_one_resident_copy(tmp_path: Path) -> None:
    # Each F16 tensor has a 16 MiB payload. Reuse the path with changed
    # metadata: cached parametric layouts must never shadow new GGUF headers.
    path: Path = tmp_path / "weights.gguf"
    names: tuple[bytes, ...]
    for names in ((b"token_embd.weight",), (b"token_embd.weight", b"output.weight")):
        header: bytearray = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(names), 0))
        idx: int
        name: bytes
        for idx, name in enumerate(names):
            header += struct.pack("<Q", len(name)) + name
            header += struct.pack("<IQQIQ", 2, 4096, 2048, 1, idx * 2**24)
        path.write_bytes(header)
        placement: dict[str, Any] = analyze_moe_offload_placement(
            path, prompt_len=0, gen_len=0
        )
        assert placement["pinned_backbone_and_kv_GiB"] == round(len(names) / 64, 3)
