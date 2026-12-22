"""Verify that catalog changes reach all observable sides of an inference plan."""

from __future__ import annotations

import pickle
from dataclasses import replace
from typing import Any

import pytest
from proofline.llm_moe import (
    LLMConfig,
    LLMQuantSpec,
    analyze_llm_generation,
    analyze_serving_slo,
    llm_quantization_sweep,
    prove_llm_trajectory_z3,
    resolve_llm_config,
)

from proofline.config import ConfigError, use_config
from proofline.hardware.devices import GPU, GPU_PRESETS
from proofline.serving.gguf import _ggml_tensor_payload_bytes


def test_custom_precision_sweep_is_resolved_per_snapshot() -> None:
    cfg: LLMConfig = resolve_llm_config("llama3-8b")
    overlay: dict[str, Any] = {
        "catalogs": {
            "formats": {"w6": {"storage_bytes": 0.75, "activation_bytes": 2}},
            "quantization": {
                "w6": {"extends": "w8a16", "kv_dtype": "fp8", "group_metadata_bytes": 4}
            },
            "quantization_sweeps": {
                "default": {"formats": [{"fmt": "w6", "group_size": 64}]}
            },
        },
    }
    with use_config(overlay):
        first: dict[str, Any]
        (first,) = llm_quantization_sweep(cfg)
        assert first["weight_bytes_per_elem"] == 0.8125
        assert first["act_bytes_per_elem"] == 2
        assert first["kv_bytes_per_elem"] == 1
        with use_config({"catalogs": {"quantization": {"w6": {"kv_dtype": "fp16"}}}}):
            second: dict[str, Any]
            (second,) = llm_quantization_sweep(cfg)
            assert second["Q_kv_read_total_MB"] == first["Q_kv_read_total_MB"] * 2
        assert llm_quantization_sweep(cfg) == [first]
    with pytest.raises(ValueError, match="w6"):
        analyze_llm_generation(cfg, quant="w6")


def test_checkpoint_dequant_coefficients_and_explicit_cache_format() -> None:
    model: LLMConfig = resolve_llm_config("llama3-8b")
    quant: LLMQuantSpec = LLMQuantSpec("nvfp4", kv_dtype="bf16")
    original: dict[str, Any] = analyze_llm_generation(
        model, "v100", prompt_len=4096, quant=quant
    )
    with use_config({"catalogs": {"quantization": {"nvfp4": {"unpack_cost": 0}}}}):
        fast: dict[str, Any] = analyze_llm_generation(
            model, "v100", prompt_len=4096, quant=quant
        )
        assert fast["kv_dtype"] == original["kv_dtype"] == "bf16"
        assert fast["dequant_overhead_us"] == 0 < original["dequant_overhead_us"]
        assert fast["T_decode_total_ms"] == original["T_decode_total_ms"]
        assert fast["T_prefill_us"] == original["T_prefill_floor_us"]
    assert (
        analyze_llm_generation(model, "v100", prompt_len=4096, quant=quant) == original
    )


@pytest.mark.parametrize("stride", [1, 7, 32, 127, 16384])
def test_sparse_windowed_cache_counts_distinct_read_and_retention(stride: int) -> None:
    cfg: LLMConfig = LLMConfig(
        n_layers=5,
        n_kv_heads=2,
        sliding_window=75,
        num_sliding_layers=3,
        num_full_layers=2,
        sparse_attn_kv_budget=60,
    )
    prompt: int = 20
    decoded: int = 2061
    with use_config(
        {"catalogs": {"serving": {"inference": {"compressed_kv_stride": stride}}}}
    ):
        row: dict[str, Any] = analyze_llm_generation(
            cfg, "h100", prompt_len=prompt, gen_len=decoded, batch_size=3, quant="bf16"
        )
    unit: int = cfg.kv_elements_per_token_per_layer() * 2
    positions: list[int] = [
        min(n, 60) + n // stride for n in range(prompt, prompt + decoded)
    ]
    expected: int = sum(2 * p + 3 * min(p, 75) for p in positions)
    assert row["Q_kv_read_total_MB"] == (3 * unit * expected) / 1e6
    assert row["kv_bytes_per_sequence"] == unit * (2 * (prompt + decoded) + 3 * 75)


def test_serving_overrides_change_parallelism_and_candidate_grid() -> None:
    cfg: LLMConfig = resolve_llm_config("llama3-8b")
    with use_config(
        {
            "catalogs": {
                "serving": {
                    "inference": {
                        "tp_degrees": [3],
                        "batch_growth": 2,
                        "allow_pd_disagg": False,
                    }
                }
            }
        }
    ):
        row: dict[str, Any] = analyze_serving_slo(cfg, "6xh100", quant="fp8")
        assert (row["tp_degree"], row["dp_replicas"]) == (3, 2)
        assert [r["batch_per_replica"] for r in row["batch_sweep"][:4]] == [1, 2, 4, 8]
        assert row["pd_disaggregated_best"] is None
        with pytest.raises(ValueError, match="tp_degrees"):
            analyze_serving_slo(cfg, "2xh100")
    with (
        use_config(
            {"catalogs": {"serving": {"inference": {"compressed_kv_stride": 0}}}}
        ),
        pytest.raises(ConfigError, match="compressed_kv_stride"),
    ):
        analyze_llm_generation(cfg, "h100")


def test_certificates_follow_native_compressed_stream() -> None:
    pytest.importorskip("z3")
    cfg: LLMConfig = resolve_llm_config("qwen3.8-flash-next")
    with use_config(
        {"catalogs": {"serving": {"inference": {"compressed_kv_stride": 3}}}}
    ):
        result: dict[str, Any] = prove_llm_trajectory_z3(
            cfg, gen_len=11, prompt_len=32768, batch_size=8
        )
        assert result["proven"]
        assert result["T_decode_total_ms"] > 0


def test_packed_geometry_rounds_up_every_row_and_honors_scope() -> None:
    with use_config(
        {"catalogs": {"ggml": {"sample": {"id": 310, "elements": 32, "bytes": 25}}}}
    ):
        assert _ggml_tensor_payload_bytes((33, 2, 4), 310) == 2 * 25 * 2 * 4
    assert _ggml_tensor_payload_bytes((33, 2, 4), 310) == 33 * 2 * 4 * 2


def test_legacy_config_state_and_profile_selection() -> None:
    model: LLMConfig = LLMConfig(kv_lora_rank=256)
    # Reconstruct the historical instance payload, without the newer field.
    vars(model).pop("mla_rope_default")
    saved: bytes = pickle.dumps(model)
    with use_config(
        {
            "defaults": {
                "serving": {
                    "policy": "alternate",
                    "prompt_len": 9,
                    "gen_len": 6,
                    "quant": "fp16",
                },
                "fit": {"gpu": "4xh100", "quant": "w4a16", "gen_len": 3},
            },
            "catalogs": {
                "serving": {"alternate": {"extends": "inference", "tp_degrees": [2]}},
                "model_formats": {"native": {"defaults": {"mla_rope_default": 96}}},
            },
        }
    ):
        restored: LLMConfig = pickle.loads(saved)
        row: dict[str, Any] = analyze_llm_generation(restored)
        assert row["kv_bytes_per_sequence"] == (256 + 96) * restored.n_layers * 2 * (
            9 + 6
        )
        assert row["quant_label"] == "FP16/KV-FP16"
        fit: dict[str, Any] = analyze_serving_slo(restored)
        assert (fit["num_gpus"], fit["tp_degree"], fit["gen_len"]) == (4, 2, 3)
        assert fit["quant_label"] == "W4A16/KV-BF16"
    assert restored.rope_width == 96


def test_compute_plateau_has_a_stable_low_latency_tie_break() -> None:
    # Under a compute bottleneck, doubling the decode batch doubles its time.
    # Equal throughput should therefore select one request, including when a
    # change of summation order moves the last few bits of the quotient.
    gpu: GPU = replace(GPU_PRESETS["h100"], F=1e13, F_fp32=1e13, BW=3e13, tau_graph=0.0)
    result: dict[str, Any] = analyze_serving_slo(
        LLMConfig(),
        gpu,
        num_gpus=4,
        prompt_len=1,
        gen_len=64,
        quant="bf16",
        tpot_slo_ms=8000,
        ttft_slo_ms=50000,
    )
    assert result["pd_disaggregated_best"]["decode_batch_per_replica"] == 1
