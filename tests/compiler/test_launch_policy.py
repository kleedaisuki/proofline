"""Compiler policy overrides, native calibration and transport across session boundaries."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import pytest

from proofline import (
    GPU_PRESETS,
    MultiFactorCalibrator,
    OperatorOptSession,
    advise_gguf_graph,
    analyze_gguf_generation,
    compare_host_device_stacks,
    emit_operator_bench_harness,
    forge_iterate,
    lower_fx_module_to_triton,
    optimize_module,
    plan_launch_strategy,
    synthesize_kernel_scaffold,
)
from proofline.compiler.forge.policy import TUNING, validate_catalogs
from proofline.compiler.tuning.search import _step_down_reg_cliff
from proofline.config import ConfigError, use_config


def test_custom_stack_and_launch_from_toml(tmp_path: Path) -> None:
    experiment: Path = tmp_path / "launch.toml"
    experiment.write_text(
        """
        [catalogs.launch_hosts.static_ffi]
        extends = "cpp_aot"
        extra_us = 0.125

        [catalogs.launch_backends.new_kernel]
        extends = "cuda_cpp_cute"
        compute = 0.5

        [catalogs.launch_policy.default]
        triton_python_wrapper_us = 42
        pdl_archs = []
        """,
        encoding="utf-8",
    )
    with use_config(experiment):
        validate_catalogs()
        stack: dict[str, Any] = compare_host_device_stacks(
            4.0, "h100", num_kernels_in_chain=5, stacks=[("static_ffi", "new_kernel")]
        )["recommended_stack"]
        assert stack["device_us_per_kernel"] == 8
        assert stack["total_wall_us"] == pytest.approx((8 + stack["dispatch_us_per_kernel"]) * 5)
        assert plan_launch_strategy(1.0, "h100")["regimes"][0]["launch_overhead_us"] == 42
        assert (
            plan_launch_strategy(1.0, "h100", triton_python_wrapper_us=48)["regimes"][0]["launch_overhead_us"]
            == 48
        )
        assert not plan_launch_strategy(1.0, "h100", num_kernels_in_chain=4)["regimes"][3]["feasible"]
    assert plan_launch_strategy(1.0, "h100", num_kernels_in_chain=4)["regimes"][3]["feasible"]
    with pytest.raises(ValueError, match="Unknown host/device stack"):
        compare_host_device_stacks(4.0, "h100", stacks=[("static_ffi", "new_kernel")])


def test_calibration_coordinates_recover_known_costs_and_round_trip() -> None:
    samples: list[tuple[tuple[float, float, float, float], float]] = [
        ((2.0, 0.0, 0.0, 0.0), 4.0),
        ((0.0, 1.0, 0.0, 0.0), 3.0),
        ((0.0, 0.0, 1.0, 0.0), 4.0),
        ((0.0, 0.0, 0.0, 1.0), 5.0),
    ] * 2
    with use_config(
        {
            "catalogs": {
                "tuning": {
                    "default": {
                        "register_cliffs": [160, 100, 96, 72],
                        "regularization": 0.0,
                        "factor_bounds": [0.0, 6.0],
                    }
                }
            }
        }
    ):
        assert _step_down_reg_cliff(128) == 100
        cal: MultiFactorCalibrator = MultiFactorCalibrator()
    assert cal.fit(samples)["objective"] == 0
    assert cal.factors_tuple == pytest.approx((2.0, 3.0, 4.0, 5.0))
    restored: MultiFactorCalibrator = MultiFactorCalibrator.from_dict(json.loads(json.dumps(cal.to_dict())))
    assert restored.loo_mape(samples) == 0.0
    assert restored.predict((1.0, 2.0, 1.0, 2.0)) == 20
    assert restored.predict((6.0, 2.0, 1.0, 2.0)) == 22
    assert restored.fit([])["n_samples"] == 0
    assert restored.loo_mape(samples[:1]) is None


@pytest.mark.parametrize("bad", [[], [128, 64], [64, 64], [True, 16]])
def test_invalid_ladder_has_precise_catalog_path(bad: list[int]) -> None:
    with use_config({"catalogs": {"tuning": {"default": {"tiles": bad}}}}):
        with pytest.raises(ConfigError, match="tuning.*tiles"):
            _ = TUNING["default"]


def test_forge_defaults_apply_at_call_time_and_yield_to_explicit_arguments() -> None:
    config: dict[str, Any] = {
        "defaults": {
            "analysis": {"gpu": "v100", "dtype": "fp16"},
            "forge": {
                "stack_gpu": "a100",
                "kernels": 4,
                "backend": "cuda",
                "rows": 24,
                "steps": 6,
                "hidden": 512,
            },
        }
    }
    with use_config(config):
        chain: dict[str, Any] = plan_launch_strategy(1.0)
        assert (chain["device"], chain["num_kernels_in_chain"]) == (GPU_PRESETS["v100"].name, 4)
        assert compare_host_device_stacks(1.0)["device"] == GPU_PRESETS["a100"].name
        assert forge_iterate(4.0)["launch_plan"]["num_kernels_in_chain"] == 4
        generated: dict[str, Any] = synthesize_kernel_scaffold("recurrent_megakernel")
        assert (generated["dtype"], generated["backend"]) == ("fp16", "cuda")
        assert generated["schedule_summary"]["num_rows"] == 24
        assert generated["schedule_summary"]["hidden_dim"] == 512
        assert generated["launch_plan"]["num_kernels_in_chain"] == 6
        explicit: dict[str, Any] = synthesize_kernel_scaffold(
            "recurrent_megakernel", "h100", dtype="bf16", backend="triton", recurrent_steps=2
        )
        assert explicit["device"] == GPU_PRESETS["h100"].name
        assert explicit["backend"] == "triton"
        assert explicit["launch_plan"]["num_kernels_in_chain"] == 2
        assert explicit["dtype"] == "bf16"


def test_fx_uses_independent_gpu_and_shared_precision_defaults() -> None:
    from torch import nn

    with use_config({"defaults": {"forge": {"fx_gpu": "a100", "dtype": "fp16"}}}):
        report: dict[str, Any] = lower_fx_module_to_triton(
            nn.Sequential(nn.Linear(32, 32), nn.ReLU()), (4, 32), verify_cpu=False
        )
        assert (report["device"], report["dtype"]) == (GPU_PRESETS["a100"].name, "fp16")


def test_session_pins_resolved_shape_and_constraints_on_resume(tmp_path: Path) -> None:
    path: Path = tmp_path / "session.json"
    config: dict[str, Any] = {
        "defaults": {
            "forge": {"m": 128, "n": 1024, "k": 512},
            "autoopt": {
                "gpu": "a100",
                "dtype": "fp16",
                "target_eff": 0.94,
                "batch_size": 1,
                "max_rounds": 7,
                "patience": 4,
                "harness_iters": 26,
                "l2_flush_mb": 0,
            },
        }
    }
    with use_config(config):
        session: OperatorOptSession = OperatorOptSession.create(path, {"mode": "family", "m": 64}, patience=2)
        assert len(session.propose_next_batch()["proposed_candidates"]) == 1
        assert "iters=26, l2_flush_mb=0" in session.state["bench_harness_code"]
    with use_config({"defaults": {"forge": {"m": 16, "n": 32, "k": 64}, "autoopt": {"gpu": "h100"}}}):
        resumed: OperatorOptSession = OperatorOptSession.load(path)
        state: dict[str, Any] = resumed.state
        assert state["spec"] == {"mode": "family", "family": "gemm", "m": 64, "n": 1024, "k": 512, "batch": 1}
        assert (state["gpu_spec"], state["dtype"], state["target_efficiency"]) == ("a100", "fp16", 0.94)
        assert (state["max_rounds"], state["patience"]) == (7, 2)
        # A partial pre-configuration session carries the original package dimensions.
        del state["spec"]["n"]
        resumed.save()
        assert OperatorOptSession.load(path).state["spec"]["n"] == 4096


def test_harness_uses_the_same_domain_checks_as_config_validation() -> None:
    with use_config({"defaults": {"autoopt": {"harness_iters": 2}}}):
        with pytest.raises(ValueError, match="harness_iters"):
            validate_catalogs()
        with pytest.raises(ValueError, match="harness_iters"):
            emit_operator_bench_harness({}, [])
        assert "iters=3," in emit_operator_bench_harness({}, [], iters=3)


def test_standalone_schedule_templates_preserve_bound_compiler_workloads() -> None:
    import torch
    from torch import Tensor, nn

    class Attention(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            return torch.nn.functional.scaled_dot_product_attention(x, x, x, is_causal=False)

    config: dict[str, Any] = {
        "defaults": {
            "analysis": {"gpu": "v100", "dtype": "fp32"},
            "schedule": {
                "batch": 97,
                "gpu": "a100",
                "dtype": "fp16",
                "mla_rank": 32,
                "paged_kv_block": 16,
                "v_head_dim": 24,
                "kv_dtype": "fp8",
                "weight_dtype": "fp8",
                "gated_mlp": False,
            },
        }
    }
    model: nn.Module = nn.Sequential(nn.Linear(256, 512), nn.ReLU())
    base: dict[str, Any] = lower_fx_module_to_triton(model, (2, 8, 256), "h100", dtype="bf16")
    expected: dict[str, dict[str, Any]] = {
        family: synthesize_kernel_scaffold(family, "h100", dtype="bf16") for family in ("attention", "moe")
    }
    with use_config(config):
        for family, scaffold in expected.items():
            generated: dict[str, Any] = synthesize_kernel_scaffold(family, "h100", dtype="bf16")
            assert generated["schedule_summary"] == scaffold["schedule_summary"]
            assert generated["code"] == scaffold["code"]
        lowered: dict[str, Any] = lower_fx_module_to_triton(model, (2, 8, 256), "h100", dtype="bf16")
        assert lowered["kernels"] == base["kernels"]
        optimized: dict[str, Any] = optimize_module(
            Attention(), (1, 4, 32, 64), "h100", dtype="bf16", depth="kernel"
        )
    attention: dict[str, Any] = optimized["non_gemm_schedules"]["attention"][0]["problem"]
    assert attention["batch"] == 1 and attention["num_kv_heads"] == 4
    assert attention["head_dim"] == attention["v_head_dim"] == 64
    assert attention["dtype"] == attention["kv_dtype"] == "bf16"
    assert attention["causal"] is False
    assert attention["mla_kv_lora_rank"] is None and attention["paged_kv_block_size"] is None


def test_gguf_advice_prices_the_requested_batch_and_phase(tmp_path: Path) -> None:
    path: Path = tmp_path / "model.gguf"
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
    with use_config({"defaults": {"serving": {"batch_size": 5, "gen_len": 0, "prompt_len": 1024}}}):
        prompt: dict[str, Any] = advise_gguf_graph(path, spec_tokens=4)
        measured: dict[str, Any] = analyze_gguf_generation(path, gen_len=0)
        assert prompt["roofline_floor_ms"] == round(1000 * measured["TTFT_floor_s"], 3)
        decode: dict[str, Any] = advise_gguf_graph(path, batch_size=3, prompt_len=48, gen_len=5)
        reference: dict[str, Any] = analyze_gguf_generation(path, batch_size=3, prompt_len=48, gen_len=5)
        assert decode["roofline_floor_ms"] == round(reference["TPOT_no_draft_floor_ms"], 3)


def test_gguf_offload_inherits_the_decoded_cache_layout(tmp_path: Path) -> None:
    # A host-only table triggers placement while leaving KV as the sole device resident.
    path: Path = tmp_path / "ngram.gguf"
    name: bytes = b"ngram.weight"
    path.write_bytes(
        struct.pack("<4sIQQQ", b"GGUF", 3, 1, 0, len(name)) + name + struct.pack("<IQQIQ", 2, 32, 32, 1, 0)
    )
    with use_config({"defaults": {"fit": {"quant": "bf16"}}}):
        advice: dict[str, Any] = advise_gguf_graph(
            path, prompt_len=4096, gen_len=16, batch_size=3, kv_dtype="q4_0"
        )
        generation: dict[str, Any] = analyze_gguf_generation(
            path, prompt_len=4096, gen_len=16, batch_size=3, kv_dtype="q4_0"
        )
    placement: dict[str, Any] = next(
        item["details"] for item in advice["prescriptions"] if item["category"] == "tiered_moe_and_ngram_offload"
    )
    assert placement["quant_label"] == "GGUF/KV-Q4_0"
    assert placement["verify_tokens_M"] == 3
    assert placement["pinned_backbone_and_kv_GiB"] == round(generation["vram_kv_allocated_GiB"], 3)
