"""Replay Python plans from the same configuration as the CLI and MCP."""

from __future__ import annotations

from typing import Any

import pytest

from proofline import (
    GPU_PRESETS,
    ConcurrentWorkloadSpec,
    analyze_concurrent_workloads,
    analyze_diffusion_generation,
    analyze_distributed_llm,
    analyze_grpo_step,
    analyze_lora_training,
    analyze_training_saturation,
    recommend_optimal_parallelism,
    reconcile_cluster_evidence,
    residual_gpu_envelope,
    sweep_optimal_job_packing,
    workload_from_llm,
    workload_from_module,
)
from proofline.commands.verbs.plan import PlanRequest
from proofline.config import ConfigError, load_config, use_config, validate_config
from proofline.serving.models import LLMConfig, resolve_llm_config


def test_direct_plans_share_command_values_and_explicit_arguments_win() -> None:
    cfg: LLMConfig = resolve_llm_config("llama3-8b")
    scoped: dict[str, Any] = {
        "analysis": {"gpu": "b200", "dtype": "fp32"},
        "plan": {"gpu": "h100", "dtype": "fp16"},
        "plan_lora": {
            "lora_rank": 24,
            "base_quant": "fp8",
            "batch_size": 5,
            "seq_len": 320,
        },
        "plan_grpo": {
            "lora_rank": 12,
            "prompt_len": 112,
            "gen_len": 20,
            "group_size": 3,
            "batch_size": 2,
        },
        "plan_parallel": {"world_size": 2},
        "fleet_api": {
            "lora_checkpointing": False,
            "lora_target_modules": 4,
            "post_training_reserve_gib": 0.0,
            "grpo_ref_on_gpu": False,
            "parallel_global_batch_size": 6,
            "parallel_gen_len": 9,
        },
    }

    def command(mode: str) -> dict[str, Any]:
        return PlanRequest(
            mode=mode, target="llama3-8b", gpu="h100", dtype="fp16"
        ).execute()

    with use_config({"defaults": scoped}):
        lora: dict[str, Any] = analyze_lora_training(cfg)
        assert lora == command("lora")
        assert lora["activation_checkpointing"] is False
        assert lora["trainable_params_M"] == round(32 * 4 * 2 * 4096 * 24 / 1e6, 3)
        assert lora["usable_vram_GiB"] == round(
            GPU_PRESETS["h100"].usable_vram_bytes(0) / 1024**3, 3
        )
        assert (
            analyze_lora_training(cfg, rank=7, activation_checkpointing=True)[
                "lora_rank"
            ]
            == 7
        )
        assert analyze_grpo_step(cfg) == command("grpo")
        assert analyze_grpo_step(cfg, lora_rank=0)["lora_rank"] == 0
        assert recommend_optimal_parallelism(llm_config=cfg) == command("parallel")
        with use_config({"defaults": {"plan": {"gpu": "3xh100"}}}):
            assert analyze_grpo_step(cfg)["num_gpus"] == 3
            assert analyze_grpo_step(cfg, num_gpus=1)["num_gpus"] == 1
            assert recommend_optimal_parallelism(llm_config=cfg)["world_size"] == 3
            assert (
                recommend_optimal_parallelism(llm_config=cfg, world_size=1)[
                    "world_size"
                ]
                == 1
            )
        assert recommend_optimal_parallelism(llm_config=cfg)["world_size"] == 2


def test_grpo_standalone_convention_survives_snapshot_export() -> None:
    cfg: LLMConfig = resolve_llm_config("llama3-8b")
    with use_config(load_config(discover=False)) as snapshot:
        shipped: dict[str, Any] = analyze_grpo_step(cfg)
        assert shipped["device"] == GPU_PRESETS["h100"].name
        with use_config(snapshot.to_dict()):
            assert analyze_grpo_step(cfg) == shipped
        with use_config(
            {
                "defaults": {"analysis": {"gpu": "2xb200"}},
                "catalogs": {"training": {"lora": {"grpo_gpu": None}}},
            }
        ):
            assert analyze_grpo_step(cfg) == analyze_grpo_step(cfg, "2xb200")


def test_module_and_diffusion_defaults_follow_the_active_invocation() -> None:
    from torch import nn

    model: nn.Module = nn.Linear(128, 128)
    sample: tuple[int, int] = (4, 128)
    with use_config(
        {
            "defaults": {
                "analysis": {"gpu": "h100", "dtype": "fp32"},
                "legacy": {"grad_accum": 3},
                "plan_diffusion": {"steps": 17},
                "fleet_api": {
                    "cfg_scale": 0.0,
                    "training_reserve_gib": 5.0,
                    "training_fused_optimizer": True,
                },
            }
        }
    ):
        workload: ConcurrentWorkloadSpec = workload_from_module(model, sample)
        assert workload == workload_from_module(
            model, sample, GPU_PRESETS["h100"], dtype="fp32", grad_accum_steps=3
        )
        assert workload.W_tc_flops == 0 and workload.W_alu_flops > 0
        result: dict[str, Any] = analyze_training_saturation(model, sample)
        assert result == analyze_training_saturation(
            model,
            sample,
            GPU_PRESETS["h100"],
            dtype="fp32",
            grad_accum_steps=3,
            vram_reserve_gib=5.0,
            fused_optimizer=True,
        )
        with use_config({"defaults": {"plan": {"gpu": "b200", "dtype": "bf16"}}}):
            diffusion: dict[str, Any] = analyze_diffusion_generation(model, sample)
            assert (
                diffusion["device"] == GPU_PRESETS["b200"].name
                and diffusion["dtype"] == "bf16"
            )
            assert diffusion["num_steps"] == 17 and diffusion["cfg_multiplier"] == 1
            assert (
                analyze_diffusion_generation(model, sample, num_steps=9, cfg_scale=2)[
                    "num_steps"
                ]
                == 9
            )


def test_distinct_workload_and_parallel_horizons_and_packing() -> None:
    cfg: LLMConfig = resolve_llm_config("llama3-8b")
    with use_config(
        {
            "defaults": {
                "analysis": {"gpu": "h100"},
                "legacy": {
                    "prompt_len": 350,
                    "batch_size": 2,
                    "quant": "fp8",
                    "bg_tc_util_pct": 35.0,
                },
                "fleet_api": {
                    "parallel_gen_len": 11,
                    "workload_gen_len": 3,
                    "packing_max_jobs": 4,
                    "packing_reserve_gib": 5.0,
                    "packing_mode": "shared_process_packed",
                },
            }
        }
    ):
        assert analyze_distributed_llm(cfg) == analyze_distributed_llm(
            cfg, prompt_len=350, batch_size=2, gen_len=11
        )
        job: ConcurrentWorkloadSpec = workload_from_llm(cfg)
        assert job == workload_from_llm(
            cfg, prompt_len=350, batch_size=2, quant="fp8", gen_len=3
        )
        assert analyze_concurrent_workloads([job, job]) == analyze_concurrent_workloads(
            [job, job], mode="shared_process_packed", vram_reserve_gib=5.0
        )
        assert len(sweep_optimal_job_packing(job)["curve"]) == 4
        assert residual_gpu_envelope().F == pytest.approx(GPU_PRESETS["h100"].F * 0.65)
        assert residual_gpu_envelope(tc_util_pct=0.0).F == GPU_PRESETS["h100"].F


def test_reconciliation_and_configuration_errors_point_at_the_active_setting() -> None:
    prediction: dict[str, Any] = {
        "kind": "cluster_training",
        "T_step_ideal_ms": 100.0,
        "ettr": 1.0,
    }
    measured: list[dict[str, float]] = [{"step_time_ms": 111.0}]
    with use_config({"defaults": {"cluster": {"tolerance_pct": 4.0}}}):
        assert (
            reconcile_cluster_evidence(prediction, training_log=measured)[
                "overall_status"
            ]
            == "REFUTED"
        )
        assert (
            reconcile_cluster_evidence(
                prediction, training_log=measured, tolerance_pct=20.0
            )["overall_status"]
            == "CONFIRMED"
        )
    with pytest.raises(ConfigError, match=r"cluster_topology\.default_gpu"):
        validate_config(
            {"defaults": {"cluster_topology": {"default_gpu": "missing-gpu"}}}
        )
    with pytest.raises(ConfigError, match=r"fleet_api\.packing_mode"):
        validate_config({"defaults": {"fleet_api": {"packing_mode": "missing-mode"}}})
