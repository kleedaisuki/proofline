"""Launch controls must depend on native outcomes, not rendered report keys."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from proofline.commands.fitting import FitRequest, ServingPlan, fit
from proofline.presentation.launch import emit_launch_configs
from proofline.serving import economics
from proofline.serving.models import resolve_llm_config


def test_fleet_launch_is_independent_of_report_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request: FitRequest = FitRequest(
        "llama3-8b", "4xh100", 1024, 256, "w4a16", 1000, 50, 0.25, []
    )
    complete: ServingPlan = fit(request)

    def abbreviated(*args: Any) -> dict[str, Any]:
        return {"gen_len": request.gen_len}

    monkeypatch.setattr(economics, "report", abbreviated)
    abbreviated_plan: ServingPlan = fit(request)
    assert abbreviated_plan.slo == {"gen_len": request.gen_len}
    assert abbreviated_plan.launch == complete.launch


def test_fit_replays_direct_emitter_for_pinned_and_partial_placements() -> None:
    request: FitRequest = FitRequest(
        "deepseek-v3", "h100", 1024, 256, "w4a16", 1000, 50, 0.25, [], host_ram_gb=512
    )
    for size, pinned in ((512, True), (8, False)):
        plan: ServingPlan = fit(replace(request, host_ram_gb=size))
        assert plan.offload is not None
        assert plan.offload["fits_tiered_vram_plus_host"] is pinned
        assert ("-ot " in plan.launch["llama_cpp"]) is pinned
        replay: dict[str, Any] = emit_launch_configs(
            resolve_llm_config(request.target),
            request.gpu,
            model_ref=request.target,
            quant=request.quant,
            prompt_len=request.prompt_len,
            gen_len=request.gen_len,
            slo_report=plan.slo,
            offload_report=plan.offload,
        )
        assert replay == plan.launch


def test_supplied_offload_resolves_external_weight_format_without_generation_probe() -> (
    None
):
    launch: dict[str, Any] = emit_launch_configs(
        resolve_llm_config("deepseek-v3"),
        "h100",
        quant="external-gguf",
        gen_len=0,
        slo_report={"fits_vram": False},
        offload_report={
            "fits_tiered_vram_plus_host": True,
            "host_offloaded_expert_layers": 5,
            "pinned_backbone_and_kv_GiB": 32,
            "routed_expert_pool_GiB": 128,
        },
    )
    assert "-ot " in launch["llama_cpp"]
    assert "128.0 GiB" in launch["notes"][0]
