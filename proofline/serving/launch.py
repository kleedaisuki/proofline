"""Translate resolved fleet and host resources for native launch planning."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from proofline._native import launch_plan
from proofline.config import settings
from proofline.hardware.devices import GPU

if TYPE_CHECKING:
    from proofline.serving.routing import OffloadStudy


def plan_launch(
    cfg: Any,
    device: GPU,
    devices: int,
    quant: str,
    prompt: int,
    generated: int,
    sizing: launch_plan.LaunchSizing,
    *,
    host_ram_gb: float,
    host_bw_gbs: float,
    dist_strategy: Any = None,
) -> tuple[launch_plan.LaunchPlan, dict[str, Any] | None]:
    policy: Mapping[str, Any] = settings("launch")
    target: launch_plan.LaunchTarget = launch_plan.LaunchTarget(
        devices=devices,
        layers=int(getattr(cfg, "n_layers", 0)),
        prompt=int(prompt),
        generated=int(generated),
        moe=bool(getattr(cfg, "is_moe", False)),
        tp=int(getattr(dist_strategy, "tp", 0) or 0),
        pp=int(getattr(dist_strategy, "pp", 0) or 0),
        dp=int(getattr(dist_strategy, "dp", 0) or 0),
        ep=int(getattr(dist_strategy, "ep", 0) or 0),
    )
    options: launch_plan.LaunchPolicy = launch_plan.LaunchPolicy(
        max_fallback_seqs=policy["max_fallback_seqs"],
        max_parallel=policy["max_parallel"],
        minimum_weights_bytes=policy["minimum_weights_gib"] * 1024**3,
        usable_bytes=device.usable_vram_bytes(reserve_gib=policy["vram_reserve_gib"]),
    )
    study: OffloadStudy | None = None
    if sizing.evaluate_expert_offload:
        from proofline.serving.routing import prepare_offload

        study = prepare_offload(
            cfg,
            device,
            quant=quant,
            prompt_len=prompt,
            gen_len=generated,
            host_ram_gb=host_ram_gb,
            host_bw_gbs=host_bw_gbs,
        )
    plan: launch_plan.LaunchPlan = launch_plan.plan_launch(
        target, options, sizing, study.request if study else None
    )
    return plan, study.report(
        plan.offload
    ) if study and plan.offload is not None else None
