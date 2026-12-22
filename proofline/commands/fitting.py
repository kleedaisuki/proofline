"""Serving plan composition shared by the fit CLI and RPC wire formats."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from proofline.commands.application import Report, _parse_gpu_spec
from proofline.commands.targets import resolve_target
from proofline.config import effective_settings

if TYPE_CHECKING:
    from proofline.hardware.devices import GPU
    from proofline.serving.models import LLMConfig


@dataclass(frozen=True, slots=True)
class FitRequest:
    target: str
    gpu: str
    prompt_len: int
    gen_len: int
    quant: str
    ttft_slo_ms: float
    tpot_slo_ms: float
    prefix_cache_hit_rate: float
    compare_gpus: list[str] | None
    sweep: str | None = None
    online: bool = False
    host_ram_gb: float | None = None
    host_bw_gbs: float | None = None


@dataclass(frozen=True, slots=True)
class ServingPlan:
    gpu: GPU
    count: int
    slo: Report
    sweep: list[Report]
    scope: str
    offload: Report | None
    launch: Report
    economics: list[Report] | None

    def cli_payload(self) -> Report:
        result: Report = {
            **self.slo,
            "sweep": self.sweep,
            "sweep_scope": self.scope,
            "sweep_num_gpus": self.count,
            "moe_offload": self.offload,
            "launch_configs": self.launch,
        }
        if self.economics is not None:
            result["economics"] = self.economics
        return result

    def mcp_payload(self) -> Report:
        result: Report = {
            "slo": self.slo,
            "quant_sweep": self.sweep,
            "quant_sweep_scope": self.scope,
            "quant_sweep_num_gpus": self.count,
            "moe_offload": self.offload,
            "launch_configs": self.launch,
        }
        if self.economics is not None:
            result["economics_comparison"] = self.economics
        return result


def fit(request: FitRequest) -> ServingPlan:
    from proofline.presentation.launch import emit_launch_configs
    from proofline.serving.economics import (
        analyze_serving_slo,
        compare_serving_economics,
    )
    from proofline.serving.models import resolve_llm_config

    target: str = resolve_target(request.target, None).spec
    cfg: LLMConfig = resolve_llm_config(target, allow_hub=request.online)
    gpu: GPU
    count: int
    gpu, count = _parse_gpu_spec(request.gpu)
    workload: dict[str, Any] = {
        "prompt_len": request.prompt_len,
        "gen_len": request.gen_len,
        "ttft_slo_ms": request.ttft_slo_ms,
        "tpot_slo_ms": request.tpot_slo_ms,
        "prefix_cache_hit_rate": request.prefix_cache_hit_rate,
    }
    slo: Report = analyze_serving_slo(cfg, gpu, num_gpus=count, quant=request.quant, **workload)
    sweep: list[Report]
    scope: str
    policy: Report = effective_settings("fit")
    sweep, scope = _fit_quantization_sweep(cfg, gpu, num_gpus=count, sweep=request.sweep, **workload)
    host: dict[str, Any] = {
        "prompt_len": request.prompt_len,
        "gen_len": request.gen_len,
        "quant": request.quant,
        "host_ram_gb": policy["host_ram_gb"] if request.host_ram_gb is None else request.host_ram_gb,
        "host_bw_gbs": policy["host_bw_gbs"] if request.host_bw_gbs is None else request.host_bw_gbs,
    }
    offload: Report | None = None
    if cfg.is_moe and count == 1 and not slo["fits_vram"]:
        from proofline.serving.routing import analyze_moe_offload_placement

        offload = analyze_moe_offload_placement(cfg, gpu, **host)
    launch: Report = emit_launch_configs(
        cfg,
        gpu,
        num_gpus=count,
        slo_report=slo,
        offload_report=offload,
        model_ref=target,
        **host,
    )
    economics: list[Report] | None = None
    compare: list[str] | tuple[str, ...] | None = request.compare_gpus
    if compare is None:
        compare = policy["compare_gpus"]
    if compare:
        economics = compare_serving_economics(cfg, compare, quant=request.quant, **workload)
    return ServingPlan(gpu, count, slo, sweep, scope, offload, launch, economics)


def _fit_quantization_sweep(
    cfg: LLMConfig,
    gpu: GPU,
    *,
    num_gpus: int,
    prompt_len: int,
    gen_len: int,
    ttft_slo_ms: float,
    tpot_slo_ms: float,
    prefix_cache_hit_rate: float,
    sweep: str | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Run SLO-aware quantization sweep at the exact hardware scale (1 GPU vs multi-GPU cluster)."""
    from proofline.serving.economics import analyze_serving_slo
    from proofline.serving.quantization import LLMQuantSpec, quantization_formats

    eff_n_gpu: int = max(1, int(num_gpus))
    scope: str = "single_gpu" if eff_n_gpu == 1 else "multi_gpu_cluster"

    try:
        specs: tuple[LLMQuantSpec, ...] = quantization_formats(sweep)
    except KeyError as exc:
        raise ValueError(f"unknown catalogs.quantization_sweeps entry {exc}") from exc
    rows: list[dict[str, Any]] = []
    for spec in specs:
        # A platform fallback (e.g. V100 KV-FP16) applies equally to the
        # calculation and the metadata displayed alongside its result.
        sp: LLMQuantSpec = spec.for_device(gpu)
        sr: Report = analyze_serving_slo(
            cfg,
            gpu,
            num_gpus=eff_n_gpu,
            prompt_len=prompt_len,
            gen_len=gen_len,
            quant=sp,
            ttft_slo_ms=ttft_slo_ms,
            tpot_slo_ms=tpot_slo_ms,
            prefix_cache_hit_rate=prefix_cache_hit_rate,
        )
        rows.append(
            {
                "quant_label": sr["quant_label"],
                "weight_fmt": sp.fmt,
                "kv_dtype": sp.effective_kv_dtype,
                "group_size": sp.group_size,
                "num_gpus": eff_n_gpu,
                "sweep_scope": scope,
                "tp_degree": sr["tp_degree"],
                "dp_replicas": sr["dp_replicas"],
                "fits_vram": sr["fits_vram"],
                "meets_slo": sr["meets_slo"],
                "recommended_mode": sr["recommended_mode"],
                "vram_weights_GiB": sr["vram_weights_GiB"],
                "kv_per_seq_MiB": sr["kv_per_seq_MiB"],
                "best_output_tok_per_s": sr["best_output_tok_per_s"],
                "best_usd_per_1m_output_tokens": sr["best_usd_per_1m_output_tokens"],
                **{
                    key: sr[key]
                    for key in (
                        "output_metrics_status",
                        "best_input_tok_per_s",
                        "best_usd_per_1m_input_tokens",
                        "best_prefill_ms",
                    )
                    if key in sr
                },
            }
        )
    return rows, scope
