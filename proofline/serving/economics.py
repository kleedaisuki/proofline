"""Host projection of native serving decisions to the established report schema."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from proofline._native import inference
from proofline.hardware.devices import GPU
from proofline.serving.deployment import Offer, Study, prepare_study
from proofline.serving.generation import PREFILL_ONLY
from proofline.serving.models import LLMConfig
from proofline.serving.quantization import LLMQuantSpec

if TYPE_CHECKING:
    from proofline._native import deployment


def _scale_device_for_tp(device: GPU, tp: int) -> GPU:
    """Aggregate resources within one replica; collectives are charged separately."""
    if tp <= 1:
        return device

    def scaled(rate: float | None) -> float | None:
        return None if rate is None else float(rate) * tp

    return replace(
        device,
        name=f"{tp}x{device.name}",
        F=float(device.F) * tp,
        BW=float(device.BW) * tp,
        F_fp32=scaled(device.F_fp32),
        F_tf32=scaled(device.F_tf32),
        F_fp8=scaled(device.F_fp8),
        F_int8=scaled(device.F_int8),
        F_fp4=scaled(device.F_fp4),
        sram_bytes=float(device.sram_bytes) * tp,
        vram_gb=float(device.vram_gb) * tp,
        usable_vram_gb=scaled(device.usable_vram_gb),
        hourly_usd=float(device.hourly_usd) * tp,
        sm_count=device.sm_count * tp,
        format_rates=tuple((key, rate * tp) for key, rate in device.format_rates),
    )


def _batch(row: deployment.Batch, replicas: int, generated: int) -> dict[str, Any]:
    point: inference.BatchPoint = row.latency
    output: deployment.Rate = row.output
    total: deployment.Rate = row.total
    data: dict[str, Any] = {
        "batch_per_replica": point.batch,
        "active_concurrency_fleet": point.batch * replicas,
        "TTFT_ms": round(point.ttft_ms, 2),
        "TPOT_ms": round(point.tpot_ms, 3),
        "meets_slo": row.meets_slo,
        "output_tok_per_s": round(output.tokens_per_second, 1),
        "total_tok_per_s": round(total.tokens_per_second, 1),
        "usd_per_1m_output_tokens": round(output.usd_per_million, 4),
        "usd_per_1m_total_tokens": round(total.usd_per_million, 4),
    }
    if not generated:
        data.update(
            output_metrics_status=PREFILL_ONLY,
            input_tok_per_s=data["total_tok_per_s"],
            usd_per_1m_input_tokens=data["usd_per_1m_total_tokens"],
        )
    return data


def _split(split: deployment.Split | None) -> dict[str, Any] | None:
    if split is None:
        return None
    point: inference.BatchPoint = split.decode
    return {
        "prefill_replicas": split.prefill_replicas,
        "decode_replicas": split.decode_replicas,
        "prefill_gpus": split.prefill_replicas * split.degree,
        "decode_gpus": split.decode_replicas * split.degree,
        "decode_batch_per_replica": point.batch,
        "TTFT_ms": round(point.ttft_ms, 2),
        "TPOT_ms": round(point.pure_tpot_ms, 3),
        "output_tok_per_s": round(split.output.tokens_per_second, 1),
        "usd_per_1m_output_tokens": round(split.output.usd_per_million, 4),
    }


def _summary(
    offer: Offer, result: deployment.Outcome, generated: int
) -> dict[str, Any]:
    rate: deployment.Rate = result.objective
    throughput: float = round(rate.tokens_per_second, 1)
    price: float = round(rate.usd_per_million, 4)
    data: dict[str, Any] = {
        "quant_label": offer.label,
        "num_gpus": offer.request.devices,
        "tp_degree": result.degree,
        "dp_replicas": result.replicas,
        "fits_vram": result.fits_vram,
        "meets_slo": result.meets_slo,
        "recommended_mode": result.mode.name,
        "vram_weights_GiB": round(result.weights_bytes / 1024**3, 3),
        "kv_per_seq_MiB": round(result.cache_bytes / 1024**2, 3),
        "best_output_tok_per_s": throughput if generated else 0.0,
        "best_usd_per_1m_output_tokens": price if generated else 0.0,
    }
    if not generated:
        best: deployment.Batch | None = result.colocated
        data.update(
            output_metrics_status=PREFILL_ONLY,
            best_input_tok_per_s=throughput,
            best_usd_per_1m_input_tokens=price,
            best_prefill_ms=round(best.latency.ttft_ms, 2)
            if best is not None
            else None,
        )
    return data


def report(study: Study, offer: Offer, result: deployment.Outcome) -> dict[str, Any]:
    scenario: deployment.Scenario = study.scenario
    chosen: deployment.Batch | None = result.colocated
    replicas: int = result.replicas
    generated: int = scenario.generated
    return {
        "model": study.model,
        "device": offer.device,
        "prompt_len": scenario.prompt,
        "gen_len": generated,
        "prefix_cache_hit_rate": scenario.prefix_hit,
        "ttft_slo_ms": scenario.ttft_ms,
        "tpot_slo_ms": scenario.tpot_ms,
        "fleet_hourly_usd": round(result.fleet_hourly_usd, 3),
        **_summary(offer, result, generated),
        "max_kv_batch_per_replica": result.max_batch,
        "colocated_best": _batch(chosen, replicas, generated)
        if chosen is not None
        else None,
        "pd_disaggregated_best": _split(result.disaggregated),
        "batch_sweep": [_batch(point, replicas, generated) for point in result.grid],
    }


def sweep_report(
    study: Study,
    offers: Sequence[Offer],
    results: Sequence[deployment.Outcome],
    count: int,
) -> tuple[list[dict[str, Any]], str]:
    scope: str = "single_gpu" if count == 1 else "multi_gpu_cluster"
    return [
        {
            **_summary(offer, outcome, study.scenario.generated),
            "weight_fmt": offer.fmt,
            "kv_dtype": offer.kv_dtype,
            "group_size": offer.group_size,
            "sweep_scope": scope,
        }
        for offer, outcome in zip(offers, results, strict=True)
    ], scope


def analyze_serving_slo(
    cfg: LLMConfig,
    gpu: GPU | str | None = None,
    *,
    num_gpus: int = 1,
    prompt_len: int | None = None,
    gen_len: int | None = None,
    quant: LLMQuantSpec | str | None = None,
    ttft_slo_ms: float | None = None,
    tpot_slo_ms: float | None = None,
    prefix_cache_hit_rate: float | None = None,
    kv_pool_util: float | None = None,
    hourly_usd: float | None = None,
    chunked_prefill: bool | None = None,
    allow_pd_disagg: bool | None = None,
    vram_reserve_gib: float | None = None,
) -> dict[str, Any]:
    """Rank fleet layouts using raw native timings against TTFT and TPOT targets."""
    study: Study = prepare_study(
        cfg,
        prompt_len=prompt_len,
        gen_len=gen_len,
        ttft_slo_ms=ttft_slo_ms,
        tpot_slo_ms=tpot_slo_ms,
        prefix_cache_hit_rate=prefix_cache_hit_rate,
        kv_pool_util=kv_pool_util,
        vram_reserve_gib=vram_reserve_gib,
        allow_pd_disagg=allow_pd_disagg,
        chunked_prefill=chunked_prefill,
    )
    offer: Offer = study.offer(gpu, quant, num_gpus=num_gpus, hourly_usd=hourly_usd)
    return report(study, offer, study.request.assess(offer.request))


def compare_serving_economics(
    cfg: LLMConfig,
    device_specs: Sequence[str | GPU],
    *,
    prompt_len: int | None = None,
    gen_len: int | None = None,
    quant: LLMQuantSpec | str | None = None,
    ttft_slo_ms: float | None = None,
    tpot_slo_ms: float | None = None,
    prefix_cache_hit_rate: float | None = None,
) -> list[dict[str, Any]]:
    """Compare SLO-constrained Goodput and `$/1M output tokens` across multiple GPU/cluster specs."""
    study: Study = prepare_study(
        cfg,
        prompt_len=prompt_len,
        gen_len=gen_len,
        ttft_slo_ms=ttft_slo_ms,
        tpot_slo_ms=tpot_slo_ms,
        prefix_cache_hit_rate=prefix_cache_hit_rate,
    )
    offers: list[Offer] = [study.offer(device, quant) for device in device_specs]
    ranked: list[deployment.Comparison] = study.request.compare(
        [offer.request for offer in offers]
    )
    return [report(study, offers[row.offer], row.outcome) for row in ranked]
