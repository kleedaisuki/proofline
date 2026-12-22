"""Serving policy: enumerate replica layouts, score native batches and rank offers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from proofline._native import inference
from proofline.config import settings
from proofline.hardware.devices import GPU, parse_device_spec
from proofline.serving.generation import (
    PREFILL_ONLY,
    ServingPolicy,
    default_device,
    lower_target,
    make_plan,
    serving_policy,
)
from proofline.serving.models import LLMConfig
from proofline.serving.quantization import LLMQuantSpec, _coerce_quant_spec


def _scale_device_for_tp(device: GPU, tp: int) -> GPU:
    """Aggregate resources within one replica; collectives are charged separately."""
    if tp <= 1:
        return device
    fields: dict[str, float] = {
        key: float(value) * tp
        for key in (
            "F",
            "BW",
            "F_fp32",
            "F_tf32",
            "F_fp8",
            "F_int8",
            "F_fp4",
            "sram_bytes",
            "vram_gb",
            "usable_vram_gb",
            "hourly_usd",
        )
        if (value := getattr(device, key)) is not None
    }
    return replace(
        device,
        name=f"{tp}x{device.name}",
        sm_count=device.sm_count * tp,
        format_rates=tuple((key, rate * tp) for key, rate in device.format_rates),
        **fields,
    )


def _degrees(
    count: int, required: float, usable: float, explicit: Sequence[int]
) -> list[int]:
    if explicit:
        degrees: list[int] = sorted(
            {degree for degree in explicit if count % degree == 0}
        )
        if not degrees:
            raise ValueError(
                f"No configured tp_degrees divide the fleet of {count} devices"
            )
        return degrees
    # Powers of two, plus the full fleet so a non-power-of-two fleet is usable.
    return [
        degree
        for bit in range(count.bit_length())
        if (degree := 1 << bit) < count
        and count % degree == 0
        and required <= usable * degree
    ] + [count]


def _grid(limit: int, growth: float) -> list[int]:
    if limit <= 0:
        return []
    batches: list[int] = []
    batch: int = 1
    while batch < limit:
        batches.append(batch)
        batch = max(batch + 1, round(batch * growth))
    batches.append(limit)
    return batches


@dataclass(frozen=True)
class _Budget:
    ttft: float
    tpot: float
    hourly: float
    prompt: int
    steps: int

    def meets(self, point: inference.BatchPoint) -> bool:
        return point.ttft_ms <= self.ttft and (
            self.steps == 0 or point.tpot_ms <= self.tpot
        )

    def price(self, tokens_per_second: float) -> float:
        if self.hourly <= 0 or tokens_per_second <= 0:
            return 0.0
        return round(self.hourly / 3600 * (1e6 / tokens_per_second), 4)

    def throughput(self, point: inference.BatchPoint, replicas: int) -> float:
        if self.steps:
            return point.throughput
        # Count logical input tokens, including those served from a prefix cache.
        return (
            point.batch * replicas * self.prompt * 1e3 / point.ttft_ms
            if point.ttft_ms > 0
            else 0.0
        )

    def describe(self, point: inference.BatchPoint, replicas: int) -> dict[str, Any]:
        total: float = self.throughput(point, replicas)
        prefill: dict[str, Any] = {}
        if self.steps:
            total *= 1 + self.prompt / self.steps
        else:
            prefill = {
                "output_metrics_status": PREFILL_ONLY,
                "input_tok_per_s": round(total, 1),
                "usd_per_1m_input_tokens": self.price(total),
            }
        return {
            **prefill,
            "batch_per_replica": point.batch,
            "active_concurrency_fleet": point.batch * replicas,
            "TTFT_ms": round(point.ttft_ms, 2),
            "TPOT_ms": round(point.tpot_ms, 3),
            "meets_slo": self.meets(point),
            "output_tok_per_s": round(point.throughput, 1),
            "total_tok_per_s": round(total, 1),
            "usd_per_1m_output_tokens": self.price(point.throughput),
            "usd_per_1m_total_tokens": self.price(total),
        }


def _replica(
    cfg: LLMConfig,
    device: GPU,
    spec: LLMQuantSpec,
    policy: ServingPolicy,
    degree: int,
    replicas: int,
    prompt_tokens: int,
    chunked: bool,
) -> inference.Replica:
    latency: float = 0.0
    transfer: float = 0.0
    if degree > 1:
        link: float = max(
            policy.min_link_gbs,
            device.interconnect_bw_gbs
            or device.host_bw_gbs
            or policy.fallback_link_gbs,
        )
        collective_us: float = (
            policy.fast_collective_us
            if link >= policy.fast_link_gbs
            else policy.slow_collective_us
        )
        # Two ring collectives per decoder layer; one startup per collective.
        latency = 2 * cfg.n_layers * (collective_us * 1e-6)
        transfer = (
            2
            * cfg.n_layers
            * (2 * (degree - 1) / degree)
            * cfg.d_model
            * spec.act_bytes_per_elem()
            / (link * 1e9)
        )
    return inference.Replica(latency, transfer, float(chunked), replicas, prompt_tokens)


def _best_colocated(
    points: Sequence[inference.BatchPoint],
    plan: inference.Plan,
    replica: inference.Replica,
    replicas: int,
    budget: _Budget,
    refinements: int,
) -> inference.BatchPoint | None:
    accepted: list[inference.BatchPoint] = [pt for pt in points if budget.meets(pt)]
    if not accepted:
        return None
    lo: int = accepted[-1].batch
    hi: int = next((pt.batch for pt in points if pt.batch > lo), lo)
    # Adaptive refinement only needs one point per round. Keep these out of the
    # public geometric grid, matching the original serving report contract.
    for _ in range(refinements):
        if hi - lo <= 1:
            break
        mid: int = (lo + hi) // 2
        sample: inference.BatchPoint = plan.sweep(replica, [mid])[0]
        if budget.meets(sample):
            lo = mid
            accepted.append(sample)
        else:
            hi = mid
    return max(accepted, key=lambda pt: round(budget.throughput(pt, replicas), 1))


def _disaggregated(
    points: Sequence[inference.BatchPoint],
    replicas: int,
    degree: int,
    budget: _Budget,
) -> dict[str, Any] | None:
    if replicas < 2 or not points or points[0].ttft_ms > budget.ttft:
        return None
    eligible: list[inference.BatchPoint] = [
        pt for pt in points if pt.pure_tpot_ms <= budget.tpot
    ]
    if not eligible:
        return None

    def requests_per_second(pt: inference.BatchPoint) -> float:
        return pt.batch * 1e3 / max(pt.pure_tpot_ms, 1e-6) / budget.steps

    # Compute-bound decode can have exactly constant throughput across many
    # batches. Preserve the fastest latency on such a plateau rather than let
    # endpoint summation or a fused instruction pick an arbitrary large batch.
    peak: float = max(map(requests_per_second, eligible))
    threshold: float = peak - 8 * math.ulp(peak)
    decode: inference.BatchPoint = min(
        (point for point in eligible if requests_per_second(point) >= threshold),
        key=lambda point: (point.pure_tpot_ms, point.batch),
    )
    pre_rate: float = 1e3 / max(decode.ttft_ms, 1e-6)
    dec_rate: float = requests_per_second(decode)
    # The minimum of an increasing and a decreasing affine function peaks at
    # their intersection. Only its two integer neighbours can improve capacity.
    crossing: int = int(replicas * dec_rate / (pre_rate + dec_rate))
    choices: tuple[int, int] = (max(1, crossing), min(replicas - 1, crossing + 1))

    def throughput(prefill: int) -> float:
        return min(prefill * pre_rate, (replicas - prefill) * dec_rate) * budget.steps

    pre: int = max(choices, key=lambda n: round(throughput(n), 1))
    output: float = throughput(pre)
    return {
        "prefill_replicas": pre,
        "decode_replicas": replicas - pre,
        "prefill_gpus": pre * degree,
        "decode_gpus": (replicas - pre) * degree,
        "decode_batch_per_replica": decode.batch,
        "TTFT_ms": round(decode.ttft_ms, 2),
        "TPOT_ms": round(decode.pure_tpot_ms, 3),
        "output_tok_per_s": round(output, 1),
        "usd_per_1m_output_tokens": budget.price(output),
    }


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
    fit: Mapping[str, Any] = settings("fit")
    gpu = fit["gpu"] if gpu is None else gpu
    prompt_len = fit["prompt_len"] if prompt_len is None else prompt_len
    gen_len = fit["gen_len"] if gen_len is None else gen_len
    quant = fit["quant"] if quant is None else quant
    ttft_slo_ms = fit["ttft_slo_ms"] if ttft_slo_ms is None else ttft_slo_ms
    tpot_slo_ms = fit["tpot_slo_ms"] if tpot_slo_ms is None else tpot_slo_ms
    prefix_cache_hit_rate = (
        fit["prefix_hit"] if prefix_cache_hit_rate is None else prefix_cache_hit_rate
    )
    device: GPU
    parsed: int
    device, parsed = (
        parse_device_spec(gpu) if gpu is not None else (default_device(), 1)
    )
    count: int = int(num_gpus) if int(num_gpus) > 1 else parsed
    policy: ServingPolicy = serving_policy()
    pool: float = policy.kv_pool_util if kv_pool_util is None else float(kv_pool_util)
    reserve: float = (
        policy.vram_reserve_gib if vram_reserve_gib is None else float(vram_reserve_gib)
    )
    chunked: bool = (
        policy.chunked_prefill if chunked_prefill is None else chunked_prefill
    )
    prompt: int = max(1, int(prompt_len))
    generated: int = max(0, int(gen_len))
    split: bool = generated > 0 and (
        policy.allow_pd_disagg if allow_pd_disagg is None else allow_pd_disagg
    )
    hit: float = max(0.0, min(policy.prefix_hit_cap, prefix_cache_hit_rate))
    compute_tokens: int = max(1, round(prompt * (1 - hit)))
    price: float = device.hourly_usd if hourly_usd is None else float(hourly_usd)
    budget: _Budget = _Budget(
        float(ttft_slo_ms),
        float(tpot_slo_ms),
        price * count,
        prompt,
        generated,
    )
    spec: LLMQuantSpec = _coerce_quant_spec(quant).for_device(device)
    base: inference.Plan = make_plan(
        cfg, lower_target(device, spec), prompt, generated, hit_rate=hit
    )
    probe: inference.Estimate = base.evaluate(1)
    weights: float = probe.weights_bytes
    kv: float = probe.kv_retained + probe.state_bytes
    usable: float = device.usable_vram_bytes(reserve_gib=reserve) * pool
    degrees: list[int] = _degrees(count, weights + kv, usable, policy.tp_degrees)
    layouts: list[dict[str, Any]] = []
    for degree in degrees:
        replicas: int = count // degree
        available: float = usable * degree - weights
        fits: bool = available >= kv
        limit: int = int(available // max(kv, 1.0)) if fits else 0
        plan: inference.Plan = (
            base
            if degree == 1
            else make_plan(
                cfg,
                lower_target(_scale_device_for_tp(device, degree), spec),
                prompt,
                generated,
                hit_rate=hit,
            )
        )
        replica: inference.Replica = _replica(
            cfg, device, spec, policy, degree, replicas, compute_tokens, chunked
        )
        samples: list[inference.BatchPoint] = plan.sweep(
            replica, _grid(limit, policy.batch_growth)
        )
        best: inference.BatchPoint | None = _best_colocated(
            samples, plan, replica, replicas, budget, policy.frontier_steps
        )
        colocated: dict[str, Any] | None = (
            budget.describe(best, replicas) if best is not None else None
        )
        pd: dict[str, Any] | None = (
            _disaggregated(samples, replicas, degree, budget) if split else None
        )
        use_pd: bool = pd is not None and (
            colocated is None
            or pd["output_tok_per_s"]
            > colocated["output_tok_per_s"] * policy.pd_min_speedup
        )
        winner: dict[str, Any] | None = pd if use_pd else colocated
        mode: str = "pd_disaggregated" if use_pd else "colocated"
        prefill: dict[str, Any] = {}
        if not generated:
            mode = "prefill_only"
            prefill = {
                "output_metrics_status": PREFILL_ONLY,
                "best_input_tok_per_s": winner["input_tok_per_s"] if winner else 0.0,
                "best_usd_per_1m_input_tokens": winner["usd_per_1m_input_tokens"]
                if winner
                else 0.0,
                "best_prefill_ms": winner["TTFT_ms"] if winner else None,
            }
        layouts.append(
            {
                **prefill,
                "tp_degree": degree,
                "dp_replicas": replicas,
                "fits_vram": fits,
                "max_kv_batch_per_replica": limit,
                "recommended_mode": mode
                if winner and (not generated or winner["output_tok_per_s"] > 0)
                else "infeasible",
                "best_output_tok_per_s": winner["output_tok_per_s"] if winner else 0.0,
                "best_usd_per_1m_output_tokens": winner["usd_per_1m_output_tokens"]
                if winner
                else 0.0,
                "colocated_best": colocated,
                "pd_disaggregated_best": pd,
                "batch_sweep": [budget.describe(pt, replicas) for pt in samples],
            }
        )
    objective: str = "best_output_tok_per_s" if generated else "best_input_tok_per_s"
    layout: dict[str, Any] = max(
        layouts,
        key=lambda item: (
            item["recommended_mode"] != "infeasible",
            item[objective],
            item["fits_vram"],
        ),
    )
    if layout["pd_disaggregated_best"] is None:
        layout["pd_disaggregated_best"] = max(
            (
                item["pd_disaggregated_best"]
                for item in layouts
                if item["pd_disaggregated_best"]
            ),
            key=lambda item: item["output_tok_per_s"],
            default=None,
        )
    return {
        "model": cfg.name,
        "device": device.name,
        "num_gpus": count,
        "quant_label": spec.label,
        "prompt_len": prompt,
        "gen_len": generated,
        "prefix_cache_hit_rate": float(prefix_cache_hit_rate),
        "ttft_slo_ms": budget.ttft,
        "tpot_slo_ms": budget.tpot,
        "fleet_hourly_usd": round(budget.hourly, 3),
        "meets_slo": layout["recommended_mode"] != "infeasible",
        "vram_weights_GiB": round(weights / 1024**3, 3),
        "kv_per_seq_MiB": round(kv / 1024**2, 3),
        **layout,
    }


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
    rows: list[dict[str, Any]] = []
    for spec in device_specs:
        rows.append(
            analyze_serving_slo(
                cfg,
                spec,
                prompt_len=prompt_len,
                gen_len=gen_len,
                quant=quant,
                ttft_slo_ms=ttft_slo_ms,
                tpot_slo_ms=tpot_slo_ms,
                prefix_cache_hit_rate=prefix_cache_hit_rate,
            )
        )

    def rank(row: dict[str, Any]) -> tuple[bool, float, float]:
        kind: str = "output" if row["gen_len"] else "input"
        cost: float = row[f"best_usd_per_1m_{kind}_tokens"]
        return (
            not row["meets_slo"],
            cost if cost > 0 else math.inf,
            -row[f"best_{kind}_tok_per_s"],
        )

    rows.sort(key=rank)
    return rows
