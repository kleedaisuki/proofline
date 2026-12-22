"""MoE routing witnesses and tiered residency policy over a shared native engine."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from proofline._compat import publish_records
from proofline._native import launch_plan, routing
from proofline._utils import strict_float, strict_int
from proofline.config import Catalog, settings
from proofline.hardware.devices import GPU
from proofline.serving.generation import (
    PREFILL_ONLY,
    ServingPolicy,
    default_device,
    lower_target,
    selected,
    serving_policy,
)
from proofline.serving.models import (
    MODEL_FORMATS,
    LLMConfig,
    mlp_matrix_count,
    native_shape,
)
from proofline.serving.quantization import LLMQuantSpec, _coerce_quant_spec

_GIB: int = 1024**3


@dataclass(frozen=True)
class RoutingPolicy:
    experts: int
    top_k: int
    tile_m: int
    skew: float
    gate_flops: float
    link_element_bytes: float
    table_sync_rows: int
    host_ram_gib: float
    host_bandwidth_gbs: float
    vram_reserve_gib: float


def _policy(key: str, row: Mapping[str, Any]) -> RoutingPolicy:
    policy: RoutingPolicy = RoutingPolicy(**row)
    strict_int(policy.experts, "experts", min_val=1)
    strict_int(policy.top_k, "top_k", min_val=1, max_val=policy.experts)
    strict_int(policy.tile_m, "tile_m", min_val=1)
    strict_float(policy.skew, "skew", min_val=0.0, max_val=1.0)
    strict_float(policy.gate_flops, "gate_flops", min_val=0.0)
    strict_float(policy.link_element_bytes, "link_element_bytes", exclusive_min=0.0)
    strict_int(policy.table_sync_rows, "table_sync_rows", min_val=0)
    strict_float(policy.host_ram_gib, "host_ram_gib", min_val=0.0)
    strict_float(policy.host_bandwidth_gbs, "host_bandwidth_gbs", exclusive_min=0.0)
    strict_float(policy.vram_reserve_gib, "vram_reserve_gib", min_val=0.0)
    return policy


ROUTING: Catalog[RoutingPolicy] = Catalog("routing", _policy)


def routing_policy() -> RoutingPolicy:
    return selected(ROUTING, "routing")


def validate_catalogs() -> None:
    routing_policy()


@dataclass(frozen=True)
class MoELayerConfig:
    """Top-K layer dimensions resolved in the calling configuration scope."""

    name: str = "TopK-MoE-Layer"
    d_model: int = field(default_factory=lambda: MODEL_FORMATS["native"]["defaults"]["d_model"])
    d_expert: int = field(default_factory=lambda: MODEL_FORMATS["native"]["defaults"]["d_ff"])
    n_routed_experts: int = field(default_factory=lambda: routing_policy().experts)
    top_k: int = field(default_factory=lambda: routing_policy().top_k)
    n_shared_experts: int = 0
    mlp_type: str = field(default_factory=lambda: MODEL_FORMATS["native"]["defaults"]["mlp_type"])
    ep_degree: int = 1
    tile_m: int = field(default_factory=lambda: routing_policy().tile_m)

    @property
    def mlp_matrix_count(self) -> int:
        return mlp_matrix_count(self.mlp_type)


def _report(dist: routing.Distribution) -> dict[str, Any]:
    return {
        "loads": dist.loads,
        "active_routed_experts": dist.active,
        "max_expert_tokens": dist.max_load,
        "min_active_expert_tokens": dist.min_active_load,
        "max_rank_tokens": dist.max_rank_load,
        "W_exact_GFLOP": dist.work / 1e9,
        "W_tile_padded_GFLOP": dist.padded_work / 1e9,
        "Q_weights_MB": dist.weight_bytes / 1e6,
        "Q_total_MB": dist.total_bytes / 1e6,
        "T_lower_bound_us": dist.seconds * 1e6,
    }


def analyze_moe_routing_bounds(
    cfg: MoELayerConfig,
    n_tokens: int,
    gpu: GPU | None = None,
    *,
    quant: LLMQuantSpec | str | None = None,
    skew: float | None = None,
    loads: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Evaluate Top-K routing witnesses and optionally a measured expert histogram.

    The optional `observed` entry uses measured counts, not measured latencies.
    Expert order determines the contiguous rank shards used for all witnesses.
    """
    device: GPU = gpu or default_device()
    precision: LLMQuantSpec = _coerce_quant_spec(quant).for_device(device)
    policy: RoutingPolicy = routing_policy()
    tokens: int = max(1, int(n_tokens))
    experts: int = max(1, int(cfg.n_routed_experts))
    k: int = min(experts, max(1, int(cfg.top_k)))
    matrices: int = cfg.mlp_matrix_count
    activation: float = (
        serving_policy().gated_activation_flops
        if matrices == 3
        else serving_policy().activation_flops
    )
    layer: routing.Layer = routing.Layer(
        tokens=tokens,
        experts=experts,
        top_k=k,
        shared=cfg.n_shared_experts,
        ranks=max(1, int(cfg.ep_degree)),
        tile=max(1, int(cfg.tile_m)),
        width=cfg.d_model,
        expert_params=matrices * cfg.d_model * cfg.d_expert,
        activation_flops=activation * cfg.d_expert,
        gate_flops=policy.gate_flops,
    )
    rates: routing.Rates = routing.Rates(
        tensor_flops=precision.tensor_core_flops(device),
        scalar_flops=device.peak_flops("fp32"),
        bandwidth=device.BW,
        step_seconds=device.tau_graph,
        weight_bytes=precision.weight_bytes_per_elem(),
        activation_bytes=precision.act_bytes_per_elem(),
    )
    result: routing.Envelope = routing.evaluate(
        layer, rates, policy.skew if skew is None else float(skew)
    )
    collapsed: dict[str, Any] = _report(result.collapsed)
    uniform: dict[str, Any] = _report(result.uniform)
    worst: dict[str, Any] = _report(result.concentrated)
    parametric: dict[str, Any] = _report(result.interpolated)
    optimistic: float = min(
        collapsed["T_lower_bound_us"],
        result.rank_optimistic_seconds * 1e6,
        uniform["T_lower_bound_us"],
    )
    pessimistic: float = max(collapsed["T_lower_bound_us"], worst["T_lower_bound_us"])
    report: dict[str, Any] = {
        "layer": cfg.name,
        "device": device.name,
        "quant_label": precision.label,
        "n_tokens": tokens,
        "n_routed_experts": experts,
        "top_k": k,
        "ep_degree": cfg.ep_degree,
        "tile_m": cfg.tile_m,
        "active_experts_min": k,
        "active_experts_max": min(experts, k * tokens),
        "expected_iid_active_experts": result.expected_active,
        "W_exact_GFLOP": uniform["W_exact_GFLOP"],
        "Q_weights_min_MB": collapsed["Q_weights_MB"],
        "Q_weights_max_MB": worst["Q_weights_MB"],
        "weight_traffic_skew_ratio": worst["Q_weights_MB"] / max(collapsed["Q_weights_MB"], 1e-12),
        "T_optimistic_lb_us": optimistic,
        "T_balanced_uniform_us": uniform["T_lower_bound_us"],
        "T_parametric_us": parametric["T_lower_bound_us"],
        "T_worst_skewed_us": pessimistic,
        "latency_skew_ratio": pessimistic / max(optimistic, 1e-12),
        "collapsed_min_io": collapsed,
        "balanced_uniform": uniform,
        "worst_skewed": worst,
        "parametric": parametric,
    }
    if loads is not None:
        counts: list[int] = [strict_int(value, "loads", min_val=0) for value in loads]
        report["observed"] = _report(routing.evaluate_loads(layer, rates, counts))
    return report


@dataclass(frozen=True)
class _GGUFLayout:
    """Measurements and derived model dimensions use bytes before placement."""

    name: str
    width: int
    experts: int
    top_k: int
    layers: int
    backbone: float
    pool: float
    host_table: float
    speculative: float
    state_elements: int
    global_layers: int
    sliding_layers: int
    window: int
    budget: int
    kv_bytes: float


def _state_elements(layers: int, heads: int, inner: int, state: int) -> int:
    return layers * heads * (inner // heads) * state if heads > 0 else 0


def _gguf_layout(source: str | os.PathLike[str], kv_dtype: str) -> _GGUFLayout:
    from proofline.serving.gguf import _ggml_kv_bytes_per_elem, inspect_gguf_header

    hdr: dict[str, Any] = inspect_gguf_header(source)
    kv_dimensions: int = hdr["n_kv_heads"] * (hdr["d_head_k"] + hdr["d_head_v"])
    return _GGUFLayout(
        name=hdr["name"],
        width=hdr["d_model"],
        experts=hdr["n_routed_experts"],
        top_k=hdr["n_active_routed_experts"],
        layers=hdr["n_backbone_layers"],
        # A tied output head is already charged in always_active_weight_bytes.
        backbone=hdr["always_active_weight_bytes"]
        + (0 if hdr["tied_lm_head"] else hdr["token_embd_bytes"]),
        pool=hdr["routed_expert_pool_bytes"],
        host_table=hdr["ngram_ple_bytes"],
        speculative=hdr["mtp_nextn_bytes"],
        state_elements=_state_elements(
            hdr["n_ssm_layers"],
            hdr["ssm_heads"],
            hdr["ssm_inner_size"],
            hdr["ssm_state_size"],
        ),
        global_layers=hdr["n_full_attn_layers"],
        sliding_layers=0,
        window=0,
        budget=int(hdr.get("sparse_attn_kv_budget") or 0),
        kv_bytes=kv_dimensions * _ggml_kv_bytes_per_elem(kv_dtype),
    )


@dataclass(frozen=True, slots=True)
class OffloadStudy:
    model: str
    device: str
    quant_label: str
    request: launch_plan.ExpertTiers

    def report(self, result: routing.Placement) -> dict[str, Any]:
        layout: launch_plan.ExpertTiers = self.request
        verified: int = layout.verified
        generated: bool = verified > 0
        return {
            **({"output_metrics_status": PREFILL_ONLY} if not generated else {}),
            "model": self.model,
            "device": self.device,
            "quant_label": self.quant_label,
            "n_layers": layout.layers,
            "n_routed_experts": layout.experts,
            "top_k": layout.top_k,
            "verify_tokens_M": verified,
            "active_expert_fraction_M": round(result.active_fraction, 5) if generated else 0.0,
            "pinned_backbone_and_kv_GiB": round(result.pinned_bytes / _GIB, 3),
            "routed_expert_pool_GiB": round(layout.expert_pool / _GIB, 3),
            "ngram_host_table_GiB": round(layout.host_table / _GIB, 3),
            "gpu_resident_expert_fraction": round(result.resident_fraction, 4),
            "gpu_expert_layers": result.resident_layers,
            "host_offloaded_expert_layers": layout.layers - result.resident_layers,
            "host_ram_required_GiB": round(result.host_bytes / _GIB, 3),
            "fits_tiered_vram_plus_host": result.fits,
            "TPOT_cpu_expert_hybrid_ms": round(result.hybrid_seconds * 1e3, 3)
            if generated
            else 0.0,
            "ceiling_cpu_expert_hybrid_tok_per_s": round(
                verified / max(result.hybrid_seconds, 1e-12), 2
            ),
            "ceiling_pcie_active_stream_tok_per_s": round(
                verified / max(result.stream_seconds, 1e-12), 2
            ),
            "ceiling_naive_layer_swap_tok_per_s": round(
                verified / max(result.swap_seconds, 1e-12), 2
            ),
            "speedup_hybrid_vs_naive_swap_x": round(
                result.swap_seconds / max(result.hybrid_seconds, 1e-12), 2
            )
            if generated
            else 0.0,
        }


def analyze_moe_offload_placement(
    cfg_or_gguf: LLMConfig | str | os.PathLike[str],
    gpu: GPU | None = None,
    *,
    quant: LLMQuantSpec | str | None = None,
    gguf_kv_dtype: str | None = None,
    prompt_len: int | None = None,
    gen_len: int | None = None,
    batch_size: int = 1,
    host_ram_gb: float | None = None,
    host_bw_gbs: float | None = None,
    vram_reserve_gib: float | None = None,
    spec_tokens: int = 0,
) -> dict[str, Any]:
    """Compare CPU-assisted, streamed and full-swap expert placement for a tiered memory.

    An explicit GGUF cache format (e.g. q4_0) uses the file's GGML block
    layouts. Otherwise the historical quantization profile owns the KV choice.
    """

    study: OffloadStudy = prepare_offload(
        cfg_or_gguf,
        gpu,
        quant=quant,
        gguf_kv_dtype=gguf_kv_dtype,
        prompt_len=prompt_len,
        gen_len=gen_len,
        batch_size=batch_size,
        host_ram_gb=host_ram_gb,
        host_bw_gbs=host_bw_gbs,
        vram_reserve_gib=vram_reserve_gib,
        spec_tokens=spec_tokens,
    )
    return study.report(study.request.place())


def prepare_offload(
    cfg_or_gguf: LLMConfig | str | os.PathLike[str],
    gpu: GPU | None = None,
    *,
    quant: LLMQuantSpec | str | None = None,
    gguf_kv_dtype: str | None = None,
    prompt_len: int | None = None,
    gen_len: int | None = None,
    batch_size: int = 1,
    host_ram_gb: float | None = None,
    host_bw_gbs: float | None = None,
    vram_reserve_gib: float | None = None,
    spec_tokens: int = 0,
) -> OffloadStudy:
    """Resolve host facts for either standalone placement or the fit application."""
    fit: Mapping[str, Any] = settings("fit")
    prompt_len = fit["prompt_len"] if prompt_len is None else prompt_len
    gen_len = fit["gen_len"] if gen_len is None else gen_len
    generated: int = max(0, int(gen_len))
    device: GPU = gpu or default_device()
    policy: RoutingPolicy = routing_policy()
    serving: ServingPolicy = serving_policy()
    reserve: float = policy.vram_reserve_gib if vram_reserve_gib is None else vram_reserve_gib
    capacity: float = policy.host_ram_gib if host_ram_gb is None else host_ram_gb
    bandwidth: float = policy.host_bandwidth_gbs if host_bw_gbs is None else host_bw_gbs
    tiers: routing.Tiers = routing.Tiers(
        unified=device.unified_memory,
        device_bytes=device.usable_vram_bytes(reserve_gib=reserve),
        host_bytes=capacity * _GIB,
        device_bandwidth=device.BW,
        host_bandwidth=max(1.0, bandwidth) * 1e9,
        link_bandwidth=max(1.0, device.host_bw_gbs or serving.fallback_link_gbs) * 1e9,
    )

    options: launch_plan.OffloadPolicy = launch_plan.OffloadPolicy(
        policy.link_element_bytes,
        policy.table_sync_rows,
        serving.ssm_state_bytes,
        serving.compressed_kv_stride,
    )
    batch: int = max(1, int(batch_size))
    prompt: int = max(0, int(prompt_len))
    if isinstance(cfg_or_gguf, LLMConfig):
        if gguf_kv_dtype is not None:
            raise ValueError("gguf_kv_dtype requires a GGUF file")
        spec: LLMQuantSpec = _coerce_quant_spec(
            fit["quant"] if quant is None else quant
        ).for_device(device)
        request: launch_plan.ExpertTiers = launch_plan.expert_tiers(
            native_shape(cfg_or_gguf, cfg_or_gguf.mlp_matrix_count),
            lower_target(device, spec).precision,
            tiers,
            options,
            prompt,
            generated,
            batch,
            max(0, int(spec_tokens)),
        )
        return OffloadStudy(cfg_or_gguf.name, device.name, spec.label, request)
    # File headers carry measured storage sizes, including packing and shared weights.
    kv_dtype: str
    quant_label: str
    if gguf_kv_dtype is not None:
        kv_dtype = gguf_kv_dtype
        quant_label = f"GGUF/KV-{gguf_kv_dtype.strip().upper()}"
    else:
        precision: LLMQuantSpec = _coerce_quant_spec(
            fit["quant"] if quant is None else quant
        ).for_device(device)
        kv_dtype = precision.effective_kv_dtype
        quant_label = precision.label
    layout: _GGUFLayout = _gguf_layout(cfg_or_gguf, kv_dtype)
    tiers_request: launch_plan.ExpertTiers = launch_plan.stored_tiers(
        layout, tiers, options, prompt, generated, batch, max(0, int(spec_tokens))
    )
    return OffloadStudy(layout.name, device.name, quant_label, tiers_request)


publish_records("proofline.llm_moe", MoELayerConfig)
