"""Lower model geometry and physical rates once for any number of fleet placements."""

from __future__ import annotations

from dataclasses import dataclass

from proofline._native import fleet as kernel
from proofline._native import inference
from proofline.fleet import profiles
from proofline.hardware.devices import GPU
from proofline.serving.generation import architecture
from proofline.serving.llm_moe import LLMConfig, LLMQuantSpec

_GIB: float = float(1024**3)
_MIB: float = float(1024**2)


@dataclass(frozen=True, slots=True)
class Footprint:
    """Unique stored parameters, before stage/replica partitioning."""

    moe_layers: int
    expert_unit: float
    active_experts_per_layer: float
    backbone: float
    embeddings: float
    routed: float
    active: float

    @property
    def total(self) -> float:
        return self.backbone + self.routed + self.embeddings


def footprint(cfg: LLMConfig) -> Footprint:
    # The serving frontend owns layer geometry and its policy-aware cache.
    # Distributed training accounts shared experts as expert-width units even
    # when the prefill kernel uses a collapsed dense-width representation.
    arch: inference.Architecture = architecture(cfg)
    moe: int = arch.moe_layers
    dense: int = max(0, cfg.n_layers - moe)
    unit: float = arch.routed_moe_params / cfg.n_routed_experts if cfg.is_moe else 0.0
    selected: float = min(cfg.top_k, cfg.n_routed_experts) * unit
    router: float = cfg.d_model * cfg.n_routed_experts
    attention: float = arch.mixer.attention_params
    backbone: float = dense * (attention + arch.dense_mlp_params) + moe * (
        attention + cfg.n_shared_experts * unit + router
    )
    head: float = cfg.vocab_size * cfg.d_model
    return Footprint(
        moe,
        unit,
        selected,
        backbone,
        head if cfg.tie_word_embeddings else 2 * head,
        moe * arch.routed_moe_params,
        backbone + moe * selected + head,
    )


def native_model(
    cfg: LLMConfig, quant: LLMQuantSpec, counts: Footprint | None = None
) -> kernel.Model:
    geometry: Footprint = counts if counts is not None else footprint(cfg)
    return kernel.Model(
        cfg.n_layers,
        geometry.moe_layers,
        cfg.n_layers // max(1, cfg.full_attention_interval),
        cfg.d_model,
        cfg.n_q_heads,
        cfg.kv_heads,
        cfg.head_dim + cfg.value_head_dim,
        cfg.vocab_size,
        cfg.n_routed_experts,
        cfg.top_k,
        geometry.expert_unit,
        geometry.active_experts_per_layer,
        geometry.backbone / max(1, cfg.n_layers),
        geometry.embeddings,
        geometry.active,
        geometry.total,
        quant.weight_bytes_per_elem(),
        quant.act_bytes_per_elem(),
    )


def native_device(gpu: GPU, quant: LLMQuantSpec, reserve_gib: float) -> kernel.Device:
    return kernel.Device(
        gpu.sm_count,
        quant.tensor_core_flops(gpu),
        gpu.BW,
        gpu.tau_graph,
        gpu.usable_vram_bytes(reserve_gib=reserve_gib),
        max(profiles.training().min_host_gbs, gpu.host_bw_gbs),
    )


_TIER_NAMES: tuple[str, ...] = ("scale_up", "leaf_rail", "spine_clos")
_TIER_LABELS: tuple[tuple[str, ...], ...] = tuple(
    tuple(label for bit, label in enumerate(_TIER_NAMES) if flags & (1 << bit)) or ("none",)
    for flags in range(1 << len(_TIER_NAMES))
)


def tiers(summary: kernel.Collective) -> list[str]:
    return list(_TIER_LABELS[summary.tiers])
