"""Lower model geometry and serving assumptions once per native inference plan."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, TypeVar

from proofline._native import inference
from proofline._utils import strict_bool, strict_float, strict_int
from proofline.config import Catalog, current_config, settings
from proofline.hardware.devices import GPU, parse_device_spec
from proofline.serving.models import LLMConfig
from proofline.serving.quantization import (
    LLMQuantSpec,
    _coerce_quant_spec,
    quantization_formats,
)


@dataclass(frozen=True)
class ServingPolicy:
    norm_flops: float
    rotary_flops: float
    softmax_flops: float
    scan_flops: float
    activation_flops: float
    gated_activation_flops: float
    ssm_state_bytes: float
    compressed_kv_stride: int
    unpack_tile_rows: int
    prefix_hit_cap: float
    min_link_gbs: float
    fallback_link_gbs: float
    fast_link_gbs: float
    fast_collective_us: float
    slow_collective_us: float
    batch_growth: float
    frontier_steps: int
    pd_min_speedup: float
    kv_pool_util: float
    vram_reserve_gib: float
    chunked_prefill: bool
    allow_pd_disagg: bool
    tp_degrees: tuple[int, ...]
    spec_accept_ratio: float
    gguf_headroom_gib: float
    trace_selectivity: tuple[float, ...]

    def coefficients(self, *, gated: bool = False) -> inference.Coefficients:
        return inference.Coefficients(
            self.gated_activation_flops if gated else self.activation_flops,
            self.norm_flops,
            self.rotary_flops,
            self.softmax_flops,
            self.scan_flops,
            self.ssm_state_bytes,
            self.compressed_kv_stride,
            self.unpack_tile_rows,
        )


def _policy(name: str, data: Mapping[str, Any]) -> ServingPolicy:
    policy: ServingPolicy = ServingPolicy(**data)
    for key in ("compressed_kv_stride", "unpack_tile_rows"):
        strict_int(data[key], key, min_val=1)
    strict_int(policy.frontier_steps, "frontier_steps", min_val=0)
    strict_float(policy.batch_growth, "batch_growth", exclusive_min=1)
    strict_float(policy.kv_pool_util, "kv_pool_util", exclusive_min=0, max_val=1)
    for key in ("prefix_hit_cap", "spec_accept_ratio"):
        strict_float(data[key], key, min_val=0, max_val=1)
    for key in (
        "min_link_gbs",
        "fallback_link_gbs",
        "fast_link_gbs",
        "pd_min_speedup",
        "ssm_state_bytes",
    ):
        strict_float(data[key], key, exclusive_min=0)
    for key in (
        "norm_flops",
        "rotary_flops",
        "softmax_flops",
        "scan_flops",
        "activation_flops",
        "gated_activation_flops",
        "fast_collective_us",
        "slow_collective_us",
        "vram_reserve_gib",
        "gguf_headroom_gib",
    ):
        strict_float(data[key], key, min_val=0)
    for key in ("chunked_prefill", "allow_pd_disagg"):
        strict_bool(data[key], key)
    if not isinstance(policy.tp_degrees, tuple):
        raise TypeError(
            f"{name}.tp_degrees must be an array of tensor parallel degrees"
        )
    for degree in policy.tp_degrees:
        strict_int(degree, "tp_degrees", min_val=1)
    if not isinstance(policy.trace_selectivity, tuple) or not policy.trace_selectivity:
        raise ValueError(f"{name}.trace_selectivity must be a nonempty array")
    for ratio in policy.trace_selectivity:
        strict_float(ratio, "trace_selectivity", min_val=0, max_val=1)
    return policy


SERVING: Catalog[ServingPolicy] = Catalog("serving", _policy)
PREFILL_ONLY: str = "not_applicable_prefill_only"


def prefill_metrics(generated: int, inputs: int, seconds: float) -> dict[str, Any]:
    """Keep numeric decode fields compatible and indicate why they are zero."""
    if generated:
        return {}
    return {
        "output_metrics_status": PREFILL_ONLY,
        "input_tokens_per_sec": inputs / seconds if seconds > 0 else 0.0,
    }


_T = TypeVar("_T")


def selected(catalog: Catalog[_T], key: str) -> _T:
    choice: str = settings("serving")[key]
    try:
        return catalog[choice]
    except KeyError as exc:
        raise ValueError(
            f"defaults.serving.{key}: unknown {catalog.name} entry {choice!r}"
        ) from exc


def serving_policy() -> ServingPolicy:
    return selected(SERVING, "policy")


def validate_catalogs() -> None:
    serving_policy()
    convention: Mapping[str, Any] = settings("serving")
    _routing(convention["moe_mode"])
    for key in ("gen_len", "gguf_gen_len", "certificate_gen_len"):
        strict_int(convention[key], f"defaults.serving.{key}", min_val=0)
    for key in ("prompt_len", "batch_size"):
        strict_int(convention[key], f"defaults.serving.{key}", min_val=1)


def default_device() -> GPU:
    return parse_device_spec(settings("analysis")["gpu"])[0]


def _routing(mode: str) -> inference.Routing:
    if mode == "collapsed_min_io":
        return inference.Routing.COLLAPSED
    if mode == "expected_iid":
        return inference.Routing.INDEPENDENT
    if mode != "balanced_uniform":
        raise ValueError(
            f"unknown moe_mode {mode!r}; expected balanced_uniform, collapsed_min_io or expected_iid"
        )
    return inference.Routing.BALANCED


def architecture(cfg: LLMConfig) -> inference.Architecture:
    # The matrix count can be overridden in the active model-format catalog.
    # Include it in the cache key so the same frozen LLMConfig can be reused.
    return _architecture(cfg, cfg.mlp_matrix_count)


@lru_cache(maxsize=256)
def _architecture(cfg: LLMConfig, matrices: int) -> inference.Architecture:
    layers: int = max(1, int(cfg.n_layers))
    period: int = max(1, int(cfg.full_attention_interval))
    global_count: int
    sliding: int
    global_count, sliding = cfg.sliding_layer_split(layers // period)
    decode_width: int = (
        2 * cfg.kv_lora_rank + cfg.rope_width
        if cfg.is_mla
        else cfg.head_dim + cfg.value_head_dim
    )
    state_width: int = cfg.ssm_inner_size // cfg.ssm_heads if cfg.ssm_heads else 0
    mixer: inference.Mixer = inference.Mixer(
        layers=layers,
        global_layers=global_count,
        sliding_layers=sliding,
        window=max(0, cfg.sliding_window),
        sparse_budget=max(0, cfg.sparse_attn_kv_budget),
        width=cfg.d_model,
        query_heads=cfg.n_q_heads,
        kv_heads=cfg.kv_heads,
        key_width=cfg.head_dim,
        value_width=cfg.value_head_dim,
        decode_width=decode_width,
        kv_elements=cfg.kv_elements_per_token_per_layer(),
        attention_params=cfg.full_attn_param_count(),
        attention_period=period,
        state_width=cfg.ssm_inner_size,
        state_elements=cfg.ssm_heads * state_width * cfg.ssm_state_size,
    )
    expert_width: int = cfg.d_expert if cfg.d_expert is not None else cfg.d_ff
    experts: int = max(0, cfg.n_routed_experts)
    feed_forward: inference.FeedForward = inference.FeedForward(
        matrices=matrices,
        dense_width=cfg.d_ff,
        expert_width=expert_width,
        shared_width=expert_width if cfg.first_k_dense_replace > 0 else cfg.d_ff,
        moe_layers=cfg.effective_moe_layers(),
        experts=experts,
        selected=min(experts, max(0, cfg.top_k)),
        shared=cfg.n_shared_experts,
    )
    embedding: inference.Embedding = inference.Embedding(
        cfg.vocab_size,
        cfg.vision_params,
        cfg.vision_flops_per_image,
        cfg.ngram_lookup_rows_per_tok if cfg.ngram_params > 0 else 0,
        cfg.tie_word_embeddings,
        cfg.prefill_full_logits,
    )
    return inference.Architecture(mixer, feed_forward, embedding)


def _layer_param_breakdown(
    cfg: LLMConfig, n_tokens: int, moe_mode: str
) -> tuple[int, float, int, int]:
    usage: inference.Layer = inference.layer(
        architecture(cfg), max(1, n_tokens), _routing(moe_mode)
    )
    return (
        int(usage.compute_params),
        usage.read_params,
        int(usage.stored_params),
        int(usage.active_width),
    )


@dataclass(frozen=True, slots=True)
class _Target:
    machine: inference.Machine
    precision: inference.Precision
    fmt: str
    label: str
    kv_dtype: str
    head_dtype: str
    weight_bytes: float
    activation_bytes: float
    kv_bytes: float
    head_bytes: float
    software: bool
    unpack_cost: float


def _compile_targets() -> Callable[[GPU, LLMQuantSpec], _Target]:
    # Carry name resolution, packing and throughput together. The closure belongs
    # to the current catalog snapshot, not to the lifetime of the Python process.
    @lru_cache(maxsize=256)
    def lower(device: GPU, spec: LLMQuantSpec) -> _Target:
        spec = spec.for_device(device)
        machine: inference.Machine = inference.Machine(
            spec.tensor_core_flops(device),
            device.peak_flops("fp32"),
            device.BW,
            device.tau_graph,
        )
        weight: float = spec.weight_bytes_per_elem()
        act: float = spec.act_bytes_per_elem()
        kv: float = spec.kv_bytes_per_elem()
        head: float = spec.head_bytes_per_elem()
        software: bool = spec.software_dequant(device)
        cost: float = spec.policy.unpack_cost
        precision: inference.Precision = inference.Precision(
            weight,
            act,
            kv,
            head,
            cost if software else 0,
            spec.lm_head_dtype is None,
        )
        return _Target(
            machine,
            precision,
            spec.key,
            spec.label,
            spec.effective_kv_dtype,
            spec.lm_head_dtype or spec.key,
            weight,
            act,
            kv,
            head,
            software,
            cost,
        )

    return lower


def lower_target(device: GPU, spec: LLMQuantSpec) -> _Target:
    return current_config().memoize(_compile_targets)(device, spec)


def make_plan(
    cfg: LLMConfig,
    target: _Target,
    prompt: int,
    generated: int,
    *,
    images: int = 0,
    hit_rate: float = 0.0,
    moe_mode: str | None = None,
) -> inference.Plan:
    """Translate a resolved request to owned, immutable values with no Python callbacks."""
    request: inference.Request = inference.Request(
        prompt,
        generated,
        round(prompt * hit_rate),
        images,
        _routing(settings("serving")["moe_mode"] if moe_mode is None else moe_mode),
    )
    model: inference.Architecture = architecture(cfg)
    return inference.Plan(
        model,
        target.machine,
        target.precision,
        serving_policy().coefficients(gated=model.ff.matrices == 3),
        request,
    )


def analyze_llm_generation(
    cfg: LLMConfig,
    gpu: GPU | str | None = None,
    *,
    prompt_len: int | None = None,
    gen_len: int | None = None,
    batch_size: int | None = None,
    quant: LLMQuantSpec | str | None = None,
    moe_mode: str | None = None,
    num_images: int = 0,
    prefix_cache_hit_rate: float = 0.0,
) -> dict[str, Any]:
    """Estimate prefill and each causal decode step for one replica; use analyze_serving_slo for a fleet."""
    device: GPU = (
        parse_device_spec(gpu)[0] if isinstance(gpu, str) else gpu or default_device()
    )
    convention: Mapping[str, Any] = settings("serving")
    prompt_len = convention["prompt_len"] if prompt_len is None else prompt_len
    gen_len = convention["gen_len"] if gen_len is None else gen_len
    batch_size = convention["batch_size"] if batch_size is None else batch_size
    target: _Target = lower_target(device, _coerce_quant_spec(quant))
    policy: ServingPolicy = serving_policy()
    batch: int = max(1, int(batch_size))
    images: int = max(0, int(num_images))
    prompt: int = max(1, int(prompt_len) + images * max(0, cfg.vision_tokens_per_image))
    generated: int = max(0, int(gen_len))
    hit_rate: float = min(policy.prefix_hit_cap, max(0.0, float(prefix_cache_hit_rate)))
    plan: inference.Plan = make_plan(
        cfg,
        target,
        prompt,
        generated,
        images=images,
        hit_rate=hit_rate,
        moe_mode=moe_mode,
    )
    result: inference.Estimate = plan.evaluate(batch)
    mixer: inference.Mixer = plan.architecture.mixer
    attention_layers: int = mixer.global_layers + mixer.sliding_layers
    kv_unit: float = mixer.kv_elements * target.kv_bytes
    retained: int = mixer.global_layers + (
        mixer.sliding_layers if prompt + generated < mixer.window else 0
    )
    weight_size: float = target.weight_bytes
    ridge: float = plan.device.tensor_rate / device.BW
    vram: float = result.weights_bytes + result.kv_retained + result.state_bytes
    return {
        "model": cfg.name,
        "device": device.name,
        "quant_label": target.label,
        "weight_fmt": target.fmt,
        "lm_head_dtype": target.head_dtype,
        "lm_head_bytes": cfg.vocab_size * cfg.d_model * target.head_bytes,
        "dequant_mode": "software" if target.software else "native_or_unquantized",
        "dequant_overhead_us": (result.prefill_time - result.prefill_floor) * 1e6,
        "dequant_overhead_note": (
            f"ESTIMATED exposed prefill cost per {policy.unpack_tile_rows}-row weight tile. "
            f"Incremental cost factor: {target.unpack_cost:g} when unpacked in software. "
            "Decode uses the packed-weight bandwidth model."
        ),
        "kv_bytes_per_sequence": result.kv_retained / batch,
        "kv_dtype": target.kv_dtype,
        "batch_size": batch,
        "prompt_len": prompt,
        "gen_len": generated,
        **prefill_metrics(generated, batch * prompt, result.prefill_time),
        "gqa_group_size": cfg.gqa_group_size,
        "attention_mechanism": "MLA"
        if cfg.is_mla
        else ("Sliding+GQA" if mixer.window else "GQA/MHA"),
        "kv_bytes_per_token_total": attention_layers * kv_unit,
        "kv_bytes_per_token_retained": retained * kv_unit,
        "n_full_attn_layers": attention_layers,
        "n_global_attn_layers": mixer.global_layers,
        "n_sliding_attn_layers": mixer.sliding_layers,
        "n_ssm_layers": mixer.layers - attention_layers,
        "n_moe_layers": plan.architecture.moe_layers,
        "sparse_attn_kv_budget": mixer.sparse_budget,
        "prefix_cache_hit_rate": hit_rate,
        "active_params_B": result.active_params / 1e9,
        "backbone_params_B": result.stored_params / 1e9,
        "ngram_params_B": cfg.ngram_params / 1e9,
        "mtp_params_B": cfg.mtp_params / 1e9,
        "weight_bytes_per_elem": weight_size,
        "act_bytes_per_elem": target.activation_bytes,
        "kv_bytes_per_elem": target.kv_bytes,
        "ridge_flops_per_byte": ridge,
        "weight_ai_shift_vs_bf16": 2.0 / weight_size,
        "critical_batch_size_decode": ridge * weight_size / 2.0,
        "kv_equals_weight_seq_len": result.kv_equals_weights,
        "TTFT_ms": result.prefill_time * 1e3,
        "T_prefill_floor_us": result.prefill_floor * 1e6,
        "T_prefill_us": result.prefill_time * 1e6,
        "prefill_bound_by": result.prefill_limiter.name.lower(),
        "W_prefill_GFLOP": result.prefill_flops / 1e9,
        "Q_prefill_MB": result.prefill_bytes / 1e6,
        "T_decode_total_ms": result.decode_time * 1e3,
        "TPOT_first_ms": result.first_time * 1e3,
        "TPOT_last_ms": result.last_time * 1e3,
        "TPOT_mean_ms": result.decode_time * 1e3 / generated if generated else 0.0,
        "decode_tokens_per_sec": batch * generated / result.decode_time
        if result.decode_time
        else 0.0,
        "decode_bound_by": result.decode_limiter.name.lower(),
        "W_decode_total_GFLOP": result.decode_flops / 1e9,
        "Q_decode_total_MB": result.decode_bytes / 1e6,
        "Q_kv_read_total_MB": result.kv_read / 1e6,
        "Q_kv_write_total_MB": result.kv_write / 1e6,
        "Q_weights_per_step_MB": result.step_weights_bytes / 1e6,
        "T_e2e_total_ms": (result.prefill_time + result.decode_time) * 1e3,
        "vram_weights_GB": result.weights_bytes / 1e9,
        "host_ngram_offload_GB": cfg.ngram_params * weight_size / 1e9,
        "mtp_weights_GB": cfg.mtp_params * weight_size / 1e9,
        "vram_kv_cache_GB": (result.kv_retained + result.state_bytes) / 1e9,
        "vram_total_min_GB": vram / 1e9,
        "vram_total_min_GiB": vram / 1024**3,
        "usable_vram_GiB": device.usable_vram_bytes() / 1024**3,
        "fits_vram": vram <= device.usable_vram_bytes(),
    }


def llm_quantization_sweep(
    cfg: LLMConfig,
    gpu: GPU | None = None,
    *,
    prompt_len: int | None = None,
    gen_len: int | None = None,
    batch_size: int | None = None,
    formats: Sequence[LLMQuantSpec | str] | None = None,
) -> list[dict[str, Any]]:
    """Compare the active precision sweep with BF16 or the first selected format."""
    rows: list[dict[str, Any]] = [
        analyze_llm_generation(
            cfg,
            gpu,
            prompt_len=prompt_len,
            gen_len=gen_len,
            batch_size=batch_size,
            quant=spec,
        )
        for spec in (quantization_formats() if formats is None else formats)
    ]
    if not rows:
        return rows
    reference: dict[str, Any] = next(
        (r for r in rows if r["weight_fmt"] == "bf16"), rows[0]
    )
    e2e: float = max(reference["T_e2e_total_ms"], 1e-12)
    decode: float = max(reference["T_decode_total_ms"], 1e-12)
    for row in rows:
        row["decode_speedup_vs_bf16"] = (
            decode / max(row["T_decode_total_ms"], 1e-12) if row["gen_len"] else 1.0
        )
        row["e2e_speedup_vs_bf16"] = e2e / max(row["T_e2e_total_ms"], 1e-12)
    return rows
