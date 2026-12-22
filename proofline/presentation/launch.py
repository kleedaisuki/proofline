"""Serving and training command recipes."""

from __future__ import annotations

import math
import shlex
from collections.abc import Mapping
from dataclasses import dataclass
from string import Formatter
from typing import TYPE_CHECKING, Any

from proofline.config import Catalog, settings
from proofline.hardware.devices import GPU, parse_device_spec
from proofline.presentation.workload import prefill_only

if TYPE_CHECKING:
    from proofline.engine.expression import Expression


_INPUTS: tuple[str, ...] = (
    "tp",
    "pp",
    "dp",
    "ep",
    "gpus",
    "context",
    "batch",
    "parallel",
    "gpu_layers",
    "expert_parallel",
    "moe",
    "supports_fp8",
    "fits",
    "pinned",
)
_FIELDS: frozenset[str] = frozenset((*_INPUTS, "model", "quant", "gguf"))


def _tokens(text: str) -> tuple[str, ...]:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("expected a nonempty launch command or argument list")
    tokens: tuple[str, ...] = tuple(shlex.split(text))
    for token in tokens:
        for _, name, fmt, conv in Formatter().parse(token):
            if name is not None and (name not in _FIELDS or fmt or conv):
                raise ValueError(f"unknown launch placeholder {{{name}}}")
    return tokens


@dataclass(frozen=True)
class _Option:
    tokens: tuple[str, ...]
    formats: tuple[str, ...]
    predicate: Expression | None


def _option(args: str, *, when: str | None = None, quant: tuple[str, ...] = ()) -> _Option:
    from proofline.engine import compile_expression

    if not isinstance(quant, tuple) or not all(isinstance(item, str) for item in quant):
        raise ValueError("quant must be an array of format names")
    if when is not None and not isinstance(when, str):
        raise ValueError("when must be a numeric predicate")
    return _Option(
        _tokens(args), quant, compile_expression(when, _INPUTS) if when is not None else None
    )


@dataclass(frozen=True)
class _Recipe:
    command: tuple[str, ...]
    options: tuple[_Option, ...]

    def render(self, fields: Mapping[str, str | int], inputs: tuple[float, ...]) -> str:
        # Split templates before substituting model references, preserving each
        # input as one shell argument even for paths containing whitespace.
        tokens: list[str] = list(self.command)
        for option in self.options:
            if option.formats and fields["quant"] not in option.formats:
                continue
            if option.predicate is None or option.predicate.evaluate(inputs):
                tokens.extend(option.tokens)
        return shlex.join(token.format_map(fields) for token in tokens)


def _recipe(name: str, row: Mapping[str, Any]) -> _Recipe:
    extras: set[str] = set(row) - {"command", "options"}
    if extras:
        raise ValueError(f"unknown launch keys: {sorted(extras)}")
    if name in {"commands", "model", "device", "quant", "tp", "pp", "dp", "ep", "notes"}:
        raise ValueError(f"reserved launch key {name!r}")
    options: Any = row.get("options", ())
    if not isinstance(options, tuple) or not all(isinstance(item, Mapping) for item in options):
        raise ValueError("options must be an array of argument blocks")
    return _Recipe(_tokens(row["command"]), tuple(_option(**item) for item in options))


_RECIPES: Catalog[_Recipe] = Catalog("launch", _recipe)


def emit_launch_configs(
    cfg: Any,
    gpu: GPU | str | None = None,
    *,
    num_gpus: int = 1,
    quant: str | None = None,
    prompt_len: int | None = None,
    gen_len: int | None = None,
    slo_report: dict[str, Any] | None = None,
    offload_report: dict[str, Any] | None = None,
    dist_strategy: Any = None,
    model_ref: str | None = None,
    host_ram_gb: float | None = None,
    host_bw_gbs: float | None = None,
) -> dict[str, Any]:
    """Emit ready-to-run `vllm`, `sglang`, `llama.cpp`, and `torchrun` commands from Proofline analysis."""
    defaults: Mapping[str, Any] = settings("fit")
    if gpu is None:
        gpu = defaults["gpu"] or settings("analysis")["gpu"]
    if quant is None:
        quant = defaults["quant"]
    if prompt_len is None:
        prompt_len = defaults["prompt_len"]
    if gen_len is None:
        gen_len = defaults["gen_len"]
    if host_ram_gb is None:
        host_ram_gb = defaults["host_ram_gb"]
    if host_bw_gbs is None:
        host_bw_gbs = defaults["host_bw_gbs"]
    device: GPU
    parsed_n: int
    device, parsed_n = parse_device_spec(gpu)
    n_gpu: int = max(1, int(num_gpus) if int(num_gpus) > 1 else parsed_n)

    ref: str = str(model_ref or getattr(cfg, "name", "model")).strip()
    ctx_len: int = int(prompt_len) + int(gen_len)
    q_low: str = str(quant).lower().strip()

    slo: dict[str, Any]
    if slo_report:
        slo = slo_report
    else:
        from proofline.serving.economics import analyze_serving_slo

        slo = analyze_serving_slo(
            cfg,
            device,
            num_gpus=n_gpu,
            prompt_len=prompt_len,
            gen_len=gen_len,
            quant=q_low,
        )
    policy: Mapping[str, Any] = settings("launch")
    tp: int = int(getattr(dist_strategy, "tp", 0) or slo.get("tp_degree", 1))
    pp: int = int(getattr(dist_strategy, "pp", 1) or 1)
    ep: int = int(getattr(dist_strategy, "ep", 1) or 1)
    dp: int = int(
        getattr(dist_strategy, "dp", 0) or slo.get("dp_replicas", max(1, n_gpu // max(1, tp)))
    )
    kv_batch: int = int(slo.get("max_kv_batch_per_replica", 1) or 1)
    fallback: int = max(1, min(policy["max_fallback_seqs"], kv_batch))
    batch: int = int((slo.get("colocated_best") or {}).get("batch_per_replica") or fallback)
    moe: bool = bool(getattr(cfg, "is_moe", False))
    fits: bool = bool(slo.get("fits_vram", False))
    off: dict[str, Any] | None = offload_report
    if off is None and moe and n_gpu == 1 and not slo.get("fits_vram", True):
        from proofline.serving.routing import analyze_moe_offload_placement

        off = analyze_moe_offload_placement(
            cfg,
            device,
            quant=q_low,
            prompt_len=prompt_len,
            gen_len=gen_len,
            host_ram_gb=host_ram_gb,
            host_bw_gbs=host_bw_gbs,
        )
    gguf_name: str = (
        ref if ref.lower().endswith(".gguf") else f"{ref.replace('/', '_')}-{q_low.upper()}.gguf"
    )
    pinned_fits: bool = bool(
        moe
        and not fits
        and off is not None
        and off.get("fits_tiered_vram_plus_host", False)
        and int(off.get("host_offloaded_expert_layers", 0)) > 0
    )
    ngl: int = int(getattr(cfg, "n_layers", 0))
    if not (fits or pinned_fits):
        from proofline.serving.generation import analyze_llm_generation

        probe: dict[str, Any] = analyze_llm_generation(
            cfg, device, prompt_len=prompt_len, gen_len=gen_len, batch_size=1, quant=q_low
        )
        weight_gib: float = max(
            policy["minimum_weights_gib"], float(probe["vram_weights_GB"]) * 1e9 / 1024**3
        )
        usable_gib: float = (
            device.usable_vram_bytes(reserve_gib=policy["vram_reserve_gib"]) / 1024**3
        )
        ngl = max(0, min(ngl, math.floor(ngl * usable_gib / weight_gib)))

    fields: dict[str, str | int] = {
        "tp": tp,
        "pp": pp,
        "dp": dp,
        "ep": ep,
        "gpus": n_gpu,
        "context": ctx_len,
        "batch": batch,
        "parallel": min(batch, policy["max_parallel"]),
        "gpu_layers": ngl,
        "expert_parallel": max(ep, tp),
        "moe": int(moe),
        "supports_fp8": int(device.supports_fp8),
        "fits": int(fits),
        "pinned": int(pinned_fits),
        "model": ref,
        "quant": q_low,
        "gguf": gguf_name,
    }
    inputs: tuple[float, ...] = tuple(float(fields[k]) for k in _INPUTS)
    commands: dict[str, str] = {
        key: recipe.render(fields, inputs) for key, recipe in _RECIPES.items()
    }

    notes: list[str] = []
    input_only: bool = gen_len == 0 or prefill_only(slo)
    if not input_only and slo.get("recommended_mode") == "pd_disaggregated" and slo.get("pd_disaggregated_best"):
        pd = slo["pd_disaggregated_best"]
        notes.append(
            f"PD disaggregation recommended: dedicate {pd['prefill_gpus']} GPU(s) to Prefill and {pd['decode_gpus']} GPU(s) to Decode ({pd['output_tok_per_s']:.0f} out tok/s, ${pd['usd_per_1m_output_tokens']:.3f}/1M out tok)."
        )
    if off is not None and not slo.get("fits_vram", False) and pinned_fits:
        rate: str = "" if input_only or prefill_only(off) else f" -> ceiling {off['ceiling_cpu_expert_hybrid_tok_per_s']:.1f} tok/s"
        notes.append(
            f"MoE expert offload fits VRAM ({off['pinned_backbone_and_kv_GiB']:.1f} GiB pinned + {off['routed_expert_pool_GiB']:.1f} GiB experts on host RAM{rate})."
        )

    return {
        "model": ref,
        "device": f"{n_gpu}x{device.name}" if n_gpu > 1 else device.name,
        "quant": q_low,
        "tp": tp,
        "pp": pp,
        "dp": dp,
        "ep": ep,
        **commands,
        "commands": commands,
        "notes": notes,
    }
