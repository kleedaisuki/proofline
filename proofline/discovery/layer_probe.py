"""Measure sensitivity and admissible precision options once per shared layer."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Sequence, TypedDict

from proofline.discovery.accuracy_model import (
    _evaluate_latencies,
    _evaluate_recipe_error_analytical,
)
from proofline.discovery.precision_cpu import (
    _compute_empirical_metrics_torch,
    _extract_primary_tensor,
    evaluate_layer,
)
from proofline.discovery.precision_policy import (
    COSTS,
    AccuracyRecipe,
    Cost,
    search_policy,
)
from proofline.discovery.precision_probes import Calibration, calibration
from proofline.hardware.devices import GPU

if TYPE_CHECKING:
    import torch
    from torch import Tensor, nn


@dataclass
class _Observation:
    name: str
    module: nn.Module
    kind: str
    calls: list[dict[str, int]]
    reduction_len: int
    x: Tensor
    y: Tensor
    bound: float
    outlier_ratio: float
    out_elems: int


class Option(TypedDict):
    recipe_id: str
    label: str
    t_total_us: float
    binding: str
    layer_rms_rel_err: float
    weighted_err: float
    sqnr_db: float | None
    act_bytes: float


@dataclass(frozen=True)
class CalibratedLayer:
    name: str
    call_count: int
    out_elems: int
    sensitivity: float
    summary: dict[str, Any]
    options: list[Option]


def _predict(model: nn.Module, sample: Any) -> Tensor:
    import torch

    with torch.no_grad():
        raw: Any = model(*sample) if isinstance(sample, tuple) else model(sample)
    return _extract_primary_tensor(raw).detach().to(torch.float32)


def _observe(model: nn.Module, sample: Any) -> tuple[Tensor, list[_Observation]]:
    from functools import partial

    import torch
    from torch import nn

    policy: Calibration = calibration()
    seen: dict[str, _Observation] = {}
    handles: list[Any] = []

    def observe(name: str, mod: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
        if not inputs or not torch.is_tensor(inputs[0]) or not torch.is_tensor(output):
            return
        x: Tensor = inputs[0].detach().to(torch.float32)
        y: Tensor = output.detach().to(torch.float32)
        flat: Tensor = x.to(torch.float64).reshape(-1)
        bound: float = float(flat.abs().max().item()) if flat.numel() else 0.0
        rms: float = float(torch.linalg.vector_norm(flat).item()) / math.sqrt(max(1, flat.numel()))
        if not math.isfinite(bound):
            bound = policy.invalid_bound
        ratio: float = max(1.0, bound / max(rms, 1e-12)) if math.isfinite(rms) else 1.0
        shape: dict[str, int]
        kind: str
        reduction: int
        if isinstance(mod, nn.Linear):
            reduction = int(mod.in_features)
            shape = {
                "m": max(1, x.numel() // max(1, reduction)),
                "n": int(mod.out_features),
                "k": reduction,
                "batch": 1,
            }
            kind = "gemm"
        else:
            assert isinstance(mod, nn.Conv2d)
            kernel: int = int(mod.kernel_size[0])
            shape = {
                "batch": int(x.shape[0]),
                "c_in": int(x.shape[1]),
                "c_out": int(y.shape[1]),
                "h": int(y.shape[2]),
                "w": int(y.shape[3]),
                "kernel_size": kernel,
                "groups": int(mod.groups),
            }
            kind = "conv2d"
            reduction = max(1, shape["c_in"] // shape["groups"]) * kernel * kernel

        # One quantization choice per shared layer, charging all uses but probing
        # only the observed call with the largest input magnitude.
        entry: _Observation | None = seen.get(name)
        if entry is None:
            seen[name] = _Observation(
                name,
                mod,
                kind,
                [shape],
                reduction,
                x,
                y,
                max(bound, policy.minimum_bound),
                round(ratio, 3),
                int(y.numel()),
            )
        else:
            entry.calls.append(shape)
            entry.out_elems += int(y.numel())
            entry.outlier_ratio = round(max(entry.outlier_ratio, ratio), 3)
            if bound > entry.bound:
                entry.bound, entry.x, entry.y = bound, x, y

    try:
        for name, mod in model.named_modules():
            if isinstance(mod, (nn.Linear, nn.Conv2d)):
                handles.append(mod.register_forward_hook(partial(observe, name)))
        prediction: Tensor = _predict(model, sample)
    finally:
        for handle in handles:
            handle.remove()
    if not seen:
        raise ValueError("No executed nn.Linear or nn.Conv2d layers found during model forward pass")
    return prediction, list(seen.values())


def _sensitivity(
    layer: _Observation,
    model: nn.Module,
    sample: Any,
    reference: Tensor,
    ref_norm: float,
    rng: torch.Generator,
) -> float:
    import torch

    policy: Calibration = calibration()
    delta: float = search_policy().sensitivity_perturbation

    def perturbation(output: Tensor) -> Tensor:
        magnitude: float = float(torch.linalg.vector_norm(output.to(torch.float64).reshape(-1)).item())
        noise: Tensor = torch.randn(output.shape, generator=rng, dtype=torch.float32)
        norm: float = max(
            float(torch.linalg.vector_norm(noise.to(torch.float64).reshape(-1)).item()), 1e-12
        )
        return noise * ((magnitude * delta) / norm) if math.isfinite(magnitude) else torch.zeros_like(noise)

    probe: Tensor = perturbation(layer.y)

    def perturb(_module: nn.Module, _inputs: Any, out: Any) -> Any:
        if not torch.is_tensor(out):
            return out
        change: Tensor = probe if out.shape == probe.shape else perturbation(out)
        return out + change.to(dtype=out.dtype)

    handle: Any = layer.module.register_forward_hook(perturb)
    try:
        changed: Tensor = _predict(model, sample)
    finally:
        handle.remove()
    if not bool(torch.isfinite(changed).all().item()) or not math.isfinite(ref_norm):
        return policy.maximum_sensitivity
    difference: Tensor = changed.to(torch.float64) - reference.to(torch.float64)
    relative: float = float(torch.linalg.vector_norm(difference.reshape(-1)).item()) / ref_norm
    return (
        min(policy.maximum_sensitivity, max(policy.minimum_sensitivity, relative / delta))
        if math.isfinite(relative)
        else policy.maximum_sensitivity
    )


def _calibrate(
    layer: _Observation,
    recipes: Sequence[AccuracyRecipe],
    gpu: GPU,
    sensitivity: float,
) -> CalibratedLayer:
    policy: Cost = COSTS[layer.kind]
    uniform: bool = all(call == layer.calls[0] for call in layer.calls[1:])
    costs: list[list[dict[str, Any]]] = [
        _evaluate_latencies(recipes, policy, gpu, shape)
        for shape in (layer.calls[:1] if uniform else layer.calls)
    ]
    options: list[Option] = []
    for index, recipe in enumerate(recipes):
        analytic: dict[str, Any] = _evaluate_recipe_error_analytical(
            recipe,
            policy,
            reduction_len=layer.reduction_len,
            input_bound=layer.bound,
            outlier_ratio=layer.outlier_ratio,
        )
        if analytic["overflow_risk"]:
            continue
        actual: Tensor = evaluate_layer(layer.module, layer.x, recipe)
        measured: dict[str, Any] = _compute_empirical_metrics_torch(layer.y, actual)
        rms: float | None = measured["rms_rel_err"]
        if measured["overflow_detected"] or rms is None or not math.isfinite(rms):
            continue
        predictions: list[dict[str, Any]] = [batch[index] for batch in costs]
        time: float = sum(row["t_total_us"] for row in predictions) * (len(layer.calls) if uniform else 1)
        binding: str = max(predictions, key=lambda row: row["t_total_us"])["binding"]
        options.append(
            Option(
                recipe_id=recipe.recipe_id,
                label=recipe.label,
                t_total_us=time,
                binding=binding,
                layer_rms_rel_err=rms,
                weighted_err=sensitivity * rms,
                sqnr_db=measured["sqnr_db"],
                act_bytes=recipe.act_bytes,
            )
        )
    if not options:
        raise ValueError(f"All precision recipes overflowed on layer {layer.name!r}")
    # Ordering matters: auto-tightening always walks toward index zero.
    options.sort(key=lambda option: (option["weighted_err"], option["t_total_us"]))
    baseline: Option = next((o for o in options if o["recipe_id"] == "fp32"), options[0])
    summary: dict[str, Any] = {
        "layer": layer.name,
        "kind": layer.kind,
        "shape_spec": layer.calls[0],
        "call_count": len(layer.calls),
        "input_bound": round(layer.bound, 4),
        "outlier_ratio": layer.outlier_ratio,
        "sensitivity": round(sensitivity, 4),
        "fp32_us": round(baseline["t_total_us"], 4),
        "n_safe_recipes": len(options),
    }
    return CalibratedLayer(
        layer.name, len(layer.calls), layer.out_elems, round(sensitivity, 4), summary, options
    )


def calibrate_layers(
    model: nn.Module,
    sample: Any,
    recipes: Sequence[AccuracyRecipe],
    gpu: GPU,
    seed: int,
) -> tuple[Tensor, list[CalibratedLayer]]:
    """Release transient activations before entering the allocation and verification loop."""
    import torch

    reference: Tensor
    observations: list[_Observation]
    reference, observations = _observe(model, sample)
    ref_norm: float = max(
        float(torch.linalg.vector_norm(reference.to(torch.float64).reshape(-1)).item()), 1e-12
    )
    rng: torch.Generator = torch.Generator(device="cpu").manual_seed(seed)
    sensitivities: list[float] = [
        _sensitivity(layer, model, sample, reference, ref_norm, rng) for layer in observations
    ]
    return reference, [
        _calibrate(layer, recipes, gpu, sensitivity)
        for layer, sensitivity in zip(observations, sensitivities, strict=True)
    ]
