"""Named, inheritable factory recipes. Loading a catalog never imports user code."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from proofline.config import Catalog, ConfigError, current_config, to_plain


@dataclass(frozen=True)
class Target:
    spec: str
    inputs: str | None


def _decode(name: str, row: Mapping[str, Any]) -> Target:
    from proofline.commands.models import _split_spec_and_call, parse_tensor_specs

    extras: set[str] = set(row) - {"target", "args", "params", "input"}
    if extras:
        raise ValueError(f"unknown recipe fields {sorted(extras)}")
    spec: Any = row.get("target")
    inputs: Any = row.get("input")
    if not isinstance(spec, str) or not spec.strip() or spec.startswith("@"):
        raise ValueError("expected a direct target (use extends for inheritance)")
    if inputs is not None and (not isinstance(inputs, str) or not inputs.strip()):
        raise ValueError("input must be a non-empty shape specification")
    if inputs is not None:
        parse_tensor_specs(inputs)
    args: Any = row.get("args", ())
    params: Any = row.get("params", {})
    if not isinstance(params, Mapping) or not all(k.isidentifier() for k in params):
        raise ValueError("expected a table of named constructor parameters")
    if not isinstance(args, (tuple, list)):
        raise TypeError("expected an array of positional constructor arguments")
    if args or params:
        _, _, positional, named, _ = _split_spec_and_call(spec)
        if positional or named or spec.endswith(")"):
            raise ValueError(
                "place constructor arguments either in target or in args/params"
            )
        # Render only ordinary data literals. The normal factory parser remains the
        # authority for positional arguments, keywords and nested value semantics.
        parts: list[str] = [repr(v) for v in to_plain(args)]
        parts.extend(f"{k}={v!r}" for k, v in to_plain(params).items())
        spec = f"{spec}({','.join(parts)})"
        _split_spec_and_call(spec)
    elif ":" in spec and "(" in spec:
        _split_spec_and_call(spec)
    return Target(spec, inputs)


TARGETS: Catalog[Target] = Catalog("targets", _decode)


def resolve_target(spec: str, inputs: str | None) -> Target:
    if not spec.startswith("@"):
        return Target(spec, inputs)
    try:
        recipe: Target = TARGETS[spec[1:]]
    except KeyError as exc:
        raise ValueError(
            f"unknown target recipe {spec!r}; use 'config show --catalog targets'"
        ) from exc
    return Target(recipe.spec, recipe.inputs if inputs is None else inputs)


def _validate_target(spec: str, *, model_only: bool) -> None:
    """Validate a symbolic reference without executing user code or fetching a model."""
    from proofline.commands.models import _split_spec_and_call
    from proofline.serving.models import resolve_llm_config

    raw: str = spec.strip()
    if raw.lower().endswith((".json", ".gguf")):
        return
    if raw.lower().endswith(".onnx"):
        if model_only:
            raise ValueError(f"{raw!r} is an ONNX graph; this operation expects an LLM")
        return

    # A qualified file reference may be written for a different execution host.
    tail: str = raw[2:] if len(raw) >= 3 and raw[1] == ":" and raw[2] in "/\\" else raw
    if ":" in tail:
        if model_only:
            raise ValueError(
                f"{raw!r} is a Python factory; this operation expects an LLM"
            )
        _, symbol, *_ = _split_spec_and_call(raw)
        if not all(part.isidentifier() for part in symbol.split(".")):
            raise ValueError(f"invalid model factory name {symbol!r}")
        return
    if "/" in raw or "\\" in raw or os.path.exists(raw):
        return
    # Only a plain preset name or inline field list remains. Give the same
    # alias and architecture checks as execution; paths above are deferred.
    resolve_llm_config(raw)


def _setting_error(section: str, field: str, detail: object) -> ConfigError:
    source: str = current_config().setting_source(section, field)
    return ConfigError(f"{source}: defaults.{section}.{field}: {detail}")


def validate_catalogs() -> None:
    """Resolve cross-catalog references for config validate, without importing user models."""
    from proofline.commands.models import parse_tensor_specs
    from proofline.commands.subcommands import KNOWN_SUBCOMMANDS
    from proofline.config.validation import validate_device_reference
    from proofline.hardware.formats import format_spec

    for key, target in TARGETS.items():
        try:
            _validate_target(target.spec, model_only=False)
        except ValueError as exc:
            source: str = current_config().source_for("targets", key, "target")
            raise ConfigError(
                f"{source}: catalogs.targets.{key}.target: {exc}"
            ) from exc
    commands: set[str] = {verb.replace("-", "_") for verb in KNOWN_SUBCOMMANDS}
    commands.update(
        {
            "legacy",
            "plan_lora",
            "plan_grpo",
            "plan_diffusion",
            "plan_parallel",
            "serving",
        }
    )
    for section, row in current_config().defaults.items():
        if section not in commands:
            continue
        for field in ("gpu", "fx_gpu", "stack_gpu", "gpu_b"):
            selector: str | None = row.get(field)
            if selector is None:
                continue
            try:
                validate_device_reference(
                    selector, single=section not in ("fit", "plan", "legacy")
                )
            except (ValueError, OSError) as exc:
                raise _setting_error(section, field, exc) from exc
        for field in (
            "dtype",
            "quant",
            "kv_dtype",
            "weight_dtype",
            "base_quant",
            "serve_quant",
        ):
            name: str | None = row.get(field)
            if name is not None and format_spec(name) is None:
                raise _setting_error(section, field, f"unknown format {name!r}")
        if section == "schedule":
            _validate_schedule(row)
        if section not in ("check", "fit", "diff", "cluster"):
            continue
        if row.get("input") is not None:
            try:
                parse_tensor_specs(row["input"])
            except ValueError as exc:
                raise _setting_error(section, "input", exc) from exc
        for field in ("target", "target_a", "target_b", "model"):
            if row.get(field) is not None:
                try:
                    resolved: Target = resolve_target(row[field], row.get("input"))
                    _validate_target(
                        resolved.spec, model_only=section in ("fit", "cluster")
                    )
                except ValueError as exc:
                    raise _setting_error(section, field, exc) from exc
        if section == "fit":
            for index, spec in enumerate(row["compare_gpus"] or ()):
                try:
                    validate_device_reference(spec)
                except (ValueError, OSError) as exc:
                    origin: str = current_config().setting_source("fit", "compare_gpus")
                    raise ConfigError(
                        f"{origin}: defaults.fit.compare_gpus[{index}]: {exc}"
                    ) from exc


def _validate_schedule(row: Mapping[str, Any]) -> None:
    from proofline.scheduling import nongemm_policy, policies

    for field, kind in (
        ("attention_policy", nongemm_policy.Attention),
        ("moe_policy", nongemm_policy.MoE),
        ("reduction_policy", nongemm_policy.Reduction),
    ):
        if row[field] is not None:
            try:
                nongemm_policy.resolve_policy(row[field], kind)
            except ValueError as exc:
                raise _setting_error("schedule", field, exc) from exc
    try:
        nongemm_policy.resolve_row_operation(row["op"])
    except ValueError as exc:
        raise _setting_error("schedule", "op", exc) from exc
    if row["gemm_policy"] is not None:
        try:
            policies.resolve_policy(row["gemm_policy"], policies.GemmPolicy)
        except ValueError as exc:
            raise _setting_error("schedule", "gemm_policy", exc) from exc
