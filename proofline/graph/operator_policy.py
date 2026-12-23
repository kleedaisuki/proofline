"""Model selection for ATen packets. Formula execution belongs to the native VM."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from proofline._native.recipes import AttentionAccounting
from proofline.config import Catalog, current_config, settings
from proofline.config.documents import EMPTY, builtin_rows
from proofline.engine.expression import Expression, compile_expression


def _names(row: Mapping[str, Any], key: str) -> tuple[str, ...]:
    values: Any = row.get(key, ())
    if not isinstance(values, (tuple, list)) or not all(
        isinstance(s, str) and s for s in values
    ):
        raise ValueError(f"{key} must be a sequence of nonempty names")
    return tuple(values)


@dataclass(frozen=True)
class Work:
    name: str
    inputs: tuple[str, ...]
    expression: Expression

    def evaluate(self, values: tuple[float, ...]) -> float:
        result: float = self.expression.evaluate(values)
        if not math.isfinite(result) or result < 0:
            raise ValueError(
                f"work model {self.name!r} produced invalid FLOPs: {result}"
            )
        return result


def _work(key: str, inputs: tuple[str, ...], source: Any) -> Work:
    if not isinstance(source, str) or not source.strip():
        raise ValueError("work must be a nonempty expression")
    return Work(key, inputs, compile_expression(source, inputs))


def decode_work(key: str, row: Mapping[str, Any]) -> Work:
    extra: set[str] = set(row) - {"inputs", "work"}
    if extra:
        raise ValueError(f"unknown work model fields: {sorted(extra)}")
    return _work(key, _names(row, "inputs"), row.get("work"))


WORK_MODELS: Catalog[Work] = Catalog("work_models", decode_work)


def work(model: str, **facts: float) -> float:
    recipe: Work = WORK_MODELS[model]
    try:
        values: tuple[float, ...] = tuple(facts[name] for name in recipe.inputs)
    except KeyError as exc:
        raise ValueError(
            f"{model}: missing {exc}; available facts: {sorted(facts)}"
        ) from exc
    return recipe.evaluate(values)


@dataclass(frozen=True)
class AttentionWork:
    tensor: float
    scalar: float
    sfu: float

    @property
    def total(self) -> float:
        return self.tensor + self.scalar

    @property
    def units(self) -> dict[str, float]:
        return {"tensor": self.tensor, "alu": self.scalar - self.sfu, "sfu": self.sfu}


def _attention_accounting() -> AttentionAccounting:
    return AttentionAccounting(
        WORK_MODELS["attention_dot"].expression,
        WORK_MODELS["attention_softmax"].expression,
        WORK_MODELS["attention_softcap"].expression,
        WORK_MODELS["attention_dropout"].expression,
        WORK_MODELS["attention_sfu"].expression,
    )


def attention_accounting() -> AttentionAccounting:
    """Resolve the same work contract for individual calls and compiled graph passes."""
    return current_config().memoize(_attention_accounting)


def attention_work(
    pairs: float,
    qk: int,
    value: int,
    *,
    masked: bool = False,
    softcap: bool = False,
    dropout: bool = False,
) -> AttentionWork:
    """Apply one work allocation to SDPA, FlashAttention and inferred Q/K/V calls."""
    account: AttentionAccounting = attention_accounting()
    return AttentionWork(*account.evaluate(pairs, qk, value, masked, softcap, dropout))


@dataclass(frozen=True)
class OperatorRule:
    kind: str
    aliases: tuple[str, ...] = ()
    prefixes: tuple[str, ...] = ()
    contains: tuple[str, ...] = ()
    cost: Work | None = None


def decode_rule(key: str, row: Mapping[str, Any]) -> OperatorRule:
    extra: set[str] = set(row) - {"kind", "aliases", "prefixes", "contains", "work"}
    if extra:
        raise ValueError(f"unknown operator fields: {sorted(extra)}")
    kind: Any = row.get("kind")
    if kind not in (
        "view",
        "prim",
        "embedding",
        "linalg_decomp",
        "cdist",
        "scatter_atomic",
        "fft",
        "deform_conv",
        "conv",
        "sdpa",
        "gemm",
        "pool_interp",
        "reduce",
        "spatial_mem",
        "pointwise",
        "other",
    ):
        raise ValueError(f"unsupported operator kind {kind!r}")
    if "work" in row and kind in ("view", "prim"):
        raise ValueError(f"{kind} operators are metadata-only")
    variables: tuple[str, ...] = ("inputs", "outputs", "complex_values", "complex_pair")
    cost: Work | None = _work(key, variables, row["work"]) if "work" in row else None
    return OperatorRule(
        kind,
        _names(row, "aliases"),
        _names(row, "prefixes"),
        _names(row, "contains"),
        cost,
    )


OPERATORS: Catalog[OperatorRule] = Catalog("operators", decode_rule)
_OTHER: OperatorRule = OperatorRule("other")


def _index() -> tuple[dict[str, OperatorRule], tuple[OperatorRule, ...]]:
    rules: dict[str, OperatorRule] = dict(OPERATORS)
    # A user can specialize one alias (e.g. mv) with an exact catalog row.
    indexed: dict[str, OperatorRule] = {
        alias: rule for rule in rules.values() for alias in rule.aliases
    }
    indexed.update(rules)
    patterns: tuple[OperatorRule, ...] = tuple(
        r for r in rules.values() if r.prefixes or r.contains
    )
    return indexed, patterns


def rule_for(short: str) -> OperatorRule:
    indexed: dict[str, OperatorRule]
    patterns: tuple[OperatorRule, ...]
    indexed, patterns = current_config().memoize(_index)
    exact: OperatorRule | None = indexed.get(short)
    if exact is not None:
        return exact
    for rule in patterns:
        if short.startswith(rule.prefixes) or any(
            fragment in short for fragment in rule.contains
        ):
            return rule
    return _OTHER


@dataclass(frozen=True)
class CustomPolicy:
    """Cost contract for a registered extension, independent of any Torch callable."""

    name: str
    adapter: str
    aliases: tuple[str, ...]
    kernels: int
    serial_steps: float
    bwd_dx_ratio: float
    bwd_dw_ratio: float
    shape: Mapping[str, int]
    alignment: str


def _factor(row: Mapping[str, Any], key: str) -> float:
    value: Any = row[key]
    if key == "bwd_dx_ratio" and value == "sdpa_backward_ratio":
        value = settings("graph")["sdpa_backward_ratio"]
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{key} must be finite and nonnegative")
    return float(value)


def _custom_policy(key: str, row: Mapping[str, Any]) -> CustomPolicy:
    # Each shipped adapter declares its own shape contract. Additional names
    # can extend it without introducing a Python import path in configuration.
    adapter: str = row["adapter"]
    base: Mapping[str, Any] | None = builtin_rows("custom_operators").get(adapter)
    if base is None:
        raise ValueError(f"unknown custom operator adapter {adapter!r}")
    extra: set[str] = set(row) - base.keys()
    if extra:
        raise ValueError(f"unsupported {adapter} fields: {sorted(extra)}")
    shape: Mapping[str, int] = row.get("shape", EMPTY)
    if not isinstance(shape, Mapping) or shape.keys() != base.get("shape", {}).keys():
        raise ValueError(
            f"{adapter} requires shape fields {sorted(base.get('shape', {}))}"
        )
    for field, value in shape.items():
        minimum: int = 0 if field.startswith("pad_") else 1
        if type(value) is not int or value < minimum:
            raise ValueError(f"shape.{field} must be an integer >= {minimum}")
    alignment: str = row.get("alignment", "")
    if "alignment" in base and alignment not in ("top_left", "bottom_right"):
        raise ValueError("alignment must be top_left or bottom_right")
    kernels: int = row["kernels"]
    if type(kernels) is not int or kernels < 0:
        raise ValueError("kernels must be a nonnegative integer")
    return CustomPolicy(
        key,
        adapter,
        _names(row, "aliases"),
        kernels,
        _factor(row, "serial_steps"),
        _factor(row, "bwd_dx_ratio"),
        _factor(row, "bwd_dw_ratio"),
        shape,
        alignment,
    )


CUSTOM_OPERATORS: Catalog[CustomPolicy] = Catalog("custom_operators", _custom_policy)
