"""Default values define the shape of an overlay; named fields add semantic types."""

from __future__ import annotations

import ast
import keyword
import math
from collections.abc import Mapping
from typing import Any

from .documents import ConfigError, Layer, Table, builtin_defaults, table
from .domains import NumericDomain, domain_for
from .export import CHOICES as EXPORT_CHOICES


def _name(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def check_capacity(value: Any, path: str) -> None:
    """Reject invalid literals; the native plan checks formulas on first use."""
    if isinstance(value, str) and value.strip():
        # A quoted signed literal and its numeric spelling carry the same
        # contract. Never evaluate formulas here: inactive links can be absent.
        source: str = value.strip()
        if source[0] not in "-+(.0123456789":
            return
        try:
            literal: Any = ast.literal_eval(source)
        except (ValueError, SyntaxError):
            return
        if type(literal) not in (float, int):
            return
        value = literal
    if (
        type(value) not in (float, int)
        or value < 0
        or (isinstance(value, float) and not math.isfinite(value))
    ):
        raise ConfigError(
            f"{path}: expected a nonnegative finite capacity or a formula, got {value!r}"
        )


def _check_leaf(path: str, value: Any, default: Any) -> None:
    if default is None and value is None:
        return
    if path.startswith("compile."):
        choices: tuple[str, ...] | None = EXPORT_CHOICES.get(path.removeprefix("compile."))
        if choices and value not in choices:
            raise ValueError(f"expected one of {choices}, got {value!r}")
    domain: NumericDomain | None = domain_for(path)
    if domain is not None:
        domain.parse(value, "value")
    elif path == "trace.scalar_default":
        if not isinstance(value, (int, float)):
            raise ValueError("expected a number or boolean")
    elif path == "fit.compare_gpus":
        if not isinstance(value, tuple) or not all(_name(name) for name in value):
            raise ValueError("expected an array of device names")
    elif isinstance(default, float):
        if type(value) not in (int, float):
            raise ValueError("expected a number")
    elif default is None or path in (
        "analysis.gpu",
        "analysis.dtype",
        "hardware.vendor",
    ):
        if not _name(value):
            raise ValueError("expected a nonempty string")
    elif type(value) is not type(default):
        raise ValueError(f"expected {type(default).__name__}, got {value!r}")


def _check_table(
    overrides: Table, schema: Table, source: str, prefix: str = ""
) -> None:
    key: str
    value: Any
    for key, value in overrides.items():
        path: str = f"{prefix}.{key}" if prefix else key
        location: str = f"{source}: defaults.{path}"
        if key not in schema:
            raise ConfigError(f"{location}: unknown setting")
        default: Any = schema[key]
        if isinstance(default, Mapping):
            children: Table = table(value, location)
            # The compiler owns symbol resolution for each concrete program.
            if path == "solver.resources":
                resource: str
                expr: Any
                for resource, expr in children.items():
                    field: str = f"{location}.{resource}"
                    if not resource.isidentifier() or keyword.iskeyword(resource):
                        raise ConfigError(f"{field}: expected a resource identifier")
                    if isinstance(expr, Mapping):
                        if expr.keys() != {"seconds_per_unit"}:
                            raise ConfigError(
                                f"{field}: expected a rate or a seconds_per_unit expression"
                            )
                        field += ".seconds_per_unit"
                        expr = expr["seconds_per_unit"]
                    check_capacity(expr, field)
            elif path == "solver.objectives":
                metric: str
                direction: Any
                for metric, direction in children.items():
                    if not _name(metric) or direction not in ("min", "max"):
                        raise ConfigError(
                            f"{location}.{metric}: expected a named min or max objective"
                        )
            else:
                _check_table(children, default, source, path)
        else:
            try:
                _check_leaf(path, value, default)
            except ValueError as exc:
                raise ConfigError(f"{location}: {exc}") from exc


def validate_defaults(layer: Layer) -> None:
    _check_table(layer.defaults, builtin_defaults(), layer.source)
