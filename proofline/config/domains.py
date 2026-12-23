"""Shared numeric domains for configuration defaults, CLI values and wire schemas."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Literal, TypeAlias

from .documents import ConfigError, Table, builtin_defaults, read_table

Number: TypeAlias = int | float


@dataclass(frozen=True, slots=True)
class NumericDomain:
    """Bounds are described in the same vocabulary advertised to RPC clients."""

    kind: Literal["integer", "number"]
    minimum: Number | None = None
    maximum: Number | None = None
    exclusive_minimum: Number | None = None

    def parse(self, value: Any, label: str) -> Number:
        result: Number
        if self.kind == "integer":
            if type(value) is not int:
                raise ValueError(f"{label} must be an integer, got {value!r}")
            result = value
        else:
            if type(value) not in (int, float):
                raise ValueError(f"{label} must be a finite number, got {value!r}")
            try:
                result = float(value)
            except OverflowError as exc:
                raise ValueError(
                    f"{label} must be finite, got overflowing integer"
                ) from exc
            if not math.isfinite(result):
                raise ValueError(f"{label} must be finite, got {value!r}")
        if self.minimum is not None and result < self.minimum:
            raise ValueError(f"{label} must be >= {self.minimum}, got {result}")
        if self.maximum is not None and result > self.maximum:
            raise ValueError(f"{label} must be <= {self.maximum}, got {result}")
        if self.exclusive_minimum is not None and result <= self.exclusive_minimum:
            raise ValueError(
                f"{label} must be > {self.exclusive_minimum}, got {result}"
            )
        return result

    def schema(self, default: Number | None = None) -> dict[str, Any]:
        fields: dict[str, Any] = {
            "type": self.kind,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "exclusiveMinimum": self.exclusive_minimum,
            "default": default,
        }
        return {key: value for key, value in fields.items() if value is not None}


@cache
def _domains() -> dict[str, NumericDomain]:
    # Field semantics are shipped with the protocol, independent of user-selected defaults.
    path: Path = Path(__file__).with_name("schema") / "numeric.json"
    result: dict[str, NumericDomain] = {}
    conventions: Table = builtin_defaults()
    row: Table
    for row in read_table(path).values():
        domain: NumericDomain = NumericDomain(
            row["type"],
            row.get("minimum"),
            row.get("maximum"),
            row.get("exclusiveMinimum"),
        )
        section: str
        names: tuple[str, ...]
        for section, names in row["fields"].items():
            name: str
            for name in names:
                field: str = f"{section}.{name}"
                if field in result:
                    raise ConfigError(f"{path}: duplicate numeric domain for {field}")
                if name not in conventions.get(section, {}):
                    raise ConfigError(f"{path}: unknown setting defaults.{field}")
                default: Any = conventions[section][name]
                if default is not None:
                    try:
                        domain.parse(default, f"defaults.{field}")
                    except ValueError as exc:
                        raise ConfigError(f"package: {exc}") from exc
                result[field] = domain
    return result


def numeric_domain(section: str, key: str) -> NumericDomain:
    return _domains()[f"{section}.{key}"]


def domain_for(path: str) -> NumericDomain | None:
    return _domains().get(path)


def validate_option(section: str, key: str, value: Any) -> None:
    """Check a parsed CLI value while preserving omission of optional arguments."""
    domain: NumericDomain | None = domain_for(f"{section}.{key}")
    if domain is not None and value is not None:
        domain.parse(value, f"--{key.replace('_', '-')}")
