"""Source documents, persistent overlays and same-catalog inheritance."""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, TypeAlias

Table: TypeAlias = Mapping[str, Any]
Rows: TypeAlias = Mapping[str, Table]
Source: TypeAlias = str | Path | Table
DATA: Path = Path(__file__).with_name("data")
EMPTY: Table = MappingProxyType({})


class ConfigError(ValueError):
    """A configuration source failed to parse or resolve."""


def _freeze(value: Any, path: str) -> Any:
    if isinstance(value, Mapping):
        fields: dict[str, Any] = {}
        key: str
        item: Any
        for key, item in value.items():
            if not isinstance(key, str):
                raise ConfigError(f"{path}: expected a string key, got {key!r}")
            fields[key] = _freeze(item, f"{path}.{key}")
        return MappingProxyType(fields)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item, f"{path}[{i}]") for i, item in enumerate(value))
    if isinstance(value, float) and not math.isfinite(value):
        raise ConfigError(f"{path}: expected a finite number, got {value!r}")
    if value is None or isinstance(value, (float, int, str)):
        return value
    raise ConfigError(
        f"{path}: expected JSON-compatible data, got {type(value).__name__}"
    )


def to_plain(value: Any) -> Any:
    """Return a detached tree suitable for json.dumps and Python editing."""
    if isinstance(value, Mapping):
        return {key: to_plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [to_plain(item) for item in value]
    return value


def table(value: Any, path: str) -> Table:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{path}: expected a table, got {type(value).__name__}")
    return value


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    key: str
    value: Any
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def read_table(path: Path) -> Table:
    try:
        text: str = path.read_text(encoding="utf-8")
        raw: Any
        if path.suffix.lower() == ".toml":
            if sys.version_info >= (3, 11):
                import tomllib
            else:
                import tomli as tomllib
            raw = tomllib.loads(text)
        elif path.suffix.lower() == ".json":
            raw = json.loads(text, object_pairs_hook=_unique_pairs)
        else:
            raise ValueError("expected a .json or .toml file")
    except (OSError, ValueError, RecursionError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc
    return table(_freeze(raw, str(path)), str(path))


def merge(base: Table, patch: Table) -> Table:
    """Recursively overlay immutable tables, sharing untouched branches."""
    if not patch:
        return base
    result: dict[str, Any] = dict(base)
    key: str
    value: Any
    for key, value in patch.items():
        previous: Any = base.get(key)
        result[key] = (
            merge(previous, value)
            if isinstance(previous, Mapping) and isinstance(value, Mapping)
            else value
        )
    return MappingProxyType(result)


@cache
def catalog_names() -> tuple[str, ...]:
    return tuple(
        sorted(path.stem for path in DATA.glob("*.json") if path.stem != "defaults")
    )


@cache
def builtin_rows(name: str) -> Rows:
    if name not in catalog_names():
        raise ConfigError(
            f"unknown catalog {name!r}; choose from {', '.join(catalog_names())}"
        )
    return read_table(DATA / f"{name}.json")


@cache
def builtin_defaults() -> Rows:
    defaults: Rows = read_table(DATA / "defaults.json")
    path: Path
    for path in sorted((DATA / "defaults").glob("*.json")):
        other: Rows = read_table(path)
        duplicate: set[str] = defaults.keys() & other.keys()
        if duplicate:
            raise ConfigError(
                f"{path}: duplicate defaults sections {sorted(duplicate)}"
            )
        defaults = merge(defaults, other)
    return defaults


@dataclass(frozen=True, slots=True)
class Layer:
    source: str
    defaults: Rows
    catalogs: Mapping[str, Rows]
    program: Table | None

    @classmethod
    def read(cls, source: Source) -> Layer:
        origin: str
        document: Table
        if isinstance(source, Mapping):
            origin = "<mapping>"
            document = _freeze(source, origin)
        else:
            path: Path = Path(source).expanduser().resolve()
            origin = str(path)
            document = read_table(path)
        unsupported: set[str] = document.keys() - {
            "version",
            "defaults",
            "catalogs",
            "program",
        }
        if unsupported:
            raise ConfigError(
                f"{origin}: unknown configuration fields {sorted(unsupported)}"
            )
        version: Any = document.get("version", 1)
        if type(version) is not int or version != 1:
            raise ConfigError(f"{origin}: expected version 1, got {version!r}")
        defaults: Rows = table(document.get("defaults", EMPTY), f"{origin}: defaults")
        catalogs: Mapping[str, Rows] = table(
            document.get("catalogs", EMPTY), f"{origin}: catalogs"
        )
        program: Table | None = None
        if "program" in document:
            program = table(document["program"], f"{origin}: program")

        name: str
        rows: Rows
        for name, rows in catalogs.items():
            if name not in catalog_names():
                raise ConfigError(
                    f"{origin}: unknown catalog {name!r}; choose from {', '.join(catalog_names())}"
                )
            key: str
            row: Table
            for key, row in table(rows, f"{origin}: catalogs.{name}").items():
                table(row, f"{origin}: catalogs.{name}.{key}")
                if not key.strip():
                    raise ConfigError(f"{origin}: catalogs.{name}: empty entry name")
        return cls(origin, defaults, catalogs, program)


def resolve_rows(name: str, rows: Rows, origins: Mapping[str, str]) -> Rows:
    """Resolve after merging all layers so children inherit overrides to parents."""
    return inherit_rows(f"catalogs.{name}", rows, origins)


def inherit_rows(
    group: str, rows: Rows, origins: Mapping[str, str] | None = None
) -> Rows:
    """Resolve named records in declaration order, allowing forward references."""
    resolved: dict[str, Table] = {}
    key: str
    for key in rows:
        visiting: dict[str, None] = {}
        current: str = key
        base: Table
        while current not in resolved:
            path: str = f"{group}.{current}"
            if origins is not None:
                path = f"{origins.get(current, 'package')}: {path}"
            if current in visiting:
                chain: str = " -> ".join((*visiting, current))
                raise ConfigError(f"{path}.extends: inheritance cycle {chain}")
            row: Table = table(rows[current], path)
            if "extends" not in row:
                base = resolved[current] = row
                break
            parent: Any = row["extends"]
            if not isinstance(parent, str) or parent not in rows:
                raise ConfigError(f"{path}.extends: unknown parent {parent!r}")
            visiting[current] = None
            current = parent
        else:
            base = resolved[current]

        child: str
        for child in reversed(visiting):
            fields: Table = MappingProxyType(
                {k: v for k, v in rows[child].items() if k != "extends"}
            )
            base = resolved[child] = merge(base, fields)
    return MappingProxyType({key: resolved[key] for key in rows})


def has_path(root: Table, keys: tuple[str, ...]) -> bool:
    """Arrays replace in full; provenance descends only through table keys."""
    cursor: Any = root
    key: str
    for key in keys:
        if not isinstance(cursor, Mapping) or key not in cursor:
            return False
        cursor = cursor[key]
    return True
