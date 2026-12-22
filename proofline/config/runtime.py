"""Immutable configuration snapshots; acquisition and decoding stay outside native loops."""

from __future__ import annotations

import os
from collections.abc import Callable, Generator, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any, TypeVar

from .defaults import validate_defaults
from .documents import (
    EMPTY,
    ConfigError,
    Layer,
    Rows,
    Source,
    Table,
    builtin_defaults,
    builtin_rows,
    catalog_names,
    has_path,
    merge,
    resolve_rows,
    to_plain,
)

T = TypeVar("T")


@cache
def _shipped(name: str) -> Rows:
    return resolve_rows(name, builtin_rows(name), {})


@dataclass(frozen=True, slots=True, eq=False)
class Configuration:
    """A read-only view with per-snapshot caches and identity-based equality.

    Construct with load_config(). Contexts may share snapshots across threads: cold
    cache misses publish a single canonical result with setdefault. Pure decoders
    can run concurrently without holding a lock across imports or callbacks.
    """

    _layers: tuple[Layer, ...] = field(repr=False, default=())
    defaults: Rows = field(init=False, repr=False)
    program: Table | None = field(init=False, repr=False)
    sources: tuple[str, ...] = field(init=False)
    _tables: dict[str, Rows] = field(default_factory=dict, init=False, repr=False)
    _effective: dict[str, dict[str, Any]] = field(
        default_factory=dict, init=False, repr=False
    )
    _cache: dict[object, Any] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        defaults: Rows = builtin_defaults()
        program: Table | None = None
        layer: Layer
        for layer in self._layers:
            validate_defaults(layer)
            defaults = merge(defaults, layer.defaults)
            if layer.program is not None:
                program = merge(program or EMPTY, layer.program)
        object.__setattr__(self, "defaults", defaults)
        object.__setattr__(self, "program", program)
        object.__setattr__(
            self, "sources", ("package", *(layer.source for layer in self._layers))
        )
        # Structural failures such as cycles belong to the overlay that introduced
        # them. Keep untouched packaged catalogs and all domain decoders lazy.
        name: str
        for layer in self._layers:
            for name in layer.catalogs:
                self.catalog(name)

    def settings(self, name: str) -> Table:
        try:
            return self.defaults[name]
        except KeyError as exc:
            raise ConfigError(f"unknown defaults section {name!r}") from exc

    def effective_settings(self, section: str) -> dict[str, Any]:
        """Resolve command conventions once; callers can override their local copy."""
        if section not in self._effective:
            values: dict[str, Any] = dict(self.settings("analysis"))
            key: str
            value: Any
            for key, value in self.settings(section).items():
                if value is not None or key not in values:
                    values[key] = value
            self._effective.setdefault(section, values)
        return self._effective[section].copy()

    def has_override(self, section: str, key: str) -> bool:
        """Whether a user layer supplies this field, even if equal to the convention."""
        return any(key in layer.defaults.get(section, EMPTY) for layer in self._layers)

    def setting_source(self, section: str, *fields: str) -> str:
        """Locate an effective setting, including a command's inherited analysis value."""
        values: Table = self.settings(section)
        if (
            fields
            and values.get(fields[0]) is None
            and fields[0] in self.defaults["analysis"]
        ):
            section = "analysis"
            values = self.settings(section)
        if not has_path(values, fields):
            path: str = ".".join((section, *fields))
            raise ConfigError(f"unknown configuration path: defaults.{path}")
        layer: Layer
        for layer in reversed(self._layers):
            if has_path(layer.defaults, (section, *fields)):
                return layer.source
        return "package"

    def catalog(self, name: str) -> Rows:
        if name in self._tables:
            return self._tables[name]
        origins: dict[str, str] = {}
        rows: Rows = builtin_rows(name)
        layer: Layer
        for layer in self._layers:
            changes: Rows | None = layer.catalogs.get(name)
            if changes:
                rows = merge(rows, changes)
                origins.update(dict.fromkeys(changes, layer.source))
        value: Rows = resolve_rows(name, rows, origins) if origins else _shipped(name)
        return self._tables.setdefault(name, value)

    def source_for(self, name: str, key: str, *fields: str) -> str:
        """Origin of a row or one nested field, following inheritance on demand."""
        rows: Rows = self.catalog(name)
        if not has_path(rows, (key, *fields)):
            raise ConfigError(
                f"unknown configuration path: catalogs.{name}.{'.'.join((key, *fields))}"
            )
        # The resolver has already established an acyclic chain. Prefer the
        # child's own fields over even the newest override of its parent.
        shipped: Rows = builtin_rows(name)
        while True:
            parent: str | None = None
            layer: Layer
            for layer in reversed(self._layers):
                row: Table | None = layer.catalogs.get(name, EMPTY).get(key)
                if row is not None:
                    if has_path(row, fields):
                        return layer.source
                    if parent is None:
                        parent = row.get("extends")
            built: Table | None = shipped.get(key)
            if built is not None:
                if has_path(built, fields):
                    return f"package:{name}.json"
                if parent is None:
                    parent = built.get("extends")
            assert parent is not None
            key = parent

    def memoize(self, factory: Callable[[], T]) -> T:
        """Share a derived value within this snapshot, keyed by its named factory."""
        if factory in self._cache:
            return self._cache[factory]
        with use_config(self):
            result: T = factory()
        return self._cache.setdefault(factory, result)

    def to_dict(self) -> dict[str, Any]:
        """Materialize an editable, resolved document (including all catalogs)."""
        doc: dict[str, Any] = {
            "version": 1,
            "defaults": to_plain(self.defaults),
            "catalogs": {
                name: to_plain(self.catalog(name)) for name in catalog_names()
            },
        }
        if self.program is not None:
            doc["program"] = to_plain(self.program)
        return doc


_BOUND: ContextVar[Configuration | None] = ContextVar("proofline_config", default=None)
_DISCOVERED: ContextVar[Configuration | None] = ContextVar(
    "proofline_discovered", default=None
)


def load_config(
    source: Source | None = None, *, discover: bool = True
) -> Configuration:
    """Load package → local proofline.toml → PROOFLINE_CONFIG → explicit source."""
    layers: list[Layer] = []
    if discover:
        local: Path = Path("proofline.toml")
        if local.is_file():
            layers.append(Layer.read(local))
        path: str | None = os.environ.get("PROOFLINE_CONFIG")
        if path:
            layers.append(Layer.read(path))
    if source is not None:
        layers.append(Layer.read(source))
    return Configuration(tuple(layers))


def current_config() -> Configuration:
    """Return this task's pinned snapshot, discovering one on first access."""
    config: Configuration | None = _BOUND.get() or _DISCOVERED.get()
    if config is None:
        config = load_config()
        _DISCOVERED.set(config)
    return config


def invocation_config(source: Source | None = None) -> Configuration:
    """Resolve a new CLI/MCP request, respecting any explicitly bound parent."""
    parent: Configuration | None = _BOUND.get()
    if parent is None:
        return load_config(source)
    if source is None:
        return parent
    return Configuration((*parent._layers, Layer.read(source)))


@contextmanager
def use_config(
    source: Source | Configuration | None = None,
) -> Generator[Configuration, None, None]:
    """Bind a snapshot or layer an override on the current one, restoring on exit."""
    config: Configuration = (
        source if isinstance(source, Configuration) else invocation_config(source)
    )
    token: Token[Configuration | None] = _BOUND.set(config)
    try:
        yield config
    finally:
        _BOUND.reset(token)


def catalog(name: str) -> Rows:
    return current_config().catalog(name)


def settings(name: str) -> Table:
    return current_config().settings(name)


def effective_settings(section: str) -> dict[str, Any]:
    return current_config().effective_settings(section)


class Catalog(Mapping[str, T]):
    """A typed mapping, resolved lazily against the task's current snapshot."""

    __slots__ = ("_decode", "_token", "name")

    def __init__(self, name: str, decode: Callable[[str, Table], T]) -> None:
        self.name: str = name
        self._decode: Callable[[str, Table], T] = decode
        self._token: object = object()

    def __getitem__(self, key: str) -> T:
        config: Configuration = current_config()
        try:
            return config._cache[self._token][key]
        except KeyError:
            pass
        row: Table = config.catalog(self.name)[key]
        try:
            value: T = self._decode(key, row)
        except ConfigError:
            raise
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            origin: str = config.source_for(self.name, key)
            raise ConfigError(f"{origin}: catalogs.{self.name}.{key}: {exc}") from exc
        return config._cache.setdefault(self._token, {}).setdefault(key, value)

    def __iter__(self) -> Iterator[str]:
        return iter(catalog(self.name))

    def __len__(self) -> int:
        return len(catalog(self.name))

    def __contains__(self, key: object) -> bool:
        return key in catalog(self.name)

    def copy(self) -> dict[str, T]:
        return dict(self)

    def __reduce__(self) -> tuple[type[dict[str, T]], tuple[dict[str, T]]]:
        # A receiver may be using a different snapshot, or the pre-Catalog
        # release. Serialize the observed values, never a lookup in its context.
        return dict, (self.copy(),)
