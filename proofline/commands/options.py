"""Resolve user policy once at the CLI or MCP boundary."""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from functools import partial
from typing import Any, TypeVar, overload

from proofline.config import effective_settings, settings
from proofline.config.domains import validate_option

_Namespace = TypeVar("_Namespace")
_INHERIT: object = object()


class CommandParser(argparse.ArgumentParser):
    """An option with setting='key' reads defaults.<section>.key if omitted."""

    def __init__(self, *, section: str, **kwargs: Any) -> None:
        self.section: str = section
        self._settings: dict[str, tuple[str, argparse.Action]] = {}
        super().__init__(**kwargs)

    def add_subparsers(self, **kwargs: Any) -> Any:
        kwargs.setdefault("parser_class", partial(type(self), section=self.section))
        return super().add_subparsers(**kwargs)

    def add_target(self, key: str, *, help: str) -> argparse.Action:
        """Only make a positional optional if this invocation supplies it by policy."""
        target: str | None = settings(self.section)[key]
        if target is None:
            return self.add_argument(key, help=help)
        if not isinstance(target, str) or not target.strip():
            raise ValueError(f"defaults.{self.section}.{key}: expected a non-empty target")
        return self.add_argument(key, nargs="?", default=target, help=help)

    def add_argument(self, *args: str, setting: str | None = None, **kwargs: Any) -> argparse.Action:
        action: argparse.Action = super().add_argument(*args, **kwargs)
        if setting is not None:
            self._settings[action.dest] = (setting, action)
            action.default = _INHERIT
        return action

    def _resolve(self, action: argparse.Action, setting: str, raw: Any) -> Any:
        if raw is None:
            return None
        # argparse converts only string defaults and skips choices checks for
        # defaults. Reuse its converter registry and choices semantics, including
        # registered type aliases, for the selected command's omitted options.
        try:
            value: Any = raw if action.type is None else self._get_value(action, str(raw))
            self._check_value(action, value)
        except argparse.ArgumentError as exc:
            raise ValueError(f"defaults.{self.section}.{setting}={raw!r}: {exc}") from exc
        return value

    def defaults_for(self, namespace: object) -> dict[str, Any]:
        """Resolve omitted options after the command's mode and target are known."""
        return effective_settings(self.section)

    @overload
    def parse_known_args(
        self, args: Iterable[str] | None = None, namespace: None = None
    ) -> tuple[argparse.Namespace, list[str]]: ...

    @overload
    def parse_known_args(
        self, args: Iterable[str] | None, namespace: _Namespace
    ) -> tuple[_Namespace, list[str]]: ...

    @overload
    def parse_known_args(self, *, namespace: _Namespace) -> tuple[_Namespace, list[str]]: ...

    def parse_known_args(
        self, args: Iterable[str] | None = None, namespace: _Namespace | None = None
    ) -> tuple[argparse.Namespace | _Namespace, list[str]]:
        parsed: argparse.Namespace | _Namespace
        remaining: list[str]
        if namespace is None:
            parsed, remaining = super().parse_known_args(args)
        else:
            parsed, remaining = super().parse_known_args(args, namespace)
        values: dict[str, Any] | None = None
        for key, (setting, action) in self._settings.items():
            value: Any = getattr(parsed, key)
            if value is _INHERIT:
                if values is None:
                    values = self.defaults_for(parsed)
                setattr(parsed, key, self._resolve(action, setting, values[setting]))
            else:
                # Only CLI-supplied values still need domain validation. The
                # config loader has already validated the inherited settings.
                validate_option(self.section, setting, value)
        return parsed, remaining
