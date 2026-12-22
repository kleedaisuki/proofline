"""Reusable program API. All per-point decisions are executed by the C++ interpreter."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from proofline._native.resource_study import ResourceStudy
from proofline.config import ConfigError, Configuration, current_config, use_config

from .bindings import Axis, Inputs, ProgramSource, Table, axis, read_program
from .lowering import link


@dataclass(frozen=True, slots=True)
class CompiledProgram:
    """Linked immutable model. The same instance can be solved from multiple threads."""

    _model: ResourceStudy

    @property
    def name(self) -> str:
        return self._model.name

    @property
    def inputs(self) -> tuple[str, ...]:
        return tuple(self._model.inputs)

    @property
    def results(self) -> tuple[str, ...]:
        return tuple(self._model.results)

    def solve(
        self, inputs: Inputs | None = None, *, frontier_only: bool = False
    ) -> dict[str, Any]:
        """Run the full product of numeric axes, optionally returning only Pareto witnesses."""
        overrides: list[tuple[str, Axis]] = []
        if inputs is not None:
            if not isinstance(inputs, Mapping):
                raise ConfigError("inputs: expected a name-to-value mapping")
            for name, values in inputs.items():
                if not isinstance(name, str):
                    raise ConfigError(f"inputs.{name}: unknown program input")
                overrides.append((name, axis(name, values)))
        try:
            return self._model.solve(overrides, frontier_only)
        except (ValueError, OverflowError) as exc:
            raise ConfigError(f"program {self.name!r}: {exc}") from exc


def compile_program(
    program: ProgramSource = None,
    *,
    config: Configuration | None = None,
    device: str | None = None,
    dtype: str | None = None,
) -> CompiledProgram:
    """Link one mapping, TOML/JSON document or the active configuration's program."""
    snapshot: Configuration = config if config is not None else current_config()
    origin: str = (
        str(program) if isinstance(program, (str, Path)) else snapshot.sources[-1]
    )
    data: Table
    try:
        data, snapshot = read_program(program, snapshot)
        if device is not None:
            data = {**data, "device": device}
        if dtype is not None:
            data = {**data, "dtype": dtype}
        with use_config(snapshot):
            return CompiledProgram(link(data))
    except (ValueError, OverflowError) as exc:
        raise ConfigError(f"{origin}: {exc}") from exc


def solve(
    program: ProgramSource = None,
    *,
    inputs: Inputs | None = None,
    config: Configuration | None = None,
    frontier_only: bool = False,
) -> dict[str, Any]:
    """Compile and run a program once; use compile_program() to reuse the linked model."""
    return compile_program(program, config=config).solve(
        inputs, frontier_only=frontier_only
    )
