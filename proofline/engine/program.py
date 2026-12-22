"""Reusable program API. All per-point decisions are executed by the C++ interpreter."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from proofline._native import program as kernel
from proofline.config import ConfigError, Configuration, current_config, use_config

from .bindings import Axis, Context, Inputs, ProgramSource, Table, axis, read_program
from .lowering import LinkedModel, link


@dataclass(frozen=True, slots=True)
class CompiledProgram:
    """Linked immutable model. The same instance can be solved from multiple threads."""

    _model: LinkedModel

    @property
    def name(self) -> str:
        return self._model.name

    @property
    def inputs(self) -> tuple[str, ...]:
        return self._model.inputs

    @property
    def results(self) -> tuple[str, ...]:
        return self._model.results

    def solve(
        self, inputs: Inputs | None = None, *, frontier_only: bool = False
    ) -> dict[str, Any]:
        """Run the full product of numeric axes, optionally returning only Pareto witnesses."""
        model: LinkedModel = self._model
        axes: tuple[Axis, ...] = model.axes
        if inputs is not None:
            if not isinstance(inputs, Mapping):
                raise ConfigError("inputs: expected a name-to-value mapping")
            for name in inputs:
                if name not in model.inputs:
                    raise ConfigError(f"inputs.{name}: unknown program input")
            axes = tuple(
                axis(k, inputs[k]) if k in inputs else default
                for k, default in zip(model.inputs, model.axes)
            )
        contexts: list[Axis] = [context.values for context in model.contexts]
        batch: int = math.prod(len(v) for v in axes)
        try:
            result: kernel.Solution = model.plan.run(contexts, axes, frontier_only)
        except (ValueError, OverflowError) as exc:
            raise ConfigError(f"program {model.name!r}: {exc}") from exc
        frontier: list[int] = result.frontier
        return {
            "name": model.name,
            "status": "ok" if result.feasible else "infeasible",
            "evaluated": result.evaluated,
            "feasible": result.feasible,
            "rejected": dict(zip(model.predicates, result.rejected)),
            "objectives": dict(model.objectives),
            "frontier": frontier,
            "rows": [
                self._row(row, model.contexts[row.id // batch]) for row in result.rows
            ],
        }

    def _row(self, record: kernel.Record, context: Context) -> dict[str, Any]:
        model: LinkedModel = self._model
        frame: list[float] = record.frame
        start: int = len(context.values)
        end: int = start + len(model.inputs)
        offset: int = end + len(model.definitions)
        violations: list[str] = [model.predicates[i] for i in record.violations]
        output: dict[str, Any] = {
            "id": record.id,
            "device": context.device,
            "dtype": context.dtype,
            "inputs": dict(zip(model.inputs, frame[start:end])),
            "derived": dict(zip(model.definitions, frame[end:offset])),
            "feasible": not violations,
            "violations": violations,
        }
        if context.case is not None:
            output["case"] = context.case
            output["case_values"] = dict(
                zip(
                    context.case_fields, frame[start - len(context.case_fields) : start]
                )
            )
        # A failed precondition consumed no stage: zero time would be a false observation.
        if len(frame) == offset:
            return output
        output["metrics"] = dict(zip(model.results, frame[offset:]))
        output["objective_values"] = {
            key: frame[slot]
            for (key, _), slot in zip(model.objectives, model.objective_slots)
        }
        output["critical_path"] = [model.stages[i] for i in record.critical_path]
        bound: int | None = record.binding_resource
        output["binding_resource"] = None if bound is None else model.resources[bound]
        output["stage_bindings"] = {
            stage: None if idx is None else model.resources[idx]
            for stage, idx in zip(model.stages, record.stage_bindings)
        }
        return output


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
