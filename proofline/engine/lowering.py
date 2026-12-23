"""Translate documents into symbolic facts for the native resource study linker."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypeAlias

from proofline._native import program as kernel
from proofline._native.resource_study import Goal, ResourceStudy, StudyStage
from proofline.config import ConfigError, settings
from proofline.config.defaults import check_capacity
from proofline.config.documents import table

from .bindings import Axis, Samples, Table, axis, contexts, identifier
from .expression import Expression, Source, symbolic_expression
from .schema import program_schema

Formulas: TypeAlias = list[tuple[str, Expression]]


def _keys(data: Table, allowed: Mapping[str, Any], path: str) -> None:
    key: str
    for key in data:
        if key not in allowed:
            raise ConfigError(
                f"{path}: unknown field {key!r}; expected one of {', '.join(allowed)}"
            )


def _expression(value: Any, path: str, *, boolean: bool = False) -> Source:
    if not isinstance(value, (int, float, str)) or (
        isinstance(value, bool) and not boolean
    ):
        raise ConfigError(f"{path}: expected a number or formula, got {value!r}")
    return value


def _code(value: Any, path: str, *, boolean: bool = False) -> Expression:
    source: Source = _expression(value, path, boolean=boolean)
    try:
        return symbolic_expression(source)
    except ValueError as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def _formulas(data: Table, path: str, *, assignments: bool = False) -> Formulas:
    output: Formulas = []
    name: str
    value: Any
    for name, value in data.items():
        if assignments:
            identifier(name, path)
        elif not isinstance(name, str) or not name.strip():
            raise ConfigError(f"{path}: expected a nonempty label, got {name!r}")
        output.append((name, _code(value, f"{path}.{name}")))
    return output


def _capacities(resources: Table) -> list[kernel.Capacity]:
    result: list[kernel.Capacity] = []
    key: str
    value: Any
    for key, value in resources.items():
        identifier(key, "resources")
        path: str = f"resources.{key}"
        per_unit: bool = isinstance(value, Mapping)
        if per_unit:
            if set(value) != {"seconds_per_unit"}:
                raise ConfigError(
                    f"{path}: supply a rate or a seconds_per_unit expression"
                )
            value = value["seconds_per_unit"]
        check_capacity(value, path)
        code: Expression = _code(value, path)
        result.append(kernel.Capacity(key, code, per_unit))
    return result


def _stages(data: Any) -> list[StudyStage]:
    if not isinstance(data, (tuple, list)) or not data:
        raise ConfigError("program.stages: expected a nonempty array")
    schema: Table = program_schema()["properties"]["stages"]["items"]["properties"]
    stages: list[StudyStage] = []
    for i, item in enumerate(data):
        path: str = f"stages[{i}]"
        stage: Table = table(item, path)
        _keys(stage, schema, path)
        name: str = identifier(stage.get("name"), f"{path}.name")
        parents: Any = stage.get("after", ())
        if not isinstance(parents, (tuple, list)) or not all(
            isinstance(s, str) for s in parents
        ):
            raise ConfigError(f"stages.{name}.after: expected an array of stage names")
        path = f"stages.{name}"
        demand: Table = table(stage.get("demand", {}), f"{path}.demand")
        optional: dict[str, Expression | None] = {
            field: _code(stage[field], f"{path}.{field}", boolean=field == "when")
            if field in stage
            else None
            for field in ("latency", "repeat", "when")
        }
        stages.append(
            StudyStage(
                name,
                parents,
                _formulas(demand, f"{path}.demand"),
                optional["latency"],
                optional["repeat"],
                optional["when"],
            )
        )
    return stages


def link(data: Table) -> ResourceStudy:
    _keys(data, program_schema()["properties"], "program")
    title: str = data.get("name", "program")
    if not isinstance(title, str) or not title.strip():
        raise ConfigError("program.name: expected a nonempty string")
    defaults: Table = settings("solver")
    samples: Samples = contexts(data)
    inputs: Table = table(data.get("inputs", {}), "inputs")
    axes: list[tuple[str, Axis]] = []
    for key, values in inputs.items():
        identifier(key, "inputs")
        if key in samples.machine_fields or key in samples.case_fields:
            raise ConfigError(f"inputs.{key}: already supplied by the device or case")
        axes.append((key, axis(key, values)))
    rates: Table = defaults["resources"] if samples.machines else {}
    goals: Table = table(data.get("objectives", defaults["objectives"]), "objectives")
    if not goals:
        raise ConfigError("objectives: expected at least one optimization goal")
    objectives: list[tuple[str, Goal]] = []
    for key, sense in goals.items():
        if sense not in ("min", "max"):
            raise ConfigError(
                f"objectives.{key}: choose a known variable or metric and 'min' or 'max'"
            )
        objectives.append((key, Goal.MAX if sense == "max" else Goal.MIN))
    return ResourceStudy(
        name=title,
        machine_fields=samples.machine_fields,
        machines=samples.machines,
        case_fields=samples.case_fields,
        cases=samples.cases,
        inputs=axes,
        definitions=_formulas(
            table(data.get("let", {}), "let"), "let", assignments=True
        ),
        requirements=_formulas(table(data.get("require", {}), "require"), "require"),
        resources=_capacities(table(data.get("resources", rates), "resources")),
        stages=_stages(data.get("stages")),
        metrics=_formulas(
            table(data.get("metrics", {}), "metrics"), "metrics", assignments=True
        ),
        constraints=_formulas(
            table(data.get("constraints", {}), "constraints"), "constraints"
        ),
        objectives=objectives,
    )
