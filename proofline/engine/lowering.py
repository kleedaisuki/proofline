"""Link named expressions and stage dependencies into a positional, native plan."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from typing import Any, TypeAlias

from proofline._native import program as kernel
from proofline.config import ConfigError, settings
from proofline.config.defaults import check_capacity
from proofline.config.documents import table

from .bindings import Axis, Context, Table, axis, contexts, identifier
from .expression import Expression, Source, compile_expression, expression_names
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


def _code(source: Source, names: list[str], path: str) -> Expression:
    try:
        return compile_expression(source, names)
    except ValueError as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def _order(edges: dict[str, tuple[str, ...]], path: str) -> tuple[str, ...]:
    try:
        return tuple(TopologicalSorter(edges).static_order())
    except CycleError as exc:
        raise ConfigError(f"{path}: cycle: {' -> '.join(exc.args[1])}") from exc


def _assignments(data: Table, names: list[str], path: str) -> Formulas:
    """Resolve forward references within let/metrics without shadowing earlier bindings."""
    dependencies: dict[str, tuple[str, ...]] = {}
    name: str
    value: Any
    for name, value in data.items():
        identifier(name, path)
        if name in names:
            raise ConfigError(f"{path}.{name}: name already bound")
        try:
            used: frozenset[str] = expression_names(_expression(value, name))
        except ValueError as exc:
            raise ConfigError(f"{path}.{name}: {exc}") from exc
        dependencies[name] = tuple(sorted(used.intersection(data)))
    output: Formulas = []
    for name in _order(dependencies, path):
        output.append((name, _code(data[name], names, f"{path}.{name}")))
        names.append(name)
    return output


def _formulas(data: Table, names: list[str], path: str) -> Formulas:
    output: Formulas = []
    name: str
    value: Any
    for name, value in data.items():
        if not isinstance(name, str) or not name.strip():
            raise ConfigError(f"{path}: expected a nonempty label, got {name!r}")
        source: Source = _expression(value, f"{path}.{name}")
        output.append((name, _code(source, names, f"{path}.{name}")))
    return output


def _capacities(resources: Table, names: list[str]) -> list[kernel.Capacity]:
    result: list[kernel.Capacity] = []
    key: str
    value: Any
    for key, value in resources.items():
        path: str = f"resources.{key}"
        per_unit: bool = isinstance(value, Mapping)
        if per_unit:
            if set(value) != {"seconds_per_unit"}:
                raise ConfigError(
                    f"{path}: supply a rate or a seconds_per_unit expression"
                )
            value = value["seconds_per_unit"]
        check_capacity(value, path)
        code: Expression = _code(_expression(value, path), names, path)
        result.append(kernel.Capacity(key, code, per_unit))
    return result


def _stages(
    data: Any, names: list[str], rates: dict[str, int]
) -> dict[str, kernel.Stage]:
    if not isinstance(data, (tuple, list)) or not data:
        raise ConfigError("program.stages: expected a nonempty array")
    schema: Table = program_schema()["properties"]["stages"]["items"]["properties"]
    stages: dict[str, Table] = {}
    edges: dict[str, tuple[str, ...]] = {}
    i: int
    item: Any
    for i, item in enumerate(data):
        path: str = f"stages[{i}]"
        stage: Table = table(item, path)
        _keys(stage, schema, path)
        name: str = identifier(stage.get("name"), f"{path}.name")
        if name in stages:
            raise ConfigError(f"{path}: duplicate stage {name!r}")
        stages[name] = stage
        parents: Any = stage.get("after", ())
        if not isinstance(parents, (tuple, list)) or not all(
            isinstance(s, str) for s in parents
        ):
            raise ConfigError(f"stages.{name}.after: expected an array of stage names")
        if len(set(parents)) != len(parents):
            raise ConfigError(f"stages.{name}.after: duplicate predecessor")
        edges[name] = tuple(parents)
    for name, deps in edges.items():
        missing: set[str] = set(deps).difference(stages)
        if missing:
            raise ConfigError(
                f"stages.{name}.after: unknown predecessor(s) {sorted(missing)}"
            )
    slots: dict[str, int] = {}
    linked: dict[str, kernel.Stage] = {}
    for name in _order(edges, "stages"):
        stage = stages[name]
        path = f"stages.{name}"
        demand: Table = table(stage.get("demand", {}), f"{path}.demand")
        if not demand and "latency" not in stage:
            raise ConfigError(f"{path}: supply a resource demand or a latency")
        _keys(demand, rates, f"{path}.demand")
        charges: list[tuple[int, Expression]] = [
            (rates[resource], code)
            for resource, code in _formulas(demand, names, f"{path}.demand")
        ]
        optional: dict[str, Expression | None] = {}
        field: str
        for field in ("latency", "repeat", "when"):
            option: str = f"{path}.{field}"
            optional[field] = (
                _code(
                    _expression(stage[field], option, boolean=field == "when"),
                    names,
                    option,
                )
                if field in stage
                else None
            )
        slots[name] = len(linked)
        linked[name] = kernel.Stage(
            name,
            [slots[p] for p in edges[name]],
            charges,
            optional["latency"],
            optional["repeat"],
            optional["when"],
        )
    return linked


@dataclass(frozen=True, slots=True)
class LinkedModel:
    """The native plan and the symbol table needed to render its positional results."""

    name: str
    contexts: tuple[Context, ...]
    inputs: tuple[str, ...]
    axes: tuple[Axis, ...]
    definitions: tuple[str, ...]
    results: tuple[str, ...]
    resources: tuple[str, ...]
    stages: tuple[str, ...]
    predicates: tuple[str, ...]
    objectives: tuple[tuple[str, str], ...]
    objective_slots: tuple[int, ...]
    plan: kernel.Plan


def link(data: Table) -> LinkedModel:
    _keys(data, program_schema()["properties"], "program")
    title: str = data.get("name", "program")
    if not isinstance(title, str) or not title.strip():
        raise ConfigError("program.name: expected a nonempty string")
    defaults: Table = settings("solver")
    parameters_in_context: tuple[str, ...]
    environments: tuple[Context, ...]
    parameters_in_context, environments = contexts(data)
    inputs: Table = table(data.get("inputs", {}), "inputs")
    names: list[str] = list(parameters_in_context)
    key: str
    for key in inputs:
        identifier(key, "inputs")
        if key in parameters_in_context:
            raise ConfigError(f"inputs.{key}: already supplied by the device or case")
        names.append(key)
    axes: tuple[Axis, ...] = tuple(axis(k, v) for k, v in inputs.items())
    parameters: int = len(names)
    definitions: Formulas = _assignments(
        table(data.get("let", {}), "let"), names, "let"
    )
    before: Table = table(data.get("require", {}), "require")
    requirements: Formulas = _formulas(before, names, "require")
    default_rates: Table = (
        defaults["resources"] if environments[0].device is not None else {}
    )
    resources: Table = table(data.get("resources", default_rates), "resources")
    rate_slots: dict[str, int] = {
        identifier(k, "resources"): i for i, k in enumerate(resources)
    }
    rates: list[kernel.Capacity] = _capacities(resources, names)
    stages: dict[str, kernel.Stage] = _stages(data.get("stages"), names, rate_slots)
    outputs: list[str] = kernel.result_names(tuple(resources), tuple(stages))
    for key in outputs:
        if key in names:
            raise ConfigError(f"{key}: reserved result name")
    offset: int = len(names)
    names.extend(outputs)
    metrics: Formulas = _assignments(
        table(data.get("metrics", {}), "metrics"), names, "metrics"
    )
    after: Table = table(data.get("constraints", {}), "constraints")
    if before.keys() & after.keys():
        raise ConfigError("require and constraints must use distinct labels")
    constraints: Formulas = _formulas(after, names, "constraints")
    goals: Table = table(data.get("objectives", defaults["objectives"]), "objectives")
    if not goals:
        raise ConfigError("objectives: expected at least one optimization goal")
    sense: str
    for key, sense in goals.items():
        if key not in names or sense not in ("min", "max"):
            raise ConfigError(
                f"objectives.{key}: choose a known variable or metric and 'min' or 'max'"
            )
    slots: tuple[int, ...] = tuple(names.index(name) for name in goals)
    plan: kernel.Plan = kernel.Plan(
        parameters,
        definitions,
        requirements,
        rates,
        list(stages.values()),
        metrics,
        constraints,
        [(slot, sense == "max") for slot, sense in zip(slots, goals.values())],
    )
    return LinkedModel(
        title,
        environments,
        tuple(inputs),
        axes,
        tuple(names[parameters:offset]),
        tuple(names[offset:]),
        tuple(resources),
        tuple(stages),
        (*before, *after),
        tuple(goals.items()),
        slots,
        plan,
    )
