"""Editable analytical graph families, lowered through the native expression VM."""

from __future__ import annotations

import keyword
from collections.abc import Mapping
from dataclasses import dataclass, fields
from string import Template
from typing import TYPE_CHECKING, Any, TypeAlias

from proofline._native import recipes
from proofline.config import Catalog, settings
from proofline.engine.expression import (
    Expression,
    expression_names,
    symbolic_expression,
)
from proofline.hardware.formats import format_spec

from .ir import ComputeDAG, OpNode

if TYPE_CHECKING:
    from proofline.hardware.devices import GPU

Table: TypeAlias = Mapping[str, Any]
Frame: TypeAlias = dict[str, float]
Assignments: TypeAlias = tuple[tuple[str, Expression], ...]
_COSTS: frozenset[str] = frozenset(field.name for field in fields(OpNode)) - {
    "name",
    "id",
    "kind",
    "parents",
    "attrs",
}
_INPUTS: frozenset[str] = frozenset({"element_bytes", "sdpa_backward_ratio", "fast_bytes"})


def _expr(source: Any, available: set[str]) -> Expression:
    used: frozenset[str] = expression_names(source)
    if used - available:
        raise ValueError(f"{source!r}: unknown variables {sorted(used - available)}")
    return symbolic_expression(source)


def _assignments(table: Table, available: set[str]) -> Assignments:
    if not isinstance(table, Mapping):
        raise ValueError("expected a mapping of named expressions")  # noqa: TRY004
    for key in table:
        if not key.isidentifier() or keyword.iskeyword(key) or key in {*available, "i", "op"}:
            raise ValueError(f"invalid or reserved name {key!r}")
    # TOML object order and deep-merge order do not affect expression binding.
    dependencies: dict[str, list[str]] = {
        key: sorted(expression_names(value) & table.keys()) for key, value in table.items()
    }
    available.update(table)
    return tuple(
        (key, _expr(table[key], available))
        for key in recipes.dependency_order(list(dependencies.items()))
    )


@dataclass(frozen=True)
class _Stage:
    kind: str
    name: str
    label: Template
    after: tuple[str, ...]
    repeat: Expression
    work: Expression
    traffic: Expression
    tiled_io: Expression | tuple[Expression, ...]
    costs: Assignments

    def lower(self, ids: Mapping[str, int]) -> recipes.Stage:
        return recipes.Stage(
            self.kind,
            [ids[p] for p in self.after],
            self.repeat,
            self.work,
            self.traffic,
            self.tiled_io,
            dict(self.costs),
        )


def _stage(row: Table, names: set[str]) -> _Stage:
    if not isinstance(row, Mapping):
        raise ValueError("each stage must be a mapping")  # noqa: TRY004
    kind: str = row["kind"]
    if not isinstance(kind, str) or not kind:
        raise ValueError("kind must be a nonempty string")
    extra: set[str] = set(row) - _COSTS - {"kind", "name", "label", "repeat", "after"}
    if extra:
        raise ValueError(f"unknown stage fields: {sorted(extra)}")
    variables: set[str] = names | {"i"}
    work: Expression = _expr(row["W_fwd"], variables)
    traffic: Expression = _expr(row["Q_fwd"], variables)
    variables.update(("W_fwd", "Q_fwd"))
    io: Any = row.get("Q_hk_fwd", 0)
    tiled: Expression | tuple[Expression, ...]
    if isinstance(io, Mapping):
        operation: str
        args: tuple[Any, ...]
        ((operation, args),) = io.items()
        if (
            operation not in {"gemm", "sdpa"}
            or not isinstance(args, (list, tuple))
            or len(args) != (4 if operation == "gemm" else 5)
        ):
            raise ValueError("Q_hk_fwd expects gemm=[M,N,K,B] or sdpa=[B*H,Nq,Nkv,D,causal]")
        tiled = tuple(_expr(arg, variables) for arg in args)
    else:
        tiled = _expr(io, variables)
    variables.add("Q_hk_fwd")
    costs: Assignments = tuple(
        (key, _expr(source, variables))
        for key, source in row.items()
        if key in _COSTS - {"W_fwd", "Q_fwd", "Q_hk_fwd"}
    )
    name: str = row.get("name", kind)
    if not isinstance(name, str) or not name:
        raise ValueError("stage name must be a nonempty string")
    label: Template = Template(row.get("label", name))
    label.substitute(dict.fromkeys(names | {"i", "op"}))
    after: Any = row.get("after", ())
    if not isinstance(after, (tuple, list)) or not all(isinstance(dep, str) for dep in after):
        raise ValueError(f"{name}.after must be a sequence of stage names")
    return _Stage(
        kind,
        name,
        label,
        tuple(after),
        _expr(row.get("repeat", 1), names),
        work,
        traffic,
        tiled,
        costs,
    )


@dataclass(frozen=True)
class Operator:
    label: Template
    dtype: str | None
    variables: tuple[str, ...]
    recipe: recipes.OperatorRecipe
    notes: tuple[str, ...]
    stages: tuple[_Stage, ...]


def _decode(key: str, row: Table) -> Operator:
    if "dtype" in row and (not isinstance(row["dtype"], str) or format_spec(row["dtype"]) is None):
        raise ValueError(f"unknown dtype {row['dtype']!r}")
    extra: set[str] = set(row) - {
        "label",
        "dtype",
        "parameters",
        "let",
        "notes",
        "stages",
    }
    if extra:
        raise ValueError(f"unknown operator fields: {sorted(extra)}")
    available: set[str] = set(_INPUTS)
    parameters: Assignments = _assignments(row.get("parameters", {}), available)
    derived: Assignments = _assignments(row.get("let", {}), available)
    raw_notes: Any = row.get("notes", ())
    if not isinstance(raw_notes, (list, tuple)) or not all(
        isinstance(name, str) for name in raw_notes
    ):
        raise ValueError("notes must be a sequence of variable names")
    notes: tuple[str, ...] = tuple(raw_notes)
    if set(notes) - available:
        raise ValueError(f"unknown note references: {sorted(set(notes) - available)}")
    # Aggregate-only operators lower to the same stage representation.
    templates: Any = row.get(
        "stages",
        (
            {
                "kind": key,
                "W_fwd": "work",
                "Q_fwd": "traffic",
                "tau_fwd": "steps" if "steps" in available else 1,
            },
        ),
    )
    registry: dict[str, _Stage] = {}
    for template in templates:
        stage: _Stage = _stage(template, available)
        if stage.name in registry:
            raise ValueError(f"duplicate stage name {stage.name!r}")
        registry[stage.name] = stage
    if not registry:
        raise ValueError("expected one or more stage templates")
    edges: dict[str, tuple[str, ...]] = {name: stage.after for name, stage in registry.items()}
    for name, parents in edges.items():
        if set(parents) - registry.keys():
            raise ValueError(
                f"{name}: unknown dependencies {sorted(set(parents) - registry.keys())}"
            )
    stages: tuple[_Stage, ...] = tuple(
        registry[name] for name in recipes.dependency_order(list(edges.items()))
    )
    label: Template = Template(row.get("label", key))
    label.substitute(dict.fromkeys(available | {"op"}))
    ids: dict[str, int] = {stage.name: i for i, stage in enumerate(stages)}
    assignments: Assignments = parameters + derived
    recipe: recipes.OperatorRecipe = recipes.OperatorRecipe(
        key, assignments, [stage.lower(ids) for stage in stages]
    )
    return Operator(
        label, row.get("dtype"), tuple(k for k, _ in assignments), recipe, notes, stages
    )


GRAPH_OPERATORS: Catalog[Operator] = Catalog("graph_ops", _decode)


def _inputs(element_bytes: float, fast_bytes: float, overrides: Table) -> recipes.Inputs:
    return recipes.Inputs(
        element_bytes,
        fast_bytes,
        settings("graph")["sdpa_backward_ratio"],
        {key: float(value) for key, value in overrides.items()},
    )


def _frame(spec: Operator, values: list[float]) -> Frame:
    # Preserve the Python spelling of integer dimensions in labels and notes.
    frame: Frame = dict(
        zip(
            ("element_bytes", "fast_bytes", "sdpa_backward_ratio"),
            values[:3],
            strict=True,
        )
    )
    for key, value in zip(spec.variables, values[3:], strict=True):
        frame[key] = int(value) if value.is_integer() else value
    return frame


def operator_variables(
    op_name: str, *, element_bytes: float, fast_bytes: float = 0.0, **overrides: Any
) -> Frame:
    """Resolve the same dimensions and derived quantities for graph and aggregate cost frontends."""
    spec: Operator = GRAPH_OPERATORS[op_name]
    return _frame(spec, spec.recipe.variables(_inputs(element_bytes, fast_bytes, overrides)))


def dag_from_op(op_name: str, gpu: GPU | None = None, **kw: Any) -> ComputeDAG:
    """Instantiate a configured analytical operator as a differentiable graph."""
    from proofline.hardware.devices import dtype_bytes

    from .stages import default_gpu

    key: str = op_name.strip()
    if key not in GRAPH_OPERATORS:
        key = key.lower()
    if key not in GRAPH_OPERATORS:
        raise ValueError(f"Unsupported op_name={op_name!r}")
    spec: Operator = GRAPH_OPERATORS[key]
    device: GPU = gpu or default_gpu()
    dtype: str = str(kw.pop("dtype", spec.dtype or settings("analysis")["dtype"]))
    if format_spec(dtype) is None:
        raise ValueError(f"{op_name}: unknown dtype {dtype!r}")
    inputs: recipes.Inputs = _inputs(
        dtype_bytes(dtype), max(device.sram_bytes, device.sm_sram_bytes), kw
    )
    values, rows, input_bytes, param_bytes, output_bytes = spec.recipe.instantiate(inputs)
    frame: Frame = _frame(spec, values)
    nodes: list[OpNode] = []
    for index, row in enumerate(rows):
        stage_id, iteration = row[:2]
        stage: _Stage = spec.stages[stage_id]
        node: OpNode = OpNode(index, "", stage.kind, *row[2:])
        node.name = stage.label.substitute(
            frame, i=iteration, op=key, W_fwd=node.W_fwd, Q_fwd=node.Q_fwd, Q_hk_fwd=node.Q_hk_fwd
        )
        nodes.append(node)
    return ComputeDAG(
        spec.label.substitute(frame, op=key),
        nodes,
        dtype=dtype,
        param_bytes=frame.get("param_bytes", param_bytes),
        input_bytes=frame.get("input_bytes", input_bytes),
        output_bytes=frame.get("output_bytes", output_bytes),
        notes={name: frame[name] for name in spec.notes},
    )
