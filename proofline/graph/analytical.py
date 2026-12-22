"""Editable analytical graph families, lowered through the native expression VM."""

from __future__ import annotations

import keyword
import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from graphlib import TopologicalSorter
from string import Template
from typing import TYPE_CHECKING, Any, TypeAlias

from proofline._native import graph as kernel
from proofline.config import Catalog, settings
from proofline.engine.expression import Expression, compile_expression, expression_names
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
    return compile_expression(source, sorted(used))


def _assignments(table: Table, available: set[str]) -> Assignments:
    if not isinstance(table, Mapping):
        raise ValueError("expected a mapping of named expressions")
    for key in table:
        if not key.isidentifier() or keyword.iskeyword(key) or key in {*available, "i", "op"}:
            raise ValueError(f"invalid or reserved name {key!r}")
    # TOML object order and deep-merge order do not affect expression binding.
    dependencies: dict[str, set[str]] = {
        key: set(expression_names(value)) & table.keys() for key, value in table.items()
    }
    available.update(table)
    return tuple(
        (key, _expr(table[key], available))
        for key in TopologicalSorter(dependencies).static_order()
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
    tiled_io: Expression | tuple[str, tuple[Expression, ...]]
    costs: Assignments

    def instantiate(
        self, op: str, inputs: Frame, nodes: list[OpNode], parents: tuple[int, ...]
    ) -> tuple[int, ...]:
        count: float = self.repeat(inputs)
        iterations: int = int(count)
        if iterations != count or count < 0:
            raise ValueError(
                f"{op}: {self.kind}.repeat must produce a nonnegative integer, got {count}"
            )
        frame: Frame = inputs.copy()
        for i in range(iterations):
            frame["i"] = i
            frame["W_fwd"] = self.work(frame)
            frame["Q_fwd"] = self.traffic(frame)
            if isinstance(self.tiled_io, tuple):
                mechanism: str
                arguments: tuple[Expression, ...]
                mechanism, arguments = self.tiled_io
                shape: list[float] = [argument(frame) for argument in arguments]
                memory: tuple[float, ...] = (
                    frame["element_bytes"],
                    frame["Q_fwd"],
                    frame["fast_bytes"],
                )
                if mechanism == "gemm":
                    frame["Q_hk_fwd"] = kernel.gemm_io(*shape, *memory)
                else:
                    frame["Q_hk_fwd"] = kernel.sdpa_io(*shape[:4], *memory, bool(shape[4]))
            else:
                frame["Q_hk_fwd"] = self.tiled_io(frame)
            costs: Frame = {key: expr(frame) for key, expr in self.costs}
            gradient_input: bool = bool(costs.pop("requires_grad_in", costs["W_bwd_dx"] > 0))
            gradient_parameter: bool = bool(costs.pop("requires_grad_param", costs["W_bwd_dw"] > 0))
            costs.setdefault("tau_bwd", float(gradient_input or gradient_parameter))
            index: int = len(nodes)
            nodes.append(
                OpNode(
                    id=index,
                    name=self.label.substitute(frame, op=op),
                    kind=self.kind,
                    parents=parents,
                    W_fwd=frame["W_fwd"],
                    Q_fwd=frame["Q_fwd"],
                    Q_hk_fwd=frame["Q_hk_fwd"],
                    requires_grad_in=gradient_input,
                    requires_grad_param=gradient_parameter,
                    W_bwd_dx=costs["W_bwd_dx"],
                    W_bwd_dw=costs["W_bwd_dw"],
                    Q_bwd_store=costs["Q_bwd_store"],
                    Q_bwd_remat=costs["Q_bwd_remat"],
                    Q_hk_bwd=costs.get("Q_hk_bwd", 0.0),
                    act_save_bytes=costs.get("act_save_bytes", 0.0),
                    remat_flops=costs.get("remat_flops", 0.0),
                    tau_fwd=costs.get("tau_fwd", 1.0),
                    tau_bwd=costs["tau_bwd"],
                )
            )
            parents = (index,)
        # A zero-trip stage contributes no work while preserving its dependencies.
        return parents


def _stage(row: Table, names: set[str]) -> _Stage:
    if not isinstance(row, Mapping):
        raise ValueError("each stage must be a mapping")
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
    tiled: Expression | tuple[str, tuple[Expression, ...]]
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
        tiled = (operation, tuple(_expr(arg, variables) for arg in args))
    else:
        tiled = _expr(io, variables)
    variables.add("Q_hk_fwd")
    zero_costs: dict[str, int] = dict.fromkeys(
        ("W_bwd_dx", "W_bwd_dw", "Q_bwd_store", "Q_bwd_remat"), 0
    )
    costs: Assignments = tuple(
        (key, _expr(source, variables))
        for key, source in {**zero_costs, **row}.items()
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
    parameters: Assignments
    derived: Assignments
    notes: tuple[str, ...]
    stages: tuple[_Stage, ...]


def _decode(key: str, row: Table) -> Operator:
    if "dtype" in row and (not isinstance(row["dtype"], str) or format_spec(row["dtype"]) is None):
        raise ValueError(f"unknown dtype {row['dtype']!r}")
    extra: set[str] = set(row) - {"label", "dtype", "parameters", "let", "notes", "stages"}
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
        registry[name] for name in TopologicalSorter(edges).static_order()
    )
    label: Template = Template(row.get("label", key))
    label.substitute(dict.fromkeys(available | {"op"}))
    return Operator(label, row.get("dtype"), parameters, derived, notes, stages)


GRAPH_OPERATORS: Catalog[Operator] = Catalog("graph_ops", _decode)


def operator_variables(
    op_name: str, *, element_bytes: float, fast_bytes: float = 0.0, **overrides: Any
) -> Frame:
    """Resolve the same dimensions and derived quantities for graph and aggregate cost frontends."""
    spec: Operator = GRAPH_OPERATORS[op_name]
    frame: Frame = {
        "element_bytes": element_bytes,
        "fast_bytes": fast_bytes,
        "sdpa_backward_ratio": settings("graph")["sdpa_backward_ratio"],
    }
    for name, expr in (*spec.parameters, *spec.derived):
        value: float = float(overrides.pop(name)) if name in overrides else expr(frame)
        if not math.isfinite(value):
            raise ValueError(f"{op_name}.{name}: expected a finite number")
        whole: int = int(value)
        frame[name] = whole if whole == value else value
    if overrides:
        raise ValueError(f"{op_name}: unknown parameter(s): {sorted(overrides)}")
    return frame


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
    frame: Frame = operator_variables(
        key,
        element_bytes=dtype_bytes(dtype),
        fast_bytes=max(device.sram_bytes, device.sm_sram_bytes),
        **kw,
    )
    nodes: list[OpNode] = []
    tails: dict[str, tuple[int, ...]] = {}
    for stage in spec.stages:
        parents: tuple[int, ...] = tuple(
            dict.fromkeys(p for name in stage.after for p in tails[name])
        )
        tails[stage.name] = stage.instantiate(key, frame, nodes, parents)
    if len(nodes) == 1 and not frame.keys() & {"input_bytes", "param_bytes", "output_bytes"}:
        # A standalone cost has no internal edges. Count its declared traffic
        # once at the boundary, retaining explicit zero-I/O declarations.
        frame["input_bytes"] = nodes[0].Q_fwd
    return ComputeDAG(
        spec.label.substitute(frame, op=key),
        nodes,
        dtype=dtype,
        param_bytes=frame.get("param_bytes", 0.0),
        input_bytes=frame.get("input_bytes", 0.0),
        output_bytes=frame.get("output_bytes", 0.0),
        notes={name: frame[name] for name in spec.notes},
    )
