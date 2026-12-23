"""Trace completion is separate from assumptions about a successfully taken path."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, TypeAlias

from .ir import ComputeDAG
from .trace_policy import DynamicTracePolicy, get_dynamic_trace_policy


def trace_assumptions(
    dynamic_ops_used: Mapping[str, int],
    auto_inferred_ops: Mapping[str, Any],
) -> dict[str, Any]:
    """Keep only assumptions used in this trace, independent of later config scopes."""
    policy: DynamicTracePolicy = get_dynamic_trace_policy()
    result: dict[str, Any] = {}
    if "item_scalar" in dynamic_ops_used or "_local_scalar_dense" in dynamic_ops_used:
        result["scalar_default"] = policy.scalar_default
    if any(key in dynamic_ops_used for key in ("nonzero", "nonzero_numpy", "bool_mask_index")):
        result["nonzero_ratio"] = policy.nonzero_ratio
    if auto_inferred_ops:
        result["auto_inferred_ops"] = dict(auto_inferred_ops)
    return result


def trace_warnings(assumptions: Mapping[str, Any], error: str | None) -> list[str]:
    warnings: list[str] = []
    if "scalar_default" in assumptions:
        warnings.append(
            "Host-sync scalar extraction (_local_scalar_dense / .item()) encountered during trace; "
            "data-dependent control flow was specialized to the single taken branch. "
            f"Assumed scalar_default={assumptions['scalar_default']!r}."
        )
    if "nonzero_ratio" in assumptions:
        warnings.append(
            "Data-dependent dynamic shape op (nonzero/bool mask indexing) encountered during trace; "
            f"output sizes depend on DynamicTracePolicy: nonzero_ratio={assumptions['nonzero_ratio']!r}."
        )
    if "auto_inferred_ops" in assumptions:
        warnings.append(
            "Operator implementations inferred from metadata: "
            + ", ".join(sorted(assumptions["auto_inferred_ops"]))
        )
    if error is not None:
        warnings.append(
            f"Partial trace: metrics describe only the prefix before trace_error: {error}"
        )
    return warnings


class IncompleteTraceError(ValueError):
    """A forward trace ended early. Its prefix is useful only for diagnostics."""


def report_error(report: Mapping[str, Any]) -> str | None:
    """Accept both legacy and typed reports; non-tracing frontends may omit status."""
    error: Any = report.get("trace_error")
    if error or report.get("ok") is False or report.get("trace_status") == "partial":
        return str(error or report.get("error") or "incomplete graph trace")
    return None


def require_complete_report(report: Mapping[str, Any]) -> None:
    error: str | None = report_error(report)
    if error is not None:
        raise IncompleteTraceError(f"Incomplete trace (trace_error): {error}")


def require_complete_dag(dag: ComputeDAG) -> None:
    error: str | None = report_error(dag.notes)
    if error is not None:
        raise IncompleteTraceError(f"Incomplete ComputeDAG {dag.name!r} (trace_error): {error}")


@dataclass(frozen=True)
class CompleteTrace:
    graph: ComputeDAG

    def __post_init__(self) -> None:
        require_complete_dag(self.graph)


@dataclass(frozen=True)
class PartialTrace:
    prefix: ComputeDAG
    error: str

    def __post_init__(self) -> None:
        if report_error(self.prefix.notes) != self.error:
            raise ValueError("PartialTrace requires the trace error attached to its prefix")


TraceResult: TypeAlias = CompleteTrace | PartialTrace


def trace_result(dag: ComputeDAG) -> TraceResult:
    error: str | None = report_error(dag.notes)
    return CompleteTrace(dag) if error is None else PartialTrace(dag, error)


def describe_trace(dag: ComputeDAG) -> dict[str, Any]:
    """Serialize status for legacy dict consumers, retaining the taken path's inputs."""
    error: str | None = report_error(dag.notes)
    return {
        "ok": error is None,
        "error": error,
        "trace_status": "complete" if error is None else "partial",
        "trace_assumptions": dict(dag.notes.get("trace_assumptions", {})),
    }
