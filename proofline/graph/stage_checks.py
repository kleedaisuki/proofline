"""Adapter between a framework capture and the native performance checks.

Keep the cost projection and just the metadata needed to display it. In
particular, model comparisons need not retain graphs or Python model objects.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import torch

from proofline._native import analysis, stages
from proofline.graph.aten import _short_op_name
from proofline.graph.ir import ComputeDAG
from proofline.graph.stages import stage_policy, stage_target, stage_trace
from proofline.graph.storage import StorageLayout, storage_layout
from proofline.graph.trace import CompleteTrace, PartialTrace, TraceResult, report_error


def parse_dtype(dtype: Any) -> torch.dtype:
    """Trace the configured execution format, keeping storage cost separate."""
    from proofline.hardware.formats import NumericFormat, format_spec

    if dtype is None:
        return torch.float32
    spec: NumericFormat | None = format_spec(dtype)
    if spec is not None:
        return {
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
            "fp32": torch.float32,
            "fp64": torch.float64,
        }[spec.trace_dtype]
    if isinstance(dtype, torch.dtype):
        return dtype
    raise ValueError(f"Unsupported dtype={dtype!r}")


@dataclass(frozen=True, slots=True)
class StageCapture:
    layout: StorageLayout
    trace_name: str
    trace: stages.Trace
    trace_error: str | None
    summary: Mapping[str, Any]
    assumptions: Mapping[str, Any]
    caveats: list[str]
    top_ops: list[tuple[str, int]]
    custom_ops: Mapping[str, Any]
    inferred_ops: Mapping[str, Any]
    dynamic_ops: Mapping[str, Any]

    def request(self, gpu: Any) -> tuple[stages.Trace, stages.Machine, str | None]:
        return self.trace, stage_target(gpu, self.layout), self.trace_error

    def check(self, gpu: Any) -> analysis.TraceCheck:
        trace, machine, error = self.request(gpu)
        return analysis.check(trace, machine, stage_policy(), error)

    def report(self, check: analysis.TraceCheck) -> dict[str, Any]:
        """Project the decision into the public report. Each row owns its editable data."""
        ss: Mapping[str, Any] = self.summary
        layout: StorageLayout = self.layout
        estimate: stages.Estimate = check.estimate
        return {
            "runtime_caveats": list(self.caveats),
            "ok": check.complete,
            "error": check.trace_error,
            "trace_status": "complete" if check.complete else "partial",
            "trace_assumptions": deepcopy(self.assumptions),
            "dtype": layout.dtype,
            "dtype_key": layout.key,
            "trace_dtype": self.trace_name,
            "weight_bytes_per_elem": layout.weight_bytes,
            "act_bytes_per_elem": layout.activation_bytes,
            "n_ops": int(ss["n_ops"]),
            "n_kernels": int(ss["n_kernels"]),
            "n_view_ops": int(ss["n_view_ops"]),
            "n_stages": check.stage_count,
            "W_GFLOP": estimate.work / 1e9,
            "Q_MB": estimate.fused_bytes / 1e6,
            "Q_fused_MB": estimate.fused_bytes / 1e6,
            "Q_unfused_MB": estimate.unfused_bytes / 1e6,
            "Q_min_io_MB": estimate.minimum_io / 1e6,
            "arithmetic_intensity": estimate.intensity,
            "binding": estimate.binding,
            "T_compute_us": estimate.compute * 1e6,
            "T_memory_us": estimate.memory * 1e6,
            "T_serial_us": estimate.serial * 1e6,
            "T_stage_fwd_us": estimate.forward * 1e6,
            "T_stage_l2_recurrent_us": estimate.cached_forward * 1e6,
            "max_param_reuse_steps": int(ss["max_param_reuse"]),
            "l2_recurrent_resident": estimate.resident,
            "repeated_param_MB": estimate.repeated_bytes / 1e6,
            "host_sync_ops": dict(ss["host_sync_ops"]),
            "T_stage_train_us": estimate.train * 1e6,
            "T_abs_floor_fwd_us": estimate.floor * 1e6,
            "T_no_fusion_us": estimate.unfused * 1e6,
            "T_fused_us": estimate.forward * 1e6,
            "T_eager_us": estimate.eager * 1e6,
            "fusion_gain_x": check.fusion_gain,
            "top_ops": list(self.top_ops),
            "custom_ops_used": dict(self.custom_ops),
            "auto_inferred_ops": dict(self.inferred_ops),
            "dynamic_ops_used": dict(self.dynamic_ops),
            "rec": {name: dict(row) for name, row in ss["rec"].items()},
            "stages": estimate.scaled_costs or list(ss["stages"]),
        }


def prepare(dag: ComputeDAG | TraceResult, dtype: Any) -> StageCapture:
    """Resolve the execution dtype and project one immutable native trace."""
    from proofline.hardware.formats import NumericFormat, format_spec

    if isinstance(dag, CompleteTrace):
        dag = dag.graph
    elif isinstance(dag, PartialTrace):
        dag = dag.prefix
    ss: Mapping[str, Any] | None = dag.notes.get("stage_summary")
    if not ss or "stages" not in ss:
        raise ValueError(
            f"{dag.name}: missing stage_summary; use a DAG from dag_from_torch_module"
        )
    if ss.get("n_nodes", len(dag.nodes)) != len(dag.nodes):
        raise ValueError(
            f"{dag.name}: stale stage_summary; the node count changed after tracing"
        )
    requested: Any = (
        dtype if dtype is not None else dag.notes.get("dtype_key", dag.dtype)
    )
    spec: NumericFormat | None = format_spec(requested)
    if dtype is None and spec is None:
        # A trace may carry a PyTorch dtype outside the numeric format catalog (e.g. complex).
        requested = getattr(torch, str(requested), requested)
    target_dtype: torch.dtype = parse_dtype(requested)
    if str(target_dtype).removeprefix("torch.") != str(dag.dtype).removeprefix(
        "torch."
    ):
        raise ValueError(
            f"{dag.name}: {requested} requires {target_dtype}; retrace the {dag.dtype} DAG"
        )
    trace_name: str = str(target_dtype).removeprefix("torch.")
    layout: StorageLayout = storage_layout(requested, trace_name, target_dtype.itemsize)
    per: dict[str, Any] = ss["rec"]
    top: list[tuple[str, Any]] = sorted(per.items(), key=lambda kv: -kv[1]["count"])[
        :12
    ]
    caveats: list[str] = list(dag.notes.get("warnings", []))
    if any(_short_op_name(key) == "masked_fill" for key in per):
        caveats.append(
            "Out-of-place masked_fill may copy its input in some eager backends. "
            "The static estimate does not charge a backend-specific copy. "
            "Check device_to_device_copies with proofline gap --from-trace TRACE.json."
        )
    return StageCapture(
        layout,
        trace_name,
        stage_trace(dag, layout),
        report_error(dag.notes),
        ss,
        dag.notes.get("trace_assumptions", {}),
        caveats,
        [(_short_op_name(k), v["count"]) for k, v in top],
        dag.notes.get("custom_ops_used", {}),
        dag.notes.get("auto_inferred_ops", {}),
        dag.notes.get("dynamic_ops_used", {}),
    )


def check_dag(
    dag: ComputeDAG | TraceResult, gpu: Any, dtype: Any = None
) -> tuple[analysis.TraceCheck, dict[str, Any]]:
    """Keep typed completion available to workflows that can request downstream actions."""
    captured: StageCapture = prepare(dag, dtype)
    result: analysis.TraceCheck = captured.check(gpu)
    return result, captured.report(result)
