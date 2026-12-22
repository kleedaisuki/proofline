"""Lower a trace summary and the current cost policy to one native stage batch."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from proofline._native import stages as native
from proofline.config import settings
from proofline.graph.ir import ComputeDAG
from proofline.graph.storage import StorageLayout
from proofline.hardware.devices import GPU, parse_device_spec


def default_gpu() -> GPU:
    return parse_device_spec(settings("analysis")["gpu"])[0]


def stage_policy() -> native.Policy:
    policy: Mapping[str, Any] = settings("stages")
    return native.Policy(
        backward_work_ratio=policy["backward_work_ratio"],
        backward_traffic_ratio=policy["backward_traffic_ratio"],
        recurrent_l2_fraction=policy["recurrent_l2_fraction"],
    )


def stage_machine(
    gpu: Any,
    throughput: float,
    bandwidth: float,
    step_seconds: float | None = None,
) -> native.Machine:
    if step_seconds is None:
        step_seconds = getattr(gpu, "tau_graph", None)
    if step_seconds is None:
        step_seconds = default_gpu().tau_graph
    dispatch: float | None = getattr(gpu, "tau_eager", None)
    return native.Machine(
        throughput=throughput,
        bandwidth=bandwidth,
        step_seconds=step_seconds,
        dispatch_seconds=getattr(gpu, "t", 0.0) if dispatch is None else dispatch,
        cache_capacity=float(getattr(gpu, "l2_bytes", getattr(gpu, "sram_bytes", 0.0)) or 0.0),
        cache_bandwidth=float(getattr(gpu, "l2_bw_gbs", 0.0) or 0.0) * 1e9,
    )


def estimate_stages(
    dag: ComputeDAG,
    gpu: Any,
    layout: StorageLayout,
) -> native.Estimate:
    summary: Mapping[str, Any] = dag.notes["stage_summary"]
    trace: native.Trace = native.Trace(
        summary["stages"],
        minimum_io=summary["Q_min_io_bytes"],
        unfused_bytes=sum(op["bytes"] for op in summary["rec"].values()),
        kernels=summary["n_kernels"],
        serial_steps=summary["stage_serial_steps"],
        backward_ratios=summary["stage_bwd_ratios"],
        cache_hits=summary["stage_l2_hits"],
        parameter_bytes=summary["unique_param_bytes"],
        peak_activation_bytes=summary["max_stage_act_bytes"],
        max_reuse=summary["max_param_reuse"],
        parameter_reads=layout.parameter_reads(dag),
        weight_scale=layout.weight_scale,
        activation_scale=layout.activation_scale,
    )
    throughput: float = gpu.peak_flops(layout.key) if hasattr(gpu, "peak_flops") else gpu.F
    return native.evaluate(trace, stage_machine(gpu, throughput, gpu.BW), stage_policy())
