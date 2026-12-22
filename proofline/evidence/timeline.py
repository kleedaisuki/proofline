"""Kineto/Chrome trace front end. Only a supplied model requires PyTorch."""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias

from proofline._native import attribution, evidence
from proofline.config import settings
from proofline.evidence.kineto import EventFields, read_events
from proofline.evidence.policy import TimelinePolicy, timeline_policy
from proofline.hardware.devices import GPU, parse_device_spec

if TYPE_CHECKING:
    import torch.nn as nn


_Event: TypeAlias = tuple[float, float, int, bool]
_Interval: TypeAlias = tuple[float, float]


@dataclass(frozen=True, slots=True)
class _Samples:
    samples: list[_Event]
    windows: list[_Interval]
    labels: tuple[str, ...]
    payloads: dict[int, int | None]

    def payload(self, indices: list[int], clipped: bool) -> int | None:
        # Keep the original arbitrary-precision Python integer for every copy.
        if clipped:
            return None
        total: int = 0
        for index in indices:
            size: int | None = self.payloads[index]
            if size is None:
                return None
            total += size
        return total


def _project(
    events: Iterable[EventFields], policy: TimelinePolicy
) -> _Samples:
    """Translate event categories to opaque labels and a selected-activity bit."""
    windows: list[_Interval] = []
    labels: dict[str, int] = {}
    samples: list[_Event] = []
    sizes: dict[int, int | None] = {}
    categories: frozenset[str] = frozenset(
        (*policy.gpu_categories, *policy.copy_categories)
    )
    for raw_category, raw_name, tid, ts, duration, size in events:
        category: str = str(raw_category).lower()
        name: str = str(raw_name)
        is_step: bool = category in policy.step_categories and name.startswith(
            policy.step_prefix
        )
        if (
            not is_step
            and category not in categories
            and (
                category in policy.host_categories
                or not policy.stream_marker
                or policy.stream_marker not in str(tid).lower()
            )
        ):
            continue
        start: float = float(ts)
        end: float = start + float(duration)
        if is_step:
            windows.append((start, end))
            continue
        selected: bool = (
            category in policy.copy_categories
            and policy.copy_label.search(name) is not None
        )
        if selected:
            sizes[len(samples)] = size if type(size) is int and size >= 0 else None
        samples.append((start, end, labels.setdefault(name, len(labels)), selected))
    return _Samples(samples, windows, tuple(labels), sizes)


def model_floors(
    model: nn.Module,
    example_input: Any,
    device: GPU,
    dtype: Any,
) -> tuple[float, float]:
    from proofline.compiler.canonical import canonical_report
    from proofline.graph.meter import analyze
    from proofline.graph.trace import require_complete_report

    staged: dict[str, Any] = analyze(
        model, example_input, device, quiet=True, dtype=dtype
    )
    require_complete_report(staged)
    canonical: dict[str, Any] = canonical_report(
        model,
        example_input,
        gpu=device,
        dtype=dtype,
        phase="forward",
    )
    require_complete_report(canonical)
    return float(staged["T_stage_l2_recurrent_us"]), float(
        canonical["T_canonical_stage_us"]
    )


def attribute_from_profiler_trace(
    trace_json_path: str | os.PathLike[str],
    model: nn.Module | None = None,
    example_input: Any = None,
    gpu: GPU | None = None,
    *,
    dtype: Any = None,
    n_steps_in_trace: int | None = None,
) -> dict[str, Any]:
    """Attribute wall time across explicit profiler windows, or the observed GPU span."""
    device: GPU = gpu or parse_device_spec(settings("analysis")["gpu"])[0]
    policy: TimelinePolicy = timeline_policy()
    events: Iterable[EventFields] = read_events(
        trace_json_path,
        projection_min_bytes=policy.projection_min_bytes,
    )
    sample: _Samples = _project(events, policy)
    floors: tuple[float, float] | None = None
    if model is not None and example_input is not None:
        precision: Any = settings("analysis")["dtype"] if dtype is None else dtype
        floors = model_floors(model, example_input, device, precision)
    result: attribution.TraceAttribution = attribution.attribute_trace(
        sample.samples,
        sample.windows,
        max(1, int(n_steps_in_trace)) if n_steps_in_trace is not None else None,
        min(policy.top_kernels, len(sample.labels)),
        floors,
    )
    gap: evidence.Attribution | None = result.model_gap
    copies: attribution.CopyActivity = result.copies
    indices: list[int] = copies.sample_indices
    bubble: float | None = result.host_bubble_us

    return {
        "trace_path": str(trace_json_path),
        "device_model": device.name,
        "has_step_markers": bubble is not None,
        "has_model_baseline": gap is not None,
        "steps_averaged": result.steps,
        "T_wall_measured_us": round(result.wall_us, 3),
        "T_gpu_busy_us": round(result.busy_us, 3),
        "device_to_device_copies": {
            "events_in_window": len(indices),
            "payload_bytes_in_window": sample.payload(indices, copies.clipped),
            "busy_us_per_step": round(copies.busy_us, 3),
            "overlap_with_other_gpu_work_us_per_step": round(copies.overlap_us, 3),
            "exclusive_us_per_step": round(copies.exclusive_us, 3),
        },
        "modeled_canonical_floor_unclamped_us": round(floors[1], 3) if floors else None,
        "model_exceeds_measurement_discrepancy_us": round(gap.excess, 3) if gap else None,
        "buckets_us": {
            "1_host_launch_and_sync_bubble_us": round(bubble, 3) if bubble is not None else None,
            "1_intra_gpu_span_idle_us": round(result.idle_us, 3),
            "2_unfused_spill_and_graph_redundancy_us": round(gap.redundancy, 3) if gap else None,
            "3_kernel_microefficiency_gap_us": round(gap.residual, 3) if gap else None,
            "4_canonical_model_floor_us": round(gap.floor, 3) if gap else None,
        },
        "top_gpu_kernels": [
            {
                "kernel": sample.labels[row.label],
                "calls_per_step": round(row.calls_per_step, 2),
                "gpu_time_us_per_step": round(row.duration_us_per_step, 3),
                "share_of_gpu_busy_pct": round(row.share_pct, 1),
                "stream_concurrency_vs_union": round(row.concurrency, 3),
            }
            for row in result.kernels
        ],
    }
