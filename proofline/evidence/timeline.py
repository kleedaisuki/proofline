"""Kineto/Chrome trace front end. Only a supplied model requires PyTorch."""

from __future__ import annotations

import math
import os
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias

from proofline._native import evidence
from proofline.config import settings
from proofline.evidence.kineto import EventFields, read_events
from proofline.evidence.policy import TimelinePolicy, timeline_policy
from proofline.hardware.devices import GPU, parse_device_spec

if TYPE_CHECKING:
    import torch.nn as nn


_Event: TypeAlias = tuple[float, float, int, bool]
_Interval: TypeAlias = tuple[float, float]


@dataclass(frozen=True, slots=True)
class _Observation:
    timeline: evidence.Timeline
    labels: tuple[str, ...]
    windows: int
    copy_count: int
    payload: int | None


def _account(
    events: Iterable[EventFields],
    policy: TimelinePolicy,
) -> _Observation:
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
        if not (math.isfinite(start) and math.isfinite(end) and start < end):
            continue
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
    result: evidence.Timeline = evidence.summarize(samples, windows)

    # Preserve arbitrary-precision payloads. Clipped copies have no defensible
    # byte estimate; missing sizes outside the observed windows are irrelevant.
    selected_indices: list[int] = result.selected_indices
    payload: int | None = 0
    if result.clipped:
        payload = None
    else:
        for index in selected_indices:
            value: int | None = sizes[index]
            if value is None:
                payload = None
                break
            payload += value
    return _Observation(
        result, tuple(labels), len(windows), len(selected_indices), payload
    )


def _top_kernels(
    timeline: evidence.Timeline,
    names: tuple[str, ...],
    steps: int,
    limit: int,
) -> list[dict[str, Any]]:
    groups: list[tuple[int, int, float]] = timeline.groups
    total: float = sum(elapsed for _, _, elapsed in groups)
    # Sort on the published precision; stable ties preserve first visible occurrence.
    groups.sort(key=lambda group: round(group[2] / steps, 3), reverse=True)
    return [
        {
            "kernel": names[label],
            "calls_per_step": round(count / steps, 2),
            "gpu_time_us_per_step": round(elapsed / steps, 3),
            "share_of_gpu_busy_pct": round(100.0 * elapsed / max(total, 1e-9), 1),
            "stream_concurrency_vs_union": round(elapsed / max(timeline.busy, 1e-9), 3),
        }
        for label, count, elapsed in groups[:limit]
    ]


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
    sample: _Observation = _account(events, policy)
    timeline: evidence.Timeline = sample.timeline
    # Touching windows coalesce for coverage, but still count as separate iterations.
    steps: int = max(
        1, int(n_steps_in_trace) if n_steps_in_trace is not None else sample.windows
    )
    wall: float = timeline.wall / steps
    busy: float = timeline.busy / steps
    idle: float = max(0.0, wall - busy)
    attribution: evidence.Attribution | None = None
    canonical: float | None = None
    if model is not None and example_input is not None:
        precision: Any = settings("analysis")["dtype"] if dtype is None else dtype
        staged: float
        staged, canonical = model_floors(model, example_input, device, precision)
        attribution = evidence.attribute(busy, staged, canonical)

    return {
        "trace_path": str(trace_json_path),
        "device_model": device.name,
        "has_step_markers": timeline.windowed,
        "has_model_baseline": attribution is not None,
        "steps_averaged": steps,
        "T_wall_measured_us": round(wall, 3),
        "T_gpu_busy_us": round(busy, 3),
        "device_to_device_copies": {
            "events_in_window": sample.copy_count,
            "payload_bytes_in_window": sample.payload,
            "busy_us_per_step": round(timeline.selected / steps, 3),
            "overlap_with_other_gpu_work_us_per_step": round(
                timeline.overlap / steps, 3
            ),
            "exclusive_us_per_step": round(
                max(0.0, timeline.selected - timeline.overlap) / steps, 3
            ),
        },
        "modeled_canonical_floor_unclamped_us": round(canonical, 3)
        if canonical is not None
        else None,
        "model_exceeds_measurement_discrepancy_us": round(attribution.excess, 3)
        if attribution
        else None,
        "buckets_us": {
            "1_host_launch_and_sync_bubble_us": round(idle, 3)
            if timeline.windowed
            else None,
            "1_intra_gpu_span_idle_us": round(idle, 3),
            "2_unfused_spill_and_graph_redundancy_us": round(attribution.redundancy, 3)
            if attribution
            else None,
            "3_kernel_microefficiency_gap_us": round(attribution.residual, 3)
            if attribution
            else None,
            "4_canonical_model_floor_us": round(attribution.floor, 3)
            if attribution
            else None,
        },
        "top_gpu_kernels": _top_kernels(
            timeline, sample.labels, steps, policy.top_kernels
        ),
    }
