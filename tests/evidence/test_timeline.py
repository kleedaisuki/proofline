"""Time-union laws and producer-format compatibility for offline profiles."""

from __future__ import annotations

import gzip
import json
import random
from pathlib import Path
from typing import Any

import pytest

from proofline._native import evidence
from proofline.config import ConfigError, use_config
from proofline.evidence.kineto import read_events
from proofline.evidence.policy import idle_limits, timeline_policy
from proofline.evidence.timeline import attribute_from_profiler_trace


def test_windowed_accounting_matches_individual_ticks() -> None:
    # Different streams may overlap, arrive in any order, touch exactly or
    # straddle several CPU step windows. Count an event once in all cases.
    rng: random.Random = random.Random(168)
    for _ in range(125):
        windows: list[tuple[int, int]] = [
            (start, start + rng.randrange(1, 7))
            for start in rng.choices(range(-7, 45), k=rng.randrange(9))
        ]
        events: list[tuple[int, int, int, bool]] = [
            (
                start,
                start + rng.randrange(1, 18),
                rng.randrange(4),
                rng.choice([True, False]),
            )
            for start in rng.choices(range(-12, 45), k=rng.randrange(40))
        ]
        covered: set[int] = {t for a, b in windows for t in range(a, b)}
        selected: set[int] = set()
        other: set[int] = set()
        groups: dict[int, tuple[int, int]] = {}
        visible_indices: list[int] = []
        partial: bool = False
        for i, (start, end, label, chosen) in enumerate(events):
            ticks: set[int] = set(range(start, end))
            if windows:
                ticks &= covered
            if not ticks:
                continue
            if chosen:
                selected.update(ticks)
                partial |= len(ticks) < end - start
                visible_indices.append(i)
            else:
                other.update(ticks)
            count, elapsed = groups.get(label, (0, 0))
            groups[label] = count + 1, elapsed + len(ticks)
        actual: evidence.Timeline = evidence.summarize(events, windows)
        busy: set[int] = selected | other
        wall: int = (
            len(covered) if windows else (max(busy) - min(busy) + 1 if busy else 0)
        )
        assert actual.wall == wall
        assert actual.busy == len(busy)
        assert actual.overlap == len(selected & other)
        assert actual.selected == len(selected)
        assert actual.clipped is partial
        assert actual.selected_indices == visible_indices
        assert actual.groups == [(label, *row) for label, row in groups.items()]


def test_configuration_defines_the_exporter_dialect(tmp_path: Path) -> None:
    path: Path = tmp_path / "trace.json.gz"
    records: list[dict[str, Any]] = [
        {"ph": "X", "cat": "stream_gpu", "name": "slow", "ts": 3, "dur": 4},
        {"ph": "X", "cat": "stream_gpu", "name": "fast", "ts": 5, "dur": 2},
        {
            "ph": "X",
            "cat": "DMA",
            "name": "Peer",
            "args": {"bytes": 2**70},
            "ts": 2,
            "dur": 3,
        },
        {"ph": "X", "cat": "batch", "name": "Iteration 1", "ts": 0, "dur": 4},
        {"ph": "X", "cat": "batch", "name": "Iteration 2", "ts": 4, "dur": 6},
    ]
    path.write_bytes(gzip.compress(json.dumps(records).encode()))
    timeline: dict[str, Any] = {
        "gpu_categories": ["stream_gpu"],
        "copy_categories": ["dma"],
        "copy_name_pattern": "peer",
        "step_categories": ["batch"],
        "step_prefix": "Iteration",
        "top_kernels": 1,
    }
    with use_config({"catalogs": {"profiling": {"timeline": timeline}}}):
        report: dict[str, Any] = attribute_from_profiler_trace(path)
        assert report["steps_averaged"] == 2
        assert report["T_wall_measured_us"] == 5
        assert report["T_gpu_busy_us"] == 2.5
        assert report["device_to_device_copies"] == {
            "events_in_window": 1,
            "payload_bytes_in_window": 2**70,
            "busy_us_per_step": 1.5,
            "overlap_with_other_gpu_work_us_per_step": 1,
            "exclusive_us_per_step": 0.5,
        }
        assert [row["kernel"] for row in report["top_gpu_kernels"]] == ["slow"]
        with use_config(
            {"catalogs": {"profiling": {"timeline": {"projection_min_bytes": 0}}}}
        ):
            assert attribute_from_profiler_trace(path) == report
    assert attribute_from_profiler_trace(path)["T_gpu_busy_us"] == 0


def test_projected_and_standard_readers_agree_on_timestamps_and_payloads(
    tmp_path: Path,
) -> None:
    pytest.importorskip("msgspec")
    from proofline.evidence._projection import project

    path: Path = tmp_path / "timeline"
    event: dict[str, Any] = {
        "ph": "X",
        "cat": "gpu_memcpy",
        "ts": 9829.09,
        "dur": "0.001",
        "tid": 7,
        "name": "Memcpy DtoD",
        "args": {"bytes": 2**70, "unused": [1, 2]},
    }
    data: bytes = json.dumps({"traceEvents": [event]}).encode()
    path.write_bytes(data)
    assert list(project(data)) == list(
        read_events(path, projection_min_bytes=len(data) + 1)
    )
    # Irregular unrelated rows cause a fallback, not a dropped GPU measurement.
    path.write_text(
        json.dumps([None, 42, event, {"ph": "i", "args": []}]), encoding="utf-8"
    )
    assert list(read_events(path, projection_min_bytes=0)) == list(project(data))


def test_historical_probe_and_invalid_policy_diagnostics() -> None:
    historical: tuple[int, int] = idle_limits(builtin=True)
    with use_config({"catalogs": {"profiling": {"live": {"idle_memory_mib": 4096}}}}):
        assert idle_limits()[1] == 4096
        assert idle_limits(builtin=True) == historical
    with use_config(
        {"catalogs": {"profiling": {"timeline": {"copy_name_pattern": "["}}}}
    ):
        with pytest.raises(
            ConfigError, match=r"profiling\.timeline.*copy_name_pattern"
        ):
            timeline_policy()


def test_visible_tie_and_unmarked_normalization(tmp_path: Path) -> None:
    # First seen before the window, but last visible. The top two round to
    # identical timestamps; the third still contributes to the denominator.
    records: list[dict[str, Any]] = [
        {"ph": "X", "cat": "cpu_op", "name": "ProfilerStep#-1", "ts": 0, "dur": 0},
        {"ph": "X", "cat": "kernel", "name": "B", "ts": -2, "dur": 1},
        {"ph": "X", "cat": "kernel", "name": "A", "ts": 2, "dur": 4},
        {"ph": "X", "cat": "kernel", "name": "B", "ts": 3, "dur": 4.0002},
        {"ph": "X", "cat": "kernel", "name": "C", "ts": 5, "dur": 2},
    ]
    path: Path = tmp_path / "trace.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    unmarked: dict[str, Any] = attribute_from_profiler_trace(path, n_steps_in_trace=3)
    assert unmarked["steps_averaged"] == 3
    assert unmarked["buckets_us"]["1_host_launch_and_sync_bubble_us"] is None
    assert unmarked["buckets_us"]["1_intra_gpu_span_idle_us"] == 1
    assert unmarked["model_exceeds_measurement_discrepancy_us"] is None

    records.append(
        {"ph": "X", "cat": "cpu_op", "name": "ProfilerStep#0", "ts": 0, "dur": 10}
    )
    path.write_text(json.dumps(records), encoding="utf-8")
    with use_config({"catalogs": {"profiling": {"timeline": {"top_kernels": 1}}}}):
        marked: dict[str, Any] = attribute_from_profiler_trace(path)
    assert marked["top_gpu_kernels"] == [
        {
            "kernel": "A",
            "calls_per_step": 1,
            "gpu_time_us_per_step": 4,
            "share_of_gpu_busy_pct": 40,
            "stream_concurrency_vs_union": 0.8,
        }
    ]
