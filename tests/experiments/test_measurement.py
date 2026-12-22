"""Replayed benchmark evidence must survive the native bootstrap migration."""

from __future__ import annotations

import json
import math
import random
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest
import torch

from proofline._native.statistics import paired_bootstrap
from proofline.config import ConfigError, use_config
from proofline.evidence.hw_evidence import parse_ncu_csv
from proofline.experiments.autoloop import OptimizationSession
from proofline.experiments.bench import (
    _paired_bootstrap_stats_with_exact,
    benchmark_pair,
    validate_bench_report,
)
from proofline.experiments.measurement.statistics import _regression_interval
from proofline.experiments.policy import MeasurementPolicy, measurements, tolerances


@pytest.mark.parametrize(("blocks", "seed"), [(6, 34), (8, 77), (150, 88)])
def test_resampling_keeps_order_balanced_blocks_and_python_rng(
    blocks: int, seed: int
) -> None:
    data: random.Random = random.Random(seed)
    baseline: list[float] = [data.lognormvariate(3.0, 0.12) for _ in range(2 * blocks)]
    candidate: list[float] = [data.lognormvariate(2.8, 0.12) for _ in baseline]
    count: int = 187
    speedups, means, medians, counts, overflow = paired_bootstrap(
        baseline, candidate, count, random.Random(seed).randbytes
    )
    expected_ratios: list[float] = []
    expected_means: list[float] = []
    expected_medians: list[float] = []
    expected_counts: dict[tuple[float, ...], int] = {}
    replay: random.Random = random.Random(seed)
    for _ in range(count):
        draws: list[int] = [replay.randrange(blocks) for _ in range(blocks)]
        indices: list[int] = [2 * b + offset for b in draws for offset in (0, 1)]
        b_lo, b_hi = sorted(baseline[i] for i in indices)[blocks - 1 : blocks + 1]
        c_lo, c_hi = sorted(candidate[i] for i in indices)[blocks - 1 : blocks + 1]
        deltas: list[float] = [candidate[i] - baseline[i] for i in indices]
        d_lo, d_hi = sorted(deltas)[blocks - 1 : blocks + 1]
        expected_ratios.append((b_lo + b_hi) / (c_lo + c_hi))
        expected_means.append(math.fsum(deltas) / len(indices))
        expected_medians.append((d_lo + d_hi) * 0.5)
        pair: tuple[float, ...] = (b_lo, b_hi, c_lo, c_hi)
        expected_counts[pair] = expected_counts.get(pair, 0) + 1

    assert not overflow
    assert speedups == sorted(expected_ratios)
    assert means == sorted(expected_means)
    assert medians == sorted(expected_medians)
    assert {row[:4]: row[4] for row in counts} == expected_counts


def test_overflowed_sum_and_rounded_medians_preserve_exact_interval() -> None:
    baseline: list[float] = [1e308, math.nextafter(1e308, math.inf)] * 6
    candidate: list[float] = [1e307] * 12
    summary, point, bounds = _paired_bootstrap_stats_with_exact(baseline, candidate)
    exact_b: Fraction = (Fraction(baseline[0]) + Fraction(baseline[1])) / 2
    exact_delta: Fraction = (Fraction(candidate[0]) - exact_b) * 100 / exact_b
    assert summary["timing_valid"] is True
    assert point == exact_delta
    assert bounds == (exact_delta, exact_delta)
    assert all(math.isfinite(x) for x in summary["delta_mean_ci95_us_raw"])


def test_scoped_benchmark_settings_and_report_replay() -> None:
    model: torch.nn.Module = torch.nn.Identity()
    sample: torch.Tensor = torch.arange(16.0).reshape(4, 4)
    previous: tuple[float, float] = tolerances["float32"]
    with use_config(
        {
            "defaults": {
                "bench": {"warmup": 0, "iters": 12, "seed": 71, "dtype": "fp32"}
            },
            "catalogs": {
                "tolerances": {"float32": {"rtol": 0.001}},
                "measurements": {"paired": {"foreign_device_drain_us": 77}},
            },
        }
    ):
        report: dict[str, Any] = benchmark_pair(
            model, torch.nn.Identity(), sample, backend="cpu", seed=3
        )
        assert report["environment"]["iters"] == 12
        assert report["environment"]["warmup"] == 0
        assert report["environment"]["seed"] == 3
        assert report["parity"]["rtol"] == 0.001
        assert report["parity"]["atol"] == previous[1]

    assert tolerances["float32"] == previous
    # The optional idle policy was absent from existing persisted v2 evidence.
    historical: dict[str, Any] = json.loads(json.dumps(report, allow_nan=False))
    historical["environment"].pop("idle_limits")
    assert (
        historical["environment"].pop("measurement_policy")["foreign_device_drain_us"]
        == 77
    )
    assert validate_bench_report(historical)[0] is True


def test_read_only_reports_reach_session_replay_and_diagnosis(tmp_path: Path) -> None:
    model: torch.nn.Module = torch.nn.Linear(8, 8)
    sample: torch.Tensor = torch.ones(8, 8)
    session: OptimizationSession = OptimizationSession.create(
        tmp_path / "session.json",
        baseline_model=model,
        example_input=sample,
        gpu="cpu_epyc_9654",
        dtype="fp32",
    )
    bench: dict[str, Any] = benchmark_pair(
        model,
        model,
        sample,
        backend="cpu",
        dtype="fp32",
        warmup=0,
        iters=2,
        label_candidate="external",
    )
    ingested: dict[str, Any] = session.record_external_bench(
        "external", MappingProxyType(bench)
    )
    assert ingested["record"]["evidence_tier"].startswith("MEASURED")
    assert (
        session.state["baseline"]["measured_median_us_raw"]
        == bench["baseline_us"]["median_us_raw"]
    )

    ncu: dict[str, Any] = parse_ncu_csv(
        "ID,Kernel Name,Duration,Compute (SM) Throughput,DRAM Throughput\n"
        ",,us,%,%\n1,K,2.4,72,30\n"
    )
    result: dict[str, Any] = session.evaluate_candidate(
        "local",
        model,
        baseline_model=model,
        example_input=sample,
        backend="cpu",
        warmup=0,
        iters=2,
        force_skip_prune=True,
        ncu_csv=MappingProxyType(ncu),
    )
    assert sum(result["record"]["hardware_evidence"]["reconcile_summary"].values()) > 0


def test_bad_tolerance_reports_catalog_key() -> None:
    with use_config({"catalogs": {"tolerances": {"float32": {"rtol": -0.5}}}}):
        with pytest.raises(ConfigError, match="rtol"):
            _ = tolerances["float32"]


def test_measurement_policy_overrides_and_profile_inheritance() -> None:
    with use_config(
        {
            "catalogs": {
                "measurements": {
                    "small": {
                        "extends": "paired",
                        "cache_cap_mib": 64,
                        "cache_floor_mib": 4,
                        "cache_multiplier": 1.5,
                        "stream_drain_us": 60.0,
                    },
                }
            }
        }
    ):
        small: MeasurementPolicy = measurements["small"]
        assert small.desired_cache_bytes(16 << 20, None) == 24 << 20
        assert small.desired_cache_bytes(16 << 20, 1e308) == 64 << 20
        assert small.classify_drain(100, 100) == (True, False)
        assert measurements["paired"].classify_drain(100, 100) == (False, False)
    assert "small" not in measurements


def test_float_ties_do_not_collapse_exact_regression_endpoints() -> None:
    low: float = math.nextafter(1.0, 0)
    high: float = math.nextafter(1.0, 2)
    assert (low + 1) / 2 == (1 + high) / 2 == 1
    counts: list[tuple[float, float, float, float, int]] = [
        (1.0, 1.0, 1.0, high, 5),
        (1.0, 1.0, low, 1.0, 5),
        (1.0, 1.0, 1.0, 1.0, 90),
    ]
    assert _regression_interval(counts, 100) == (
        50 * (Fraction(low) - 1),
        50 * (Fraction(high) - 1),
    )


def test_custom_device_identity_keeps_variant_and_capacity() -> None:
    from proofline.experiments.bench import _gpu_devices_match

    assert not _gpu_devices_match("orion12", "orion12")
    with use_config(
        {
            "catalogs": {
                "measurement_devices": {"matching": {"extra_models": ["Orion12"]}}
            }
        }
    ):
        assert _gpu_devices_match("orion12-SXM", "Orion12 SXM 96GB")
        assert not _gpu_devices_match("orion12-PCIe", "Orion12 SXM 96GB")
        assert not _gpu_devices_match("orion12-24GB", "Orion12 96GB")
        assert not _gpu_devices_match("gpu123", "gpu123")
    assert not _gpu_devices_match("orion12", "orion12")
