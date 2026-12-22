"""Hardware fitting invariants, including non-identifiable device workloads."""

from __future__ import annotations

from typing import Any

import pytest
from proofline.calibrate import (
    categorize,
    fit_category,
    fit_simple,
    predict_category,
    predict_s,
)
from proofline.devices import GPU

from proofline.config import use_config
from proofline.hardware.profiles import decode_profile


def test_fit_recovers_dispatch_from_latency_beyond_the_floor() -> None:
    gpu: GPU = GPU("custom", F=1e14, BW=2e12, t=1e-6)
    pairs: list[tuple[dict[str, Any], float]] = [
        ({"W_GFLOP": 2, "Q_MB": 1, "n_ops": n}, 20e-6 + 8e-6 + n * 1.7e-6)
        for n in (1, 200, 15, 128)
    ]
    calibrated: GPU
    intercept: float
    calibrated, intercept = fit_simple(pairs, gpu)
    assert calibrated.t == pytest.approx(1.7e-6)
    assert intercept == pytest.approx(8e-6)
    for report, seconds in pairs:
        assert predict_s(report, calibrated, intercept) == pytest.approx(seconds)


def test_nnls_recovers_predictions_with_collinear_categories() -> None:
    gpu: GPU = GPU("custom", F=1e14, BW=2e12, t=1e-6)
    pairs: list[tuple[dict[str, Any], float]] = []
    for mm, relu in ((1, 2), (0, 0), (12, 4), (0, 12)):
        record: dict[str, Any] = {
            "aten.mm.default": {"count": mm},
            "aten.relu.default": {"count": relu},
            "custom.fused": {"count": 2 * mm},
        }
        pairs.append(({"W_GFLOP": 2, "Q_MB": 1, "rec": record}, 25e-6 + mm * 9e-6 + relu * 1e-6))
    with use_config({"catalogs": {"calibration_rules": {"fused": {"patterns": ["custom.fused"]}}}}):
        counts: dict[str, int] = categorize(pairs[0][0]["rec"])
        assert counts["matmul"] == 1 and counts["fused"] == 2
        costs: dict[str, float]
        offset: float
        costs, offset = fit_category(pairs, gpu)
        assert min(costs.values()) >= 0
        for data, actual in pairs:
            assert predict_category(data, costs, offset, gpu) == pytest.approx(actual)
    assert "fused" not in categorize(pairs[0][0]["rec"])


def test_standalone_measurement_uses_backend_policy() -> None:
    profile: dict[str, Any] = {"F": 1e14, "BW": 1e12, "t": 8e-6, "backend": "cuda:2"}
    assert decode_profile(profile)[0].tau_graph == 2e-6
    with use_config({"catalogs": {"calibration": {"cuda": {"eager_ratio": 0.125}}}}):
        assert decode_profile(profile)[0].tau_graph == 1e-6
    assert decode_profile(profile)[0].tau_graph == 2e-6


def test_cpu_probe_uses_catalog_buffers_and_sampling(monkeypatch: pytest.MonkeyPatch) -> None:
    from proofline.hardware import measure_machine

    original = measure_machine._bench_stats
    samples: list[tuple[int, int]] = []

    def observe(*args: Any, **kwargs: Any) -> tuple[float, float, float]:
        samples.append((kwargs["it"], kwargs["rep"]))
        return original(*args, **kwargs)

    monkeypatch.setattr(measure_machine, "_bench_stats", observe)
    plan: dict[str, Any] = {
        "gemm_size": 64,
        "vector_elements": 32768,
        "launch_iterations": 7,
        "gemm_iterations": 2,
        "bandwidth_iterations": 4,
        "warmup_iterations": 1,
        "repetitions": 2,
        "bandwidth_repetitions": 3,
        "eager_ratio": 0.125,
    }
    with use_config({"catalogs": {"calibration": {"cpu": plan}}}):
        result: dict[str, Any] = measure_machine.measure("cpu")
    assert samples[0] == (7, 2)
    assert (2, 2) in samples
    assert samples[-1] == (4, 3)
    assert result["bw_working_set_MB"] == round(32768 * 2 * 2 / 1e6, 2)
    assert result["tau_graph"] == result["tau_eager"] / 8
    device: GPU = decode_profile(result)[0]
    assert device.F == result["F"] > 0 and device.BW == result["BW"] > 0
