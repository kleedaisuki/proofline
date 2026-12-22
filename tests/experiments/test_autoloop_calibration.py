"""Cross-layer checks for residual fitting and partial-information Pareto pruning."""

from __future__ import annotations

import itertools
import json
import math
import pickle
from pathlib import Path
from typing import Any

import pytest

from proofline._native import calibration
from proofline.config import use_config
from proofline.experiments.optimization.frontier import classify_candidates
from proofline.experiments.optimization.residuals import OnlineResidualCalibrator


def test_fit_policy_is_pinned_across_session_reload() -> None:
    samples: list[dict[str, float]] = [
        {"predicted_us": x, "measured_us": 2.0 * x} for x in (10.0, 20.0, 30.0)
    ]
    custom: dict[str, Any] = {
        "catalogs": {
            "residuals": {
                "online": {"min_loo_gain_pct": 51.0},
                "scale_only": {"extends": "online", "min_loo_gain_pct": 0.1},
            }
        }
    }
    with use_config(custom):
        fit: OnlineResidualCalibrator = OnlineResidualCalibrator(samples)
        assert not fit.fit_parameters()["improved"]
        assert OnlineResidualCalibrator(samples, policy="scale_only").predict_us(10.0) == 20.0
        # Policy-less checkpoints predate the configurable gain threshold.
        assert OnlineResidualCalibrator.from_dict({"samples": samples}).predict_us(10.0) == 20.0
        checkpoint: str = json.dumps(fit.to_dict(), allow_nan=False)
    assert OnlineResidualCalibrator(samples).predict_us(10.0) == 20.0
    assert OnlineResidualCalibrator.from_dict(json.loads(checkpoint)).predict_us(10.0) == 10.0


def test_residual_checkpoint_retains_observations_and_rebuilds_derived_fit() -> None:
    calibrator: OnlineResidualCalibrator = OnlineResidualCalibrator()
    calibrator.add_sample(predicted_us=5.0, measured_us=10.0, candidate_id="a")
    cold: bytes = pickle.dumps(calibrator)
    assert pickle.loads(cold).predict_us(5.0) == 5.0
    calibrator.add_sample(predicted_us=10.0, measured_us=20.0, candidate_id="b")
    assert calibrator.predict_us(5.0) == 10.0
    encoded: bytes = pickle.dumps(calibrator)
    assert b"proofline._native" not in encoded
    replay: OnlineResidualCalibrator = pickle.loads(encoded)
    assert replay.to_dict() == calibrator.to_dict()

    # Pre-policy workers used a portable dictionary cache. An old cached
    # prediction is never authoritative for the snapshot being replayed.
    legacy: OnlineResidualCalibrator = OnlineResidualCalibrator.__new__(
        OnlineResidualCalibrator
    )
    legacy.__setstate__(
        {
            "_samples": replay.summary()["samples"],
            "_cached_fit": {"mode": "identity"},
        }
    )
    assert legacy.predict_us(5.0) == 10.0


def test_deletion_fit_matches_refitting_each_fold() -> None:
    pairs: list[tuple[float, float]] = [
        (1.0, 4.0),
        (1.0, 4.5),
        (1.0, 4.5),
        (3.0, 7.0),
        (8.0, 15.0),
        (1e130, 1.5e130),
    ]
    limits: tuple[float, float, float, float] = (0.1, 20, 0.05, 20)
    scores: calibration.Scores = calibration.cross_validate(pairs, *limits)
    for name in ("median", "affine"):
        errors: list[float] = []
        for i, (predicted, observed) in enumerate(pairs):
            fold: calibration.Scores = calibration.cross_validate(
                pairs[:i] + pairs[i + 1 :], *limits
            )
            fit: calibration.Fit = getattr(fold, name)
            errors.append(abs(fit.scale * (predicted / observed) + fit.offset / observed - 1))
        assert getattr(scores, name).loo_mape == pytest.approx(
            math.fsum(errors) * 100 / len(errors)
        )


def test_partial_memory_certificate_agrees_with_enumerated_completions() -> None:
    # Each unknown may be below, equal to or above any known value in its domain.
    rows: list[dict[str, Any]] = [
        {"id": str(i), "mem_domain": domain, "calibrated_latency_us": latency, "est_mem_mb": mem}
        for i, (domain, latency, mem) in enumerate(
            [
                ("op", 1, None),
                ("op", 1, 0),
                ("op", 2, None),
                ("model", 1, 4),
                ("model", 1, 4),
                ("model", 2, None),
                ("model", 2, 1),
                ("other", 1, None),
                ("other", 1, None),
            ]
        )
    ]
    always_best: set[str] = {r["id"] for r in rows}
    always_beaten: set[str] = always_best.copy()
    for assignment in itertools.product((0, 1, 2, 4, 5), repeat=5):
        values = iter(assignment)
        points = [
            (
                r["id"],
                r["mem_domain"],
                r["calibrated_latency_us"],
                r["est_mem_mb"] if r["est_mem_mb"] is not None else next(values),
            )
            for r in rows
        ]
        for label, domain, speed, memory in points:
            dominated: bool = any(
                other == domain and x <= speed and y <= memory and (x < speed or y < memory)
                for _, other, x, y in points
            )
            (always_best if dominated else always_beaten).discard(label)
    assert classify_candidates(rows) == (always_best, always_beaten)


def test_partial_traces_cannot_steer_candidate_promotion() -> None:
    from proofline.autoloop import diagnose_optimization_gap, prune_and_rank_candidates

    failed: dict[str, Any] = {"ok": False, "error": "partial operator", "T_stage_fwd_us": 1.0}
    with pytest.raises(ValueError, match="partial operator"):
        prune_and_rank_candidates(failed, [])
    with pytest.raises(ValueError, match="partial operator"):
        diagnose_optimization_gap(analysis=failed)


def test_explicit_controls_win_over_experiment_settings() -> None:
    from proofline.autoloop import diagnose_optimization_gap, prune_and_rank_candidates

    options: dict[str, Any] = {
        "defaults": {
            "autoloop": {"target_efficiency": 0.95, "gpu": "h100", "patience": 7},
            "optimization_shapes": {"triton_config": {"M": 512}},
            "optimization_tiles": {"BLOCK_M": 64, "BLOCK_N": 64},
        }
    }
    with use_config(options):
        analysis: dict[str, float] = {"T_stage_fwd_us": 10.0, "T_eager_us": 12.0}
        stop: dict[str, Any] = diagnose_optimization_gap(
            analysis=analysis,
            measured_latency_us=11.0,
        )["stopping_decision"]
        assert stop["patience_no_gain"] == 7
        assert stop["should_stop"] is False
        assert (
            diagnose_optimization_gap(
                analysis=analysis,
                measured_latency_us=11.0,
                target_efficiency=0.9,
            )["stopping_decision"]["should_stop"]
            is True
        )
        report: dict[str, Any] = prune_and_rank_candidates(
            {"T_stage_fwd_us": 100.0},
            [
                {
                    "id": "implicit",
                    "kind": "triton_config",
                    "standalone_kernel": True,
                    "problem": {},
                },
                {
                    "id": "explicit",
                    "kind": "triton_config",
                    "standalone_kernel": True,
                    "problem": {"M": 1024},
                },
            ],
        )
        assert report["device"] == "H100"
        assert {
            candidate["id"]: candidate["metrics"]["n_ctas"] for candidate in report["kept"]
        } == {
            "implicit": 128,
            "explicit": 256,
        }


def test_sparse_liveness_across_input_and_retained_values() -> None:
    from proofline.autoloop import _estimate_dag_peak_mem_mb

    from proofline.graph.ir import ComputeDAG, OpNode

    def node(i: int, parents: tuple[int, ...], size: int) -> OpNode:
        return OpNode(
            i,
            "step",
            "custom",
            0,
            0,
            0,
            0,
            0,
            0,
            parents=parents,
            act_save_bytes=size,
            attrs={"has_external_input": not parents},
        )

    dag: ComputeDAG = ComputeDAG(
        "unordered",
        [node(42, (17,), 20), node(17, (9, 9), 2), node(9, (), 3)],
        input_bytes=1,
        param_bytes=100,
    )
    assert _estimate_dag_peak_mem_mb(dag) == pytest.approx(122 / 1e6)
    assert _estimate_dag_peak_mem_mb(dag, include_saved_activations=True) == pytest.approx(
        126 / 1e6
    )
    dag.notes["model_outputs"] = [{"is_model_input": True}]
    assert _estimate_dag_peak_mem_mb(dag) == pytest.approx(123 / 1e6)
    dag.notes["output_node_ids"] = [9, 42]
    assert _estimate_dag_peak_mem_mb(dag) == pytest.approx(126 / 1e6)


def test_untraceable_session_preserves_identity_without_a_partial_floor(tmp_path: Path) -> None:
    import torch
    from proofline.autoloop import OptimizationSession

    class DataDependent(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y: torch.Tensor = x.relu()
            if x.is_meta:
                raise RuntimeError("needs real values")
            return y @ y.T

    path: Path = tmp_path / "session.json"
    OptimizationSession.create(
        path,
        baseline_model=DataDependent(),
        example_input=torch.ones(8, 8),
        gpu="cpu_epyc_9654",
        dtype="fp32",
    )
    restored: OptimizationSession = OptimizationSession.load(path)
    assert "needs real values" in restored.summary()["baseline_trace_error"]
    assert restored.summary()["baseline_est_us"] is None
    assert restored.diagnose()["latency_summary_us"]["modeled_effective_floor_us"] is None
    with pytest.raises(ValueError, match="needs real values"):
        restored.prune([])


def test_incomplete_canonical_plan_keeps_session_measurement_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    from proofline.experiments import autoloop
    from proofline.graph.trace import IncompleteTraceError

    def incomplete_plan(*args: Any, **kwargs: Any) -> None:
        raise IncompleteTraceError("canonical pass requires data")

    monkeypatch.setattr(autoloop, "optimize_module", incomplete_plan)
    baseline: torch.nn.Module = torch.nn.Linear(8, 8)
    sample: torch.Tensor = torch.ones(8, 8)
    path: Path = tmp_path / "canonical.json"
    autoloop.OptimizationSession.create(
        path, baseline_model=baseline, example_input=sample, gpu="cpu_epyc_9654", dtype="fp32"
    )
    restored: autoloop.OptimizationSession = autoloop.OptimizationSession.load(path)
    assert "canonical pass requires data" in restored.summary()["baseline_trace_error"]
    assert restored.summary()["baseline_est_us"] is None
    with pytest.raises(IncompleteTraceError, match="canonical pass requires data"):
        restored.prune([])

    restored.evaluate_candidate(
        "forced",
        baseline,
        baseline_model=baseline,
        example_input=sample,
        backend="cpu",
        force_skip_prune=True,
        warmup=0,
        iters=2,
    )
    measured: dict[str, Any] = restored.state["history"][-1]
    assert measured["measured_median_us"] is not None
    assert measured["est_latency_us"] is None
