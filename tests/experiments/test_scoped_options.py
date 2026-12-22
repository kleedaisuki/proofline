"""Direct Python calls share the scoped command policy, including nested overrides."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from proofline.config import use_config
from proofline.experiments import (
    OptimizationSession,
    benchmark_pair,
    locate_operator_error,
)


def test_error_locator_draws_the_configured_inputs_and_restores_outer_policy() -> None:
    baseline: torch.nn.Module = torch.nn.Identity()
    candidate: torch.nn.Module = torch.nn.ReLU()
    shape: tuple[int, int] = (2, 16)
    with use_config({"defaults": {"analysis": {"dtype": "fp64"}}}):
        with use_config({"defaults": {"locate_error": {"dtype": "fp32", "seed": 751}}}):
            implicit: dict[str, Any] = locate_operator_error(
                baseline, candidate, shape, backend="cpu"
            )
            explicit: dict[str, Any] = locate_operator_error(
                baseline, candidate, shape, backend="cpu", dtype=torch.float64, seed=0
            )
            assert implicit["dtype"] == "fp32"
            assert explicit["dtype"] == "fp64"
            # The strict reference always runs in FP32. ReLU clamps precisely
            # the most negative input, making the witness a check of the draw.
            for result, seed in ((implicit, 751), (explicit, 0)):
                generator: torch.Generator = torch.Generator().manual_seed(seed)
                expected: torch.Tensor = torch.randn(
                    shape, generator=generator, dtype=torch.float32
                )
                assert (
                    result["worst_output_witness"]["ref_value"] == expected.min().item()
                )
        inherited: dict[str, Any] = locate_operator_error(
            baseline, candidate, shape, backend="cpu"
        )
        assert inherited["dtype"] == "fp64"


def test_session_uses_creation_policy_and_fresh_per_trial_options(
    tmp_path: Path,
) -> None:
    model: torch.nn.Module = torch.nn.Linear(8, 8)
    sample: torch.Tensor = torch.ones(8, 8)
    path: Path = tmp_path / "loop.json"
    with use_config(
        {
            "defaults": {
                "analysis": {"gpu": "cpu_epyc_9654", "dtype": "fp32"},
                "autoloop": {"session_min_speedup": 1.07, "min_speedup": 1.5},
                "bench": {"warmup": 0, "iters": 2, "seed": 43},
            }
        }
    ):
        OptimizationSession.create(path, baseline_model=model, example_input=sample)
        report: dict[str, Any] = benchmark_pair(
            model, model, sample, backend="cpu", label_candidate="external"
        )
        assert report["workload_identity"]["dtype_canonical"] == "fp32"
        assert report["environment"]["seed"] == 43

    with use_config(
        {
            "defaults": {
                "analysis": {"dtype": "fp64"},
                "autoloop": {"notes": "run 7", "warmup": 0, "iters": 2},
            }
        }
    ):
        session: OptimizationSession = OptimizationSession.load(path)
        assert session.state["config"]["min_expected_speedup_x"] == 1.07
        assert session.state["config"]["dtype"] == "fp32"
        local: dict[str, Any] = session.evaluate_candidate(
            "local",
            model,
            baseline_model=model,
            example_input=sample,
            force_skip_prune=True,
        )
        assert local["record"]["notes"] == "run 7"
        assert local["record"]["parity_passed"] is True
        external: dict[str, Any] = session.record_external_bench("external", report)
        assert external["record"]["notes"] == "run 7"
        assert external["record"]["evidence_tier"].startswith("MEASURED")
        cleared: dict[str, Any] = session.record_external_bench(
            "external", report, notes=""
        )
        assert cleared["record"]["notes"] == ""
