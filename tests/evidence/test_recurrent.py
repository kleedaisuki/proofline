"""Batch-1 is the reference for a recurrent planning budget."""

from __future__ import annotations

from typing import Any

import pytest
from torch import nn

from proofline import analyze_recurrent_rollout
from proofline.cli import main
from proofline.config import use_config


def test_missing_baseline_preserves_curve_without_inventing_a_budget(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Pairwise reshaping is valid at the requested batch, but not at the
    # additional reference batch the planner needs to establish its budget.
    config: dict[str, Any] = {
        "catalogs": {"profiling": {"rollout": {"batch_candidates": [2, 4]}}}
    }
    with use_config(config):
        report: dict[str, Any] = analyze_recurrent_rollout(
            nn.Unflatten(0, (2, -1)), (2, 4)
        )
        assert not report["ok"] and report["error"]
        assert report["free_planning_batch_size"] is None
        assert [row["trace_status"] for row in report["batch_curve"]] == [
            "partial",
            "complete",
            "complete",
        ]
        with pytest.raises(SystemExit) as exc:
            main(
                [
                    "--model",
                    "torch.nn:Unflatten(0,(2,-1))",
                    "--input",
                    "2,4",
                    "--recurrent-rollout",
                ]
            )
    assert exc.value.code == 1
    out: str = capsys.readouterr().out
    assert "batch-1 trace failed" in out and "B_free=" not in out
