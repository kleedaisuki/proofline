"""Persistent plans can be replayed as legacy reports without changing a verdict."""

from typing import Any

from proofline._native.persistence import (
    PersistentDecision,
    PersistentScope,
    assess_persistent,
)
from proofline.compiler.plans.certification import evaluate_megakernel_certification
from proofline.compiler.plans.persistent import publish_persistent, read_persistent


def test_replay_and_prior_claims() -> None:
    report: dict[str, Any] = {
        "applicable": True,
        "n_stages": 3,
        "megakernel_feasible": True,
        "t_megakernel_est_us_raw": 6.00,
        "t_seq_graph_us": 12.0,
        "hbm_megakernel_mb": 16.0,
        "t_abs_floor_us": 3.0,
    }
    scope: PersistentScope = PersistentScope(
        floor_us=4.0,
        has_work=True,
        valid_work=True,
        inference=True,
        budget_active=False,
        kernel_depth=True,
    )
    decision: PersistentDecision = assess_persistent(read_persistent(report), scope)
    metadata: dict[str, Any] | None = publish_persistent(report, decision)
    assert metadata is not None
    assert metadata["speedup_vs_seq_graph_x_raw"] == 2.0
    assert report["upstream_t_abs_floor_us_raw"] == 3.0
    assert report["t_abs_floor_us_raw"] == 4.0
    assert evaluate_megakernel_certification(report)["certified"] is True

    report["certified_speedup_vs_seq_graph_x_raw"] = None
    withheld: PersistentDecision = assess_persistent(read_persistent(report), scope)
    assert withheld.certified and withheld.speedup is None
    assert evaluate_megakernel_certification(report)["speedup_vs_seq_graph_x"] is None

    report["est_speedup_vs_seq_graph_x"] = 2.5
    assert not assess_persistent(read_persistent(report), scope).certified
    assert evaluate_megakernel_certification(report)["certified"] is False
