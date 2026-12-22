"""Replay portfolio decisions through the same candidate records used by AutoOpt."""

from typing import Any

from proofline import GPU_PRESETS, auto_optimize_operator
from proofline.compiler.tuning.portfolio import _select_neighbors


def test_error_recipe_retains_the_only_slot() -> None:
    report: dict[str, Any] = auto_optimize_operator(
        {"mode": "family", "family": "gemm", "m": 256, "n": 4096, "k": 4096},
        "h100",
        dtype="bf16",
        max_rel_error=0.05,
        max_candidates=1,
    )
    (winner,) = report["surviving_candidates"]
    assert (
        winner["candidate_id"]
        in report["accuracy_pareto_summary"]["injected_candidate_ids"]
    )
    assert winner["pareto_active_error"] <= 0.05
    assert winner["predicted_wall_us"] == report["predicted_best_wall_us"]
    assert winner["predicted_occupancy_pct"] > 0
    assert any(
        "DOMINATED_OUTSIDE_TOP_K" in c["prune_reasons"]
        for c in report["pruned_candidates"]
    )


def test_recalibrated_neighbors_share_target_limits_and_tie_order() -> None:
    def candidate(label: str, score: float, memory: float) -> dict[str, Any]:
        return {
            "config_signature": label,
            "calibrated_pred_us": score,
            "predicted_wall_us": 10.0 - score,
            "smem_kb": memory,
            "regs_per_thread": 64,
            "config": {"num_warps": 4},
            "backend": "triton",
        }

    candidates: list[dict[str, Any]] = [
        candidate("overflow", 1.0, 512.0),
        candidate("slow", 6.0, 4.0),
        candidate("tie", 2.0, 32.0),
        candidate("winner", 2.0, 16.0),
    ]
    picked: list[dict[str, Any]] = _select_neighbors(candidates, GPU_PRESETS["h100"], 2)
    assert [row["config_signature"] for row in picked] == ["winner", "tie"]
    assert all(0.0 < row["predicted_occupancy_pct"] <= 100 for row in picked)
