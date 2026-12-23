"""Replay a chain crossing both a light and a materialized stage boundary."""

from __future__ import annotations

from typing import Any

from examples.quickstart_models import ResidualMLPBlock
from proofline import plan_fusion_blueprint


def test_layernorm_replay_feeds_gemm_and_stops_at_its_result() -> None:
    report: dict[str, Any] = plan_fusion_blueprint(
        ResidualMLPBlock(),
        (1, 32, 512),
        "rtx5090_measured",
        dtype="bf16",
        eval_mode=False,
        include_backward=True,
        recompute_policy="auto",
        memory_budget_mb=1e-12,
    )
    stages: dict[str, dict[str, Any]] = {
        row["kernel_id"]: row
        for row in report["backward_kernels"]
        if row["bwd_role"] == "remat"
    }
    # The direct producer must run before the GEMM. Replaying layer norm a
    # second time alongside the activation cannot provide that earlier input.
    assert stages["B_replay_t0"]["op_ids"] == [0]
    assert stages["B_replay_t1"]["op_ids"] == [1]
    assert stages["B_replay_t2"]["op_ids"] == [2]
    assert stages["B_replay_t2"]["tile_config"]["param_read_bytes"] == 0
    transfers: list[tuple[str, str, str]] = [
        (edge["src_kernel"], edge["dst_kernel"], edge["tensor_id"])
        for edge in report["bwd_cut_edges"]
        if edge["src_kernel"] in stages
    ]
    assert len(set(transfers)) == len(transfers)
    assert ("B_replay_t0", "B_replay_t1", "t0") in transfers
    assert ("B_replay_t1", "B_replay_t2", "t1") in transfers
    assert report["training_step_summary"]["all_kernels_acyclic"]
