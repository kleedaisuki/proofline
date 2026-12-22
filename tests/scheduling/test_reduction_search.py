"""Public row planning across execution contracts and tight launch domains."""

from typing import Any

import pytest

from proofline.config import use_config
from proofline.scheduling.reduction import solve_fused_reduction_schedule


@pytest.mark.parametrize(
    ("op", "split_kind"),
    [
        ("rmsnorm", "split_row_two_kernel"),
        ("layernorm", "split_row_two_kernel"),
        ("rmsnorm_residual_rope", "split_row_two_kernel"),
        ("softmax", "split_row_two_kernel"),
        ("cross_entropy", "split_row_online_merge"),
    ],
)
def test_regime_winners_survive_display_limit(op: str, split_kind: str) -> None:
    inputs: dict[str, Any] = {
        "num_rows": 4,
        "hidden_dim": 4234,
        "dtype": "bf16",
        "device": "h100",
        "op_kind": op,
    }
    one: dict[str, Any] = solve_fused_reduction_schedule(**inputs, top_k=1)
    all_rows: dict[str, Any] = solve_fused_reduction_schedule(**inputs, top_k=100)
    assert one["regime_comparison"] == all_rows["regime_comparison"]
    assert one["top_candidates"] == [all_rows["best_schedule"]]
    signatures: set[tuple[str, int, int]] = set()
    for row in all_rows["top_candidates"]:
        signatures.add((row["regime"], row["block_threads"], row["split_row"]))
        if op == "rmsnorm_residual_rope":
            assert row["chunk_hidden_dim"] % 2 == 0
    assert len(signatures) == len(all_rows["top_candidates"])
    assert one["regime_comparison"][split_kind]["hbm_read_passes"] == (
        1 if op == "cross_entropy" else 2
    )
    assert one["n_candidates_evaluated"] == one["n_feasible"] + sum(
        one["rejection_histogram"].values()
    )


def test_tight_register_cap_and_split_only_domain() -> None:
    with use_config(
        {"catalogs": {"nongemm": {"reduction": {"splits": [3], "threads": [128]}}}}
    ):
        query: dict[str, Any] = {
            "num_rows": 7,
            "hidden_dim": 4096,
            "device": "h100",
            "dtype": "bf16",
            "op_kind": "softmax",
        }
        no_fit: dict[str, Any] = solve_fused_reduction_schedule(
            **query, max_regs_per_thread=35
        )
        assert no_fit["best_schedule"] is None
        assert no_fit["rejection_histogram"] == {"register_cap_exceeded": 4}
        tight: dict[str, Any] = solve_fused_reduction_schedule(
            **query, max_regs_per_thread=36
        )
        assert tight["best_schedule"]["vector_elems"] == 1
        assert tight["best_schedule"]["chunk_hidden_dim"] == 1368
        assert tight["n_feasible"] == 1


def test_symbolic_dimensions_preserve_exact_grid_counts() -> None:
    width: int = (1 << 84) + 10
    large: dict[str, Any] = solve_fused_reduction_schedule(
        num_rows=2,
        hidden_dim=width,
        dtype="bf16",
        device="h100",
        op_kind="rmsnorm_residual_rope",
    )
    split: dict[str, Any] = large["regime_comparison"]["split_row_two_kernel"]
    assert (
        split["chunk_hidden_dim"]
        == ((width + 2 * split["split_row"] - 1) // (2 * split["split_row"])) * 2
    )
    assert large["problem"]["max_legal_vector_elems"] == 2
    rows: int = (1 << 85) + 9
    tall: dict[str, Any] = solve_fused_reduction_schedule(
        num_rows=rows, hidden_dim=64, device="h100", op_kind="softmax"
    )
    assert tall["best_schedule"]["cta_count"] == rows
