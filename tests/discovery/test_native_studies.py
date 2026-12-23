"""Use the public discovery paths, retaining labels and configuration scopes."""

from __future__ import annotations

from typing import Any

from proofline import (
    analyze_semiring_and_recurrence,
    discover_egraph_from_expr,
    solve_einsum_and_hbl_io,
    solve_hbl_io_bound,
)
from proofline.config import use_config


def test_search_replays_the_selected_shape_and_prices_shared_terms_once() -> None:
    matrices: dict[str, dict[str, Any]] = {
        "X": {"shape": (256, 16), "label": "shared label"},
        "A": {"shape": (16, 256), "const": True, "label": "shared label"},
        "B": {"shape": (256, 16), "const": True},
    }
    for inference, kernels in ((True, 1), (False, 2)):
        study: dict[str, Any] = discover_egraph_from_expr(
            "(X @ A) @ B", matrices, "h100", eval_mode=inference, verify_numeric=True
        )
        assert study["numerical_equivalence_witness"]["verified"]
        assert study["discovered"]["flops"] == kernels * 2 * 256 * 16 * 16
        assert study["discovered"]["kernels"] == kernels
        assert ("[const-fold]" in study["discovered"]["expression"]) is inference
    with use_config({"catalogs": {"algebra": {"egraph": {"enabled_rules": []}}}}):
        study = discover_egraph_from_expr("X @ A + X @ A", matrices, "h100")
    assert study["baseline"]["flops"] == 2 * 256 * 16 * 256 + 256**2
    assert study["discovered"]["kernels"] == 2
    assert study["baseline"]["expression"] == study["discovered"]["expression"]


def test_precision_failure_keeps_the_original_witness_and_reason() -> None:
    report: dict[str, Any] = discover_egraph_from_expr(
        "(X @ A) @ B",
        {
            "X": {"shape": (256, 16)},
            "A": {"shape": (16, 256)},
            "B": {"shape": (256, 16)},
        },
        "h100",
        dtype="fp32",
        max_rel_error_budget=1e-10,
        verify_numeric=True,
    )
    assert report["numerical_equivalence_witness"]["verified"]
    assert report["baseline"]["expression"] == report["discovered"]["expression"]
    assert not report["discovered"]["stability"]["stable"]
    assert not report["rewrite_improved"]


def test_projection_and_joint_contraction_share_the_same_evidence() -> None:
    dims: dict[str, int] = {"i": 7, "j": 19, "k": 31}
    for axes in ((), ("i",), ("i", "j", "k")):
        expected: dict[str, Any] = solve_hbl_io_bound(
            "ii,ij,jk->k", dims, "h100", atomic_dims=axes
        )
        actual: dict[str, Any] = solve_einsum_and_hbl_io(
            "ii,ij,jk->k", dims, "h100", atomic_dims=axes
        )
        assert actual["hbl_multilevel_bound"] == expected
        assert expected["compulsory_bytes"] == 2 * (7**2 + 7 * 19 + 19 * 31 + 31)
        assert all(
            level["strong_duality_verified"]
            for level in expected["memory_levels"].values()
        )


def test_infeasible_zero_cost_chunk_remains_diagnostic_only() -> None:
    with use_config(
        {
            "catalogs": {
                "algebra": {"recurrence": {"chunks": [128]}},
                "recurrence_costs": {
                    "chunked": {
                        "scratch": 1e14,
                        "overhead_us": 0,
                        "work": 0,
                        "traffic": 0,
                    }
                },
            }
        }
    ):
        report: dict[str, Any] = analyze_semiring_and_recurrence(
            "mamba2", "h100", seq_len=2, emit_scaffold=False
        )
    assert report["chunk_sweep"][0]["num_chunks"] == 1
    assert not report["chunk_sweep"][0]["smem_feasible"]
    assert not report["recommended_algorithm"].startswith("chunkwise")
