"""Semantic invariants for the indexed traffic sweep and scoped reduction policies."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from proofline.config import ConfigError, use_config
from proofline.discovery.loop_ir import (
    IRNode,
    find_hbm_bottleneck_tensors,
    parse_index_expr,
    sweep_hbm_bottlenecks,
)
from proofline.discovery.monoid_policy import POLICIES
from proofline.discovery.monoid_synth import discover_online_algorithm
from proofline.discovery.monoid_triton_emit import emit_monoid_triton_kernel
from proofline.hardware.devices import GPU, GPU_PRESETS


def test_shape_sweep_preserves_order_and_crosses_capacity() -> None:
    ir: IRNode = parse_index_expr("x=X[i,j]*Y[i,j]; sum_j(x)/max_j(x)")
    shapes: list[dict[str, int]] = [{"i": 4, "j": n} for n in (33, 32, 1, 33)]
    gpu: GPU = replace(GPU_PRESETS["h100"], sm_sram_bytes=256)
    rows: list[dict[str, Any]] = sweep_hbm_bottlenecks(ir, iter(shapes), gpu)
    assert rows == [find_hbm_bottleneck_tensors(ir, shape, gpu) for shape in shapes]
    assert [r["bottleneck_axes"][0]["exceeds_sm_sram"] for r in rows] == [
        True,
        False,
        False,
        True,
    ]
    for row, shape in zip(rows, shapes, strict=True):
        tensor_bytes: int = 2 * shape["i"] * shape["j"]
        assert row["input_bytes"] == 2 * tensor_bytes
        assert row["output_bytes"] == 2 * shape["i"]
        assert row["naive_hbm_bytes"] == 5 * tensor_bytes + row["output_bytes"]
        assert row["materialized_intermediates"][0]["ref_count"] == 2
    rows[0]["bottleneck_axes"][0]["passes_over_axis"].clear()
    assert len(rows[-1]["bottleneck_axes"][0]["passes_over_axis"]) == 2
    assert sweep_hbm_bottlenecks(ir, []) == []
    with pytest.raises(ValueError, match="Missing dimensions"):
        sweep_hbm_bottlenecks(ir, [shapes[0], {"i": 4}])


def test_scoped_plan_changes_costs_and_tile_defaults() -> None:
    expr: str = "x=sum_k(A[i,k]*B[j,k]); sum_j(exp(x)*C[j,d])/sum_j(exp(x))"
    dims: dict[str, int] = {"i": 256, "j": 8192, "k": 16, "d": 32}

    def discover() -> dict[str, Any]:
        return discover_online_algorithm(expr, dims, verify_cpu=False, verify_z3=False)

    base: dict[str, Any] = discover()
    original: dict[str, Any] = base["remat_min_cut"]["cuts"][1]
    with use_config(
        {
            "catalogs": {
                "monoids": {
                    "policy": {"state_bytes": 8, "block_r": 128, "work_per_cell": 5}
                }
            }
        }
    ):
        candidate: dict[str, Any] = discover()
        summary: dict[str, Any] = candidate["remat_min_cut"]["cuts"][1]
        assert (
            summary["recompute_flops"] - original["recompute_flops"] == 2 * 256 * 8192
        )
        assert summary["hbm_bytes_fwd_plus_bwd"] > original["hbm_bytes_fwd_plus_bwd"]
        assert (
            emit_monoid_triton_kernel(base, verify_cpu=False)["tile_config"]["block_r"]
            == 128
        )
        assert (
            emit_monoid_triton_kernel(base, verify_cpu=False, block_r=16)[
                "tile_config"
            ]["block_r"]
            == 16
        )
    assert (
        emit_monoid_triton_kernel(base, verify_cpu=False)["tile_config"]["block_r"]
        == 64
    )
    assert discover()["remat_min_cut"] == base["remat_min_cut"]


def test_policy_reports_source_and_key() -> None:
    with (
        use_config({"catalogs": {"monoids": {"policy": {"block_out": 47}}}}),
        pytest.raises(ConfigError, match="monoids.*block_out"),
    ):
        POLICIES["policy"]


def test_user_defined_checkpoint_drives_lowering() -> None:
    candidate: dict[str, Any] = {
        "save": "summary",
        "moves": 2,
        "input_moves": 2,
        "output_moves": 3,
        "work_passes": 2,
        "replay_passes": 1,
    }
    policy: dict[str, Any] = {"cuts": {"fused_summary": candidate}}
    with use_config({"catalogs": {"monoids": {"policy": policy}}}):
        plan: dict[str, Any] = discover_online_algorithm(
            "x=sum_k(A[i,k]*B[j,k]); sum_j(exp(x)*C[j,d])/sum_j(exp(x))",
            {"i": 256, "j": 8192, "k": 16, "d": 32},
            verify_cpu=False,
            verify_z3=False,
        )
        assert plan["remat_min_cut"]["recommended_save_set"] == "fused_summary"
    # Serialized recommendations must remain meaningful outside the original scope.
    assert (
        "SAVE_SUMMARY = True"
        in emit_monoid_triton_kernel(plan, verify_cpu=False)["code"]
    )


def test_warm_metadata_is_scoped_to_immutable_ir_and_lexical_environment() -> None:
    from proofline.discovery.loop_ir import (
        Let,
        Var,
        inline_lets,
        ir_from_dict,
        node_hash,
        output_index_order,
    )

    inner: IRNode = Let("z", Var("x"), Var("z"))
    before: dict[str, Any] = inner.to_dict()
    digest: str = node_hash(inner)
    assert inline_lets(inner) == Var("x")
    assert output_index_order(Let("x", Var("A", ("i",)), inner)) == ("i",)
    assert output_index_order(Let("x", Var("B", ("j",)), inner)) == ("j",)
    assert inner.to_dict() == before
    assert node_hash(ir_from_dict(before)) == digest
    assert inline_lets(inner) == Var("x")


def test_warm_metadata_respects_discovery_override() -> None:
    ir: IRNode = parse_index_expr("sum_j(X[i,j])")
    dims: dict[str, int] = {"i": 17, "j": 13}
    base: dict[str, Any] = find_hbm_bottleneck_tensors(ir, dims)
    with use_config({"defaults": {"discover": {"dtype": "fp32"}}}):
        widened: dict[str, Any] = find_hbm_bottleneck_tensors(ir, dims)
        assert widened["input_bytes"] == 2 * base["input_bytes"]
        assert find_hbm_bottleneck_tensors(ir, dims, dtype="bf16") == base
    assert find_hbm_bottleneck_tensors(ir, dims) == base


def test_monoid_workload_flags_seeds_and_explicit_overrides() -> None:
    expr: str = "sum_j(exp(X[i,j]))"
    shape: dict[str, int] = {"i": 4, "j": 17}
    policy: dict[str, object] = {
        "seed": 71,
        "verify_cpu": False,
        "verify_z3": False,
        "split_axis": False,
        "emit_backward_remat": False,
        "num_splits": 8,
    }
    with use_config({"catalogs": {"monoids": {"policy": policy}}}):
        plan: dict[str, Any] = discover_online_algorithm(expr, shape)
        assert plan["z3_proof"] is None and plan["cpu_parity"] is None
        first: dict[str, Any] = emit_monoid_triton_kernel(plan)
        assert first["cpu_tiled_parity"] is None
        assert first["provenance"]["seed"] == 71
        assert not first["split_axis_enabled"] and not first["backward_remat_emitted"]
        second: dict[str, Any] = emit_monoid_triton_kernel(
            plan,
            seed=0,
            split_axis=True,
            emit_backward_remat=True,
        )
        assert second["provenance"]["seed"] == 0
        assert second["split_axis_enabled"] and second["backward_remat_emitted"]
        assert "num_splits=8," in second["code"]
        assert (
            "num_splits=2,"
            in emit_monoid_triton_kernel(plan, split_axis=True, num_splits=2)["code"]
        )
        with pytest.raises(ValueError, match="seed"):
            discover_online_algorithm(expr, shape, seed=True)
    restored: dict[str, Any] = emit_monoid_triton_kernel(plan, verify_cpu=False)
    assert restored["provenance"]["seed"] == 0
    assert "num_splits=4," in restored["code"]


def test_fallback_cost_and_error_budget_conventions() -> None:
    from proofline.discovery.monoid_synth import discover_approximate_fallback

    ir: IRNode = parse_index_expr("sum_j(sin(sum_k(A[i,k]*B[j,k]))*C[j,d])")
    dims: dict[str, int] = {"i": 4, "j": 8, "k": 3, "d": 2}
    overrides: dict[str, object] = {
        "seed": 13,
        "factorization_work": 2,
        "projection_work": 1,
        "max_rel_error": 0.02,
        "rank_fractions": [0.25],
    }
    with use_config({"catalogs": {"monoids": {"policy": overrides}}}):
        base: dict[str, Any] = discover_approximate_fallback(ir, "j", dims)
        unconstrained: dict[str, Any] = discover_approximate_fallback(
            ir, "j", dims, seed=13, max_rel_error=None
        )
        assert base["max_rel_error"] == 0.02 and unconstrained["max_rel_error"] is None
        assert base["candidates"] == unconstrained["candidates"]
        svd: dict[str, Any] = next(
            c for c in base["candidates"] if c["kind"] == "truncated_svd"
        )
        with use_config(
            {"catalogs": {"monoids": {"policy": {"factorization_work": 3}}}}
        ):
            other: dict[str, Any] = discover_approximate_fallback(ir, "j", dims)
            changed: dict[str, Any] = next(
                c for c in other["candidates"] if c["kind"] == "truncated_svd"
            )
            assert changed["estimated_flops"] - svd["estimated_flops"] == 4 * 8 * 4
