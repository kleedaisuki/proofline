"""Microarchitecture policy, snapshot and user-defined stage regressions."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from proofline.devices import GPU, GPU_PRESETS
from proofline.microarch import (
    CompiledMicroarch,
    compile_microarch,
    evaluate_microarch_dag,
    fuse_stage_dag,
)

from proofline.config import ConfigError, use_config
from proofline.graph.ir import ComputeDAG, OpNode


def _stage(index: int, kind: str, **attrs: Any) -> OpNode:
    return OpNode(index, kind, kind, 1e9, 0, 0, 4096, 0, 0, attrs=attrs)


def test_microarch_compiled_snapshot_and_config_scope() -> None:
    """A custom stage can change execution unit without changing Python dispatch."""
    graph: ComputeDAG = ComputeDAG("projection", [_stage(0, "custom_fft")])
    target: GPU = GPU_PRESETS["h100"]
    before: CompiledMicroarch = compile_microarch(graph)
    with use_config(
        {
            "defaults": {"microarch": {"policy": "science"}},
            "catalogs": {
                "microarch": {
                    "science": {
                        "extends": "policy",
                        "kind_mix": {"custom_fft": [0.0, 0.125, 0.875]},
                        "training_work": 4,
                        "usable_fraction": 0.5,
                    }
                }
            }
        }
    ):
        during: CompiledMicroarch = compile_microarch(graph)
        assert before.evaluate(target)["W_alu_GFLOP"] == 1
        assert during.evaluate(target, "train")["W_sfu_GFLOP"] == 3.5
    graph.nodes.clear()
    report: dict[str, Any] = during.evaluate(target, "forward")
    assert report["W_sfu_GFLOP"] == 0.875
    assert report["usable_vram_gb"] == target.vram_gb / 2
    assert before.evaluate(target)["W_sfu_GFLOP"] == 0
    assert compile_microarch(graph).evaluate(target)["n_stages"] == 0


def test_microarch_sync_ring_and_wave_geometry() -> None:
    gpu: GPU = replace(
        GPU_PRESETS["h100"],
        sm_count=8,
        smem_per_sm_kb=32,
        cluster_max_sms=2,
        vram_gb=1,
        host_bw_gbs=10,
    )
    graph: ComputeDAG = ComputeDAG(
        "grids",
        [
            _stage(0, "gemm", m=32, n=32, k=8192, act_in_bytes=65537),
            _stage(1, "reduce", act_in_bytes=65536),
            _stage(2, "reduce", act_in_bytes=32768),
        ],
    )
    plan: CompiledMicroarch = compile_microarch(graph)
    result: dict[str, Any] = plan.evaluate(gpu, kv_cache_gb=1)
    assert result["grid_sync_stages"] == result["cluster_dsm_stages"] == 1
    assert result["wave_efficiency"] == 1 / 8
    assert result["min_chips_no_offload"] == 2
    assert result["T_offload_us"] == pytest.approx((1 - 0.9) * 2**30 / 10e9 * 1e6)
    assert plan.evaluate(replace(gpu, mxu_dim=64))["wave_efficiency"] == 0.25
    with use_config({"catalogs": {"microarch": {"policy": {"split_depth": 9000}}}}):
        assert evaluate_microarch_dag(graph, gpu)["grid_sync_stages"] == 0


def test_microarch_fusion_uses_external_traffic_once() -> None:
    source: OpNode = _stage(0, "gemm", out_bytes=64)
    other: OpNode = _stage(1, "gemm", out_bytes=128)
    merge: OpNode = _stage(2, "add", act_in_bytes=192, out_bytes=128)
    merge.parents = (0, 1)
    graph: ComputeDAG = ComputeDAG("residual", [source, other, merge])
    fused: ComputeDAG = fuse_stage_dag(graph)
    assert fused.nodes[1].parents == (0,)
    assert fused.nodes[1].Q_fwd == other.Q_fwd + 64
    assert fused.nodes[1].attrs["fused_ops"] == ("gemm", "add")
    assert "unit_flops" not in other.attrs
    assert fuse_stage_dag(fused) is fused
    with pytest.raises(ValueError, match="trace_error"):
        compile_microarch(replace(graph, notes={"trace_error": "unsupported operand"}))


def test_training_certificate_uses_the_same_spill_policy_as_solver() -> None:
    pytest.importorskip("z3")
    from proofline.formal_prover import prove_microarch_bound_z3

    gpu: GPU = GPU_PRESETS["h100"]
    graph: ComputeDAG = ComputeDAG("oversize", [_stage(0, "gemm")], param_bytes=40 * 2**30)
    with use_config({"catalogs": {"microarch": {"policy": {"training_spill_transfers": 5}}}}):
        report: dict[str, Any] = prove_microarch_bound_z3(graph, gpu, phase="train_store")
    assert report["dominant_wall"] == "pcie_offload"
    assert report["T_offload_us"] == pytest.approx(
        5 * report["spill_gb"] * 2**30 / (gpu.host_bw_gbs * 1e9) * 1e6
    )
    assert report["proven"]


@pytest.mark.parametrize(
    "override",
    [
        {"tile_side_max": 4},
        {"usable_fraction": 1.1},
        {"kind_mix": {"fft": [0, 0.5, 0.6]}},
        {"training_work": 0},
        {"split_depth": False},
    ],
)
def test_microarch_invalid_policy(override: dict[str, Any]) -> None:
    with (
        pytest.raises(ConfigError, match="microarch"),
        use_config({"catalogs": {"microarch": {"policy": override}}}),
    ):
        compile_microarch(ComputeDAG("empty", []))
