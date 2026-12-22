"""Behavior at the resource / planning and resource / performance boundaries."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from proofline import (
    GPU_PRESETS,
    CompiledMicroarch,
    compile_microarch,
    fuse_stage_dag,
    use_config,
)
from proofline._native.profile import ResourceProfile
from proofline.graph.ir import ComputeDAG, OpNode
from proofline.hardware.devices import GPU
from proofline.hardware.profiles import decode_profile


def test_repricing_and_calibration_have_distinct_scopes() -> None:
    h100: GPU = GPU_PRESETS["h100"]
    baseline: ResourceProfile = h100.resource_profile()
    expensive: GPU = replace(h100, hourly_usd=h100.hourly_usd * 2)
    assert expensive.resource_profile().revision() == baseline.revision()
    observed: GPU = decode_profile({"extends": "h100", "BW": h100.BW * 0.6})[0]
    assert observed.resource_profile().source == "profile"
    assert observed.resource_profile().revision() != baseline.revision()
    assert baseline.bandwidth() == h100.BW
    assert baseline.cache_capacity() == h100.sram_bytes
    assert baseline.cache_bandwidth() == (h100.l2_bw_gbs or 0) * 1e9


def test_profile_owns_effective_rates_across_policy_scopes() -> None:
    gpu: GPU = replace(
        GPU_PRESETS["h100"],
        sparse_24_multiplier=2,
        format_rates=(("half", 50.0), ("experimental", 20.0)),
    )
    reference: ResourceProfile = gpu.resource_profile()
    with use_config({"catalogs": {"formats": {"fp16": {"sparse": False}}}}):
        changed: ResourceProfile = gpu.resource_profile()
        assert reference.revision() != changed.revision()
        assert changed.peak_flops("fp16", True) == 50
        assert changed.peak_flops("experimental", True) == 40
        assert reference.peak_flops("fp16", True) == 100
    assert changed.peak_flops("half", True) == 50
    assert gpu.resource_profile() is reference
    assert reference.peak_flops("unknown") == gpu.F


def test_observable_outputs_follow_stage_ownership_and_batch_order() -> None:
    projection: OpNode = OpNode(7, "mm", "gemm", 1e7, 0, 0, 1024, 0, 0)
    activation: OpNode = OpNode(
        11, "relu", "pointwise", 64, 0, 0, 256, 0, 0, parents=(7,)
    )
    outputs: list[dict[str, int | None]] = [
        {"node_id": 11},
        {"node_id": 7},
        {"node_id": None},
    ]
    graph: ComputeDAG = ComputeDAG(
        "projection",
        [projection, activation],
        notes={
            "output_node_ids": [11, 7],
            "diff_output_node_ids": [11],
            "mutated_external_node_ids": [11],
            "model_outputs": outputs,
        },
    )
    fused: ComputeDAG = fuse_stage_dag(graph)
    assert fused.notes["stage_by_raw_id"] == {7: 0, 11: 0}
    assert fused.notes["output_node_ids"] == [0]
    assert fused.notes["diff_output_node_ids"] == [0]
    assert fused.notes["mutated_external_node_ids"] == [0]
    assert [r["node_id"] for r in fused.notes["model_outputs"]] == [0, 0, None]
    assert outputs[0]["node_id"] == 11
    devices: list[GPU] = [GPU_PRESETS[key] for key in ["v100", "h100", "v100"]]
    plan: CompiledMicroarch = compile_microarch(graph)
    rows: list[dict[str, Any]] = plan.sweep(devices, dtype="bf16")
    assert rows == [plan.evaluate(g, dtype="bf16") for g in devices]
    assert [row["effective_tc_dtype"] for row in rows] == ["fp16", "bf16", "fp16"]
    assert plan.sweep([]) == []
