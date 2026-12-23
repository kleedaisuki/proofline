"""Executable contracts across graph lowering, native queries and trace consumers."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from proofline.devices import GPU, GPU_PRESETS

from proofline.config import use_config
from proofline.graph.analytical import dag_from_op
from proofline.graph.bounds import CompiledDAG, compile_dag, evaluate_dag_bounds
from proofline.graph.ir import ComputeDAG, OpNode
from proofline.graph.phase import Phase
from proofline.graph.trace import CompleteTrace, IncompleteTraceError, PartialTrace


def _step(identity: int, parents: tuple[int, ...], fwd: float, bwd: float) -> OpNode:
    return OpNode(
        identity,
        "step",
        "compute",
        0,
        0,
        0,
        0,
        0,
        0,
        tau_fwd=fwd,
        tau_bwd=bwd,
        parents=parents,
    )


def test_critical_chains_are_independent_of_order_and_can_differ_across_phases() -> None:
    pytest.importorskip("z3")
    from proofline.formal_prover import prove_lower_bound_z3

    # Forward and reverse limiting chains are on different branches.
    dag: ComputeDAG = ComputeDAG(
        "diamond",
        [
            _step(70, (20, 40), 1, 1),
            _step(40, (10,), 2, 8),
            _step(20, (10,), 5, 1),
            _step(10, (), 1, 1),
        ],
    )
    device: GPU = GPU_PRESETS["h100"]
    plan: CompiledDAG = compile_dag(dag)
    for phase, steps in [("forward", 7), ("fwd", 7), ("train", 17), ("train_remat", 17)]:
        expected: float = steps * device.tau_graph * 1e6
        report: dict[str, Any] = plan.evaluate(device, phase)
        assert report["S_crit_tot"] == steps
        assert report["T_abs_floor_us"] == pytest.approx(expected)
        cert: dict[str, Any] = prove_lower_bound_z3(dag, device, phase)
        assert cert["phase"] == report["phase"] == Phase.parse(phase).value
        assert cert["T_abs_floor_us"] == pytest.approx(expected)
        assert cert["proven"]
    with pytest.raises(ValueError, match="phase"):
        plan.evaluate(device, "forwad")


def test_compiled_plan_freezes_numeric_facts_across_device_sweeps() -> None:
    dag: ComputeDAG = dag_from_op("gemm", M=512, K=256, N=4096, input_requires_grad=False)
    plan: CompiledDAG = compile_dag(dag)
    devices: list[GPU] = [GPU_PRESETS[key] for key in ("h100", "v100", "h100", "rtx5090_measured")]
    expected: list[dict[str, Any]] = [evaluate_dag_bounds(dag, d, "forward") for d in devices]
    dag.nodes.clear()
    assert plan.sweep([], "forward") == []
    assert plan.sweep(devices, "fwd") == expected
    with ThreadPoolExecutor(max_workers=2) as pool:
        results: list[list[dict[str, Any]]] = list(
            pool.map(lambda p: plan.sweep(devices, p), ("fwd", "forward"))
        )
    assert results == [expected, expected]
    assert plan.estimate(devices[0], Phase.FORWARD).work == 2 * 512 * 256 * 4096


def test_operator_language_instantiates_custom_and_inherited_stages() -> None:
    config: dict[str, Any] = {
        "catalogs": {
            "graph_ops": {
                "pipeline": {
                    "parameters": {"repeats": 3, "rows": 15, "cols": 32},
                    "let": {
                        "output_bytes": "input_bytes",
                        "input_bytes": "rows * cols * element_bytes",
                    },
                    "stages": [
                        {
                            "kind": "filter",
                            "repeat": "repeats",
                            "W_fwd": "rows * cols * (1+i)",
                            "Q_fwd": "input_bytes + output_bytes",
                            "W_bwd_dx": "2 * W_fwd",
                        }
                    ],
                },
                "longer": {"extends": "pipeline", "parameters": {"repeats": 4}},
            }
        }
    }
    with use_config(config):
        long: ComputeDAG = dag_from_op("longer", dtype="fp32", rows=7)
        short: ComputeDAG = dag_from_op("pipeline", dtype="fp32", rows=7)
    assert len(long.nodes) == 4 and len(short.nodes) == 3
    assert long.input_bytes == long.output_bytes == 7 * 32 * 4
    assert long.nodes[2].parents == (1,)
    assert compile_dag(long).estimate(GPU_PRESETS["h100"]).work == 7 * 32 * 10 * 3
    with pytest.raises(ValueError, match="Unsupported"):
        dag_from_op("longer")


def test_trace_prefix_stays_diagnostic_and_complete_graph_is_reusable() -> None:
    import torch
    from proofline.autodiff_bounds import trace_torch_module
    from proofline.meter import report_from_dag

    class Branch(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y: torch.Tensor = x.relu()
            if y.sum().item() > 0:
                raise RuntimeError("unsupported path")
            return y @ y.T

    gpu: GPU = GPU_PRESETS["h100"]
    fail = trace_torch_module(Branch(), (128, 128), gpu=gpu)
    assert isinstance(fail, PartialTrace)
    assert "unsupported path" in fail.error and fail.prefix.nodes
    partial: dict[str, Any] = report_from_dag(fail, gpu)
    assert partial["trace_status"] == "partial" and not partial["ok"]
    assert any("Partial trace" in text for text in partial["runtime_caveats"])
    with pytest.raises(IncompleteTraceError, match="unsupported path"):
        compile_dag(fail.prefix)
    with use_config({"defaults": {"trace": {"scalar_default": -1}}}):
        success = trace_torch_module(Branch(), (128, 128), gpu=gpu)
    assert isinstance(success, CompleteTrace)
    assert report_from_dag(success, gpu)["trace_assumptions"]["scalar_default"] == -1
    assert compile_dag(success).estimate(gpu, "fwd").work >= 2 * 128**3


def test_parallel_templates_bypass_zero_repeats_and_preserve_dependencies() -> None:
    config: dict[str, Any] = {
        "parameters": {"repeats": 0},
        "stages": [
            {"kind": "finish", "after": ["branch", "other"], "W_fwd": 0, "Q_fwd": 0},
            {"kind": "start", "W_fwd": 0, "Q_fwd": 0},
            {"kind": "branch", "after": ["start"], "repeat": "repeats", "W_fwd": 0, "Q_fwd": 0},
            {"kind": "other", "W_fwd": 0, "Q_fwd": 0},
        ],
    }
    with use_config({"catalogs": {"graph_ops": {"fork": config}}}):
        skipped: ComputeDAG = dag_from_op("fork")
        repeated: ComputeDAG = dag_from_op("fork", repeats=2)
    assert tuple(skipped.nodes[p].name for p in skipped.nodes[-1].parents) == ("start", "other")
    assert tuple(repeated.nodes[p].name for p in repeated.nodes[-1].parents) == ("branch", "other")
    gpu: GPU = GPU_PRESETS["h100"]
    assert compile_dag(skipped).estimate(gpu, "forward").steps == 2
    assert compile_dag(repeated).estimate(gpu, "forward").steps == 4


def test_configured_convention_applies_to_primal_and_adjoint() -> None:
    import torch

    from proofline import dag_from_torch_module

    model: torch.nn.Module = torch.nn.Linear(8, 8, bias=False)
    config: dict[str, Any] = {"catalogs": {"work_models": {"contraction": {"work": "macs"}}}}
    with use_config(config):
        dag: ComputeDAG = dag_from_torch_module(model, (8, 8), input_requires_grad=True)
    result: dict[str, Any] = compile_dag(dag).evaluate(GPU_PRESETS["h100"])
    assert result["W_fwd_GFLOP"] == 512 / 1e9
    assert result["W_bwd_GFLOP"] == 1024 / 1e9


def test_rate_policy_is_pinned_across_scopes_and_threads() -> None:
    device: GPU = GPU_PRESETS["h100"]
    dag: ComputeDAG = dag_from_op("gemm", M=8192, N=8192, K=8192, gpu=device)
    config: dict[str, Any] = {
        "catalogs": {"formats": {"bf16": {"rates": [{"source": "F", "scale": 0.1}]}}}
    }
    with use_config(config):
        plan: CompiledDAG = compile_dag(dag)
        forward: dict[str, Any] = plan.evaluate(device, "forward")
        canonical: dict[str, Any] = plan.evaluate_canonical(device)
    assert plan.evaluate(device, "forward") == forward
    assert plan.evaluate_canonical(device) == canonical
    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(plan.sweep, [device], "forward").result() == [forward]
    assert compile_dag(dag).estimate(device, "forward").floor == pytest.approx(
        plan.estimate(device, "forward").floor * 0.1
    )


@pytest.mark.parametrize("dtype", ["fp8", "w4a16", "w4a8", "tf32", "nvfp4"])
def test_certificate_and_stage_use_requested_storage_not_trace_precision(dtype: str) -> None:
    pytest.importorskip("z3")
    import torch

    from proofline import dag_from_torch_module, prove_lower_bound_z3, report_from_dag

    model: torch.nn.Module = torch.nn.Linear(4096, 4096, bias=False, device="meta")
    device: GPU = GPU_PRESETS["h100"]
    dag: ComputeDAG = dag_from_torch_module(model, (1, 4096), dtype=dtype, gpu=device)
    estimated: dict[str, Any] = report_from_dag(dag, device)
    certificate: dict[str, Any] = prove_lower_bound_z3(dag, device, phase="forward")
    assert certificate["proven"]
    assert certificate["dtype"] == estimated["dtype"] == dtype
    assert certificate["trace_dtype"] == estimated["trace_dtype"]
    assert certificate["Q_min_io_MB"] == pytest.approx(estimated["Q_min_io_MB"])
    assert certificate["T_abs_floor_us"] == pytest.approx(estimated["T_abs_floor_fwd_us"])


def test_unregistered_graph_format_reports_its_source() -> None:
    config: dict[str, Any] = {
        "catalogs": {"graph_ops": {"bad": {"extends": "gemm", "dtype": "bff16"}}}
    }
    with use_config(config), pytest.raises(ValueError, match=r"graph_ops.bad.*bff16"):
        dag_from_op("bad")
    with pytest.raises(ValueError, match="bff16"):
        dag_from_op("gemm", dtype="bff16")


@pytest.mark.parametrize("key", ["nsi", "nsi_complex", "mg_nsi", "recurrent_wm", "sdpa", "gemm"])
def test_catalog_graph_costs_replay_both_training_choices(key: str) -> None:
    plan: CompiledDAG = compile_dag(dag_from_op(key))
    gpu: GPU = GPU_PRESETS["h100"]
    assert plan.estimate(gpu, Phase.FORWARD).floor <= plan.estimate(gpu, Phase.TRAIN_STORE).floor
    assert plan.estimate(gpu, Phase.TRAIN_REMAT).work >= plan.estimate(gpu, Phase.TRAIN_STORE).work
