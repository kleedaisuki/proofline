"""Bind the native replay schedule to the public forward and backward reports."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from proofline._native import replay
from proofline.compiler.fusion.contracts import KernelContract, _fmt_mb, _fmt_shape
from proofline.compiler.fusion.passes import (
    BackwardProblem,
    ForwardTotals,
    Primals,
    Replay,
    Resources,
)
from proofline.compiler.fusion.policy import fits_l2


def _input(value: replay.Read) -> str:
    return value.tensor if value.buffer else f"{value.tensor} ({_fmt_mb(value.bytes)})"


def _stage(problem: BackwardProblem, stage: replay.Stage, result: Replay) -> None:
    target: str = f"t{stage.output}"
    kid: str = stage.kernel_id
    names: list[str] = [problem.by_id[u].name for u in stage.members]
    shape: str = _fmt_shape(problem.by_id[stage.output].attrs.get("out_shape"))
    labels: list[str] = [_input(item) for item in stage.reads]
    if stage.parameters:
        labels.append(f"W_{stage.source} ({_fmt_mb(stage.parameters)})")
    contract: KernelContract = KernelContract(
        kernel_id=kid,
        title=f"Remat Replay {target} ({' + '.join(dict.fromkeys(names))})",
        backend="cublas" if stage.cublas else "triton_remat",
        op_ids=stage.members,
        op_names=names,
        inputs=labels,
        outputs=[f"{target} {shape} ({_fmt_mb(stage.output_bytes)})"],
        on_the_fly_recompute=[f"{tid}(recompute)" for tid in stage.recomputed],
        tile_config={
            "remat_replay": True,
            "replay_target": target,
            "param_read_bytes": round(stage.parameters),
            "uses_global_atomic_add": False,
        },
        smem_limit_kb=float(problem.device.smem_per_sm_kb),
        est_regs_per_thread=stage.registers,
        est_occupancy_pct=stage.occupancy,
        register_spill_risk="high" if stage.spill else "low",
        hbm_bytes_fused=stage.traffic,
        W_GFLOP=round((stage.tensor_work + stage.alu_work) / 1e9, 4),
        T_fused_us=round(stage.us, 3),
        notes=[
            (
                f"Explicit backward rematerialization replay of {target} ({_fmt_mb(stage.output_bytes)}) "
                f"reading anchors + weights ({_fmt_mb(stage.parameters)}) before downstream consumer(s)."
            )
        ],
        fp_error_bound={
            "status": "unavailable",
            "kind": "remat_replay",
            "dtype": str(problem.dtype),
            "reason": "rematerialization replay step",
        },
    )
    result.replay_kernels_map[kid] = {
        **asdict(contract),
        "pass_type": "backward",
        "bwd_role": "remat",
        "critical_path": stage.critical,
        "overlappable_with": None,
        "fwd_kernel_id": stage.source,
    }
    result.replay_raw_work[kid] = {
        "w_tc": stage.tensor_work,
        "w_alu": stage.alu_work,
        "w_sfu": 0.0,
        "w_tc_unfused": 0.0,
        "w_alu_unfused": 0.0,
        "w_sfu_unfused": 0.0,
        "hbm_fused": stage.traffic,
        "hbm_unfused": 0.0,
        "t_fused_us": stage.us,
        "t_unfused_us": 0.0,
    }


def _edge(edge: replay.Edge, resources: Resources) -> dict[str, Any]:
    return {
        "src_kernel": edge.source,
        "dst_kernel": edge.consumer,
        "tensor_id": edge.tensor,
        "fwd_tensor_id": edge.tensor,
        "shape": edge.shape,
        "bytes": round(edge.bytes),
        "bytes_MB": round(edge.bytes / 1e6, 4),
        "l2_resident": fits_l2(edge.bytes, resources.l2_b),
        "is_skip_bypass": False,
        "fan_in_count": 1,
        "grad_accum_fused": False,
        "saved_hbm_passes": 0,
        "saved_hbm_MB": 0.0,
    }


def bind_replay(
    plan: replay.Plan,
    problem: BackwardProblem,
    resources: Resources,
    primals: Primals,
) -> tuple[Replay, ForwardTotals]:
    for i, (forward, contract) in enumerate(
        zip(plan.forward, problem.contracts, strict=True)
    ):
        for label, _ in primals.fwd_extra_writes.get(i, ()):
            if label not in contract.outputs:
                contract.outputs.append(label)
        contract.hbm_bytes_fused = forward.fused_bytes
        contract.hbm_bytes_unfused = forward.unfused_bytes
        contract.T_fused_us = forward.fused_us
        contract.T_unfused_us = forward.unfused_us

    result: Replay = Replay(
        bwd_recompute_flops={},
        bwd_recompute_labels={},
        bwd_saved_input_labels={},
        bwd_saved_read_bytes={},
        bwd_store_all_read_bytes={},
        replay_edges=[_edge(e, resources) for e in plan.edges],
        replay_kernels_map={},
        replay_raw_work={},
    )
    for stage in plan.stages:
        _stage(problem, stage, result)
    for cid, reader in plan.consumers.items():
        result.bwd_store_all_read_bytes[cid] = reader.store_all_bytes
        if reader.reads:
            result.bwd_saved_read_bytes[cid] = reader.read_bytes
            result.bwd_saved_input_labels[cid] = [_input(item) for item in reader.reads]
        if reader.recomputed:
            result.bwd_recompute_flops[cid] = reader.work
            result.bwd_recompute_labels[cid] = [
                f"{tid}(recompute)" for tid in reader.recomputed
            ]
        if reader.buffers or reader.parameters:
            labels: list[str] = primals.bwd_buf_input_labels.setdefault(cid, [])
            labels.extend(reader.buffers)
            if reader.parameters:
                labels.append(f"W_replay ({_fmt_mb(reader.parameters)})")
            primals.bwd_buf_read_bytes[cid] = (
                primals.bwd_buf_read_bytes.get(cid, 0.0)
                + reader.buffer_bytes
                + reader.parameters
            )
    return result, ForwardTotals(
        tot_hbm_after=plan.fused_bytes,
        tot_hbm_before=plan.unfused_bytes,
        tot_t_after=plan.fused_us,
        tot_t_before=plan.unfused_us,
    )
