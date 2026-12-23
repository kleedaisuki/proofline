"""Translate live gradient demand and stable storage identities into a primal plan."""

from __future__ import annotations

from typing import Any

from proofline._native import primals as native
from proofline._native import replay as planner
from proofline.compiler.fusion.contracts import _fmt_mb, _fmt_shape
from proofline.compiler.fusion.passes import (
    BackwardProblem,
    ForwardTotals,
    Liveness,
    Primals,
    Replay,
    Resources,
    Retention,
)
from proofline.compiler.fusion.rematerialization import bind_retention, retention_budget
from proofline.compiler.fusion.replay import bind_replay
from proofline.compiler.fusion.roles import _IMPURE_OPS


def plan_activations(
    problem: BackwardProblem,
    resources: Resources,
    live: Liveness,
) -> tuple[Primals, Retention, Replay, ForwardTotals]:
    ext_ids: dict[tuple[Any, ...], str] = {}
    buffer_ids: dict[tuple[Any, ...], str] = {}

    def external_id(ext: dict[str, Any]) -> str:
        key: tuple[Any, ...] = (
            ext.get("root_id"),
            ext.get("byte_range"),
            ext.get("view_sig"),
        )
        if key not in ext_ids:
            ext_ids[key] = f"x{len(ext_ids)}" if ext_ids else "x"
        return ext_ids[key]

    def external(ext: dict[str, Any]) -> native.External:
        root: int | None = ext.get("root_id")
        shape: tuple[int, ...] = tuple(ext.get("shape") or ())
        width: float = float(ext.get("bytes", 0.0))
        if ext.get("is_buffer"):
            tid: str = buffer_ids.setdefault((root, shape), f"buf{len(buffer_ids)}")
            label: str = f"buf_replay {_fmt_shape(shape)} ({_fmt_mb(width)})"
            return tid, root, True, shape, width, label
        return external_id(ext), root, False, shape, width, ""

    kernels: list[native.Kernel] = []
    for i, contract in enumerate(problem.contracts):
        meta: dict[str, Any] = problem.fwd_meta_list[i]
        # Forward kernel order defines user-visible input names; by_id can have
        # a different order after hoisting, fusion and split-KV lowering.
        for node in meta["knodes"]:
            for ext in node.attrs.get("external_inputs") or ():
                if not ext.get("is_buffer"):
                    external_id(ext)
        kernels.append(
            (
                contract.kernel_id,
                meta["g_kind"],
                contract.W_GFLOP * 1e9,
                [n.id for n in meta["knodes"]],
                [n.id for n in live.live_knodes_of[i]],
                live.dx_kid_of[i] or "",
                live.dw_kid_of[i] or "",
                live.prep_kid_of[i] or "",
                meta.get("meta") or {},
                any("LSE" in str(label) for label in contract.outputs),
            )
        )

    rows: list[native.Operation] = [
        (
            node,
            problem.node_to_out_kidx.get(node.id),
            node.id in live.externalized_pids,
            node.id in problem.eval_inv_ids,
            live.node_live_dx(node),
            live.node_live_dw(node),
            node.name.lower() in _IMPURE_OPS,
            [external(ext) for ext in node.attrs.get("external_inputs") or ()],
        )
        for node in problem.by_id.values()
    ]
    result: planner.ActivationPlan = planner.plan_activations(
        rows,
        kernels,
        [
            (c.hbm_bytes_fused, c.hbm_bytes_unfused, c.T_fused_us, c.T_unfused_us)
            for c in problem.contracts
        ],
        retention_budget(problem, resources),
        resources.tau_g,
        problem.max_regs_per_thread,
        sum(problem.by_id[i].Q_fwd for i in problem.eval_inv_ids),
    )
    plan: native.PrimalPlan = result.primals

    labels: dict[str, list[str]] = {}
    read_bytes: dict[str, float] = {}
    writes: dict[int, list[tuple[str, float]]] = {}
    for cid, tag, shape, nb in plan.reads:
        labels.setdefault(cid, []).append(f"{tag} {_fmt_shape(shape)} ({_fmt_mb(nb)})")
        read_bytes[cid] = read_bytes.get(cid, 0.0) + nb
    for fk, kind, shape, nb in plan.writes:
        label: str = (
            "PhiloxRNG [2] int64 (16 B)"
            if kind == "PhiloxRNG"
            else f"LSE {_fmt_shape(shape)} fp32 ({_fmt_mb(nb)})"
        )
        writes.setdefault(fk, []).append((label, nb))

    primals: Primals = Primals(
        get_ext_tid=external_id,
        bwd_buf_input_labels=labels,
        bwd_buf_read_bytes=read_bytes,
        fwd_extra_writes=writes,
    )
    retention: Retention = bind_retention(result, primals, problem.memory_budget_mb)
    replay: Replay
    totals: ForwardTotals
    replay, totals = bind_replay(result.replay, problem, resources, primals)
    return primals, retention, replay, totals
