"""Present the decisions of one native, anchor-aware activation plan."""

from __future__ import annotations

from typing import Any

from proofline._native import replay
from proofline._native.primals import PrimalCandidate
from proofline._native.retention import (
    Budget,
    Decision,
    Entry,
    Policy,
    Reason,
)
from proofline.compiler.fusion.contracts import _fmt_mb, _fmt_shape
from proofline.compiler.fusion.passes import (
    BackwardProblem,
    Primals,
    Resources,
    Retention,
)

_POLICIES: dict[str, Policy] = {
    "auto": Policy.AUTO,
    "store_all": Policy.STORE_ALL,
    "recompute_cheap": Policy.RECOMPUTE_CHEAP,
}
_DECISIONS: dict[Decision, str] = {
    Decision.SAVE: "save_to_hbm",
    Decision.RECOMPUTE: "recompute_in_bwd",
    Decision.COMPACT: "lse_compact",
}


def _reason(entry: Entry, c: PrimalCandidate, budget_mb: float | None) -> str:
    """The solver keeps quantitative evidence; labels remain a presentation choice."""
    reason: Reason = entry.reason
    if reason == Reason.COMPACT:
        if c.custom_reason == "native_sdpa_lse":
            return f"native SDPA retains compact fp32 LSE ({_fmt_mb(c.bytes)}); S,P recomputed inside SRAM"
        return c.custom_reason or (
            f"compact fp32 LSE ({_fmt_mb(c.bytes)}) replaces O(N^2) attention matrix "
            f"({_fmt_mb(c.score_matrix_bytes)}); S,P recomputed inside SRAM"
        )
    if reason == Reason.MANDATORY:
        return (
            c.custom_reason
            or "mandatory save (model input or non-deterministic/impure producer)"
        )
    if reason == Reason.STORE_ALL:
        return "policy=store_all (retain all backward-needed activations in HBM)"
    if reason == Reason.CHEAP_REMAT:
        return f"policy=recompute_cheap (remat {entry.decision_us:.2f} us vs HBM {_fmt_mb(c.bytes)} {entry.read_write_us:.2f} us)"
    if reason == Reason.HEAVY_SAVE:
        return (
            c.custom_reason
            or f"heavy producer ({c.producer_backend}): keep saved in HBM under recompute_cheap"
        )
    if reason == Reason.AUTO_REMAT:
        return f"auto remat ({entry.decision_us:.2f} us < HBM {entry.read_write_us:.2f} us)"
    if reason == Reason.AUTO_SAVE:
        return (
            c.custom_reason
            or f"auto save (HBM {entry.read_write_us:.2f} us <= remat {entry.decision_us:.2f} us)"
        )
    if reason == Reason.UNECONOMICAL:
        return f"auto save (direct HBM {entry.read_write_us:.2f} us <= anchor+remat {entry.alternative_us:.2f} us)"
    if reason == Reason.IMPURE:
        return "auto save (replay path contains non-recomputable op)"
    if reason == Reason.ANCHOR:
        return f"retained replay anchor for {entry.anchor_for}"
    if reason == Reason.REQUIRED_ANCHOR:
        return f"retained replay anchor required to recompute {entry.anchor_for}"
    if reason == Reason.DEMOTION and budget_mb is not None:
        return (
            f"memory_budget_mb={budget_mb:g} MB demotion "
            f"(remat {entry.decision_us:.2f} us to net-free {_fmt_mb(entry.freed_bytes)})"
        )
    raise ValueError(f"Unknown retention reason: {reason}")


def retention_budget(problem: BackwardProblem, resources: Resources) -> Budget:
    budget_mb: float | None = problem.memory_budget_mb
    return Budget(
        _POLICIES[problem.recompute_policy],
        None if budget_mb is None else float(budget_mb) * 1e6,
        resources.bw,
        resources.f_tc,
        resources.f_alu,
        problem.b_elem,
    )


def bind_retention(
    result: replay.ActivationPlan, primals: Primals, budget_mb: float | None
) -> Retention:
    """Bind the final readers and charges once, after native replay scheduling."""
    planned: list[dict[str, Any]] = []
    for entry, usage in zip(
        result.retention.entries, result.replay.entries, strict=True
    ):
        c: PrimalCandidate = entry.candidate
        tensor_id: str = c.tensor_id
        shape: list[int] = c.shape
        amount: int = c.bytes
        if usage.write is not None:
            label: str = f"{tensor_id} {_fmt_shape(shape)} ({_fmt_mb(amount)}) [saved]"
            primals.fwd_extra_writes.setdefault(usage.write, []).append(
                (label, float(amount))
            )
        planned.append(
            {
                "tensor_id": tensor_id,
                "producer_kernel": c.producer_kernel,
                "consumer_bwd_kernels": usage.consumers,
                "shape": shape,
                "bytes": amount,
                "decision": _DECISIONS[entry.decision],
                "hbm_saved_vs_store_all_bytes": entry.saved_bytes,
                "extra_recompute_gflop": round((usage.work or 0.0) / 1e9, 6),
                "reason": _reason(entry, c, budget_mb),
            }
        )
    return Retention(
        memory_budget_exceeded=result.retention.exceeded, planned_entries=planned
    )
