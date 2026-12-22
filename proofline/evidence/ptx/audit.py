from __future__ import annotations

from typing import Any

from proofline.evidence.ptx.addresses import check_addresses
from proofline.evidence.ptx.audit_context import AuditContext, AuditReport
from proofline.evidence.ptx.barriers import check_barriers
from proofline.evidence.ptx.dataflow import RegisterTrace, reaching_definitions
from proofline.evidence.ptx.elections import check_elections
from proofline.evidence.ptx.float_values import check_float_values
from proofline.evidence.ptx.guards import (
    _compute_versioned_bb_guards,
    _effective_guards_for_ins,
)
from proofline.evidence.ptx.output_error import check_output_error
from proofline.evidence.ptx.shared_memory import check_shared_memory
from proofline.evidence.ptx.synchronization import check_synchronization
from proofline.evidence.ptx.transactions import check_transactions
from proofline.evidence.ptx.witnesses import _try_import_z3


def _analyze_ptx_kernel(
    kernel: dict[str, Any],
    shared_globals: list[dict[str, Any]],
    *,
    arch: str,
    spec_tol: dict[str, Any] | None,
    max_dim: int,
    use_z3: bool,
    input_bound: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    """Run all 4 TensorLean-inspired verification pillars on one parsed PTX kernel."""
    kname = kernel["name"]
    insns: list[dict[str, Any]] = kernel["instructions"]
    cfg = kernel["cfg"]
    blocks = cfg["blocks"]
    reachable: set[int] = cfg["reachable"]
    ins_to_bb: dict[int, int] = cfg.get("ins_to_bb", {})
    loops: list[dict[str, Any]] = cfg["loops"]
    maxntid: int | None = kernel.get("maxntid")
    launch_dims: tuple[int, int, int] | None = kernel.get("launch_dims")

    known_shared: set[str] = {s["name"] for s in shared_globals} | {s["name"] for s in kernel["local_shared"]}

    solver_used = "z3" if (use_z3 and _try_import_z3() is not None) else "static_fallback"
    report: AuditReport = AuditReport(kname, solver_used)
    # Report unresolved indirect branches and opaque/external function calls (PTX-02, PTX-17, PTX-23)
    for ub in cfg.get("unresolved_branches", []):
        report.complete = False
        report.add(
            ub["code"], "cfg_completeness", "medium", ub["line"], ub["message"],
            instr_idx=int(ub.get("instr_idx", -1)), detail_key=ub["message"], reference="PTX ISA .branchtargets",
        )
    for oc_i, oc in enumerate(kernel.get("opaque_calls", [])):
        report.complete = False
        oc_idx = int(oc.get("idx", -1))
        report.add(
            "PTX-OPAQUE-CALL", "cfg_completeness", "medium", oc["line"],
            f"Unresolved or recursive call to '{oc['callee']}' ({oc['reason']}); callee effects are not modeled.",
            instr_idx=oc_idx, detail_key=f"{oc['callee']}:{oc['line']}:{oc_idx if oc_idx >= 0 else oc_i}", reference="PTX-02",
        )

    if not insns or not blocks:
        return (
            {
                "name": kname,
                "line": kernel["line"],
                "maxntid": maxntid,
                "n_instructions": 0,
                "n_blocks": 0,
                "n_loops": 0,
                "analysis_complete": report.complete,
                "budget_exhausted": report.budget_exhausted,
                "hb_graph": {"nodes": 0, "po_edges": 0, "hb_edges": 0, "acyclic": True, "node_ranks": {}},
                "exempted_unordered_patterns": [],
                "loop_invariants": [],
                "fp_error_bound": None,
            },
            report.findings,
            solver_used,
        )

    # 1. Per-instruction forward reaching definitions & versioned CFG guards
    definitions: RegisterTrace = reaching_definitions(
        cfg, known_shared, maxntid=maxntid, launch_dims=launch_dims
    )
    ins_env_in: dict[int, dict[str, dict[str, Any]]] = definitions.inputs
    if not definitions.converged:
        report.complete = False
        report.budget_exhausted = True
        report.add(
            "PTX-ANALYSIS-INCOMPLETE", "budget_exhausted", "medium", kernel["line"],
            "Reaching-definition worklist did not converge within step budget; kernel cannot be certified clean.",
            instr_idx=-1, detail_key="reaching_env",
        )
    bb_guards = _compute_versioned_bb_guards(cfg, ins_env_in)

    # Identify blocking wait-spin instructions & spin-loop blocks (BOTH `mbarrier.try_wait` and `mbarrier.test_wait`! PTX-16)
    wait_spin_waits: set[int] = set()
    wait_spin_bbs: set[int] = set()
    for lp in loops:
        if lp.get("is_wait_spin"):
            for bid in lp["blocks"]:
                wait_spin_bbs.add(bid)
                for ins in blocks[bid]["insns"]:
                    if ins["family"] in ("mbar_try_wait", "mbar_test_wait"):
                        wait_spin_waits.add(ins["idx"])

    # Drop unanimous wait-spin exit edges from `bb_guards`: every thread entering a blocking wait-spin exits when ready!
    if wait_spin_bbs:
        for b_k in list(bb_guards.keys()):
            bb_guards[b_k] = [
                g for g in bb_guards[b_k]
                if not (g.get("branch_bb") in wait_spin_bbs and g.get("target_bb") not in wait_spin_bbs)
            ]

    # Precompute effective guards per reachable instruction
    reach_insns: list[dict[str, Any]] = [
        ins for ins in insns if ins_to_bb.get(ins["idx"]) in reachable
    ]
    eff_guards_by_idx: dict[int, list[dict[str, Any]]] = {}
    for ins in reach_insns:
        bid = ins_to_bb[ins["idx"]]
        eff_guards_by_idx[ins["idx"]] = _effective_guards_for_ins(ins, bid, bb_guards, ins_env_in.get(ins["idx"], {}))

    ctx: AuditContext = AuditContext(
        report, kernel, known_shared, reach_insns, ins_env_in,
        eff_guards_by_idx, wait_spin_waits, definitions.outgoing_constants, definitions.inductions,
    )
    check_synchronization(ctx)
    check_barriers(ctx)
    exemptions: list[dict[str, Any]] = check_shared_memory(ctx)
    check_elections(ctx)
    hb_graph: dict[str, Any] = check_transactions(ctx)
    check_float_values(ctx)
    invariants: list[dict[str, Any]] = check_addresses(ctx, max_dim=max_dim, use_z3=use_z3)
    bounds: dict[str, Any] | None = check_output_error(ctx, spec_tol=spec_tol, input_bound=input_bound)

    kernel_summary = {
        "name": kname,
        "line": kernel["line"],
        "maxntid": maxntid,
        "n_instructions": len(insns),
        "n_blocks": len(blocks),
        "n_loops": len(loops),
        "analysis_complete": report.complete,
        "budget_exhausted": report.budget_exhausted,
        "hb_graph": hb_graph,
        "exempted_unordered_patterns": exemptions,
        "loop_invariants": invariants,
        "fp_error_bound": bounds,
    }
    return kernel_summary, report.findings, report.solver
