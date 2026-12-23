from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from proofline._native.ptx_program import SiteProgram
from proofline._native.ptx_registers import Induction
from proofline.evidence.ptx.guards import _guard_is_divergent_for_cta_bar
from proofline.evidence.ptx.reader import _decode_ptx_int_literal


@dataclass
class AuditReport:
    """One diagnostic stream per kernel. Deduplicate by witness, not source line."""
    kernel_name: str
    solver: str
    findings: list[dict[str, Any]] = field(default_factory=list)
    complete: bool = True
    budget_exhausted: bool = False
    _seen: set[tuple[str, int, str]] = field(default_factory=set)

    def add(
        self,
        code: str,
        category: str,
        severity: str,
        line: int,
        message: str,
        *,
        instr_idx: int = -1,
        detail_key: str = "",
        counterexample: dict[str, Any] | None = None,
        reference: str = "arXiv:2612.05654",
    ) -> None:
        key = (code, instr_idx, detail_key)
        if key in self._seen:
            return
        self._seen.add(key)
        self.findings.append({
            "code": code,
            "category": category,
            "severity": severity,
            "kernel": self.kernel_name,
            "line": int(line),
            "instr_idx": int(instr_idx),
            "message": message,
            "counterexample": counterexample,
            "reference": reference,
        })


@dataclass(frozen=True)
class AuditContext:
    """Facts shared by verification passes. Passes append to one ordered report."""
    report: AuditReport
    kernel: dict[str, Any]
    known_shared: set[str]
    reach_insns: list[dict[str, Any]]
    ins_env_in: dict[int, dict[str, dict[str, Any]]]
    eff_guards_by_idx: dict[int, list[dict[str, Any]]]
    wait_spin_waits: set[int]
    outgoing_constants: list[dict[str, int]]
    inductions: list[Induction | None]

    @property
    def program(self) -> SiteProgram:
        return self.kernel["cfg"]["_program"]

    def barrier_count(self, ins: dict[str, Any]) -> int | None:
        if ins["family"] not in ("bar_sync", "bar_arrive") or len(ins["operands"]) < 2:
            return None
        ec = _decode_ptx_int_literal(ins["operands"][1])
        if ec is None:
            ec = self.ins_env_in.get(ins["idx"], {}).get(ins["operands"][1].strip(), {}).get("const_int")
        return ec

    def is_full_barrier(self, ins: dict[str, Any]) -> bool:
        if ins["family"] != "bar_sync":
            return False
        if ins["pred"] is not None:
            return False
        eff_g = self.eff_guards_by_idx.get(ins["idx"], [])
        is_r, rk, _ = _guard_is_divergent_for_cta_bar(eff_g)
        if is_r and not (rk == "warp_subset" and len(ins["operands"]) < 2):
            return False
        if len(ins["operands"]) >= 2:
            ec = self.barrier_count(ins)
            reqntid: int | None = self.kernel.get("reqntid")
            # Partial or unproved barrier (`bar.sync 0, 32` or `.maxntid` without `.reqntid`) does NOT synchronize full CTA! (#73 #14)
            if ec is None or reqntid is None or ec < reqntid:
                return False
        return True
