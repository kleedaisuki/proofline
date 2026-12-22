"""Lower exact concurrent-resource bounds to Z3 and Lean, before display rounding."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from proofline._native import training
from proofline.fleet.packing import (
    ConcurrentWorkloadSpec,
    default_device,
    packing_options,
)
from proofline.fleet.packing import evaluate as _evaluate_concurrent
from proofline.fleet.packing import format_bound as _format_concurrent
from proofline.fleet.packing import share_weights as _share_weights
from proofline.fleet.packing import spill_bw_gbs as _spill_bw_gbs
from proofline.graph.lean_utils import safe_lean_ident as _safe_id
from proofline.graph.lean_utils import write_and_verify_lean
from proofline.hardware.devices import GPU


def prove_concurrent_makespan_z3(
    workloads: Sequence[ConcurrentWorkloadSpec],
    gpu: GPU | None = None,
    *,
    mode: str | None = None,
    vram_reserve_gib: float | None = None,
    eps_rel: float = 1e-7,
) -> dict[str, Any]:
    """Formally certify via Z3 SMT that under 5-unit hardware conservation + Pigeonhole VRAM spill,
    no concurrent schedule of `workloads` can finish faster than `T_concurrent_floor_us`.
    """
    import z3

    device = gpu or default_device()
    mode, vram_reserve_gib = packing_options(mode, vram_reserve_gib)
    bound: training.Bound = _evaluate_concurrent(workloads, device, mode, vram_reserve_gib)
    rep: dict[str, Any] = _format_concurrent(bound, workloads, device, mode, vram_reserve_gib)
    t_floor_us: float = max(bound.ceilings) * 1e6
    l2_thrash: bool = bound.evicted
    same_name_fwd: bool = _share_weights(workloads, mode)

    f_tc_us = float(device.peak_flops("bf16")) / 1e6
    f_alu_us = float(device.peak_flops("fp32")) / 1e6
    f_sfu_us = float(device.sfu_flops()) / 1e6
    bw_hbm_us = float(device.BW) / 1e6
    bw_l2_us = max(bw_hbm_us, (float(getattr(device, "l2_bw_gbs", 0.0) or 0.0) * 1e9) / 1e6)
    bw_pcie_us = max(1e3, _spill_bw_gbs(device) * 1e3)
    spill_b = bound.spill

    solver = z3.Solver()
    solver.set(unsat_core=True)
    T_conc = z3.Real("T_conc_us")
    solver.assert_and_track(T_conc >= 0, "non_negative_makespan")

    tc_vars, alu_vars, sfu_vars, hbm_vars, l2_vars, pcie_vars = [], [], [], [], [], []
    for p, w in enumerate(workloads):
        s_p = z3.Real(f"start_job_{p}")
        e_p = z3.Real(f"end_job_{p}")
        solver.assert_and_track(s_p >= 0, f"job_{p}_start_ge0")
        solver.assert_and_track(e_p <= T_conc, f"job_{p}_end_le_T")
        crit_us = bound.ceilings[0] * 1e6 if same_name_fwd else float(w.T_crit_solo_s) * 1e6
        solver.assert_and_track(e_p - s_p >= z3.RealVal(f"{crit_us:.10g}"), f"job_{p}_critical_path")

        wtc = z3.Real(f"wtc_{p}")
        walu = z3.Real(f"walu_{p}")
        wsfu = z3.Real(f"wsfu_{p}")
        qhbm = z3.Real(f"qhbm_{p}")
        ql2 = z3.Real(f"ql2_{p}")
        qpcie = z3.Real(f"qpcie_{p}")

        q_cold = float(w.Q_hbm_cold_bytes)
        if same_name_fwd and p > 0:
            q_cold = max(0.0, q_cold - float(w.Q_shared_weight_bytes))
        req_hbm = q_cold + (float(w.Q_l2_reused_bytes) if l2_thrash else 0.0)
        req_l2 = 0.0 if l2_thrash else float(w.Q_l2_reused_bytes)

        solver.assert_and_track(wtc >= z3.RealVal(f"{float(w.W_tc_flops):.10g}"), f"job_{p}_tc_work")
        solver.assert_and_track(walu >= z3.RealVal(f"{float(w.W_alu_flops):.10g}"), f"job_{p}_alu_work")
        solver.assert_and_track(wsfu >= z3.RealVal(f"{float(w.W_sfu_flops):.10g}"), f"job_{p}_sfu_work")
        solver.assert_and_track(qhbm >= z3.RealVal(f"{req_hbm:.10g}"), f"job_{p}_hbm_bytes")
        solver.assert_and_track(ql2 >= z3.RealVal(f"{req_l2:.10g}"), f"job_{p}_l2_bytes")
        solver.assert_and_track(qpcie >= z3.RealVal(f"{float(w.Q_pcie_bytes):.10g}"), f"job_{p}_pcie_bytes")

        tc_vars.append(wtc)
        alu_vars.append(walu)
        sfu_vars.append(wsfu)
        hbm_vars.append(qhbm)
        l2_vars.append(ql2)
        pcie_vars.append(qpcie)

    solver.assert_and_track(
        z3.Sum(tc_vars) <= z3.RealVal(f"{f_tc_us:.10g}") * T_conc, "shared_tensor_core_ceiling"
    )
    solver.assert_and_track(
        z3.Sum(alu_vars) <= z3.RealVal(f"{f_alu_us:.10g}") * T_conc, "shared_fp32_alu_ceiling"
    )
    solver.assert_and_track(z3.Sum(sfu_vars) <= z3.RealVal(f"{f_sfu_us:.10g}") * T_conc, "shared_sfu_ceiling")
    solver.assert_and_track(
        z3.Sum(hbm_vars) / z3.RealVal(f"{bw_hbm_us:.10g}") + z3.Sum(l2_vars) / z3.RealVal(f"{bw_l2_us:.10g}")
        <= T_conc,
        "shared_hbm_and_l2_bandwidth_ceiling",
    )
    solver.assert_and_track(
        z3.RealVal(f"{spill_b:.10g}") + z3.Sum(pcie_vars) <= z3.RealVal(f"{bw_pcie_us:.10g}") * T_conc,
        "shared_pcie_and_vram_pigeonhole_spill_ceiling",
    )

    solver.push()
    if t_floor_us > 0.0:
        solver.assert_and_track(
            T_conc < z3.RealVal(f"{t_floor_us * (1.0 - eps_rel):.10g}"), "claim_beating_concurrent_floor"
        )
        ref_res = solver.check()
        core = [str(x) for x in solver.unsat_core()] if ref_res == z3.unsat else []
    else:
        ref_res = z3.unsat
        core = ["zero_workload"]
    solver.pop()

    solver.push()
    solver.assert_and_track(
        T_conc <= z3.RealVal(f"{t_floor_us * (1.0 + 1e-5) + 1e-6:.10g}"), "tight_concurrent_witness"
    )
    sat_res = solver.check()
    solver.pop()

    return {
        **rep,
        "z3_refutation_unsat": ref_res == z3.unsat,
        "z3_tight_witness_sat": sat_res == z3.sat,
        "proven": bool(ref_res == z3.unsat and sat_res == z3.sat),
        "unsat_core": core,
    }


def emit_concurrent_lean4_certificate(
    workloads: Sequence[ConcurrentWorkloadSpec],
    gpu: GPU | None = None,
    out_path: str = "ConcurrentCert.lean",
    *,
    mode: str | None = None,
    vram_reserve_gib: float | None = None,
    verify: bool = False,
) -> dict[str, Any]:
    """Emit a standalone Lean 4 (`import Std`) certificate for `P` concurrent workloads."""
    device = gpu or default_device()
    mode, vram_reserve_gib = packing_options(mode, vram_reserve_gib)
    bound: training.Bound = _evaluate_concurrent(workloads, device, mode, vram_reserve_gib)
    rep: dict[str, Any] = _format_concurrent(bound, workloads, device, mode, vram_reserve_gib)
    l2_thrash: bool = bound.evicted
    same_name_fwd: bool = _share_weights(workloads, mode)

    # Conservative directional rounding (ceil rates in units/us, floor compulsory work/bytes & critical ns)
    f_tc_us = max(1, math.ceil(float(device.peak_flops("bf16")) / 1e6))
    f_alu_us = max(1, math.ceil(float(device.peak_flops("fp32")) / 1e6))
    bw_hbm_us = max(1, math.ceil(float(device.BW) / 1e6))
    bw_pcie_us = max(1, math.ceil(max(1e9, _spill_bw_gbs(device) * 1e9) / 1e6))

    w_tc = max(0, math.floor(sum(float(w.W_tc_flops) for w in workloads)))
    w_alu = max(0, math.floor(sum(float(w.W_alu_flops) for w in workloads)))
    q_hbm = 0
    for idx, w in enumerate(workloads):
        qc = float(w.Q_hbm_cold_bytes)
        if same_name_fwd and idx > 0:
            qc = max(0.0, qc - float(w.Q_shared_weight_bytes))
        q_hbm += math.floor(qc + (float(w.Q_l2_reused_bytes) if l2_thrash else 0.0))
    q_pcie = max(
        0,
        math.floor(sum(float(w.Q_pcie_bytes) for w in workloads) + bound.spill),
    )
    crit_ns = max(0, math.floor(bound.ceilings[0] * 1e9))

    t_tc_ns = (1000 * w_tc) // f_tc_us
    t_alu_ns = (1000 * w_alu) // f_alu_us
    t_hbm_ns = (1000 * q_hbm) // bw_hbm_us
    t_pcie_ns = (1000 * q_pcie) // bw_pcie_us
    t_cert_ns = max(crit_ns, t_tc_ns, t_alu_ns, t_hbm_ns, t_pcie_ns)

    ns = _safe_id(f"Concurrent_{device.name}_{len(workloads)}jobs_{mode}")
    lean_src = f"""import Std

/-!
Auto-generated Multi-Workload Concurrent Lower-Bound Certificate (`Proofline`, explicit idealized roofline model).
Device    : {device.name}
Workloads : {len(workloads)} ({mode})
-/

namespace {ns}

def peakTcPerUs   : Nat := {f_tc_us}
def peakAluPerUs  : Nat := {f_alu_us}
def bwHbmPerUs    : Nat := {bw_hbm_us}
def bwPciePerUs   : Nat := {bw_pcie_us}

def totalTcFlops  : Nat := {w_tc}
def totalAluFlops : Nat := {w_alu}
def totalHbmBytes : Nat := {q_hbm}
def totalPcieBytes: Nat := {q_pcie}
def maxCritNs     : Nat := {crit_ns}
def certifiedNs   : Nat := {t_cert_ns}

structure ValidConcurrentSchedule where
  makespanNs : Nat
  crit_ok    : maxCritNs ≤ makespanNs
  tc_ok      : 1000 * totalTcFlops ≤ peakTcPerUs * makespanNs
  alu_ok     : 1000 * totalAluFlops ≤ peakAluPerUs * makespanNs
  hbm_ok     : 1000 * totalHbmBytes ≤ bwHbmPerUs * makespanNs
  pcie_ok    : 1000 * totalPcieBytes ≤ bwPciePerUs * makespanNs

theorem concurrent_makespan_lower_bound (s : ValidConcurrentSchedule) :
    certifiedNs ≤ s.makespanNs := by
  have htc : {t_tc_ns} ≤ s.makespanNs := by
    have h1 : peakTcPerUs * {t_tc_ns} ≤ 1000 * totalTcFlops := by decide
    exact Nat.le_of_mul_le_mul_left (Nat.le_trans h1 s.tc_ok) (by decide : 0 < peakTcPerUs)
  have halu : {t_alu_ns} ≤ s.makespanNs := by
    have h1 : peakAluPerUs * {t_alu_ns} ≤ 1000 * totalAluFlops := by decide
    exact Nat.le_of_mul_le_mul_left (Nat.le_trans h1 s.alu_ok) (by decide : 0 < peakAluPerUs)
  have hhbm : {t_hbm_ns} ≤ s.makespanNs := by
    have h1 : bwHbmPerUs * {t_hbm_ns} ≤ 1000 * totalHbmBytes := by decide
    exact Nat.le_of_mul_le_mul_left (Nat.le_trans h1 s.hbm_ok) (by decide : 0 < bwHbmPerUs)
  have hpcie : {t_pcie_ns} ≤ s.makespanNs := by
    have h1 : bwPciePerUs * {t_pcie_ns} ≤ 1000 * totalPcieBytes := by decide
    exact Nat.le_of_mul_le_mul_left (Nat.le_trans h1 s.pcie_ok) (by decide : 0 < bwPciePerUs)
  have hmax :
      certifiedNs ≤ maxCritNs ∨ certifiedNs ≤ {t_tc_ns} ∨ certifiedNs ≤ {t_alu_ns} ∨
      certifiedNs ≤ {t_hbm_ns} ∨ certifiedNs ≤ {t_pcie_ns} := by decide
  rcases hmax with h | h | h | h | h
  · exact Nat.le_trans h s.crit_ok
  · exact Nat.le_trans h htc
  · exact Nat.le_trans h halu
  · exact Nat.le_trans h hhbm
  · exact Nat.le_trans h hpcie

#print axioms concurrent_makespan_lower_bound

end {ns}
"""
    lv = write_and_verify_lean(lean_src, out_path, verify=verify)
    return {
        "lean_file": out_path,
        "namespace": ns,
        "certified_ns": t_cert_ns,
        "T_concurrent_floor_us": rep["T_concurrent_floor_us"],
        "dominant_shared_bottleneck": rep["dominant_shared_bottleneck"],
        "verified": lv["verified"],
        "exit_code": lv["exit_code"],
        "stdout": lv["stdout"],
    }
