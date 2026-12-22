"""Z3 feasibility in the complete, unrounded schedule domain."""

from __future__ import annotations

import math
from typing import Any

from proofline.hardware.arch_specs import ArchCapability, get_arch_capability
from proofline.hardware.devices import GPU, _dtype_key, dtype_bytes
from proofline.scheduling.defaults import INHERIT, Default, ScheduleDefaults
from proofline.scheduling.gemm_domain import Search, enumerate_gemm
from proofline.scheduling.policies import GemmPolicy, resolve_policy


def prove_schedule_z3(
    m: int | Default = INHERIT,
    n: int | Default = INHERIT,
    k: int | Default = INHERIT,
    device: GPU | str | None = None,
    *,
    batch: int | Default = INHERIT,
    dtype: Any = None,
    policy: str | Default = INHERIT,
    target_us: float | None = None,
    max_regs_per_thread: int | Default = INHERIT,
    min_occupancy_pct: float | Default = INHERIT,
) -> dict[str, Any]:
    """Check GEMM latency feasibility over all hardware-legal points of the policy.

    This certificate minimizes latency and then maximizes occupancy. The report's
    recommendation ranking is independent (e.g. minimum workspace first).

    - Passes the FULL untruncated, unrounded feasible candidate pool to Z3 (never a Top-K shortlist!).
    - Encodes exact rational unrounded latencies (`Fraction`) so display rounding cannot flip SAT/UNSAT.
    - Explicitly handles `z3.unknown` -> `"UNKNOWN"` and empty pool -> `"EMPTY_SEARCH_SPACE"`.
    - Declares explicit scope (`finite_enumerated_gemm_domain`) and cold-cache roofline premises.
    """
    defaults: ScheduleDefaults = ScheduleDefaults()
    options: GemmPolicy = resolve_policy(defaults.policy("gemm", policy), GemmPolicy)
    if min_occupancy_pct is INHERIT:
        min_occupancy_pct = options.proof_min_occupancy_pct
    m_i: int = defaults.count("m", m)
    n_i: int = defaults.count("n", n)
    k_i: int = defaults.count("k", k)
    b_i: int = defaults.count("batch", batch)
    max_regs_i: int = defaults.count("max_regs", max_regs_per_thread, "max_regs_per_thread")
    if target_us is not None:
        if (
            isinstance(target_us, bool)
            or not isinstance(target_us, (int, float))
            or not math.isfinite(float(target_us))
            or float(target_us) < 0.0
        ):
            raise ValueError(f"target_us must be finite and >= 0 or None, got {target_us!r}")
    if (
        isinstance(min_occupancy_pct, bool)
        or not isinstance(min_occupancy_pct, (int, float))
        or not math.isfinite(float(min_occupancy_pct))
        or float(min_occupancy_pct) < 0.0
    ):
        raise ValueError(f"min_occupancy_pct must be finite and >= 0, got {min_occupancy_pct!r}")

    dev: GPU = defaults.device(device)
    dtype = defaults.dtype(dtype)
    cap: ArchCapability = get_arch_capability(dev)
    dk: str = _dtype_key(dtype)
    b_elem: float = float(dtype_bytes(dk))
    w_flops: float = 2.0 * float(b_i * m_i * n_i * k_i)
    q_comp: float = float(b_i) * float(m_i * k_i + k_i * n_i + m_i * n_i) * b_elem
    f_tc: float = max(float(dev.peak_flops(dk)), 1.0)
    bw: float = max(float(dev.BW), 1.0)
    tau_g_us: float = float(dev.tau_graph) * 1e6
    roof_comp_us: float = (w_flops / f_tc) * 1e6
    roof_mem_us: float = (q_comp / bw) * 1e6
    abs_floor_us: float = max(roof_comp_us, roof_mem_us, tau_g_us)

    # Never collapse presentation-equivalent rows before testing a latency threshold.
    domain: Search = enumerate_gemm(
        m_i,
        n_i,
        k_i,
        b_i,
        dk,
        dev,
        max_regs_per_thread=max_regs_i,
        exhaustive_for_proof=True,
        raw_dtype=dtype,
        policy=options,
    )
    cands: list[dict[str, Any]] = domain.rows
    total_attempted: int = domain.attempted
    rej_hist: dict[str, int] = domain.histogram
    assumptions: list[str] = [
        "finite_enumerated_gemm_domain",
        "cold_dram_operands_for_compulsory_io_wall",
        "explicit_idealized_roofline_and_microarch_priors",
    ]

    if not cands:
        return {
            "solver": "domain_check",
            "status": "EMPTY_SEARCH_SPACE",
            "n_domain_candidates": 0,
            "n_domain_attempted": total_attempted,
            "rejection_histogram": rej_hist,
            "abs_roofline_floor_us": round(abs_floor_us, 3),
            "target_us": target_us,
            "witness_schedule": None,
            "witness_est_us": None,
            "witness_est_us_exact": None,
            "unsat_core": [],
            "assumptions": assumptions,
            "evidence": "MODEL_DERIVED",
        }

    try:
        import z3
    except ImportError:
        # Apply the same resource constraints to unsupported-occupancy backends.
        passing: list[dict[str, Any]] = [
            c
            for c in cands
            if c["_raw_occ_pct"] >= float(min_occupancy_pct)
            and c["_raw_smem_kb"] <= cap.max_smem_per_cta_kb
            and c["est_regs_per_thread"] <= min(cap.max_regs_per_thread_hw, max_regs_i)
            and c["_raw_est_us"] >= abs_floor_us
            and (target_us is None or c["_raw_est_us"] <= float(target_us))
        ]
        passing.sort(key=lambda c: (c["_raw_est_us"], -c["_raw_occ_pct"]))
        if passing:
            return {
                "solver": "static_fallback",
                "status": "SAT",
                "optimality_proven_in_domain": True,
                "n_domain_candidates": len(cands),
                "abs_roofline_floor_us": round(abs_floor_us, 3),
                "target_us": target_us,
                "witness_schedule": passing[0]["triton_config"],
                "witness_schedule_kind": passing[0]["schedule_kind"],
                "witness_est_us": passing[0]["est_effective_us"],
                "witness_est_us_exact": passing[0]["_raw_est_us"],
                "unsat_core": [],
                "assumptions": assumptions,
                "evidence": "MODEL_DERIVED",
            }
        diag: list[str] = []
        if target_us is not None:
            if float(target_us) < roof_comp_us:
                diag.append(f"tensor_core_wall({roof_comp_us:.3f}us > target {target_us}us)")
            if float(target_us) < roof_mem_us:
                diag.append(f"hbm_bandwidth_wall({roof_mem_us:.3f}us > target {target_us}us)")
            if float(target_us) < tau_g_us:
                diag.append(f"graph_launch_wall({tau_g_us:.3f}us > target {target_us}us)")
        if not diag:
            diag.append("no_enumerated_candidate_satisfies_joint_occupancy_and_target")
        return {
            "solver": "static_fallback",
            "status": "UNSAT",
            "n_domain_candidates": len(cands),
            "abs_roofline_floor_us": round(abs_floor_us, 3),
            "target_us": target_us,
            "witness_schedule": None,
            "witness_est_us": None,
            "witness_est_us_exact": None,
            "unsat_core": [],
            "diagnostic_reasons": diag,
            "assumptions": assumptions,
            "evidence": "MODEL_DERIVED",
        }

    # Preserve one-ULP differences between the launch floor and requested bound.
    def _q(val: float) -> Any:
        num, den = float(val).as_integer_ratio()
        return z3.Q(num, den)

    s: Any = z3.Solver()
    s.set(unsat_core=True)
    idx: Any = z3.Int("sched_idx")
    t_lat: Any = z3.Real("t_lat_us")
    smem_v: Any = z3.Real("smem_kb")
    regs_v: Any = z3.Int("regs_per_thread")
    occ_v: Any = z3.Real("occupancy_pct")

    constraints: dict[str, Any] = {
        "tensor_core_throughput_wall": t_lat >= _q(roof_comp_us),
        "hbm_bandwidth_wall": t_lat >= _q(roof_mem_us),
        "kernel_launch_wall": t_lat >= _q(tau_g_us),
        f"smem_per_cta_limit_{cap.arch}": smem_v <= _q(cap.max_smem_per_cta_kb),
        "register_file_limit": regs_v <= z3.IntVal(min(cap.max_regs_per_thread_hw, max_regs_i)),
        "min_occupancy_requirement": occ_v >= _q(float(min_occupancy_pct)),
    }
    if target_us is not None:
        constraints["requested_target_latency"] = t_lat <= _q(float(target_us))

    disj: list[Any] = [
        z3.And(
            idx == i,
            t_lat == _q(c["_raw_est_us"]),
            smem_v == _q(c["_raw_smem_kb"]),
            regs_v == z3.IntVal(int(c["est_regs_per_thread"])),
            occ_v == _q(c["_raw_occ_pct"]),
        )
        for i, c in enumerate(cands)
    ]
    constraints["enumerated_tile_schedule_domain"] = z3.Or(*disj)
    for label, expression in constraints.items():
        s.assert_and_track(expression, label)

    res: Any = s.check()
    if res == z3.unknown:
        return {
            "solver": "z3",
            "status": "UNKNOWN",
            "reason": s.reason_unknown(),
            "n_domain_candidates": len(cands),
            "abs_roofline_floor_us": round(abs_floor_us, 3),
            "target_us": target_us,
            "witness_schedule": None,
            "witness_est_us": None,
            "witness_est_us_exact": None,
            "unsat_core": [],
            "assumptions": assumptions,
            "evidence": "MODEL_DERIVED",
        }
    if res == z3.sat:
        opt: Any = z3.Optimize()
        opt.add(*constraints.values())
        opt.minimize(t_lat)
        opt.maximize(occ_v)
        opt_res: Any = opt.check()
        opt_proven: bool = bool(opt_res == z3.sat)
        mdl: Any = opt.model() if opt_proven else s.model()
        chosen_i: int = int(mdl.eval(idx).as_long())
        chosen: dict[str, Any] = cands[chosen_i]
        return {
            "solver": "z3",
            "status": "SAT",
            "optimality_proven_in_domain": opt_proven,
            "n_domain_candidates": len(cands),
            "abs_roofline_floor_us": round(abs_floor_us, 3),
            "target_us": target_us,
            "witness_schedule": chosen["triton_config"],
            "witness_schedule_kind": chosen["schedule_kind"],
            "witness_est_us": chosen["est_effective_us"],
            "witness_est_us_exact": chosen["_raw_est_us"],
            "unsat_core": [],
            "assumptions": assumptions,
            "evidence": "MODEL_DERIVED",
        }

    core_names: list[str] = sorted(str(a) for a in s.unsat_core())
    return {
        "solver": "z3",
        "status": "UNSAT",
        "n_domain_candidates": len(cands),
        "abs_roofline_floor_us": round(abs_floor_us, 3),
        "target_us": target_us,
        "witness_schedule": None,
        "witness_schedule_kind": None,
        "witness_est_us": None,
        "witness_est_us_exact": None,
        "unsat_core": core_names,
        "assumptions": assumptions,
        "evidence": "MODEL_DERIVED",
    }
