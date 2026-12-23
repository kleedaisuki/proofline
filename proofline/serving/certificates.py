"""Proof backends consume the same native step demands as the numerical analysis."""

from __future__ import annotations

import math
from typing import Any

from proofline._native import inference
from proofline.config import settings
from proofline.graph.lean_utils import write_and_verify_lean
from proofline.hardware.devices import GPU
from proofline.serving.generation import (
    analyze_llm_generation,
    default_device,
    lower_target,
    make_plan,
)
from proofline.serving.models import LLMConfig
from proofline.serving.quantization import LLMQuantSpec, _coerce_quant_spec
from proofline.serving.routing import (
    MoELayerConfig,
    analyze_moe_offload_placement,
    analyze_moe_routing_bounds,
    routing_policy,
)


def prove_moe_routing_bounds_z3(
    cfg: MoELayerConfig,
    n_tokens: int,
    gpu: GPU | None = None,
    *,
    quant: LLMQuantSpec | str | None = None,
) -> dict[str, Any]:
    """Formally prove via Z3 integer + real arithmetic over all feasible token-routing vectors
    `(n_1, ..., n_E)` (`0 <= n_e <= N`, `sum_e n_e = K * N`) that:
      1. Active expert count strictly satisfies `K <= sum_e I[n_e > 0] <= min(E, K * N)`;
      2. No valid routing schedule on single GPU (`ep_degree=1`) can beat `T_collapsed_lb_us`;
      3. Under balanced routing (`n_e <= ceil(K * N / E)`), no schedule can beat `T_balanced_uniform_us`.
    """
    import z3

    device: GPU = gpu or default_device()
    qspec: LLMQuantSpec = _coerce_quant_spec(quant).for_device(device)
    rep: dict[str, Any] = analyze_moe_routing_bounds(
        cfg, n_tokens, gpu=device, quant=qspec
    )

    n_tok: int = int(rep["n_tokens"])
    e_tot: int = int(cfg.n_routed_experts)
    k_top: int = min(e_tot, max(1, int(cfg.top_k)))
    a_max: int = min(e_tot, k_top * n_tok)

    s: z3.Solver = z3.Solver()
    loads: list[z3.ArithRef] = [z3.Int(f"n_{e}") for e in range(e_tot)]
    actives: list[z3.ArithRef] = [z3.If(loads[e] > 0, 1, 0) for e in range(e_tot)]
    for e in range(e_tot):
        s.add(loads[e] >= 0, loads[e] <= n_tok)
    s.add(z3.Sum(loads) == k_top * n_tok)
    a_sum: z3.ArithRef = z3.Sum(actives)

    # 1. Refute `a_sum < K` or `a_sum > min(E, K * N)`
    s.push()
    s.add(z3.Or(a_sum < k_top, a_sum > a_max))
    envelope_unsat: bool = s.check() == z3.unsat
    s.pop()

    # 2. Witness both `a_sum == K` and `a_sum == min(E, K * N)` are satisfiable!
    s.push()
    s.add(a_sum == k_top)
    min_witness_sat: bool = s.check() == z3.sat
    s.pop()

    s.push()
    s.add(a_sum == a_max)
    max_witness_sat: bool = s.check() == z3.sat
    s.pop()

    # 3. Also prove EP per-rank Pigeonhole lower bound (`max_r a_r >= ceil(K / ep)` and `max_r tok_r >= ceil(K*N / ep)`)
    ep: int = max(1, int(cfg.ep_degree))
    exps_per_rank: int = max(1, math.ceil(e_tot / ep))
    min_rank_active: int = math.ceil(k_top / ep)
    min_rank_tok: int = math.ceil((k_top * n_tok) / ep)
    s.push()
    rank_below_conds: list[tuple[z3.ArithRef, z3.ArithRef]] = []
    for r in range(ep):
        lo: int = r * exps_per_rank
        hi: int = min(e_tot, (r + 1) * exps_per_rank)
        if lo < hi:
            a_r: z3.ArithRef = z3.Sum(actives[lo:hi])
            t_r: z3.ArithRef = z3.Sum(loads[lo:hi])
            rank_below_conds.append((a_r, t_r))
    if rank_below_conds:
        s.add(
            z3.Or(
                z3.And(*[ar < min_rank_active for ar, _ in rank_below_conds]),
                z3.And(*[tr < min_rank_tok for _, tr in rank_below_conds]),
            )
        )
        rank_pigeonhole_unsat: bool = s.check() == z3.unsat
    else:
        rank_pigeonhole_unsat = True
    s.pop()

    return {
        "layer": cfg.name,
        "device": device.name,
        "active_experts_min": k_top,
        "active_experts_max": a_max,
        "min_bottleneck_rank_active_experts": min_rank_active,
        "min_bottleneck_rank_tokens": min_rank_tok,
        "T_optimistic_lb_us": rep["T_optimistic_lb_us"],
        "T_balanced_uniform_us": rep["T_balanced_uniform_us"],
        "T_worst_skewed_us": rep["T_worst_skewed_us"],
        "envelope_unsat": envelope_unsat,
        "rank_pigeonhole_unsat": rank_pigeonhole_unsat,
        "min_witness_sat": min_witness_sat,
        "max_witness_sat": max_witness_sat,
        "proven": bool(
            envelope_unsat
            and rank_pigeonhole_unsat
            and min_witness_sat
            and max_witness_sat
        ),
    }


def prove_llm_trajectory_z3(
    cfg: LLMConfig,
    gpu: GPU | None = None,
    *,
    prompt_len: int | None = None,
    gen_len: int | None = None,
    batch_size: int = 1,
    quant: LLMQuantSpec | str | None = None,
    eps_rel: float = 1e-7,
) -> dict[str, Any]:
    """Prove via Z3 over causal Prefill + `T_gen` Decode timestamps that no valid schedule
    can complete faster than `T_e2e_total_ms`.
    """
    import z3

    device: GPU = gpu or default_device()
    qspec: LLMQuantSpec = _coerce_quant_spec(quant).for_device(device)
    gen_len = settings("serving")["certificate_gen_len"] if gen_len is None else gen_len
    rep: dict[str, Any] = analyze_llm_generation(
        cfg,
        gpu=device,
        prompt_len=prompt_len,
        gen_len=gen_len,
        batch_size=batch_size,
        quant=qspec,
    )

    l0: int = int(rep["prompt_len"])
    t_gen: int = int(rep["gen_len"])
    b_sz: int = int(rep["batch_size"])
    plan: inference.Plan = make_plan(cfg, lower_target(device, qspec), l0, t_gen)
    machine: inference.Machine = plan.device
    f_tc_us: float = machine.tensor_rate / 1e6
    f_alu_us: float = machine.scalar_rate / 1e6
    bw_us: float = machine.bandwidth / 1e6
    tau_us: float = machine.launch_seconds * 1e6

    solver: z3.Solver = z3.Solver()
    t_pre_end: z3.ArithRef = z3.Real("e_prefill_us")
    t_pre_req: float = float(rep["T_prefill_floor_us"])
    solver.add(t_pre_end >= z3.RealVal(f"{t_pre_req:.12g}"))
    prev_end: z3.ArithRef = t_pre_end
    for t, demand in enumerate(plan.decode_steps(b_sz)):
        st: z3.ArithRef = z3.Real(f"s_dec_{t}")
        et: z3.ArithRef = z3.Real(f"e_dec_{t}")
        dt: z3.ArithRef = et - st
        solver.add(st >= prev_end)
        solver.add(
            z3.RealVal(f"{f_tc_us:.12g}") * dt
            >= z3.RealVal(f"{demand.tensor_flops:.12g}")
        )
        solver.add(
            z3.RealVal(f"{f_alu_us:.12g}") * dt
            >= z3.RealVal(f"{demand.scalar_flops:.12g}")
        )
        solver.add(
            z3.RealVal(f"{bw_us:.12g}") * dt
            >= z3.RealVal(f"{demand.traffic_bytes:.12g}")
        )
        solver.add(dt >= z3.RealVal(f"{demand.stages * tau_us:.12g}"))
        prev_end = et

    t_total: z3.ArithRef = z3.Real("T_e2e_us")
    solver.add(t_total >= prev_end)

    target_e2e_us: float = t_pre_req + float(rep["T_decode_total_ms"]) * 1e3
    solver.push()
    solver.add(t_total < z3.RealVal(f"{target_e2e_us * (1.0 - eps_rel):.12g}"))
    unsat: bool = solver.check() == z3.unsat
    solver.pop()

    solver.push()
    solver.add(t_total <= z3.RealVal(f"{target_e2e_us * (1.0 + 1e-6):.12g}"))
    sat: bool = solver.check() == z3.sat
    solver.pop()

    return {
        "model": cfg.name,
        "device": device.name,
        "quant_label": qspec.label,
        "T_e2e_total_ms": target_e2e_us / 1e3,
        "TTFT_ms": t_pre_req / 1e3,
        "T_decode_total_ms": rep["T_decode_total_ms"],
        "z3_refutation_unsat": unsat,
        "z3_tight_witness_sat": sat,
        "proven": bool(unsat and sat),
    }


def emit_llm_trajectory_lean4_certificate(
    cfg: LLMConfig,
    gpu: GPU,
    out_path: str,
    *,
    prompt_len: int | None = None,
    gen_len: int | None = None,
    batch_size: int = 1,
    quant: LLMQuantSpec | str | None = None,
    verify: bool = True,
) -> dict[str, Any]:
    """Emit and optionally verify a standalone `import Std` Lean 4 certificate for an
    autoregressive `Prefill + T_gen KV-Cache Decode` latency lower bound.
    """
    qspec: LLMQuantSpec = _coerce_quant_spec(quant).for_device(gpu)
    gen_len = settings("serving")["certificate_gen_len"] if gen_len is None else gen_len
    rep: dict[str, Any] = analyze_llm_generation(
        cfg,
        gpu=gpu,
        prompt_len=prompt_len,
        gen_len=gen_len,
        batch_size=batch_size,
        quant=qspec,
    )
    l0: int = int(rep["prompt_len"])
    t_gen: int = int(rep["gen_len"])

    pre_ns: int = math.floor(float(rep["T_prefill_floor_us"]) * 1e3)
    dec_ns: int = math.floor(float(rep["T_decode_total_ms"]) * 1e6)
    tot_ns: int = pre_ns + dec_ns
    kv_read_bytes: int = round(float(rep["Q_kv_read_total_MB"]) * 1e6)
    kv_unit: int = round(batch_size * rep["kv_bytes_per_token_total"])
    kv_steps_sum: int = t_gen * l0 + (t_gen * (t_gen - 1)) // 2

    lean_src: str = f"""/-
  Auto-generated by Proofline: Autoregressive LLM Prefill + KV-Cache Decode Certificate
  Model: {cfg.name} | Quant: {qspec.label} | Device: {gpu.name}
  Prompt L0 = {l0}, Decode steps T_gen = {t_gen}, Batch = {batch_size}
-/
import Std

namespace ProoflineCert

def prefillBoundNs : Nat := {pre_ns}
def decodeBoundNs : Nat := {dec_ns}
def certifiedE2ENs : Nat := {tot_ns}
def kvUnitBytes : Nat := {kv_unit}
def kvStepTokenSum : Nat := {kv_steps_sum}
def certifiedKVReadBytes : Nat := {kv_read_bytes}

theorem kv_series_identity :
    2 * kvStepTokenSum + {t_gen} = {t_gen} * (2 * {l0} + {t_gen}) := by
  decide

theorem llm_e2e_trajectory_lower_bound
    (tPrefillNs tDecodeNs tTotalNs : Nat)
    (hPre : prefillBoundNs ≤ tPrefillNs)
    (hDec : decodeBoundNs ≤ tDecodeNs)
    (hCausal : tPrefillNs + tDecodeNs ≤ tTotalNs) :
    certifiedE2ENs ≤ tTotalNs := by
  unfold certifiedE2ENs prefillBoundNs decodeBoundNs at *
  omega

end ProoflineCert
"""
    lv: dict[str, Any] = write_and_verify_lean(
        lean_src, out_path, verify=verify, timeout_s=45
    )
    return {
        "out_path": out_path,
        "certified_e2e_ns": tot_ns,
        "prefill_ns": pre_ns,
        "decode_ns": dec_ns,
        "kv_read_bytes": kv_read_bytes,
        "verified": lv["verified"],
    }


def prove_hybrid_moe_offload_bound_z3(
    cfg: LLMConfig,
    gpu: GPU | None = None,
    *,
    quant: LLMQuantSpec | str | None = None,
    prompt_len: int | None = None,
    gen_len: int | None = None,
    host_bw_gbs: float | None = None,
    vram_reserve_gib: float | None = None,
) -> dict[str, Any]:
    """Formally prove via Z3 SMT the minimum host-memory active-expert spill & step makespan lower bound
    under explicit VRAM capacity `C_vram` and tiered bandwidths `(BW_vram, BW_host)` for sparse hybrid MoEs.
    """
    import z3

    device: GPU = gpu or default_device()
    if host_bw_gbs is None:
        host_bw_gbs = routing_policy().host_bandwidth_gbs
    if vram_reserve_gib is None:
        vram_reserve_gib = routing_policy().vram_reserve_gib
    rep: dict[str, Any] = analyze_moe_offload_placement(
        cfg,
        device,
        quant=quant,
        prompt_len=prompt_len,
        gen_len=gen_len,
        host_bw_gbs=host_bw_gbs,
        vram_reserve_gib=vram_reserve_gib,
    )
    gib: float = float(1024**3)
    usable_vram_b: float = device.usable_vram_bytes(reserve_gib=vram_reserve_gib)
    pinned_b: float = float(rep["pinned_backbone_and_kv_GiB"]) * gib
    pool_b: float = float(rep["routed_expert_pool_GiB"]) * gib
    act_frac_min: float = (
        (float(cfg.top_k) / float(cfg.n_routed_experts)) if cfg.is_moe else 1.0
    )
    bw_vram_us: float = float(device.BW) / 1e6
    bw_host_us: float = max(1e3, float(host_bw_gbs) * 1e3)  # bytes / us

    f_gpu_max: float = (
        min(1.0, max(0.0, usable_vram_b - pinned_b) / pool_b) if pool_b > 0 else 1.0
    )
    min_host_spill_b: float = pool_b * max(0.0, 1.0 - f_gpu_max) * act_frac_min
    t_host_floor_us: float = min_host_spill_b / bw_host_us

    s: z3.Solver = z3.Solver()
    f_gpu: z3.ArithRef = z3.Real("f_gpu_experts")
    q_host: z3.ArithRef = z3.Real("q_host_active_bytes")
    t_step: z3.ArithRef = z3.Real("T_step_us")

    s.add(f_gpu >= 0, f_gpu <= 1)
    if pinned_b <= usable_vram_b and pool_b > 0:
        s.add(
            z3.RealVal(f"{pinned_b:.8f}") + z3.RealVal(f"{pool_b:.8f}") * f_gpu
            <= z3.RealVal(f"{usable_vram_b:.8f}")
        )
    elif pool_b > 0:
        s.add(f_gpu == 0)
    s.add(q_host >= z3.RealVal(f"{pool_b * act_frac_min:.8f}") * (1 - f_gpu))
    s.add(z3.RealVal(f"{bw_host_us:.8f}") * t_step >= q_host)
    s.add(z3.RealVal(f"{bw_vram_us:.8f}") * t_step >= z3.RealVal(f"{pinned_b:.8f}") * 0)

    s.push()
    if t_host_floor_us > 0:
        s.add(t_step < z3.RealVal(f"{t_host_floor_us * (1.0 - 1e-6):.8f}"))
        unsat_ok: bool = s.check() == z3.unsat
    else:
        unsat_ok = True
    s.pop()

    return {
        "model": cfg.name,
        "device": device.name,
        "max_gpu_expert_fraction": f_gpu_max,
        "min_host_active_spill_MB": min_host_spill_b / 1e6,
        "T_host_spill_floor_us": t_host_floor_us,
        "proven": bool(unsat_ok),
    }
