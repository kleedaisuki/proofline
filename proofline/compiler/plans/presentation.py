"""Render optimization plans after revalidating their attached evidence."""

from __future__ import annotations

import math
from typing import Any

from proofline._utils import opt_finite_nonneg as _opt_finite_nonneg
from proofline.compiler.plans.certification import (
    evaluate_megakernel_certification,
)


def _fmt_opt_num(val: Any, fmt: str = ".2f") -> str:
    v = _opt_finite_nonneg(val)
    if v is None:
        return "n/a"
    s = format(v, fmt)
    if v > 0.0:
        try:
            if float(s.strip()) == 0.0:
                width = ""
                for ch in fmt:
                    if ch.isdigit():
                        width += ch
                    else:
                        break
                sci = f"{v:.2e}"
                return format(sci, f">{width}") if width else sci
        except ValueError:
            pass
    return s


def _fmt_signed_opt_num(val: Any, fmt: str = ".1f") -> str:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return "n/a"
    try:
        fv = float(val)
    except OverflowError:
        return "n/a"
    if not math.isfinite(fv):
        return "n/a"
    return format(fv, fmt)


def _revalidate_plan_paired_benchmark(plan_d: dict[str, Any]) -> dict[str, Any] | None:
    """Re-verify attached paired benchmark directly against plan device/dtype/workload before rendering claims."""
    ext = plan_d.get("external_evidence")
    if not isinstance(ext, dict):
        return None
    pb = ext.get("paired_benchmark")
    pbv_claim = ext.get("paired_benchmark_validation")
    if pb is None and pbv_claim is None:
        return None
    if not isinstance(pb, dict):
        return {
            "valid": False,
            "derived_evidence_tier": "UNMEASURED",
            "reason": "missing_or_invalid_paired_benchmark_payload",
        }
    from proofline.experiments.bench import validate_bench_report

    exp_dev = plan_d.get("device") if isinstance(plan_d.get("device"), str) and plan_d["device"].strip() else None
    exp_dt = plan_d.get("dtype") if isinstance(plan_d.get("dtype"), str) and plan_d["dtype"].strip() else None
    has_wl = "workload_identity" in plan_d
    exp_wl = plan_d.get("workload_identity") if has_wl else None
    if has_wl and not isinstance(exp_wl, dict):
        return {
            "valid": False,
            "derived_evidence_tier": "UNMATCHED_WORKLOAD",
            "reason": "invalid_plan_workload_identity",
        }
    b_ok, b_tier, b_reason = validate_bench_report(
        pb,
        expected_device=exp_dev,
        expected_dtype=exp_dt,
        expected_workload=exp_wl,
        require_workload_binding=True,
    )
    derived_t = b_tier if b_ok else ("UNMATCHED_WORKLOAD" if b_tier == "UNMATCHED_WORKLOAD" else "UNMEASURED")
    if not b_ok:
        return {"valid": False, "derived_evidence_tier": derived_t, "reason": b_reason}
    if isinstance(pbv_claim, dict) and pbv_claim.get("valid") is False:
        _rej_tiers = frozenset(
            {
                "UNMEASURED",
                "UNMATCHED_WORKLOAD",
                "MEASURED_PARITY_FAILED",
                "MEASURED_INVALID_TIMING",
                "MEASURED_UNISOLATED_CALLABLE",
                "MEASURED_UNBOUND_WORKLOAD",
            }
        )
        claim_t = str(pbv_claim.get("derived_evidence_tier") or "").strip()
        safe_rej_t = claim_t if claim_t in _rej_tiers else "UNMEASURED"
        return {
            "valid": False,
            "derived_evidence_tier": safe_rej_t,
            "reason": str(pbv_claim.get("reason") or "rejected_by_paired_benchmark_validation"),
        }
    return {"valid": True, "derived_evidence_tier": derived_t, "reason": b_reason}


def format_optimization_plan(plan: dict[str, Any]) -> str:
    """Format an `optimize_module` report into a crisp, layered human-readable CLI plan."""

    def _d(v: Any) -> dict[str, Any]:
        return v if isinstance(v, dict) else {}

    def _l(v: Any) -> list[Any]:
        return v if isinstance(v, list) else (list(v) if isinstance(v, tuple) else [])

    plan_d = _d(plan)
    lines: list[str] = []
    b = _d(plan_d.get("bounds_summary_us"))
    ec = _d(plan_d.get("execution_contract"))
    lines.append("PROOFLINE · Low-Level Optimization Plan")
    lines.append("=" * 68)
    lines.append(
        f"Model: {plan_d.get('model')} | Device: {plan_d.get('device')} ({plan_d.get('arch')}) | "
        f"Dtype: {plan_d.get('dtype')} | Depth: {plan_d.get('depth')} | Phase: {ec.get('phase_scope', 'fwd')}"
    )
    cap_pct = b.get("compiler_captures_headroom_pct")
    cap_pct_s = _fmt_signed_opt_num(cap_pct, ".1f")
    cap_txt = (
        f"compiler captures ~{cap_pct_s}% of headroom"
        if cap_pct_s != "n/a"
        else f"headroom={b.get('headroom_status', 'n/a')}"
    )
    ph_lbl = ec.get("phase_scope", "fwd")
    base_ph_us = b.get("T_baseline_phase_us", b.get("T_eager_us"))
    base_lbl = "baseline_proxy" if b.get("baseline_phase_is_proxy") else "baseline"
    lines.append(
        f"Bounds (us, {ph_lbl}): {base_lbl}={_fmt_opt_num(base_ph_us, '.2f')} | eager_fwd={_fmt_opt_num(b.get('T_eager_fwd_us', b.get('T_eager_us')), '.2f')} | "
        f"canonical={_fmt_opt_num(b.get('T_canonical_stage_us'), '.2f')} | abs_floor={_fmt_opt_num(b.get('T_abs_floor_us'), '.2f')} ({cap_txt})"
    )
    if b.get("inconsistent_bounds"):
        inc_ids = ", ".join(str(x) for x in _l(b.get("inconsistent_plan_ids"))) or "unknown"
        inc_rsn = b.get("inconsistent_bounds_reason")
        if b.get("dag_work_valid") is False or inc_rsn == "invalid_dag_work":
            lines.append(
                f"[WARNING: INVALID DAG WORK] DAG contains invalid/non-finite/negative node work; "
                f"bounds for plan(s) [{inc_ids}] cannot be certified and Pareto rankings/speedups are withheld."
            )
        elif inc_rsn == "upstream_bounds_veto":
            lines.append(
                f"[WARNING: UPSTREAM BOUNDS VETO] Plan(s) [{inc_ids}] were rejected by an upstream bounds flag; "
                "their Pareto rankings and speedups are withheld."
            )
        elif inc_rsn == "blueprint_fwd_below_floor":
            lines.append(
                f"[WARNING: BLUEPRINT FORWARD BOUNDS VIOLATION] Plan(s) [{inc_ids}] have blueprint forward cost below T_abs_floor_fwd_us; "
                "their Pareto rankings and speedups are withheld."
            )
        elif inc_rsn == "mixed_bounds_violations":
            bf_ids = ", ".join(str(x) for x in _l(b.get("below_floor_plan_ids"))) or "none"
            uv_ids = ", ".join(str(x) for x in _l(b.get("upstream_veto_plan_ids"))) or "none"
            lines.append(
                f"[WARNING: INCONSISTENT BOUNDS] Plan(s) [{inc_ids}] failed bounds checks "
                f"(below_floor=[{bf_ids}], upstream_veto=[{uv_ids}]); their Pareto rankings and speedups are withheld."
            )
        else:
            lines.append(
                f"[WARNING: INCONSISTENT BOUNDS] Plan(s) [{inc_ids}] fall below T_abs_floor_us; "
                "their Pareto rankings and speedups are withheld."
            )

    lines.append("\n[01] Counterfactual Plans (Single-Model Effort vs Latency Frontier)")
    pareto_set = {x for x in _l(plan_d.get("pareto_frontier")) if isinstance(x, str)}
    for pl in _l(plan_d.get("counterfactual_plans")):
        if not isinstance(pl, dict):
            continue
        pid_v = pl.get("plan_id")
        bstat = pl.get("activation_budget_status")
        bounds_bad = bool(pl.get("bounds_inconsistent")) or (pl.get("bounds_consistent") is False)
        is_cert_ok = (
            pl.get("feasible") is True
            and not bounds_bad
            and pl.get("certified_feasible") is True
            and pl.get("budget_verified") is not False
            and bstat in (None, "not_applicable", "satisfied")
        )
        star = "*" if (is_cert_ok and isinstance(pid_v, str) and pid_v in pareto_set) else " "
        feas = (
            " [INFEASIBLE]"
            if pl.get("feasible") is not True
            else (" [UNCERTIFIED]" if pl.get("certified_feasible") is not True else "")
        )
        inc_tag = (
            " [INVALID_DAG_WORK]"
            if pl.get("bounds_inconsistent_reason") == "invalid_dag_work"
            else (" [BOUNDS_INCONSISTENT]" if bounds_bad else "")
        )
        bstat = pl.get("activation_budget_status")
        btag = f" [budget={bstat}]" if bstat and bstat != "not_applicable" else ""
        sp_v = (
            _opt_finite_nonneg(pl.get("speedup_vs_baseline_x_raw", pl.get("speedup_vs_baseline_x")))
            if is_cert_ok
            else None
        )
        sp = f"{_fmt_opt_num(sp_v, '5.2f')}x" if sp_v is not None else "  n/a "
        lat_s = _fmt_opt_num(pl.get("est_latency_us_raw", pl.get("est_latency_us")), "8.2f")
        hbm_s = _fmt_opt_num(pl.get("est_hbm_mb_raw", pl.get("est_hbm_mb")), "7.2f")
        lines.append(
            f"  {star} {str(pl.get('plan_id', 'plan')):32s} | {lat_s:>8s} us | "
            f"{hbm_s:>7s} MB | {sp} | effort={pl.get('effort', 'n/a')}{feas}{inc_tag}{btag}"
        )

    lay = _d(plan_d.get("layout_analysis"))
    lines.append("\n[02] Tensor Layout, Alignment & Implicit Copies")
    lines.append(
        f"  Copies: {lay.get('n_copy_events', 0)} ({_fmt_opt_num(lay.get('total_explicit_copy_mb'), '.3f')} MB, "
        f"~{_fmt_opt_num(lay.get('est_explicit_copy_us'), '.2f')} us unverified) | "
        f"Alignment issues: {lay.get('n_alignment_issues', 0)} | "
        f"Warp coalescing hotspots: {lay.get('n_coalescing_hotspots', 0)}"
    )
    for lp in _l(lay.get("layout_plans"))[:3]:
        if not isinstance(lp, dict):
            continue
        lines.append(f"  - {lp.get('title', 'layout')} [{lp.get('evidence', 'n/a')}]")
        if lp.get("downstream_guard"):
            lines.append(f"    Guard: {lp['downstream_guard']}")

    kss = [x for x in _l(plan_d.get("kernel_schedules")) if isinstance(x, dict)]
    if kss:
        cov = _d(plan_d.get("gemm_schedule_coverage"))
        fcov_s = _fmt_opt_num(cov.get("flops_coverage_pct"), ".1f")
        inv_w = cov.get("invalid_w_fwd_nodes", 0)
        fcov_txt = f"{fcov_s}% FLOPs" if fcov_s != "n/a" else f"n/a FLOPs (invalid_w_fwd_nodes={inv_w})"
        lines.append(
            f"\n[03] Competitive Kernel Schedules (solved {cov.get('unique_shapes_solved', len(kss))} unique shape(s), "
            f"{cov.get('assigned_gemm_nodes', len(kss))}/{cov.get('total_eligible_gemm_nodes', len(kss))} eligible nodes, "
            f"{fcov_txt})"
        )
        for ks in kss[:3]:
            pr = _d(ks.get("problem"))
            inst_n = ks.get("instance_count", 1)
            lines.append(
                f"  Target: {ks.get('target')} (x{inst_n})  GEMM [{pr.get('M')}, {pr.get('K')}] x [{pr.get('K')}, {pr.get('N')}] "
                f"(batch={pr.get('batch')}, {pr.get('dtype')})"
            )
            ref = _d(ks.get("baseline_assumed_tile"))
            ref_wave = _opt_finite_nonneg(ref.get("wave_efficiency"))
            lines.append(
                f"    Naive ref : {ref.get('BLOCK_M')}x{ref.get('BLOCK_N')} -> {ref.get('cta_count')} CTAs "
                f"(wave={_fmt_opt_num(ref_wave * 100.0 if ref_wave is not None else None, '.1f')}%, "
                f"M-tail={_fmt_opt_num(ref.get('m_tail_utilization_pct'), '.1f')}%, "
                f"est={_fmt_opt_num(ref.get('est_us'), '.2f')} us)"
            )
            for idx_c, c in enumerate(_l(ks.get("top_candidates")), 1):
                if not isinstance(c, dict):
                    continue
                c_wave = _opt_finite_nonneg(c.get("wave_efficiency"))
                lines.append(
                    f"    Candidate #{idx_c} [{c.get('schedule_kind')}]: "
                    f"BM={c.get('BLOCK_M')} BN={c.get('BLOCK_N')} BK={c.get('BLOCK_K')} "
                    f"warps={c.get('num_warps')} stages={c.get('num_stages')} split_k={c.get('split_k')} GROUP_M={c.get('group_m')} | "
                    f"CTAs={c.get('cta_count')} (wave={_fmt_opt_num(c_wave * 100.0 if c_wave is not None else None, '.1f')}%) | "
                    f"SMEM={_fmt_opt_num(c.get('staged_smem_kb'), '.1f')}/{_fmt_opt_num(c.get('smem_limit_per_cta_kb'), '.0f')} KiB ({c.get('smem_swizzle')}) | "
                    f"occ={_fmt_opt_num(c.get('occupancy_pct'), '.1f')}% | ws={_fmt_opt_num(c.get('split_k_workspace_mib'), '.2f')} MiB | "
                    f"est={_fmt_opt_num(c.get('est_effective_us'), '.2f')} us ({c.get('binding')})"
                )
            for alt in _l(ks.get("alternatives"))[:2]:
                if not isinstance(alt, dict):
                    continue
                lines.append(
                    f"    Alt [{alt.get('schedule_kind')}]: "
                    f"{alt.get('BLOCK_M')}x{alt.get('BLOCK_N')}x{alt.get('BLOCK_K')} sk={alt.get('split_k')} | "
                    f"ws={_fmt_opt_num(alt.get('split_k_workspace_mib'), '.2f')} MiB ({_fmt_opt_num(alt.get('workspace_vs_weights_pct'), '.1f')}% of W) | "
                    f"est={_fmt_opt_num(alt.get('est_effective_us'), '.2f')} us"
                )
            ep = _d(ks.get("epilogue_fusion"))
            if ep.get("ops"):
                lines.append(
                    f"    Epilogue candidate: {ep['ops']} via {ep.get('recommended_backend')} "
                    f"(local opp: {_fmt_opt_num(ep.get('eliminated_hbm_mib'), '.3f')} MiB, ~{_fmt_opt_num(ep.get('est_saved_us'), '.2f')} us; not subtracted from P3)"
                )
            rej = [r for r in _l(ks.get("rejected_candidates")) if isinstance(r, dict)]
            if rej:
                lines.append(f"    Rejected  : {rej[0].get('reason')}")

    ng = _d(plan_d.get("non_gemm_schedules"))
    ng_atts = [x for x in _l(ng.get("attention")) if isinstance(x, dict)]
    ng_reds = [x for x in _l(ng.get("reduction")) if isinstance(x, dict)]
    if ng_atts or ng_reds:
        lines.append("\n[03b] Non-GEMM Hotspot Schedules (Attention / Fused Reductions)")
        for att in ng_atts[:3]:
            b_att = _d(att.get("best_schedule"))
            p_att = _d(att.get("problem"))
            lines.append(
                f"  Attention {att.get('target')} ({att.get('variant')}/{att.get('phase')}, B={p_att.get('batch')} H={p_att.get('num_q_heads')}/{p_att.get('num_kv_heads')} Q={p_att.get('q_len')} KV={p_att.get('kv_len')} D={p_att.get('head_dim')}): "
                f"[{b_att.get('schedule_kind')}] Br={b_att.get('Br')} Bc={b_att.get('Bc')} split_kv={b_att.get('split_kv')} "
                f"occ={b_att.get('occupancy_pct')}% SFU/MMA={b_att.get('sfu_to_mma_ratio')}x est={_fmt_opt_num(b_att.get('est_effective_us'), '.2f')} us ({b_att.get('binding')})"
            )
        for red in ng_reds[:3]:
            b_red = _d(red.get("best_schedule"))
            p_red = _d(red.get("problem"))
            lines.append(
                f"  Reduction {red.get('target')} ({red.get('op_kind')}, rows={p_red.get('num_rows')} H={p_red.get('hidden_dim')}): "
                f"[{b_red.get('schedule_kind')}] thr={b_red.get('block_threads')} vec={b_red.get('vector_load_bytes')}B "
                f"passes={b_red.get('hbm_read_passes')} occ={b_red.get('occupancy_pct')}% est={_fmt_opt_num(b_red.get('est_effective_us'), '.2f')} us ({b_red.get('binding')})"
            )

    mk = _d(plan_d.get("inter_kernel_boundary_analysis"))
    if mk.get("applicable") is True:
        bt = _d(mk.get("boundary_tax_breakdown_us"))
        rw = _d(mk.get("resource_wall"))
        mk_ev = evaluate_megakernel_certification(mk)
        mk_feas = mk_ev["feasible"]
        mk_cert = mk_ev["certified"]
        sp_g = mk_ev["speedup_vs_seq_graph_x"]
        if sp_g is not None:
            sp_txt = f"{_fmt_opt_num(sp_g, '.2f')}x vs CUDA Graph" + ("" if mk_cert else " (uncertified)")
        elif mk_feas:
            sp_txt = "speedup withheld / n/a"
        else:
            sp_txt = "INFEASIBLE / n/a"
        feas_lbl = "True" if mk_cert else ("True (UNCERTIFIED)" if mk_feas else "False")
        lines.append("\n[03c] Inter-Kernel Boundaries & Persistent Megakernel [ESTIMATED]")
        lines.append(
            f"  Stages: {mk.get('n_stages', 0)} ({mk.get('n_dep_boundaries', 0)} dep barriers) | "
            f"Regime: {mk.get('regime')} | Feasible: {feas_lbl} ({sp_txt})"
        )
        lines.append(
            f"  Seq Graph={_fmt_opt_num(mk_ev['t_seq_graph_us'], '.2f')} us -> Megakernel={_fmt_opt_num(mk_ev['t_megakernel_est_us'], '.2f')} us "
            f"(floor={_fmt_opt_num(mk_ev['t_abs_floor_us'], '.2f')} us, boundary_tax={_fmt_opt_num(mk.get('boundary_tax_share_pct'), '.1f')}%)"
        )
        lines.append(
            f"  Tax breakdown (us): launch={_fmt_opt_num(bt.get('graph_launch_overhead_us'), '.2f')} | "
            f"grid_drain={_fmt_opt_num(bt.get('grid_drain_and_sync_us'), '.2f')} | "
            f"tail_wave={_fmt_opt_num(bt.get('recoverable_tail_wave_bubble_us'), '.2f')} | "
            f"store||load_ov={_fmt_opt_num(bt.get('store_load_overlap_recoverable_us'), '.2f')} | "
            f"atomic_sync=-{_fmt_opt_num(bt.get('megakernel_atomic_sync_overhead_us'), '.2f')}"
        )
        lines.append(
            f"  Resource wall: SMEM={_fmt_opt_num(rw.get('unified_smem_kb'), '.1f')}/{_fmt_opt_num(rw.get('smem_limit_per_cta_kb'), '.0f')} KiB | "
            f"Regs={rw.get('unified_regs_per_thread', 'n/a')}/{rw.get('reg_budget_per_thread', 'n/a')}/thr | "
            f"Occ={_fmt_opt_num(rw.get('est_occupancy_pct'), '.1f')}% ({rw.get('resident_ctas_per_sm', 'n/a')} CTAs/SM)"
        )
        if mk.get("recommendation"):
            lines.append(f"  Advice: {mk['recommendation']}")

    ws = _d(plan_d.get("warp_analysis"))
    if ws:
        lines.append("\n[04] Warp, SMEM Swizzle, Register Cliffs & Latency Hiding")
        lines.append(
            f"  Limits: warp_size={ws.get('warp_size')}, max_warps/SM={ws.get('max_warps_per_sm')}, "
            f"SMEM/CTA={_fmt_opt_num(ws.get('smem_limit_per_cta_kb'), '.0f')} KiB, SMEM/SM={_fmt_opt_num(ws.get('smem_limit_per_sm_kb'), '.0f')} KiB"
        )
        for rc in _l(ws.get("register_cliff_opportunities"))[:3]:
            if not isinstance(rc, dict):
                continue
            lines.append(f"  - Reg cliff ({rc.get('target')}): {rc.get('action')}")
        z3c = _d(ws.get("z3_schedule_certificate"))
        if z3c:
            lines.append(
                f"  - Z3 Schedule Cert ({z3c.get('bound_target')}): status={z3c.get('status')} "
                f"(solver={z3c.get('solver')}, matches_best={z3c.get('matches_best_schedule')}, "
                f"roofline_floor={_fmt_opt_num(z3c.get('abs_roofline_floor_us'), '.2f')} us)"
            )

    ins = _d(plan_d.get("instruction_analysis"))
    if ins:
        lines.append("\n[05] Instruction Pipeline & Numerical Contracts")
        lines.append(f"  ISA: {ins.get('native_mma_instruction')} | {ins.get('pipeline_isa_note')}")
        for nc in _l(ins.get("numerical_contracts"))[:2]:
            if not isinstance(nc, dict):
                continue
            lines.append(f"  - Accum ({nc.get('target')}): {nc.get('recommended_accum')} — {nc.get('reason')}")

    ev_tiers_d = dict(_d(plan_d.get("evidence_tiers")))
    ext = _d(plan_d.get("external_evidence"))
    pbv = _revalidate_plan_paired_benchmark(plan_d)
    if pbv is not None and (pbv.get("valid") is not True or "paired_candidate_speedup" in ev_tiers_d):
        ev_tiers_d["paired_candidate_speedup"] = str(pbv.get("derived_evidence_tier") or "UNMEASURED")
    elif pbv is None and "paired_candidate_speedup" in ev_tiers_d:
        ev_tiers_d["paired_candidate_speedup"] = "UNMEASURED"
    if any(ext.values()) or pbv is not None:
        lines.append("\n[05b] External Compiler / Profiler Evidence")
        pp = _d(ext.get("ptx_performance_audit"))
        if pp:
            lines.append(
                f"  - PTX Audit: target={pp.get('target_arch')} kernels={pp.get('n_kernels')} "
                f"findings={pp.get('n_findings')} (high={pp.get('high_severity_count')})"
            )
        pl = _d(ext.get("ptxas_compiled_audit"))
        if pl:
            lines.append(
                f"  - ptxas Log: status={pl.get('status')} evidence={pl.get('evidence')} "
                f"kernels={pl.get('n_kernels')} any_spill={pl.get('any_spill')}"
            )
        ig = _d(ext.get("inductor_gap_audit"))
        if ig:
            lines.append(
                f"  - Inductor Gap: {ig.get('inductor_kernels')} kernels vs {ig.get('canonical_optimal_nodes')} canonical, "
                f"fusion_breaks={ig.get('n_fusion_breaks')}"
            )
        pbv = _revalidate_plan_paired_benchmark(plan_d) if pbv is None else pbv
        has_valid_bench = bool(pbv and pbv.get("valid") is True)
        tr = _d(ext.get("profiler_trace_audit"))
        if tr:
            tr_tier = ev_tiers_d.get("baseline_profiler_trace")
            tr_busy = _opt_finite_nonneg(tr.get("gpu_busy_us_per_step"))
            if tr_tier == "MEASURED" and tr_busy is not None and tr_busy > 0.0:
                tr_note = (
                    "baseline observed; paired candidate benchmark attached below"
                    if has_valid_bench
                    else "baseline observed; candidate speedup remains UNMEASURED"
                )
            else:
                tr_note = "trace unparsed or zero GPU busy time [UNPARSED]"
            lines.append(f"  - Baseline Trace: gpu_busy={tr.get('gpu_busy_us_per_step')} us/step ({tr_note})")
        hrec = _d(ext.get("hardware_reconciliation"))
        if hrec:
            hs = _d(hrec.get("summary"))
            lines.append(
                f"  - Hardware Reconciliation: confirmed={hs.get('confirmed', 0)} refuted={hs.get('refuted', 0)} "
                f"warn={hs.get('warn', 0)} unverified={hs.get('unverified', 0)}"
            )
            for chk in _l(hrec.get("reconciliation_checks"))[:5]:
                if not isinstance(chk, dict):
                    continue
                lines.append(
                    f"      [{chk.get('status')} | {chk.get('evidence_tier')}] {chk.get('check')}: {chk.get('observed')}"
                )
        pb_raw = ext.get("paired_benchmark")
        pb = _d(pb_raw)
        if pb_raw is not None or pbv is not None:
            if has_valid_bench and pb:
                pc = _d(pb.get("paired_comparison"))
                derived_t = pbv.get("derived_evidence_tier", "UNMEASURED")
                lines.append(
                    f"  - Paired Bench: verdict={pb.get('verdict')} speedup={pc.get('speedup_median_x')}x "
                    f"(95% CI {pc.get('speedup_ci95_x')}) parity={pb.get('parity_passed')} [{derived_t}]"
                )
            elif pbv:
                lines.append(
                    f"  - Paired Bench: REJECTED ({pbv.get('reason', 'validation_failed')}) "
                    f"[{pbv.get('derived_evidence_tier', 'UNMEASURED')}]"
                )
            else:
                lines.append("  - Paired Bench: UNVALIDATED (missing paired_benchmark_validation) [UNMEASURED]")

    lines.append("\n[06] Evidence Provenance & Validation Protocol")
    for k_ev, v_ev in ev_tiers_d.items():
        lines.append(f"  {str(k_ev):40s}: {v_ev}")
    for step in _l(plan_d.get("validation_protocol")):
        lines.append(f"  {step}")

    if isinstance(plan_d.get("triton_scaffold"), str) and plan_d["triton_scaffold"]:
        lines.append("\n[07] Narrowed Triton Autotune & Verification Scaffold")
        lines.append(plan_d["triton_scaffold"])

    return "\n".join(lines)
