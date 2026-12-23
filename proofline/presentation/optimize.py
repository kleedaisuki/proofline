"""Offline optimization and evidence report."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from proofline.presentation._html import (
    _as_dict,
    _as_list,
    _badge_cls,
    _esc,
    _render_html_doc,
)
from proofline.presentation._numbers import _fmt_num
from proofline.presentation.hardware_charts import (
    _build_bank_conflict_grid,
    _build_occupancy_cliff_series,
)


def render_optimize_html_report(
    plan: dict[str, Any],
    *,
    out_path: str | Path | None = None,
    title: str | None = None,
) -> str:
    """Render an offline interactive HTML report for `optimize_module` (Pareto, reg cliffs, SMEM swizzle, evidence)."""
    plan = _as_dict(plan)
    rep_title = title or f"Proofline Optimize — {plan.get('model', 'Model')} on {plan.get('device', 'GPU')}"
    b = _as_dict(plan.get("bounds_summary_us"))
    ec = _as_dict(plan.get("execution_contract"))
    ev_tiers = _as_dict(plan.get("evidence_tiers"))
    plans = [p for p in _as_list(plan.get("counterfactual_plans")) if isinstance(p, dict)]
    pareto_ids = [x for x in _as_list(plan.get("pareto_frontier")) if isinstance(x, str)]
    occ_data = _build_occupancy_cliff_series(plan)
    bank_data = _build_bank_conflict_grid(plan)

    # KPI strip (phase-aligned baseline!)
    cap_pct = b.get("compiler_captures_headroom_pct")
    cap_pct_str = _fmt_num(cap_pct, ".1f", fallback="")
    cap_kpi = f"{cap_pct_str}%" if (isinstance(cap_pct, (int, float)) and not isinstance(cap_pct, bool) and cap_pct_str) else str(b.get("headroom_status", "n/a"))
    ph_scope = str(ec.get("phase_scope") or "fwd")
    base_kpi_us = b.get("T_baseline_phase_us", b.get("T_eager_us"))
    base_kpi_lbl = f"Baseline Proxy ({ph_scope}, us)" if b.get("baseline_phase_is_proxy") else f"Baseline ({ph_scope}, us)"
    kpis = [
        ("Device / Arch", f"{plan.get('device', '')} ({plan.get('arch', '')})"),
        ("Depth / Phase", f"{plan.get('depth', '')} / {ph_scope} ({plan.get('dtype', '')})"),
        (base_kpi_lbl, base_kpi_us),
        ("Canonical Stage (us)", b.get("T_canonical_stage_us")),
        ("Abs Floor (us)", b.get("T_abs_floor_us")),
        ("Compiler Capture", cap_kpi),
    ]
    kpi_html = "".join(
        f'<div class="kpi"><div class="kpi-k">{_esc(k)}</div><div class="kpi-v">{_esc(_fmt_num(v, ".2f") if isinstance(v, float) else v)}</div></div>'
        for k, v in kpis
        if v is not None
    )

    inconsistent_banner_html = ""
    if b.get("inconsistent_bounds"):
        inc_ids = ", ".join(str(x) for x in _as_list(b.get("inconsistent_plan_ids"))) or "unknown"
        inc_rsn = b.get("inconsistent_bounds_reason")
        if b.get("dag_work_valid") is False or inc_rsn == "invalid_dag_work":
            inconsistent_banner_html = (
                '<section class="card" style="border-color:var(--bad);background:#2a1215">'
                f'<strong style="color:var(--bad)">INVALID DAG WORK DETECTED:</strong> '
                f'DAG contains invalid/non-finite/negative node work; bounds for plan(s) <code>{_esc(inc_ids)}</code> '
                "cannot be certified and comparative speedups/Pareto rankings are withheld."
                "</section>"
            )
        elif inc_rsn == "upstream_bounds_veto":
            inconsistent_banner_html = (
                '<section class="card" style="border-color:var(--bad);background:#2a1215">'
                f'<strong style="color:var(--bad)">UPSTREAM BOUNDS VETO:</strong> '
                f'Plan(s) <code>{_esc(inc_ids)}</code> were rejected by an upstream bounds flag; '
                "certified Pareto rankings and comparative speedups for vetoed plans are withheld."
                "</section>"
            )
        elif inc_rsn == "blueprint_fwd_below_floor":
            inconsistent_banner_html = (
                '<section class="card" style="border-color:var(--bad);background:#2a1215">'
                f'<strong style="color:var(--bad)">BLUEPRINT FORWARD BOUNDS VIOLATION:</strong> '
                f'Plan(s) <code>{_esc(inc_ids)}</code> report blueprint forward cost below <code>T_abs_floor_fwd_us</code>; '
                "certified Pareto rankings and comparative speedups are withheld."
                "</section>"
            )
        elif inc_rsn == "mixed_bounds_violations":
            bf_ids = ", ".join(str(x) for x in _as_list(b.get("below_floor_plan_ids"))) or "none"
            uv_ids = ", ".join(str(x) for x in _as_list(b.get("upstream_veto_plan_ids"))) or "none"
            inconsistent_banner_html = (
                '<section class="card" style="border-color:var(--bad);background:#2a1215">'
                f'<strong style="color:var(--bad)">INCONSISTENT BOUNDS DETECTED:</strong> '
                f'Plan(s) <code>{_esc(inc_ids)}</code> failed bounds verification '
                f'(below_floor: <code>{_esc(bf_ids)}</code>, upstream_veto: <code>{_esc(uv_ids)}</code>); '
                "certified Pareto rankings and comparative speedups for violating plans are withheld."
                "</section>"
            )
        else:
            inconsistent_banner_html = (
                '<section class="card" style="border-color:var(--bad);background:#2a1215">'
                f'<strong style="color:var(--bad)">INCONSISTENT BOUNDS DETECTED:</strong> '
                f'Plan(s) <code>{_esc(inc_ids)}</code> fall below <code>T_abs_floor_us</code>; '
                "certified Pareto rankings and comparative speedups for violating plans are withheld."
                "</section>"
            )

    from proofline.compiler.optimizer import _revalidate_plan_paired_benchmark

    ext: dict[str, Any] = _as_dict(plan.get("external_evidence"))
    bench = ext.get("paired_benchmark")
    bench_val = _revalidate_plan_paired_benchmark(plan)
    ev_tiers_eff = dict(ev_tiers)
    if isinstance(bench_val, dict) and (bench_val.get("valid") is not True or "paired_candidate_speedup" in ev_tiers_eff):
        ev_tiers_eff["paired_candidate_speedup"] = str(bench_val.get("derived_evidence_tier") or "UNMEASURED")
    elif bench_val is None and "paired_candidate_speedup" in ev_tiers_eff:
        ev_tiers_eff["paired_candidate_speedup"] = "UNMEASURED"

    ev_badges = "".join(
        f'<span class="badge {_badge_cls(str(v))}">{_esc(k)}: <strong>{_esc(v)}</strong></span>'
        for k, v in ev_tiers_eff.items()
    )

    # GEMM + Non-GEMM schedule rows
    sched_rows_html: list[str] = []
    for ks in _as_list(plan.get("kernel_schedules"))[:8]:
        if not isinstance(ks, dict):
            continue
        best = _as_dict(ks.get("best_schedule"))
        pr = _as_dict(ks.get("problem"))
        sched_rows_html.append(
            "<tr>"
            f"<td>{_esc(ks.get('target'))} (x{_esc(ks.get('instance_count', 1))})</td>"
            f"<td>GEMM [{_esc(pr.get('M'))}x{_esc(pr.get('K'))}]x[{_esc(pr.get('K'))}x{_esc(pr.get('N'))}]</td>"
            f"<td>{_esc(best.get('schedule_kind', 'n/a'))}</td>"
            f"<td>{_esc(best.get('BLOCK_M', '-'))}x{_esc(best.get('BLOCK_N', '-'))}x{_esc(best.get('BLOCK_K', '-'))} w={_esc(best.get('num_warps', '-'))} s={_esc(best.get('num_stages', '-'))}</td>"
            f"<td>{_esc(best.get('smem_swizzle', '-'))} ({_esc(best.get('staged_smem_kb', '-'))} KiB)</td>"
            f"<td>{_esc(best.get('occupancy_pct', '-'))}% (regs~{_esc(best.get('est_regs_per_thread', '-'))})</td>"
            f"<td>{_fmt_num(best.get('est_effective_us'), '.2f', '-')} us ({_esc(best.get('binding', '-'))})</td>"
            "</tr>"
        )
    ng = _as_dict(plan.get("non_gemm_schedules"))
    for att in _as_list(ng.get("attention"))[:6]:
        if not isinstance(att, dict):
            continue
        best = _as_dict(att.get("best_schedule"))
        pr = _as_dict(att.get("problem"))
        sched_rows_html.append(
            "<tr>"
            f"<td>{_esc(att.get('target'))}</td>"
            f"<td>Attn/{_esc(att.get('variant'))} B={_esc(pr.get('batch'))} H={_esc(pr.get('num_q_heads'))}/{_esc(pr.get('num_kv_heads'))} Q={_esc(pr.get('q_len'))} KV={_esc(pr.get('kv_len'))} D={_esc(pr.get('head_dim'))}</td>"
            f"<td>{_esc(best.get('schedule_kind', 'n/a'))}</td>"
            f"<td>Br={_esc(best.get('Br', '-'))} Bc={_esc(best.get('Bc', '-'))} skv={_esc(best.get('split_kv', '-'))} w={_esc(best.get('num_warps', '-'))}</td>"
            f"<td>{_esc(best.get('smem_swizzle', '-'))} ({_esc(best.get('staged_smem_kb', '-'))} KiB)</td>"
            f"<td>{_esc(best.get('occupancy_pct', '-'))}% (SFU/MMA={_esc(best.get('sfu_to_mma_ratio', '-'))}x)</td>"
            f"<td>{_fmt_num(best.get('est_effective_us'), '.2f', '-')} us ({_esc(best.get('binding', '-'))})</td>"
            "</tr>"
        )
    for red in _as_list(ng.get("reduction"))[:6]:
        if not isinstance(red, dict):
            continue
        best = red.get("best_schedule") if isinstance(red.get("best_schedule"), dict) else {}
        pr = red.get("problem") if isinstance(red.get("problem"), dict) else {}
        sched_rows_html.append(
            "<tr>"
            f"<td>{_esc(red.get('target'))}</td>"
            f"<td>{_esc(red.get('op_kind'))} rows={_esc(pr.get('num_rows'))} H={_esc(pr.get('hidden_dim'))}</td>"
            f"<td>{_esc(best.get('schedule_kind', 'n/a'))}</td>"
            f"<td>thr={_esc(best.get('block_threads', '-'))} vec={_esc(best.get('vector_load_bytes', '-'))}B pass={_esc(best.get('hbm_read_passes', '-'))}</td>"
            f"<td>SMEM {_esc(best.get('staged_smem_kb', '-'))} KiB</td>"
            f"<td>{_esc(best.get('occupancy_pct', '-'))}% (regs~{_esc(best.get('est_regs_per_thread', '-'))})</td>"
            f"<td>{_fmt_num(best.get('est_effective_us'), '.2f', '-')} us ({_esc(best.get('binding', '-'))})</td>"
            "</tr>"
        )

    sched_table_html = ""
    if sched_rows_html:
        sched_table_html = (
            '<section class="card"><h2>Solved Low-Level Kernel Schedules (GEMM &amp; Non-GEMM)</h2>'
            '<div class="tbl-wrap"><table><thead><tr>'
            "<th>Target</th><th>Problem</th><th>Strategy</th><th>Tile / Launch</th><th>SMEM / Swizzle</th><th>Occ / Pressure</th><th>Est Latency / Wall</th>"
            f'</tr></thead><tbody>{"".join(sched_rows_html)}</tbody></table></div></section>'
        )

    # Hardware Reconciliation & Paired Benchmark Section
    rec = ext.get("hardware_reconciliation")
    rec_html = ""
    if isinstance(rec, dict) and isinstance(rec.get("reconciliation_checks"), list):
        r_rows = []
        for chk in rec["reconciliation_checks"]:
            if not isinstance(chk, dict):
                continue
            r_rows.append(
                "<tr>"
                f"<td>{_esc(chk.get('check'))}</td>"
                f'<td><span class="badge {_badge_cls(str(chk.get("status")))}">{_esc(chk.get("status"))}</span></td>'
                f'<td><span class="badge {_badge_cls(str(chk.get("evidence_tier")))}">{_esc(chk.get("evidence_tier"))}</span></td>'
                f"<td>{_esc(chk.get('predicted'))}</td>"
                f"<td>{_esc(chk.get('observed'))}</td>"
                f"<td>{_esc(chk.get('action'))}</td>"
                "</tr>"
            )
        if r_rows:
            rec_html = (
                '<section class="card"><h2>Hardware Evidence Reconciliation (Predicted vs Compiled / Measured)</h2>'
                '<div class="tbl-wrap"><table><thead><tr>'
                "<th>Check</th><th>Verdict</th><th>Evidence</th><th>Predicted</th><th>Observed</th><th>Action</th>"
                f'</tr></thead><tbody>{"".join(r_rows)}</tbody></table></div></section>'
            )

    bench_html = ""
    if bench is not None or isinstance(bench_val, dict):
        if isinstance(bench_val, dict) and bench_val.get("valid") is True and isinstance(bench, dict):
            pc = bench.get("paired_comparison") if isinstance(bench.get("paired_comparison"), dict) else {}
            bu = bench.get("baseline_us") if isinstance(bench.get("baseline_us"), dict) else {}
            cu = bench.get("candidate_us") if isinstance(bench.get("candidate_us"), dict) else {}
            derived_tier = str(bench_val.get("derived_evidence_tier") or "UNMEASURED")
            bench_html = (
                '<section class="card"><h2>Paired Measured Benchmark &amp; Parity Gate</h2>'
                f'<p><span class="badge {_badge_cls(str(bench.get("verdict")))}">{_esc(bench.get("verdict"))}</span> '
                f'<span class="badge {_badge_cls(derived_tier)}">{_esc(derived_tier)}</span> '
                f"Baseline median={_esc(_fmt_num(bu.get('median_us'), '.2f'))} us vs Candidate median={_esc(_fmt_num(cu.get('median_us'), '.2f'))} us "
                f"| Speedup={_esc(_fmt_num(pc.get('speedup_median_x'), '.3f'))}x (95% CI {_esc(pc.get('speedup_ci95_x'))}) "
                f"| Parity passed={_esc(bench.get('parity_passed'))}</p></section>"
            )
        else:
            rej_tier = str(bench_val.get("derived_evidence_tier") if isinstance(bench_val, dict) else "UNMEASURED")
            rej_reason = str(bench_val.get("reason") if isinstance(bench_val, dict) else "missing_validation_record")
            bench_html = (
                '<section class="card"><h2>Paired Measured Benchmark &amp; Parity Gate</h2>'
                f'<p><span class="badge b-bad">REJECTED</span> '
                f'<span class="badge {_badge_cls(rej_tier)}">{_esc(rej_tier)}</span> '
                f"Attached benchmark rejected by validator ({_esc(rej_reason)}); speedup, CI, and parity claims withheld.</p></section>"
            )

    mk_raw = plan.get("inter_kernel_boundary_analysis")
    mk_html = ""
    mk_payload: dict[str, Any] = {}
    if isinstance(mk_raw, dict) and mk_raw.get("applicable") is True:
        from proofline.compiler.optimizer import evaluate_megakernel_certification

        mk_bt = mk_raw.get("boundary_tax_breakdown_us") if isinstance(mk_raw.get("boundary_tax_breakdown_us"), dict) else {}
        mk_rw = mk_raw.get("resource_wall") if isinstance(mk_raw.get("resource_wall"), dict) else {}
        mk_ev = evaluate_megakernel_certification(mk_raw)
        mk_feas = mk_ev["feasible"]
        mk_certified = mk_ev["certified"]
        mk_regime = str(mk_raw.get("regime") or "unknown")
        mk_sp = mk_ev["speedup_vs_seq_graph_x"]
        mk_sp_txt = (
            f"{_fmt_num(mk_sp, '.2f')}x vs CUDA Graph" + ("" if mk_certified else " (uncertified)")
            if mk_sp is not None
            else "n/a"
        )
        mk_stages_list = [s for s in _as_list(mk_raw.get("timeline_stages")) if isinstance(s, dict)]
        mk_trunc = (
            f"Showing first {len(mk_stages_list)} of {mk_raw.get('timeline_total_stages')} stages."
            if mk_raw.get("timeline_truncated")
            else ""
        )
        mk_badge_txt = "FEASIBLE" if mk_certified else ("FEASIBLE (UNCERTIFIED)" if mk_feas else "INFEASIBLE")
        mk_badge_cls = _badge_cls("OK") if mk_certified else (_badge_cls("WARN") if mk_feas else _badge_cls("INFEASIBLE"))
        mk_badges = (
            f'<span class="badge {mk_badge_cls}">'
            f'{mk_badge_txt}</span> '
            f'<span class="badge {_badge_cls("ESTIMATED")}">ESTIMATED</span> '
            f'<span class="badge b-info">regime: {_esc(mk_regime)}</span> '
            f'<span class="badge b-muted">SMEM: {_esc(_fmt_num(mk_rw.get("unified_smem_kb"), ".1f"))}/{_esc(_fmt_num(mk_rw.get("smem_limit_per_cta_kb"), ".0f"))} KiB</span> '
            f'<span class="badge b-muted">Regs: {_esc(mk_rw.get("unified_regs_per_thread", "-"))}/{_esc(mk_rw.get("reg_budget_per_thread", "-"))}/thr</span> '
            f'<span class="badge b-muted">Tax: {_esc(_fmt_num(mk_raw.get("boundary_tax_share_pct"), ".1f"))}% ({_esc(mk_sp_txt)})</span>'
        )
        mk_breakdown_txt = (
            f"Seq CUDA Graph {_fmt_num(mk_ev['t_seq_graph_us'], '.2f')} us -> "
            f"Persistent Megakernel {_fmt_num(mk_ev['t_megakernel_est_us'], '.2f')} us "
            f"(floor {_fmt_num(mk_ev['t_abs_floor_us'], '.2f')} us) | "
            f"Launch {_fmt_num(mk_bt.get('graph_launch_overhead_us'), '.2f')} us · "
            f"Grid Drain {_fmt_num(mk_bt.get('grid_drain_and_sync_us'), '.2f')} us · "
            f"Tail Waves {_fmt_num(mk_bt.get('recoverable_tail_wave_bubble_us'), '.2f')} us · "
            f"Store||Load Overlap {_fmt_num(mk_bt.get('store_load_overlap_recoverable_us'), '.2f')} us · "
            f"Atomic Sync -{_fmt_num(mk_bt.get('megakernel_atomic_sync_overhead_us'), '.2f')} us"
        )
        mk_html = (
            '<section class="card">'
            '<h2>Inter-Kernel Boundaries: Sequential Kernels vs Persistent Megakernel Timeline</h2>'
            f'<div class="badges" style="margin-bottom:10px">{mk_badges}</div>'
            f'<div class="note" style="margin:0 0 8px 0">{_esc(mk_breakdown_txt)}</div>'
            '<svg id="megatimeline" viewBox="0 0 960 215"></svg>'
            '<div id="mega-info" class="note">Hover any stage bar to inspect sequential boundary bubbles vs persistent Store||Load overlap.</div>'
            + (f'<div class="note">{_esc(mk_trunc)}</div>' if mk_trunc else "")
            + (f'<div class="note">{_esc(mk_raw.get("recommendation"))}</div>' if mk_raw.get("recommendation") else "")
            + "</section>"
        )
        mk_payload = {
            "applicable": True,
            "t_seq_graph_us": mk_ev["t_seq_graph_us"],
            "t_megakernel_est_us": mk_ev["t_megakernel_est_us"],
            "t_abs_floor_us": mk_ev["t_abs_floor_us"],
            "feasible": mk_feas,
            "stages": mk_stages_list,
        }

    chart_data: dict[str, Any] = {'plans': plans, 'pareto': pareto_ids, 'occ': occ_data, 'bank': bank_data, 'mega': mk_payload}

    body = f"""  <section class="kpis">{kpi_html}</section>
  {inconsistent_banner_html}
  <section class="card"><h2>Evidence Provenance</h2><div class="badges">{ev_badges}</div></section>
  <div class="grid2">
    <section class="card">
      <h2>Counterfactual Plans (Effort vs Latency Pareto)</h2>
      <svg id="pareto" viewBox="0 0 560 300"></svg>
      <div id="pareto-info" class="note">Hover a bar to inspect latency, HBM traffic, and speedup.</div>
    </section>
    <section class="card">
      <h2>Register-Occupancy Cliff Curve</h2>
      <svg id="regcliff" viewBox="0 0 560 300"></svg>
      <div id="cliff-info" class="note">Hover curve to inspect active CTAs/SM and occupancy limiter.</div>
    </section>
  </div>
  <section class="card">
    <h2>32-Bank Shared Memory Conflict &amp; XOR-Swizzle Visualizer</h2>
    <div class="tabs">
      <button id="btn-naive" class="tab-btn active" type="button">Naive Unpadded</button>
      <button id="btn-swiz" class="tab-btn" type="button">CuTe XOR Swizzle</button>
      <span id="bank-summary" class="note" style="margin:4px 0 0 8px;"></span>
    </div>
    <svg id="bankgrid" viewBox="0 0 960 220"></svg>
  </section>
  {mk_html}
  {sched_table_html}
  {rec_html}
  {bench_html}"""
    return _render_html_doc(
        rep_title,
        "Generated offline by Proofline &middot; Low-Level Optimization Report",
        body,
        chart="optimize",
        data=chart_data,
        out_path=out_path,
    )
