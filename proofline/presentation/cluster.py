"""Offline cluster capacity, latency, and training report."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from proofline.presentation._html import (
    _as_dict,
    _as_list,
    _badge_cls,
    _esc,
    _kpi_cards_html,
    _render_html_doc,
)
from proofline.presentation._numbers import (
    _finite_nonneg_float,
    _fmt_num,
    _safe_int,
)


def render_cluster_html_report(
    report: dict[str, Any],
    *,
    out_path: str | Path | None = None,
    title: str | None = None,
) -> str:
    """Render an offline self-contained interactive HTML/SVG report for Proofline cluster-scale analyses.

    Supports all cluster report kinds: `cluster_latency_numbers`, `cluster_training`,
    `cluster_training_recommend`, `cluster_inference`, and `cluster_reconcile`.
    """
    rep = _as_dict(report)
    kind = str(rep.get("kind") or "cluster")
    if kind == "cluster_training_recommend" and isinstance(rep.get("best"), dict):
        rep_main = rep["best"]
    else:
        rep_main = rep

    rep_title = title or f"Proofline Cluster Report — {rep_main.get('model', rep_main.get('reference_model', 'Cluster'))} ({rep_main.get('device', '')})"
    kpis: list[tuple[str, str]] = []
    rows_html: list[str] = []
    chart_items: list[dict[str, Any]] = []
    chart_title = "Cluster Breakdown"
    chart_unit = "ms"
    is_log_chart = False

    def _safe_num_f(val: Any, default: float = 0.0) -> float:
        fv = _finite_nonneg_float(val)
        if fv is not None:
            return fv
        if not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val)):
            return float(val)
        return default

    ws_int = _safe_int(rep_main.get("world_size"))
    ws_txt = f"{ws_int:,}" if ws_int is not None else "N/A"
    ws_rep_int = _safe_int(rep.get("world_size"))
    ws_rep_txt = f"{ws_rep_int:,}" if ws_rep_int is not None else "N/A"

    if kind == "cluster_latency_numbers":
        chart_title = "AI-Cluster Latency Hierarchy (Log10 Nanoseconds)"
        chart_unit = "ns"
        is_log_chart = True
        kpis = [
            ("Device / Fabric", f"{rep.get('device', '')} / {_as_dict(rep.get('topology')).get('name', '')}"),
            ("Cluster Size", f"{ws_rep_txt} GPUs"),
            ("Ref KV (1 seq)", f"{_fmt_num(rep.get('reference_kv_1seq_MiB'), '.2f')} MiB ({rep.get('reference_model', '')})"),
            ("Est. MTBF", f"{_fmt_num(rep.get('cluster_mtbf_hours'), '.2f')} hr"),
        ]
        for e in _as_list(rep.get("entries")):
            if not isinstance(e, dict):
                continue
            lat_ns = _safe_num_f(e.get("latency_ns"), 0.0)
            bw = e.get("bandwidth_gbs")
            bw_s = f"{_fmt_num(bw, '.1f')} GB/s" if bw is not None else "-"
            chart_items.append({"label": str(e.get("label", ""))[:46], "value": max(0.1, lat_ns), "text": str(e.get("latency_human", "")), "color": "#58a6ff" if "T0" in str(e.get("tier")) else ("#3fb950" if "T1" in str(e.get("tier")) else ("#d29922" if "T2" in str(e.get("tier")) or "T3" in str(e.get("tier")) else "#f85149"))})
            rows_html.append(
                f"<tr><td>{_esc(e.get('label', ''))}</td><td><b>{_esc(e.get('latency_human', ''))}</b></td>"
                f"<td>{_esc(str(e.get('ratio_vs_hbm', '')) + 'x')}</td><td>{_esc(bw_s)}</td>"
                f"<td><span class='badge {_badge_cls(str(e.get('provenance', '')))}'>{_esc(e.get('provenance', ''))}</span></td>"
                f"<td>{_esc(e.get('implication', ''))}</td></tr>"
            )
        table_headers = ["Operation", "Latency", "vs HBM", "Bandwidth", "Provenance", "Engineering Implication"]

    elif kind in ("cluster_training", "cluster_training_recommend"):
        s = _as_dict(rep_main.get("strategy"))
        rel = _as_dict(rep_main.get("reliability"))
        chart_title = "Step + Straggler + Amortized ETTR Tax Breakdown (ms/step equiv)"
        kpis = [
            ("Fleet / Fabric", f"{ws_txt}x {rep_main.get('device', '')} ({_as_dict(rep_main.get('topology')).get('name', '')})"),
            ("6D Layout", f"DP={s.get('dp')} TP={s.get('tp')} PP={s.get('pp')} EP={s.get('ep')} {s.get('pipeline_schedule', '')}"),
            ("Goodput MFU / ETTR", f"{_fmt_num(rep_main.get('effective_goodput_mfu_pct'), '.2f')}% (ETTR {_fmt_num(rep_main.get('ettr_pct'), '.2f')}%)"),
            ("Cluster Goodput", f"{_fmt_num(rep_main.get('tokens_per_sec_cluster_goodput'), ',.0f')} tok/s (${_fmt_num(rep_main.get('usd_per_1t_tokens'), ',.0f')}/1T)"),
            ("VRAM / MTBF", f"{_fmt_num(rep_main.get('vram_per_gpu_GiB'), '.1f')}/{_fmt_num(rep_main.get('usable_vram_per_gpu_GiB'), '.1f')} GiB | MTBF {_fmt_num(rel.get('mtbf_hours'), '.2f')} hr"),
        ]
        bd = _as_dict(rep_main.get("step_breakdown_ms"))
        colors = {"compute": "#3fb950", "hbm_and_opt": "#58a6ff", "ep_comm_exposed": "#f85149", "straggler_tail": "#d29922", "fault_and_checkpoint_ettr_equiv": "#a371f7"}
        for bk, bv in bd.items():
            fv = _safe_num_f(bv, 0.0)
            chart_items.append({"label": bk, "value": fv, "text": f"{fv:.2f} ms", "color": colors.get(bk, "#79c0ff")})
        for lv in _as_list(rep_main.get("roi_levers")):
            if not isinstance(lv, dict):
                continue
            gp = _safe_num_f(lv.get("goodput_gain_pct"), 0.0)
            cls = "ok" if gp > 0 else "warn"
            rows_html.append(
                f"<tr><td>{_esc(lv.get('action', ''))}</td><td><span class='badge {cls}'>{gp:+.2f}%</span></td>"
                f"<td>{_fmt_num(lv.get('new_goodput_mfu_pct'), '.2f')}%</td>"
                f"<td>${_fmt_num(lv.get('saved_usd_per_1t_tokens'), ',.0f')}</td>"
                f"<td>{'FIT' if lv.get('fits_vram') else 'OOM'}</td></tr>"
            )
        table_headers = ["ROI Lever", "Goodput Delta", "New Goodput MFU", "Saved $/1T tok", "VRAM"]

    elif kind == "cluster_inference":
        sel = _as_dict(rep.get("selected"))
        chart_title = "P50 / P95 / P99 Latency Profile (ms)"
        kpis = [
            ("Fleet / Mode", f"{ws_rep_txt}x {rep.get('device', '')} ({rep.get('recommended_mode', '')})"),
            ("P99 SLO Gate", f"{'PASS' if sel.get('meets_p99_slo') else 'FAIL'} | QPS {sel.get('evaluated_qps')}/{sel.get('fleet_capacity_qps')} (rho={sel.get('utilization_rho')})"),
            ("TTFT P50 / P99", f"{sel.get('TTFT_p50_ms')} / {sel.get('TTFT_p99_ms')} ms"),
            ("TPOT P50 / P99", f"{sel.get('TPOT_p50_ms')} / {sel.get('TPOT_p99_ms')} ms"),
            ("Economics", f"{_fmt_num(sel.get('output_tok_per_s'), ',.0f')} out tok/s (${_fmt_num(sel.get('usd_per_1m_output_tokens'), '.4f')}/1M)"),
        ]
        for lbl, key, col in (
            ("TTFT P50", "TTFT_p50_ms", "#3fb950"),
            ("TTFT P95", "TTFT_p95_ms", "#58a6ff"),
            ("TTFT P99", "TTFT_p99_ms", "#d29922"),
            ("Queue Wait P99", "queue_wait_p99_ms", "#f85149"),
            ("TPOT P50", "TPOT_p50_ms", "#3fb950"),
            ("TPOT P99", "TPOT_p99_ms", "#a371f7"),
        ):
            v = _safe_num_f(sel.get(key), 0.0)
            chart_items.append({"label": lbl, "value": v, "text": f"{v:.2f} ms", "color": col})
        for mode_lbl, obj in (("Colocated", rep.get("colocated")), ("PD Disaggregated", rep.get("pd_disaggregated"))):
            if not isinstance(obj, dict):
                continue
            rows_html.append(
                f"<tr><td><b>{_esc(mode_lbl)}</b></td><td>{'YES' if obj.get('meets_p99_slo') else 'NO'}</td>"
                f"<td>{_esc(str(obj.get('TTFT_p99_ms', 'N/A')))} ms</td><td>{_esc(str(obj.get('TPOT_p99_ms', 'N/A')))} ms</td>"
                f"<td>{_fmt_num(obj.get('output_tok_per_s'), ',.0f')}</td><td>${_fmt_num(obj.get('usd_per_1m_output_tokens'), '.4f')}</td></tr>"
            )
        ad = rep.get("adaptive_depth_comparison")
        if isinstance(ad, dict):
            rows_html.append(
                f"<tr><td><b>Adaptive Depth</b></td><td>E[D]={_esc(str(ad.get('mean_depth_steps')))}</td>"
                f"<td>Sync max={_esc(str(ad.get('synchronous_expected_max_steps')))}</td>"
                f"<td>Waste={_esc(str(ad.get('synchronous_depth_straggler_waste_pct')))}%</td>"
                f"<td>Continuous-Depth</td><td><b>{_esc(str(ad.get('continuous_depth_speedup_x')))}x</b></td></tr>"
            )
        table_headers = ["Mode / Aspect", "P99 SLO?", "TTFT P99 / Detail", "TPOT P99 / Waste", "Out tok/s", "$/1M out / Gain"]

    else:  # cluster_reconcile
        chart_title = "Observed-vs-Predicted Gap Attribution (ms)"
        kpis = [
            ("Overall Status", str(rep.get("overall_status", "UNVERIFIED"))),
            ("Dominant Gap", str(rep.get("dominant_gap_bucket", "none"))),
            ("Calibration Scale", str(rep.get("suggested_calibration_scale", "N/A"))),
            ("Tolerance", f"+/-{_fmt_num(rep.get('tolerance_pct'), '.1f')}%"),
        ]
        for bk, bv in _as_dict(rep.get("gap_attribution_ms")).items():
            fv = _safe_num_f(bv, 0.0)
            chart_items.append({"label": bk, "value": fv, "text": f"{fv:.2f} ms", "color": "#f85149" if fv > 0 else "#30363d"})
        for chk in _as_list(rep.get("checks")):
            if not isinstance(chk, dict):
                continue
            st = str(chk.get("status", "UNVERIFIED"))
            rows_html.append(
                f"<tr><td>{_esc(chk.get('metric', ''))}</td><td>{_esc(str(chk.get('predicted', 'N/A')))}</td>"
                f"<td>{_esc(str(chk.get('measured', 'N/A')))} {_esc(chk.get('unit', ''))}</td>"
                f"<td>{_esc(str(chk.get('delta_pct', '-')))}%</td>"
                f"<td><span class='badge {_badge_cls(st)}'>{_esc(st)}</span></td></tr>"
            )
        table_headers = ["Metric", "Predicted", "Measured", "Delta", "Status"]

    kpi_html = _kpi_cards_html(kpis, k_cls="k", v_cls="v")
    th_html = "".join(f"<th>{_esc(h)}</th>" for h in table_headers)
    chart_data: dict[str, Any] = {'items': chart_items, 'is_log': is_log_chart, 'unit': chart_unit}
    svg_h = max(140, 36 + len(chart_items) * 28)
    body = f"""  <section class="kpis">{kpi_html}</section>
  <section class="card">
    <h2>{_esc(chart_title)}</h2>
    <svg id="cchart" viewBox="0 0 960 {svg_h}"></svg>
  </section>
  <section class="card">
    <h2>Detailed Breakdown</h2>
    <div class="tbl-wrap"><table><thead><tr>{th_html}</tr></thead><tbody>{"".join(rows_html)}</tbody></table></div>
  </section>"""
    return _render_html_doc(
        rep_title,
        f"Proofline Cluster-Scale Report (kind={_esc(kind)} | offline self-contained analytical &amp; reconciled view)",
        body,
        chart="cluster",
        data=chart_data,
        out_path=out_path,
        strict_out_path=True,
    )
