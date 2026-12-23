"""Offline Roofline report for a single analysis or comparison."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from proofline.config import settings
from proofline.graph.trace import report_error
from proofline.hardware.devices import parse_device_spec
from proofline.presentation._html import (
    _esc,
    _first_present,
    _kpi_cards_html,
    _render_html_doc,
    _resolve_raw_metric_val,
)
from proofline.presentation._numbers import (
    _decode_json_safe_num,
    _finite_pos_float,
    _fmt_num,
    _format_safe_int,
    _fraction_to_decimal,
    _parse_exact_frac_str,
    _safe_cell_str,
    _safe_scaled_ratio,
    _safe_tflops,
)
from proofline.presentation.workload import applicable_metrics, prefill_only


def _extract_roofline_points(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract scatter points `(label, ai, perf_tflops, time_us, kind, evidence_tier)` without fabricating runtimes or splicing mismatched models."""
    pts: list[dict[str, Any]] = []
    stages = payload.get("stages")
    if isinstance(stages, list) and stages:
        for i, st in enumerate(stages[:80]):
            if not isinstance(st, dict):
                continue
            w = _finite_pos_float(_resolve_raw_metric_val(st, "W") if ("W_raw" in st or st.get("W") is not None) else _resolve_raw_metric_val(st, "flops"))
            if "Q_raw" in st or st.get("Q") is not None:
                q_src = "Q"
                q = _finite_pos_float(_resolve_raw_metric_val(st, "Q"))
            else:
                q_src = "bytes"
                q = _finite_pos_float(_resolve_raw_metric_val(st, "bytes"))
            t_src = None
            raw_t = None
            for tk in ("T_us", "time_us", "t_stage_us"):
                if f"{tk}_raw" in st or (st.get(tk) is not None and st.get(tk) != ""):
                    raw_t = _resolve_raw_metric_val(st, tk)
                    t_src = tk
                    break
            t_us = _finite_pos_float(raw_t)
            if w is not None and q is not None:
                ai = w / q
                tf = _safe_tflops(w, t_us)
                ev_t = "MEASURED" if st.get("measured") is True else "THEORETICAL_BOUND"
                pts.append(
                    {
                        "label": _safe_cell_str(st.get("name") or st.get("kind") or f"stage_{i}"),
                        "ai": round(ai, 3) if math.isfinite(ai) else None,
                        "ai_raw": ai if math.isfinite(ai) else None,
                        "tflops": round(tf, 3) if tf is not None else None,
                        "tflops_raw": tf if tf is not None else None,
                        "time_us": round(t_us, 3) if t_us is not None else None,
                        "time_us_raw": t_us,
                        "W_GFLOP": round(w / 1e9, 4),
                        "W_GFLOP_raw": w / 1e9,
                        "Q_MB": round(q / 1e6, 4),
                        "Q_MB_raw": q / 1e6,
                        "kind": _safe_cell_str(st.get("kind", "stage")),
                        "time_source": t_src,
                        "traffic_source": q_src,
                        "evidence_tier": ev_t,
                    }
                )

    def _has_plottable(items: list[dict[str, Any]]) -> bool:
        return any(
            isinstance(p.get("ai_raw"), (int, float)) and p["ai_raw"] > 0.0
            and isinstance(p.get("tflops_raw"), (int, float)) and p["tflops_raw"] > 0.0
            for p in items
        )

    if not _has_plottable(pts):
        # Fallback: evaluate Prefill and Decode independently (handles decode-only reports!)
        pd_pts: list[dict[str, Any]] = []
        for tag, wk, qk, tk in (
            ("Prefill", "W_prefill_GFLOP", "Q_prefill_MB", "T_prefill_us"),
            ("Decode", "W_decode_total_GFLOP", "Q_decode_total_MB", "T_decode_total_ms"),
        ):
            w_gf = _finite_pos_float(_resolve_raw_metric_val(payload, wk))
            q_mb = _finite_pos_float(_resolve_raw_metric_val(payload, qk))
            t_raw = _finite_pos_float(_resolve_raw_metric_val(payload, tk))
            if w_gf is not None and q_mb is not None and t_raw is not None:
                is_ms = tk.endswith("_ms")
                ai = _safe_scaled_ratio(w_gf, q_mb, 1e3)
                tf = _safe_scaled_ratio(w_gf, t_raw, 1.0 if is_ms else 1e3)
                t_us_raw = t_raw * 1e3 if is_ms else t_raw
                t_us_disp = t_us_raw if math.isfinite(t_us_raw) else None
                if tf is not None and ai is not None:
                    pd_pts.append(
                        {
                            "label": tag,
                            "ai": round(ai, 3),
                            "ai_raw": ai,
                            "tflops": round(tf, 3),
                            "tflops_raw": tf,
                            "time_us": round(t_us_disp, 2) if t_us_disp is not None else None,
                            "time_us_raw": t_us_disp,
                            "W_GFLOP": round(w_gf, 3),
                            "W_GFLOP_raw": w_gf,
                            "Q_MB": round(q_mb, 3),
                            "Q_MB_raw": q_mb,
                            "kind": tag.lower(),
                            "time_source": tk,
                            "traffic_source": qk,
                            "evidence_tier": "THEORETICAL_BOUND",
                        }
                    )
        if pd_pts:
            pts = pd_pts
        elif "W_GFLOP_raw" in payload or "W_GFLOP" in payload:
            # Strictly pair matching traffic and time models (never splice `Q_fused_MB` with `T_abs_floor_us`!)
            w_gf = _finite_pos_float(_resolve_raw_metric_val(payload, "W_GFLOP"))
            matched_pair: tuple[str, float, str, float] | None = None
            for qk, tk in (
                ("Q_fused_MB", "T_stage_fwd_us"),
                ("Q_stage_MB", "T_stage_fwd_us"),
                ("Q_MB", "T_microarch_us"),
                ("Q_fused_MB", "T_microarch_us"),
                ("Q_min_io_MB", "T_abs_floor_us"),
                ("Q_min_MB", "T_abs_floor_us"),
                ("Q_unfused_MB", "T_eager_us"),
            ):
                qv = _finite_pos_float(_resolve_raw_metric_val(payload, qk))
                tv = _finite_pos_float(_resolve_raw_metric_val(payload, tk))
                if qv is not None and tv is not None:
                    matched_pair = (qk, qv, tk, tv)
                    break
            if w_gf is not None and matched_pair is not None:
                qk, q_mb, tk, t_us = matched_pair
                ai = _safe_scaled_ratio(w_gf, q_mb, 1e3)
                tf = _safe_scaled_ratio(w_gf, t_us, 1e3)
                pts = [
                    {
                        "label": _safe_cell_str(payload.get("model", "model")),
                        "ai": round(ai, 3) if ai is not None else None,
                        "ai_raw": ai,
                        "tflops": round(tf, 3) if tf is not None else None,
                        "tflops_raw": tf,
                        "time_us": round(t_us, 3),
                        "time_us_raw": t_us,
                        "W_GFLOP": round(w_gf, 4),
                        "W_GFLOP_raw": w_gf,
                        "Q_MB": round(q_mb, 4),
                        "Q_MB_raw": q_mb,
                        "kind": _safe_cell_str(payload.get("binding", "aggregate")),
                        "time_source": tk,
                        "traffic_source": qk,
                        "evidence_tier": "THEORETICAL_BOUND",
                    }
                ]
    return pts


def _extract_waterfall_items(payload: dict[str, Any]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    presc = payload.get("prescriptions") or payload.get("advice_items") or []
    if isinstance(presc, list):
        for p in presc[:12]:
            if isinstance(p, dict):
                if "saved_us_raw" in p:
                    raw_val = p["saved_us_raw"]
                elif "saved_us" in p:
                    raw_val = p["saved_us"]
                elif "est_saved_us_raw" in p:
                    raw_val = p["est_saved_us_raw"]
                else:
                    raw_val = p.get("est_saved_us")
                saved_raw = _finite_pos_float(raw_val)
                if saved_raw is None:
                    continue
                title = _safe_cell_str(p.get("title") or p.get("code") or p.get("action") or "optimization")
                items.append(
                    {
                        "code": _safe_cell_str(p.get("code", "")),
                        "title": title,
                        "saved_us": round(saved_raw, 4),
                        "saved_us_raw": saved_raw,
                        "detail": _safe_cell_str(p.get("detail") or p.get("rationale") or p.get("action") or ""),
                    }
                )
    return items


def render_html_report(
    payload: dict[str, Any],
    *,
    out_path: str | Path | None = None,
    title: str | None = None,
    peak_tflops: float | None = None,
    bw_gbs: float | None = None,
) -> str:
    """Render a zero-dependency, offline interactive HTML Roofline + Waterfall + Table report."""
    rep_title = title or f"Proofline Report — {_safe_cell_str(payload.get('model') or payload.get('device') or 'Analysis')}"
    error: str | None = report_error(payload)
    failures: Any = payload.get("trace_errors")
    if error or failures:
        # A partial report can carry costs for the prefix. Never turn those into
        # a full-model KPI, even when a caller combines a candidate with a diff.
        reasons: dict[str, Any] = failures if isinstance(failures, dict) and failures else {"model": error}
        body: str = "".join(
            f'<section class="card" role="alert"><h2>Incomplete {_esc(side)} trace</h2>'
            f'<pre>{_esc(reason)}</pre></section>' for side, reason in reasons.items()
        )
        return _render_html_doc(
            rep_title, "Analysis stopped early &middot; full-model estimates unavailable",
            body,
            out_path=out_path,
        )
    if peak_tflops is None or bw_gbs is None:
        device, _ = parse_device_spec(settings("analysis")["gpu"])
        if peak_tflops is None:
            peak_tflops = device.peak_flops(payload.get("dtype", settings("analysis")["dtype"])) / 1e12
        if bw_gbs is None:
            bw_gbs = device.BW / 1e9
    payload = applicable_metrics(payload)
    input_only: bool = prefill_only(payload)
    pts = _extract_roofline_points(payload)
    wf = _extract_waterfall_items(payload)

    def _kpi_raw(*keys: str) -> Any:
        for kk in keys:
            if f"{kk}_raw" in payload:
                return payload[f"{kk}_raw"]
            if kk in payload and payload[kk] is not None and payload[kk] != "":
                return payload[kk]
        return None

    # Pick key scalar KPI cards cleanly using authoritative raw fields without discarding legitimate numeric zeros
    kpi_specs = [
        ("Device", payload.get("device")),
        ("Workload", "Prefill only" if input_only else None),
        ("Binding / Wall", _first_present(payload, "binding", "dominant_wall", "prefill_bound_by" if input_only else "decode_bound_by")),
        ("T_stage_fwd (us)", _kpi_raw("T_stage_fwd_us")),
        ("T_abs_floor (us)", _kpi_raw("T_abs_floor_fwd_us", "T_abs_floor_us")),
        ("T_microarch (us)", _kpi_raw("T_microarch_us", "T_microarch_floor_us")),
        ("TTFT (ms)", _kpi_raw("TTFT_ms")),
        ("Input (tok/s)", _kpi_raw("best_input_tok_per_s", "input_tokens_per_sec", "input_tok_per_s") if input_only else None),
        ("$/1M input tok", _kpi_raw("best_usd_per_1m_input_tokens", "usd_per_1m_input_tokens") if input_only and payload.get("meets_slo") is not False else None),
        ("Meets SLO?", payload.get("meets_slo") if input_only else None),
        ("TPOT (ms)", _kpi_raw("TPOT_mean_ms")),
        ("Decode (tok/s)", _kpi_raw("decode_tokens_per_sec", "best_output_tok_per_s")),
        ("$/1M out tok", _kpi_raw("best_usd_per_1m_output_tokens")),
        ("VRAM Min (GiB)", _kpi_raw("vram_total_min_GiB", "vram_total_GiB", "vram_total_model_kv_GiB")),
        ("Fits VRAM?", _first_present(payload, "fits_vram", "fits_vram_cleanly")),
    ]
    kpis = []
    for k, v in kpi_specs:
        if v is not None and v != "":
            val_s = f"{v:.3g}" if isinstance(v, float) else _safe_cell_str(v)
            kpis.append((k, val_s))

    # Build clean table rows if payload carries economics / sweep / diff rows
    table_rows_raw = (
        payload.get("economics")
        or payload.get("sweep")
        or payload.get("rows")
        or payload.get("metrics")
        or []
    )
    table_rows = [r for r in table_rows_raw if isinstance(r, dict)] if isinstance(table_rows_raw, list) else []
    table_html = ""
    if table_rows:
        is_diff_metrics_tbl = bool(table_rows_raw is payload.get("metrics"))
        if is_diff_metrics_tbl:
            pref_cols = ["metric", "unit", "baseline", "candidate", "delta", "delta_pct", "derived_status"]
            cols = [c for c in pref_cols if c in table_rows[0]]
        elif input_only or any(prefill_only(row) for row in table_rows):
            pref_cols = [
                "device", "num_gpus", "quant_label", "fits_vram", "meets_slo", "recommended_mode",
                "best_prefill_ms", "TTFT_ms", "best_input_tok_per_s", "input_tokens_per_sec",
                "input_tok_per_s", "best_usd_per_1m_input_tokens", "usd_per_1m_input_tokens",
                "vram_weights_GiB", "kv_per_seq_MiB",
            ]
            cols = [c for c in pref_cols if any(c in row for row in table_rows)]
        else:
            cols = [
                c
                for c in table_rows[0].keys()
                if not isinstance(table_rows[0][c], (dict, list)) and not str(c).startswith("_")
            ][:9]
        th = "".join(f"<th>{_esc(c)}</th>" for c in cols)
        trs = []
        for row in table_rows[:40]:
            tds = []
            for c in cols:
                v = row.get(c, "")
                if row.get("meets_slo") is False and c in ("best_prefill_ms", "best_usd_per_1m_input_tokens"):
                    s = "n/a"
                elif is_diff_metrics_tbl and c in ("baseline", "candidate", "delta", "delta_pct"):
                    raw_cand = _decode_json_safe_num(row.get(f"{c}_raw"))
                    disp_cand = raw_cand if raw_cand is not None else v
                    dp_frac_html = _parse_exact_frac_str(row.get("delta_pct_exact_fraction")) if c == "delta_pct" else None
                    if (
                        dp_frac_html is not None
                        and dp_frac_html != 0
                        and isinstance(disp_cand, (int, float))
                        and not isinstance(disp_cand, bool)
                        and disp_cand == 0
                    ):
                        s = f"{_fraction_to_decimal(dp_frac_html, prec=32):.2e}"
                    elif isinstance(disp_cand, int) and not isinstance(disp_cand, bool) and abs(disp_cand) > (1 << 53):
                        s = _format_safe_int(disp_cand)
                    elif isinstance(disp_cand, float):
                        s = f"{disp_cand:.4g}" if (disp_cand != 0.0 and abs(disp_cand) < 1e-3) else _fmt_num(disp_cand, ".3f")
                    else:
                        s = _safe_cell_str(disp_cand)
                else:
                    s = (f"{v:.4g}" if (v != 0.0 and abs(v) < 1e-3) else _fmt_num(v, ".3f")) if isinstance(v, float) else _safe_cell_str(v)
                tds.append(f"<td>{_esc(s)}</td>")
            trs.append("<tr>" + "".join(tds) + "</tr>")
        table_html = (
            '<section class="card"><h2>Comparison / Sweep Table</h2>'
            f'<div class="tbl-wrap"><table><thead><tr>{th}</tr></thead><tbody>{"".join(trs)}</tbody></table></div></section>'
        )

    raw_caveats = payload.get("runtime_caveats")
    caveat_list = raw_caveats if isinstance(raw_caveats, list) else []
    caveat_html = "".join(
        f'<p class="card">{_esc(note)}</p>' for note in caveat_list if note is not None
    )
    launch_html = ""
    launch = payload.get("launch_configs")
    if isinstance(launch, dict):
        blocks = []
        commands: Any = launch.get("commands")
        if not isinstance(commands, dict):
            # Reports produced before programmable launch recipes used flat keys.
            commands = {k: launch.get(k) for k in ("vllm", "sglang", "llama_cpp", "torchrun")}
        for backend, command in commands.items():
            if command:
                blocks.append(f"<div class='cmd-label'>{_esc(backend)}</div><pre class='cmd'>{_esc(command)}</pre>")
        if blocks:
            launch_html = f'<section class="card"><h2>Ready-to-Run Launch Commands</h2>{"".join(blocks)}</section>'

    peak_tf = _finite_pos_float(peak_tflops)
    bw_val = _finite_pos_float(bw_gbs)
    chart_data: dict[str, Any] = {'points': pts, 'waterfall': wf, 'peak_tflops': peak_tf, 'bw_gbs': bw_val}

    kpi_html = _kpi_cards_html(kpis[:8])
    body = f"""  <section class="kpis">{kpi_html}</section>
  {caveat_html}
  <div class="grid2">
    <section class="card">
      <h2>Interactive Log-Log Roofline</h2>
      <svg id="roofline" viewBox="0 0 560 320"></svg>
      <div id="inspector">Click or hover a point to inspect FLOPs, HBM traffic, and arithmetic intensity.</div>
    </section>
    <section class="card">
      <h2>Optimization Waterfall (Saved us)</h2>
      <svg id="waterfall" viewBox="0 0 560 320"></svg>
    </section>
  </div>
  {launch_html}
  {table_html}"""
    return _render_html_doc(
        rep_title,
        "Generated offline by Proofline &middot; Zero-GPU Roofline Report",
        body,
        chart="roofline",
        data=chart_data,
        out_path=out_path,
    )
