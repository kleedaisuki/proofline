"""Offline fusion blueprint and training report."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from proofline.presentation._html import _as_dict, _as_list, _esc, _render_html_doc
from proofline.presentation._numbers import (
    _finite_nonneg_float,
    _fmt_num,
)


def render_blueprint_html_report(
    bp: dict[str, Any],
    *,
    out_path: str | Path | None = None,
    title: str | None = None,
) -> str:
    """Render an offline interactive HTML report for `plan_fusion_blueprint` (kernel bars, backward & remat, Mermaid)."""
    from proofline.compiler.optimizer import (
        _infer_blueprint_has_work_standalone,
        _raw_first,
        _validate_blueprint_completeness,
        evaluate_blueprint_step_certification,
    )

    bp = _as_dict(bp)
    rep_title = title or f"Proofline Blueprint — {bp.get('model', 'Model')} on {bp.get('device', 'GPU')}"
    fwd_ks: list[dict[str, Any]] = [
        k for k in _as_list(bp.get("kernels")) if isinstance(k, dict)
    ]
    bwd_ks: list[dict[str, Any]] = [
        k for k in _as_list(bp.get("backward_kernels")) if isinstance(k, dict)
    ]
    saved: list[dict[str, Any]] = [
        s for s in _as_list(bp.get("saved_activations")) if isinstance(s, dict)
    ]
    tsum = bp.get("training_step_summary")

    # Share the EXACT canonical manifest validator & scope/step/budget certification gate with `optimizer.py`
    from proofline.compiler.optimizer import _infer_blueprint_scope

    bp_status = str(bp.get("status") or "unknown")
    inferred_bwd, inferred_eval = _infer_blueprint_scope(bp)
    has_work_bp = _infer_blueprint_has_work_standalone(bp)
    val_info = _validate_blueprint_completeness(
        bp,
        include_backward=inferred_bwd,
        raw_dag_has_work=has_work_bp,
        eval_mode=inferred_eval,
        required_dag_op_ids=None,
        all_dag_op_ids=None,
    )
    bp_cert_ev = evaluate_blueprint_step_certification(bp, val_info)
    bp_whole_feasible = bool(bp_cert_ev["whole_plan_feasible"])
    bp_certified = bool(bp_cert_ev["certified"])
    fwd_sp_v = bp_cert_ev["fwd_speedup_x"]
    if not bp_whole_feasible:
        fwd_sp_txt = "INFEASIBLE"
    elif fwd_sp_v is not None:
        fwd_sp_txt = f"{_fmt_num(fwd_sp_v, '.2f')}x" + ("" if bp_cert_ev["fwd_certified"] else " (uncertified)")
    elif bp_cert_ev.get("fwd_speedup_conflict"):
        fwd_sp_txt = "SPEEDUP CONFLICT"
    elif bp_cert_ev.get("fwd_speedup_withheld"):
        fwd_sp_txt = "SPEEDUP WITHHELD"
    elif not bp_cert_ev.get("fwd_bounds_consistent"):
        fwd_sp_txt = "BOUNDS INCONSISTENT"
    elif bp_certified:
        fwd_sp_txt = "SPEEDUP N/A"
    else:
        fwd_sp_txt = "UNCERTIFIED"

    hbm_red_v = bp_cert_ev.get("hbm_reduction_x")
    if not bp_whole_feasible:
        hbm_red_txt = "INFEASIBLE"
    elif hbm_red_v is not None:
        hbm_red_txt = f"{_fmt_num(hbm_red_v, '.2f')}x" + ("" if bp_cert_ev.get("hbm_reduction_verified") else " (uncertified)")
    else:
        hbm_red_txt = "UNCERTIFIED"
    status_suffix = "" if bp_certified else (" [UNCERTIFIED]" if bp_whole_feasible else " [INFEASIBLE/PARTIAL]")

    bp_hbm_u_v = _raw_first(bp, "HBM_unfused_MB_raw", "HBM_unfused_MB")
    bp_hbm_f_v = _raw_first(bp, "HBM_fused_MB_raw", "HBM_fused_MB")
    bp_t_u_v = _raw_first(bp, "T_unfused_est_us_raw", "T_unfused_est_us")
    bp_t_f_v = _raw_first(bp, "T_fused_est_us_raw", "T_fused_est_us")
    n_kf_decl = bp.get("n_kernels_fused")
    n_kf_disp: Any = n_kf_decl if (isinstance(n_kf_decl, int) and not isinstance(n_kf_decl, bool)) else (f"{len(fwd_ks)} (parsed)" if fwd_ks else 0)
    kpis = [
        ("Device / Dtype", f"{bp.get('device', '')} ({bp.get('dtype', '')})"),
        ("Status / Phase", f"{bp_status} / {bp.get('phase') or ('fwd_bwd' if inferred_bwd else 'fwd')}{status_suffix}"),
        ("Ops -> Kernels", f"{bp.get('n_ops_unfused', 0)} -> {n_kf_disp}"),
        ("HBM Reduction", f"{_fmt_num(bp_hbm_u_v, '.2f')} -> {_fmt_num(bp_hbm_f_v, '.2f')} MB ({hbm_red_txt})"),
        ("Est Fwd (us)", f"{_fmt_num(bp_t_u_v, '.1f')} -> {_fmt_num(bp_t_f_v, '.1f')} ({fwd_sp_txt})"),
    ]
    if isinstance(tsum, dict):
        step_sp_v = bp_cert_ev["step_speedup_x"]
        bud_st = str(bp_cert_ev.get("budget_status") or "")
        if not bp_whole_feasible:
            step_sp_txt = "INFEASIBLE"
        elif step_sp_v is not None:
            step_sp_txt = f"{_fmt_num(step_sp_v, '.2f')}x" + ("" if bp_cert_ev["step_certified"] else " (uncertified)")
        elif bud_st == "exceeded":
            step_sp_txt = "BUDGET EXCEEDED"
        elif bud_st in ("inconsistent_budget_report", "inconsistent_upstream_budget_report", "invalid_budget", "invalid_budget_flag"):
            step_sp_txt = "BUDGET INVALID"
        elif not bp_cert_ev.get("baseline_budget_ok"):
            step_sp_txt = "BASELINE UNVERIFIED"
        elif bp_cert_ev.get("step_speedup_conflict"):
            step_sp_txt = "SPEEDUP CONFLICT"
        elif bp_cert_ev.get("step_speedup_withheld"):
            step_sp_txt = "SPEEDUP WITHHELD"
        elif bp_certified:
            step_sp_txt = "SPEEDUP N/A"
        else:
            step_sp_txt = "UNCERTIFIED"
        ts_u_v = _raw_first(tsum, "t_step_unfused_us_raw", "t_step_unfused_us")
        ts_f_v = _raw_first(tsum, "t_step_fused_us_raw", "t_step_fused_us")
        kpis.append(
            ("Joint Step (us)", f"{_fmt_num(ts_u_v, '.1f')} -> {_fmt_num(ts_f_v, '.1f')} ({step_sp_txt})")
        )
    kpi_html = "".join(
        f'<div class="kpi"><div class="kpi-k">{_esc(k)}</div><div class="kpi-v">{_esc(v)}</div></div>'
        for k, v in kpis
    )

    # Resolve ONE validated non-negative finite latency per kernel in Python matching optimizer rules
    def _resolve_kernel_lat(kd: dict[str, Any]) -> tuple[float | None, bool]:
        entries: list[tuple[float, bool]] = []
        had_decl = False
        any_null_raw = False
        for rk, dk in (("T_fused_us_raw", "T_fused_us"), ("t_est_us_raw", "t_est_us")):
            has_r = rk in kd
            has_d = dk in kd and kd.get(dk) is not None
            if has_r or has_d:
                had_decl = True
            if has_r and kd[rk] is None:
                any_null_raw = True
                if has_d:
                    return None, True
                continue
            if has_r and kd[rk] is not None:
                rv = _finite_nonneg_float(kd[rk])
                if rv is None:
                    return None, True
                if has_d:
                    dv_chk = _finite_nonneg_float(kd[dk])
                    if dv_chk is None:
                        return None, True
                    if (rv == 0.0) != (dv_chk == 0.0) or abs(rv - dv_chk) > max(0.015, 1e-3 * max(rv, dv_chk)):
                        return None, True
                entries.append((rv, True))
            elif has_d:
                dv = _finite_nonneg_float(kd[dk])
                if dv is None:
                    return None, True
                entries.append((dv, False))
        if any_null_raw:
            return None, True
        if len(entries) == 2:
            (v1, is_r1), (v2, is_r2) = entries
            if is_r1 and is_r2:
                if v1 != v2:
                    return None, True
            elif (v1 == 0.0) != (v2 == 0.0) or abs(v1 - v2) > max(0.015, 1e-3 * max(v1, v2)):
                return None, True
        for val_e, is_r_e in entries:
            if is_r_e:
                return val_e, False
        return (entries[0][0], False) if entries else (None, had_decl)

    # List membership (`kernels` vs `backward_kernels`) is authoritative over inner `phase` keys
    all_ks = []
    for k in fwd_ks:
        lat_k, lat_bad = _resolve_kernel_lat(k)
        all_ks.append({**k, "phase": "fwd", "validated_latency_us": lat_k, "latency_invalid": lat_bad})
    for k in bwd_ks:
        lat_k, lat_bad = _resolve_kernel_lat(k)
        all_ks.append({**k, "phase": "bwd", "validated_latency_us": lat_k, "latency_invalid": lat_bad})
    k_rows = []
    for kc in all_ks:
        role = (kc.get("bwd_role") or "bwd") if kc["phase"] == "bwd" else "fwd"
        inf = " [INFEASIBLE]" if kc.get("infeasible") else (" [LATENCY_INVALID]" if kc.get("latency_invalid") else "")
        k_t_v = kc["validated_latency_us"]
        lat_cell = f"{_fmt_num(k_t_v, '.2f')} us" if k_t_v is not None else "n/a"
        k_rows.append(
            "<tr>"
            f"<td>{_esc(kc.get('kernel_id'))}</td>"
            f"<td>{_esc(role)}</td>"
            f"<td>{_esc(kc.get('backend'))}</td>"
            f"<td>{_esc(kc.get('title'))}{inf}</td>"
            f"<td>{_fmt_num(kc.get('est_smem_kb'), '.1f')}/{_fmt_num(kc.get('smem_limit_kb'), '.0f')} KiB</td>"
            f"<td>~{_esc(kc.get('est_regs_per_thread', 'n/a'))} ({_esc(kc.get('register_spill_risk', '-'))})</td>"
            f"<td>{_fmt_num(kc.get('est_occupancy_pct'), '.0f')}%</td>"
            f"<td>{lat_cell}</td>"
            "</tr>"
        )

    saved_html = ""
    if saved:
        s_rows = []
        for sa in saved:
            raw_sh = sa.get("shape")
            if isinstance(raw_sh, (list, tuple)):
                sh = "x".join(str(d) for d in raw_sh) or "scalar"
            elif raw_sh is None:
                sh = "scalar"
            else:
                sh = str(raw_sh)
            raw_b = _finite_nonneg_float(sa.get("bytes"))
            if raw_b is None:
                sz_txt = "n/a"
            elif raw_b == 0.0:
                sz_txt = "0 B"
            elif raw_b < 1024.0:
                sz_txt = f"{int(raw_b)} B" if raw_b % 1 == 0 else f"{_fmt_num(raw_b, '.2f')} B"
            elif raw_b < 1e6:
                sz_txt = f"{_fmt_num(raw_b / 1024.0, '.2f')} KiB"
            else:
                sz_txt = f"{_fmt_num(raw_b / 1e6, '.3f')} MB"
            s_rows.append(
                "<tr>"
                f"<td>{_esc(sa.get('tensor_id'))}</td>"
                f"<td>{_esc(sh)}</td>"
                f"<td>{_esc(sz_txt)}</td>"
                f"<td>{_esc(sa.get('decision'))}</td>"
                f"<td>{_esc(sa.get('reason'))}</td>"
                "</tr>"
            )
        saved_html = (
            '<section class="card"><h2>Saved Activations &amp; Rematerialization Plan</h2>'
            '<div class="tbl-wrap"><table><thead><tr>'
            "<th>Tensor</th><th>Shape</th><th>Size</th><th>Decision</th><th>Reason</th>"
            f'</tr></thead><tbody>{"".join(s_rows)}</tbody></table></div></section>'
        )

    def _chart_kernel_entry(kd: dict[str, Any], phase_lbl: str) -> dict[str, Any]:
        lat_c, bad_c = _resolve_kernel_lat(kd)
        return {**kd, "phase": phase_lbl, "validated_latency_us": lat_c, "latency_invalid": bad_c}

    if bwd_ks:
        chart_ks = (
            [_chart_kernel_entry(k, "fwd") for k in fwd_ks[:5]]
            + [_chart_kernel_entry(k, "bwd") for k in bwd_ks[:5]]
        )
    else:
        chart_ks = [_chart_kernel_entry(k, "fwd") for k in fwd_ks[:10]]
    trunc_note = (
        f"Showing {len(chart_ks)} of {len(all_ks)} total kernels ({len(fwd_ks)} fwd, {len(bwd_ks)} bwd); full list in table below."
        if len(all_ks) > len(chart_ks)
        else ""
    )

    mermaid_src = str(bp.get("mermaid") or "")
    chart_data: dict[str, Any] = {'kernels': chart_ks, 'truncation_note': trunc_note}

    body = f"""  <section class="kpis">{kpi_html}</section>
  <section class="card">
    <h2>Fused Kernel Latency &amp; Resource Profile</h2>
    <svg id="kbarchart" viewBox="0 0 960 286"></svg>
    {f'<div class="sub" style="margin-top:8px">{_esc(trunc_note)}</div>' if trunc_note else ''}
  </section>
  <section class="card">
    <h2>Kernel Contracts</h2>
    <div class="tbl-wrap"><table><thead><tr>
      <th>ID</th><th>Role</th><th>Backend</th><th>Title</th><th>SMEM</th><th>Regs</th><th>Occ</th><th>Est Latency</th>
    </tr></thead><tbody>{"".join(k_rows)}</tbody></table></div>
  </section>
  {saved_html}
  <section class="card">
    <h2>Mermaid Dataflow Graph</h2>
    <pre class="code">{_esc(mermaid_src)}</pre>
  </section>"""
    return _render_html_doc(
        rep_title,
        "Generated offline by Proofline &middot; Kernel Fusion Blueprint",
        body,
        chart="blueprint",
        data=chart_data,
        out_path=out_path,
    )
