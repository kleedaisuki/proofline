"""Relate observed discrepancies to PTX and rounding-bound evidence."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

from proofline.experiments.errors.scalars import (
    _finite_float_or_none,
)


def _run_ptx_static_error_check(
    *,
    ptx_source: str | Path | None,
    triton_kernel: Any | None,
    fp_spec: str | list[dict[str, Any]] | None,
    dtype_key: str,
    rtol: float,
    atol: float,
    observed_abs_diff: float | None,
    has_structural_mismatch: bool = False,
    has_nonfinite_mismatch: bool | None = None,
) -> dict[str, Any] | None:
    if ptx_source is None and triton_kernel is None and fp_spec is None:
        return None
    from proofline.evidence.ptx_verify import (
        infer_fp_error_bound,
        verify_ptx_kernel,
        verify_triton_kernel,
    )

    tol_d: dict[str, Any] = (
        {"mode": "equal"}
        if (float(atol) == 0.0 and float(rtol) == 0.0)
        else {"mode": "allclose", "atol": float(atol), "rtol": float(rtol)}
    )
    source_bounds: dict[str, float] = {}
    sources_meta: dict[str, dict[str, Any]] = {}
    inconclusive_reasons: list[str] = []
    out: dict[str, Any] = {
        "status": "pass",
        "analysis_complete": True,
        "budget_exhausted": False,
        "inconclusive_reasons": inconclusive_reasons,
        "sources": sources_meta,
        "findings": [],
        "theoretical_max_total_error": None,
        "source_bounds": source_bounds,
        "artifact_binding": "user_supplied_unverified",
        "exceeds_static_rounding_bound": False,
        "observed_nonfinite": False,
    }

    _status_rank = {"pass": 0, "warn": 1, "inconclusive": 2, "parse_error": 3, "fail": 4}

    def _bump_status(new_st: str) -> None:
        ns = str(new_st or "pass").strip().lower()
        if _status_rank.get(ns, 2) > _status_rank.get(str(out["status"]), 0):
            out["status"] = ns

    def _record_bound(src_name: str, mt: float | None) -> None:
        if mt is None:
            return
        source_bounds[src_name] = mt
        cur = out["theoretical_max_total_error"]
        out["theoretical_max_total_error"] = mt if cur is None else min(cur, mt)

    def _collect_bound_findings(src_name: str, rep: Mapping[str, Any]) -> None:
        if not isinstance(rep, Mapping):
            out["analysis_complete"] = False
            _bump_status("inconclusive")
            inconclusive_reasons.append(f"{src_name}: static verification returned non-mapping report")
            sources_meta[src_name] = {
                "status": "inconclusive",
                "ok": False,
                "analysis_complete": False,
                "budget_exhausted": False,
            }
            return
        st = str(rep.get("status") or "").strip().lower()
        ok_v = rep.get("ok")
        comp = rep.get("analysis_complete")
        b_ex = bool(rep.get("budget_exhausted"))
        ptx_sub = rep.get("ptx_audit")
        if isinstance(ptx_sub, Mapping):
            if ptx_sub.get("analysis_complete") is False:
                comp = False
            if ptx_sub.get("budget_exhausted"):
                b_ex = True
            sub_st = str(ptx_sub.get("status") or "").strip().lower()
            if sub_st and sub_st not in ("pass", "warn") and _status_rank.get(sub_st, 2) > _status_rank.get(st or "pass", 0):
                st = sub_st
        missing_req_fields = (not st) or (not isinstance(ok_v, bool))
        is_incomp = bool(
            missing_req_fields
            or comp is False
            or b_ex
            or (st not in ("pass", "warn", "fail"))
        )
        can_certify_bound = bool((not is_incomp) and (ok_v is True) and st in ("pass", "warn"))
        eff_src_st = st if st else "inconclusive"
        if missing_req_fields:
            eff_src_st = "inconclusive"
        elif comp is False or b_ex or st in ("inconclusive", "parse_error"):
            if eff_src_st in ("pass", "warn", ""):
                eff_src_st = "inconclusive"
        elif ok_v is False and eff_src_st in ("pass", "warn", ""):
            eff_src_st = "fail"
        sources_meta[src_name] = {
            "status": eff_src_st,
            "ok": bool(ok_v) if isinstance(ok_v, bool) else False,
            "analysis_complete": (
                False
                if (missing_req_fields or comp is False or b_ex or eff_src_st in ("inconclusive", "parse_error"))
                else (bool(comp) if comp is not None else True)
            ),
            "budget_exhausted": b_ex,
        }
        _bump_status(eff_src_st)
        if missing_req_fields:
            out["analysis_complete"] = False
            inconclusive_reasons.append(
                f"{src_name}: malformed or empty static verification report (status={st!r}, ok={ok_v!r})"
            )
        elif comp is False or b_ex or st in ("inconclusive", "parse_error"):
            out["analysis_complete"] = False
            out["budget_exhausted"] = bool(out["budget_exhausted"] or b_ex)
            inconclusive_reasons.append(
                f"{src_name}: status={eff_src_st}, analysis_complete={comp}, budget_exhausted={b_ex}"
            )
        for f in (rep.get("findings") or []):
            if not isinstance(f, Mapping):
                continue
            code = str(f.get("code") or "")
            sev = str(f.get("severity") or "")
            if (
                sev == "high"
                or is_incomp
                or ok_v is False
                or any(tag in code for tag in ("FP-", "NAN", "INT32", "TMA", "UNALIGNED", "LOOP", "RACE", "BARRIER", "OPAQUE", "INCOMPLETE", "PARSE"))
            ):
                out["findings"].append(
                    {
                        "code": code,
                        "category": f.get("category"),
                        "severity": sev,
                        "line": f.get("line"),
                        "message": f.get("message"),
                        "counterexample": f.get("counterexample"),
                    }
                )
        kernel_entries: list[tuple[str, Mapping[str, Any]]] = []
        seen_fp_ids: set[int] = set()
        for idx_k, k_rep in enumerate(rep.get("kernels") or []):
            if isinstance(k_rep, Mapping) and isinstance(k_rep.get("fp_error_bound"), Mapping):
                fb_k = k_rep["fp_error_bound"]
                seen_fp_ids.add(id(fb_k))
                k_name = str(k_rep.get("name") or k_rep.get("kernel_name") or f"kernel_{idx_k}")
                kernel_entries.append((k_name, fb_k))
        if isinstance(ptx_sub, Mapping):
            for idx_k, k_rep in enumerate(ptx_sub.get("kernels") or []):
                if isinstance(k_rep, Mapping) and isinstance(k_rep.get("fp_error_bound"), Mapping):
                    fb_k = k_rep["fp_error_bound"]
                    if id(fb_k) not in seen_fp_ids:
                        seen_fp_ids.add(id(fb_k))
                        k_name = str(k_rep.get("name") or k_rep.get("kernel_name") or f"kernel_{idx_k}")
                        kernel_entries.append((k_name, fb_k))
        fp_b_top = rep.get("fp_error_bound")
        if isinstance(fp_b_top, Mapping) and id(fp_b_top) not in seen_fp_ids and not kernel_entries:
            kernel_entries.append((src_name, fp_b_top))
        is_multi_kernel = len(kernel_entries) > 1
        src_bound_certified = False
        src_bound_issue = False
        certified_kernel_bounds: list[tuple[str, float]] = []
        for k_label, fp_b in kernel_entries:
            fp_b_st = str(fp_b.get("status") or "").strip().lower()
            fp_b_tol_st = str(fp_b.get("tol_status") or "").strip().lower()
            fp_b_within = fp_b.get("within_tol")
            fp_b_dom_bad = (fp_b.get("domain_valid") is False) or bool(fp_b.get("may_overflow"))
            fp_b_refuted = fp_b_st in ("refuted", "fail", "error", "parse_error") or fp_b_tol_st in ("refuted", "fail")
            fp_b_unproved = (
                fp_b_within is False
                or fp_b_tol_st == "unproved"
                or fp_b_st in ("inconclusive", "incomplete")
            )
            fp_b_comp = fp_b.get("analysis_complete")
            fp_b_bex = bool(fp_b.get("budget_exhausted"))
            fp_b_incomplete = bool(
                fp_b.get("slice_truncated")
                or fp_b.get("unmodeled_ops")
                or (fp_b_comp is False)
                or fp_b_bex
                or fp_b_st == "unavailable"
            )
            if fp_b_dom_bad:
                src_bound_issue = True
                _bump_status("fail")
                sources_meta[src_name]["ok"] = False
                if sources_meta[src_name]["status"] in ("pass", "warn"):
                    sources_meta[src_name]["status"] = "fail"
                out["findings"].append(
                    {
                        "code": "STATIC-FP-DOMAIN-OR-OVERFLOW",
                        "category": "fp_tolerance",
                        "severity": "high",
                        "line": None,
                        "message": str(fp_b.get("domain_issue") or f"{src_name}: Static FP range/domain or overflow violation"),
                        "counterexample": None,
                    }
                )
            elif fp_b_refuted:
                src_bound_issue = True
                _bump_status("fail")
                sources_meta[src_name]["ok"] = False
                if sources_meta[src_name]["status"] in ("pass", "warn"):
                    sources_meta[src_name]["status"] = "fail"
                out["findings"].append(
                    {
                        "code": "STATIC-FP-TOLERANCE-REFUTED",
                        "category": "fp_tolerance",
                        "severity": "high",
                        "line": None,
                        "message": (
                            f"{src_name}: Nested static FP error bound refuted "
                            f"(status={fp_b_st or fp_b_tol_st}, max_total_error={fp_b.get('max_total_error')})"
                        ),
                        "counterexample": None,
                    }
                )
            elif fp_b_unproved:
                src_bound_issue = True
                _bump_status("inconclusive")
                out["analysis_complete"] = False
                sources_meta[src_name]["ok"] = False
                sources_meta[src_name]["analysis_complete"] = False
                if sources_meta[src_name]["status"] in ("pass", "warn"):
                    sources_meta[src_name]["status"] = "inconclusive"
                inconclusive_reasons.append(
                    f"{src_name}: nested fp_error_bound not proved (status={fp_b_st!r}, tol_status={fp_b_tol_st!r}, within_tol={fp_b_within!r})"
                )
                out["findings"].append(
                    {
                        "code": "STATIC-FP-TOLERANCE-UNPROVED",
                        "category": "fp_tolerance",
                        "severity": "high",
                        "line": None,
                        "message": (
                            f"{src_name}: Nested static FP error bound not proved within tolerance "
                            f"(status={fp_b_st or fp_b_tol_st or 'unproved'}, max_total_error={fp_b.get('max_total_error')})"
                        ),
                        "counterexample": None,
                    }
                )
            elif fp_b_incomplete:
                src_bound_issue = True
                _bump_status("inconclusive")
                out["analysis_complete"] = False
                out["budget_exhausted"] = bool(out["budget_exhausted"] or fp_b_bex)
                sources_meta[src_name]["ok"] = False
                sources_meta[src_name]["analysis_complete"] = False
                sources_meta[src_name]["budget_exhausted"] = bool(sources_meta[src_name]["budget_exhausted"] or fp_b_bex)
                if sources_meta[src_name]["status"] in ("pass", "warn"):
                    sources_meta[src_name]["status"] = "inconclusive"
                inconclusive_reasons.append(
                    f"{src_name}: nested fp_error_bound incomplete "
                    f"(status={fp_b_st!r}, slice_truncated={bool(fp_b.get('slice_truncated'))}, "
                    f"unmodeled_ops={bool(fp_b.get('unmodeled_ops'))}, analysis_complete={fp_b_comp!r}, budget_exhausted={fp_b_bex})"
                )
            elif can_certify_bound:
                fp_b_mte = _finite_float_or_none(fp_b.get("max_total_error"))
                if fp_b_mte is not None and fp_b_mte >= 0.0:
                    certified_kernel_bounds.append((k_label, fp_b_mte))
                    src_bound_certified = True
                else:
                    src_bound_issue = True
                    _bump_status("inconclusive")
                    out["analysis_complete"] = False
                    sources_meta[src_name]["ok"] = False
                    sources_meta[src_name]["analysis_complete"] = False
                    if sources_meta[src_name]["status"] in ("pass", "warn"):
                        sources_meta[src_name]["status"] = "inconclusive"
                    inconclusive_reasons.append(
                        f"{src_name}: nested fp_error_bound missing usable finite max_total_error (got {fp_b.get('max_total_error')!r})"
                    )
        if is_multi_kernel:
            # Never collapse independent bounds from multiple distinct kernels with min() or overwrite source_bounds[src_name].
            for idx_cb, (k_lbl, k_mt) in enumerate(certified_kernel_bounds):
                sb_key = f"{src_name}:{k_lbl}"
                if sb_key in source_bounds:
                    sb_key = f"{sb_key}#{idx_cb}"
                source_bounds[sb_key] = k_mt
            _bump_status("inconclusive")
            out["analysis_complete"] = False
            sources_meta[src_name]["ok"] = False
            sources_meta[src_name]["analysis_complete"] = False
            if sources_meta[src_name]["status"] in ("pass", "warn"):
                sources_meta[src_name]["status"] = "inconclusive"
            inconclusive_reasons.append(
                f"{src_name}: multiple kernels ({len(kernel_entries)}) have independent FP error bounds; "
                "refusing to collapse multi-kernel bounds into a single scalar bound without kernel-to-output binding"
            )
        elif certified_kernel_bounds and (not src_bound_issue):
            _record_bound(src_name, certified_kernel_bounds[0][1])
        if can_certify_bound and (not src_bound_certified) and (not src_bound_issue):
            _bump_status("inconclusive")
            out["analysis_complete"] = False
            sources_meta[src_name]["ok"] = False
            sources_meta[src_name]["analysis_complete"] = False
            if sources_meta[src_name]["status"] in ("pass", "warn"):
                sources_meta[src_name]["status"] = "inconclusive"
            inconclusive_reasons.append(
                f"{src_name}: static verification produced no certified finite FP error bound"
            )

    if fp_spec is not None:
        # `ptx_verify.infer_fp_error_bound()` omits `"status"` and certifies via
        # `kind`, `domain_valid`, `may_overflow`, `within_tol`, and `tol_status`.
        # When `"status"` or `"ok"` IS present on the report, validate it strictly.
        fb = infer_fp_error_bound(fp_spec, dtype=dtype_key, spec_tol=tol_d)
        fb_is_map = isinstance(fb, Mapping)
        fb_has_status = bool(fb_is_map and ("status" in fb))
        fb_st = str(fb.get("status") or "").strip().lower() if fb_is_map else ""
        fb_ok_present = bool(fb_is_map and ("ok" in fb))
        fb_ok_val = fb.get("ok") if fb_ok_present else None
        fb_tol_st = str(fb.get("tol_status") or "").strip().lower() if fb_is_map else ""
        fb_within = fb.get("within_tol") if fb_is_map else None
        fb_comp = fb.get("analysis_complete") if fb_is_map else None
        fb_bex = bool(fb.get("budget_exhausted")) if fb_is_map else False
        fb_dom_bad = bool(fb_is_map and ((fb.get("domain_valid") is False) or bool(fb.get("may_overflow"))))
        fb_st_failed = bool(fb_st in ("fail", "refuted") or (fb_ok_present and fb_ok_val is False))
        fb_tol_refuted = bool(fb_tol_st in ("refuted", "fail") or fb_st_failed)
        fb_st_incomp = bool(fb_has_status and fb_st not in ("pass", "ok", "warn", "fail", "refuted"))
        fb_incomplete = bool(
            fb_is_map
            and (
                bool(fb.get("slice_truncated"))
                or bool(fb.get("unmodeled_ops"))
                or (fb_comp is False)
                or fb_bex
                or fb_st_incomp
                or fb_st in ("unavailable", "inconclusive", "incomplete", "error", "parse_error")
            )
        )
        fb_has_kind = bool(fb_is_map and isinstance(fb.get("kind"), str) and bool(str(fb.get("kind")).strip()))
        fb_mte = _finite_float_or_none(fb.get("max_total_error")) if fb_is_map else None
        fb_missing_bound = bool(
            fb_is_map
            and (not fb_dom_bad)
            and (not fb_tol_refuted)
            and (not fb_incomplete)
            and (fb_mte is None or fb_mte < 0.0)
        )
        fb_malformed = bool(
            (not fb_is_map)
            or fb_missing_bound
            or (
                (not fb_dom_bad)
                and (not fb_tol_refuted)
                and (not fb_incomplete)
                and (
                    "domain_valid" not in fb
                    or not isinstance(fb.get("domain_valid"), bool)
                    or not isinstance(fb_within, bool)
                    or not fb_tol_st
                    or (fb_ok_present and not isinstance(fb_ok_val, bool))
                    or ((not fb_has_status) and (not fb_has_kind or "may_overflow" not in fb or not isinstance(fb.get("may_overflow"), bool)))
                )
            )
        )
        fb_tol_bad = bool((fb_within is not True) or (fb_tol_st != "proved"))
        if fb_is_map and (not fb_dom_bad) and (not fb_tol_refuted) and (not fb_malformed) and (not fb_incomplete) and (not fb_tol_bad):
            _record_bound("fp_spec", fb_mte)
        if fb_dom_bad:
            _bump_status("fail")
            if fb_incomplete:
                out["analysis_complete"] = False
            out["budget_exhausted"] = bool(out["budget_exhausted"] or fb_bex)
            out["findings"].append(
                {
                    "code": "STATIC-FP-DOMAIN-OR-OVERFLOW",
                    "category": "fp_tolerance",
                    "severity": "high",
                    "line": None,
                    "message": str(fb.get("domain_issue") or "Static FP range/domain violation"),
                    "counterexample": None,
                }
            )
        elif fb_tol_refuted:
            _bump_status("fail")
            if fb_incomplete:
                out["analysis_complete"] = False
            out["budget_exhausted"] = bool(out["budget_exhausted"] or fb_bex)
            out["findings"].append(
                {
                    "code": "STATIC-FP-STATUS-FAIL" if (fb_st_failed and fb_tol_st not in ("refuted", "fail")) else "STATIC-FP-TOLERANCE-REFUTED",
                    "category": "fp_tolerance",
                    "severity": "high",
                    "line": None,
                    "message": (
                        f"Static FP error bound ({fb.get('max_total_error')}) failed verification "
                        f"(status={fb_st or 'fail'}, ok={fb_ok_val!r}, tol_status={fb_tol_st or 'refuted'}, tol_margin={fb.get('tol_margin')})"
                    ),
                    "counterexample": None,
                }
            )
        elif fb_incomplete:
            _bump_status("inconclusive")
            out["analysis_complete"] = False
            out["budget_exhausted"] = bool(out["budget_exhausted"] or fb_bex)
            inconclusive_reasons.append(
                f"fp_spec: static FP error bound incomplete "
                f"(status={fb_st!r}, slice_truncated={bool(fb.get('slice_truncated'))}, "
                f"unmodeled_ops={bool(fb.get('unmodeled_ops'))}, analysis_complete={fb_comp!r}, budget_exhausted={fb_bex})"
            )
        elif fb_malformed:
            _bump_status("inconclusive")
            out["analysis_complete"] = False
            inconclusive_reasons.append(
                f"fp_spec: empty or incomplete static FP error bound report (status={fb_st!r}, tol_status={fb_tol_st!r}, within_tol={fb_within!r})"
            )
        elif fb_tol_bad:
            _bump_status("inconclusive")
            out["analysis_complete"] = False
            inconclusive_reasons.append(
                f"fp_spec: static tolerance certificate not proved (tol_status={fb_tol_st or 'unproved'}, within_tol={fb_within})"
            )
            out["findings"].append(
                {
                    "code": "STATIC-FP-TOLERANCE-UNPROVED",
                    "category": "fp_tolerance",
                    "severity": "high",
                    "line": None,
                    "message": (
                        f"Static FP error bound ({fb.get('max_total_error')}) does not satisfy requested tolerance "
                        f"rtol={rtol}, atol={atol} (tol_status={fb_tol_st or 'unproved'}, tol_margin={fb.get('tol_margin')})"
                    ),
                    "counterexample": None,
                }
            )
        sources_meta["fp_spec"] = {
            "status": (
                "fail"
                if (fb_dom_bad or fb_tol_refuted)
                else ("inconclusive" if (fb_incomplete or fb_malformed or fb_tol_bad) else "pass")
            ),
            "ok": bool((not fb_dom_bad) and (not fb_tol_refuted) and (not fb_incomplete) and (not fb_malformed) and (not fb_tol_bad)),
            "analysis_complete": bool(
                (not fb_incomplete)
                and (not fb_malformed)
                and (fb_dom_bad or fb_tol_refuted or not fb_tol_bad)
            ),
            "budget_exhausted": fb_bex,
            "within_tol": fb_within,
            "tol_status": fb_tol_st or None,
        }
        out["fp_trace"] = (fb.get("trace") or [])[:16] if fb_is_map else []

    if ptx_source is not None:
        vp = verify_ptx_kernel(ptx_source, spec_tol=tol_d)
        _collect_bound_findings("ptx", vp)

    if triton_kernel is not None:
        vt = verify_triton_kernel(triton_kernel, dtype=dtype_key, spec_tol=tol_d)
        _collect_bound_findings("triton", vt)

    th_err = out["theoretical_max_total_error"]
    if th_err is not None and not has_structural_mismatch and observed_abs_diff is not None:
        if not math.isfinite(observed_abs_diff):
            out["observed_nonfinite"] = (
                bool(has_nonfinite_mismatch)
                if has_nonfinite_mismatch is not None
                else True
            )
            out["exceeds_static_rounding_bound"] = True
        elif observed_abs_diff > th_err:
            out["exceeds_static_rounding_bound"] = True
    return out
