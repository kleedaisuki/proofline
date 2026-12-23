"""Human-readable performance diffs with exact decision boundaries."""

from __future__ import annotations

import html
import math
from decimal import ROUND_HALF_EVEN, Context, Decimal
from fractions import Fraction
from typing import Any

from proofline.presentation._numbers import (
    _INT_STR_SAFE_BITS,
    _decode_json_safe_num,
    _format_exact_frac_str,
    _format_safe_int,
    _fraction_to_decimal,
    _parse_exact_frac_str,
    _safe_cell_str,
)


def _format_gate_pair_consistent(
    val_r: float,
    max_r: float,
    *,
    reg_frac: Fraction | None,
    lim_frac: Fraction | None,
    exact_cmp: str | None,
    gate_passed: bool,
) -> tuple[str, str, str]:
    """Format `(regression, limit)` with shared adaptive precision immune to huge magnitudes or tiny exact fractions."""
    rf = reg_frac if reg_frac is not None else Fraction.from_float(val_r)
    lf = lim_frac if lim_frac is not None else Fraction.from_float(max_r)
    cmp_rel = exact_cmp if exact_cmp in ("<", "=", ">") else ("<" if rf < lf else ("=" if rf == lf else ">"))

    def _frac_int_digits(fr: Fraction) -> int:
        q = abs(fr.numerator) // max(1, fr.denominator)
        if q <= 0:
            return 1
        return max(1, int(math.floor((q.bit_length() - 1) * math.log10(2.0))) + 1)

    max_int_d = max(_frac_int_digits(rf), _frac_int_digits(lf))
    dec_prec = max(64, min(max_int_d, 2000) + 48)

    def _order_ok(rd: Decimal, ld: Decimal) -> bool:
        # Never allow a true nonzero regression or nonzero limit to be erased to 0.00%
        if rf != 0 and rd == 0:
            return False
        if lf != 0 and ld == 0:
            return False
        if cmp_rel == "=":
            return rd == ld
        if cmp_rel == "<":
            return rd < ld
        return rd > ld

    # Scientific notation branch when values are huge (>=1e15%) OR either value is tiny non-zero (<1e-4%)
    tiny_nonzero = (
        (rf != 0 and abs(rf) < Fraction(1, 10000))
        or (lf != 0 and abs(lf) < Fraction(1, 10000))
    )
    if max_int_d >= 16 or tiny_nonzero:
        r_dec = _fraction_to_decimal(rf, prec=dec_prec)
        l_dec = _fraction_to_decimal(lf, prec=dec_prec)
        for sd in range(4, 36):
            ctx = Context(prec=sd + 1, rounding=ROUND_HALF_EVEN, Emin=-999999999, Emax=999999999)
            rq = ctx.plus(r_dec)
            lq = ctx.plus(l_dec)
            if _order_ok(rq, lq):
                reg_s = f"{rq:+.{sd}e}%"
                lim_s = f"{lq:.{sd}e}%"
                return reg_s, lim_s, ""
        reg_s = f"{r_dec:+.17e}%"
        lim_s = f"{l_dec:.17e}%"
        note = f" [exact {_format_exact_frac_str(rf)}% {cmp_rel} limit]" if cmp_rel != "=" else ""
        return reg_s, lim_s, note

    # Fixed-decimal shared precision branch with dynamically sized Context precision (NEVER hits Decimal InvalidOperation!)
    r_dec = _fraction_to_decimal(rf, prec=dec_prec)
    l_dec = _fraction_to_decimal(lf, prec=dec_prec)
    for nd in range(2, 36):
        q = Decimal((0, (1,), -nd))
        ctx = Context(prec=max(64, max_int_d + nd + 12), rounding=ROUND_HALF_EVEN, Emin=-999999999, Emax=999999999)
        rq = r_dec.quantize(q, context=ctx)
        lq = l_dec.quantize(q, context=ctx)
        if _order_ok(rq, lq):
            reg_s = f"{rq:+.{nd}f}%"
            lim_s = f"{lq:.{nd}f}%"
            extra = (
                f" [exact {_format_exact_frac_str(rf)}% {cmp_rel} limit]"
                if (val_r == max_r and cmp_rel != "=")
                else ""
            )
            return reg_s, lim_s, extra

    # Fixed-decimal search exhausted (e.g. tiny difference beyond 35 decimals): use nonzero-preserving scientific fallback
    for sd in range(4, 36):
        ctx_s = Context(prec=sd + 1, rounding=ROUND_HALF_EVEN, Emin=-999999999, Emax=999999999)
        rq_s = ctx_s.plus(r_dec)
        lq_s = ctx_s.plus(l_dec)
        if _order_ok(rq_s, lq_s):
            return f"{rq_s:+.{sd}e}%", f"{lq_s:.{sd}e}%", ""
    reg_s = f"{r_dec:+.17e}%"
    lim_s = f"{l_dec:.17e}%"
    note = f" [exact {_format_exact_frac_str(rf)}% {cmp_rel} limit]" if cmp_rel != "=" else ""
    return reg_s, lim_s, note


def format_diff_markdown(diff_res: dict[str, Any]) -> str:
    """Format a `diff_reports` output as a compact GitHub PR Markdown comment table."""
    la, lb = _safe_cell_str(diff_res["label_a"]), _safe_cell_str(diff_res["label_b"])
    g_stat = str(diff_res.get("gate_status") or ("PASS" if diff_res.get("gate_passed") else "FAIL"))
    if diff_res.get("trace_errors"):
        details: str = "\n".join(
            f"- Incomplete {side} trace: <code>{html.escape(str(reason))}</code>"
            for side, reason in diff_res["trace_errors"].items()
        )
        return (
            f"### Proofline Performance Diff: `{la}` vs `{lb}`\n\n"
            f"**{g_stat}** — full-model comparison unavailable.\n\n{details}\n"
        )
    if diff_res.get("gate_passed"):
        status = "PASS" if diff_res.get("max_regression_pct") is not None else f"NO GATE ({g_stat})"
    else:
        status = f"FAIL ({g_stat})"
    prim_reg_raw = diff_res.get("primary_regression_pct_raw")
    prim_reg = prim_reg_raw if isinstance(prim_reg_raw, (int, float)) and not isinstance(prim_reg_raw, bool) else diff_res.get("primary_regression_pct")
    if diff_res.get("max_regression_pct") is not None:
        max_r = float(diff_res["max_regression_pct"])
        if prim_reg is not None and diff_res.get("primary_metric"):
            val_r = float(prim_reg)
            reg_str, lim_str, exact_note = _format_gate_pair_consistent(
                val_r,
                max_r,
                reg_frac=_parse_exact_frac_str(diff_res.get("primary_regression_exact_fraction")),
                lim_frac=_parse_exact_frac_str(diff_res.get("max_regression_exact_fraction")),
                exact_cmp=diff_res.get("primary_regression_exact_cmp"),
                gate_passed=bool(diff_res.get("gate_passed")),
            )
            gate_detail = f" (primary `{diff_res['primary_metric']}` regression `{reg_str}`, limit `{lim_str}`{exact_note})"
        else:
            gate_detail = f" (primary `{diff_res.get('primary_metric') or 'none'}` unevaluable, limit `{max_r:.4g}%`)"
    else:
        gate_detail = ""
    lines = [
        f"### Proofline Performance Diff: `{la}` vs `{lb}`",
        "",
        f"- Gate: **{status}**{gate_detail}",
        f"- Bottleneck: `{_safe_cell_str(diff_res.get('binding_a') or 'n/a')}` -> `{_safe_cell_str(diff_res.get('binding_b') or 'n/a')}`",
        "",
        f"| Metric | `{la}` | `{lb}` | Delta |",
        "| --- | ---: | ---: | ---: |",
    ]

    def _fmt_diff_pair(va_raw: Any, va_disp: Any, vb_raw: Any, vb_disp: Any) -> tuple[str, str]:
        # Preserve exact big integers (> 2**53), mixed huge float/int exact Decimal order, and >4300-digit hex_int encodings
        va_raw = _decode_json_safe_num(va_raw)
        va_disp = _decode_json_safe_num(va_disp)
        vb_raw = _decode_json_safe_num(vb_raw)
        vb_disp = _decode_json_safe_num(vb_disp)
        _safe_int_str = _format_safe_int

        def _exact_unbounded_dec_str(v: Any) -> str | None:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return None
            if isinstance(v, int):
                if v.bit_length() <= _INT_STR_SAFE_BITS:
                    return str(v)
                return None
            if math.isfinite(v):
                return format(Decimal.from_float(v), "f")
            return None

        def _single(vr: Any, vd: Any, sig: int = 3) -> str:
            v = vr if (isinstance(vr, (int, float)) and not isinstance(vr, bool)) else vd
            if isinstance(v, int) and not isinstance(v, bool):
                if abs(v) > (1 << 53):
                    return _safe_int_str(v)
                fv = float(v)
            elif isinstance(v, float) and math.isfinite(v):
                fv = v
            else:
                return "n/a"
            if not math.isfinite(fv):
                return "n/a"
            if fv != 0.0 and (abs(fv) < 1e-3 or abs(fv) >= 1e9):
                return f"{fv:.{sig}e}"
            return f"{fv:.{sig}g}"

        def _exact_frac(v: Any) -> Fraction | None:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return None
            if isinstance(v, int):
                return Fraction(v)
            return Fraction.from_float(v) if math.isfinite(v) else None

        def _order_ok(s1: str, s2: str, f1: Fraction | None, f2: Fraction | None) -> bool:
            if f1 is None or f2 is None:
                return True
            if f1 != f2 and s1 == s2:
                return False
            try:
                d1, d2 = Decimal(s1), Decimal(s2)
            except Exception:
                return s1 != s2 if f1 != f2 else True
            if f1 < f2:
                return d1 < d2
            if f1 > f2:
                return d1 > d2
            return d1 == d2

        v_a_eff = va_raw if (isinstance(va_raw, (int, float)) and not isinstance(va_raw, bool)) else va_disp
        v_b_eff = vb_raw if (isinstance(vb_raw, (int, float)) and not isinstance(vb_raw, bool)) else vb_disp
        fa_ex = _exact_frac(v_a_eff)
        fb_ex = _exact_frac(v_b_eff)
        sa, sb = _single(va_raw, va_disp, 3), _single(vb_raw, vb_disp, 3)
        if not _order_ok(sa, sb, fa_ex, fb_ex):
            if (
                isinstance(v_a_eff, int) and not isinstance(v_a_eff, bool)
                and isinstance(v_b_eff, int) and not isinstance(v_b_eff, bool)
                and v_a_eff.bit_length() <= _INT_STR_SAFE_BITS
                and v_b_eff.bit_length() <= _INT_STR_SAFE_BITS
            ):
                return str(v_a_eff), str(v_b_eff)
            for sig in (6, 9, 12, 16, 17):
                sa2, sb2 = _single(va_raw, va_disp, sig), _single(vb_raw, vb_disp, sig)
                if _order_ok(sa2, sb2, fa_ex, fb_ex):
                    return sa2, sb2
            # Exact unbounded Decimal fallback for mixed float/int (e.g. 1e40 vs int(1e40)-1; kills R12 P2-09!)
            ex_a = _exact_unbounded_dec_str(v_a_eff)
            ex_b = _exact_unbounded_dec_str(v_b_eff)
            if ex_a is not None and ex_b is not None and _order_ok(ex_a, ex_b, fa_ex, fb_ex):
                return ex_a, ex_b
            # Huge (>3900-digit) or asymmetric fallback: format BOTH sides monotonically in matching scientific notation, plus exact delta if equal!
            if fa_ex is not None and fb_ex is not None:
                def _fmt_frac_sci(fr: Fraction, sig_sc: int) -> str:
                    dv = _fraction_to_decimal(fr, prec=max(24, sig_sc + 14))
                    return f"{dv:.{sig_sc}e}"

                for sig_hi in (6, 12, 18, 30):
                    sa_h = _fmt_frac_sci(fa_ex, sig_hi)
                    sb_h = _fmt_frac_sci(fb_ex, sig_hi)
                    if sa_h != sb_h and _order_ok(sa_h, sb_h, fa_ex, fb_ex):
                        return sa_h, sb_h
                sa_h = _fmt_frac_sci(fa_ex, 6)
                sb_h = _fmt_frac_sci(fb_ex, 6)
                if fa_ex != fb_ex:
                    diff_ex = fb_ex - fa_ex
                    if diff_ex.denominator == 1 and abs(diff_ex.numerator).bit_length() <= _INT_STR_SAFE_BITS:
                        sb_h = f"{sb_h} ({'+' if diff_ex > 0 else ''}{diff_ex.numerator})"
                    else:
                        d_dec = _fraction_to_decimal(diff_ex, prec=12)
                        sb_h = f"{sb_h} ({'+' if diff_ex > 0 else ''}{d_dec:.3g})"
                return sa_h, sb_h
            return sa, sb
        return sa, sb

    for r in diff_res["metrics"]:
        dp_raw = r.get("delta_pct_raw")
        dp = dp_raw if (isinstance(dp_raw, (int, float)) and not isinstance(dp_raw, bool) and math.isfinite(float(dp_raw))) else r.get("delta_pct")
        dp_frac_row = _parse_exact_frac_str(r.get("delta_pct_exact_fraction"))
        if dp is None:
            dp_s = "n/a (overflow)" if r.get("derived_status") == "nonfinite_derived_percentage" else "n/a (0-base)"
        else:
            fdp = float(dp)
            # Preserve non-zero exact percentage even when float64 underflows to 0.0 (e.g. 10**400 vs 10**400+1 -> +1.00e-398%; kills R11 P2-13!)
            if dp_frac_row is not None and dp_frac_row != 0 and (fdp == 0.0 or round(fdp, 2) == 0.0):
                d_pct = _fraction_to_decimal(dp_frac_row, prec=32)
                sign = "+" if d_pct > 0 else ""
                dp_s = f"{sign}{d_pct:.2e}%"
            else:
                sign = "+" if fdp > 0 else ""
                if fdp != 0.0 and round(fdp, 2) == 0.0:
                    dp_s = f"{sign}{fdp:.2e}%"
                else:
                    dp_s = f"{sign}{fdp:.2f}%"
        b_s, c_s = _fmt_diff_pair(r.get("baseline_raw"), r.get("baseline"), r.get("candidate_raw"), r.get("candidate"))
        lines.append(
            f"| {r['metric']} ({r['unit']}) | {b_s} | {c_s} | {dp_s} |"
        )
    raw_diff_cav = diff_res.get("runtime_caveats")
    for note in (raw_diff_cav if isinstance(raw_diff_cav, list) else []):
        lines.extend(["", f"> {note}"])
    return "\n".join(lines) + "\n"
