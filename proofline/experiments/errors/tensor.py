"""Tensor leaf comparisons, including mixed large-integer inputs."""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from fractions import Fraction
from typing import Any

import torch

from proofline._native import witness
from proofline.experiments.buffers import _double_buffer
from proofline.experiments.errors.scalars import (
    _exact_fraction_tol_check_complex,
    _exact_fraction_tol_check_real,
    _fmt_fraction_failing,
    _p99_index0,
    _safe_float_inf,
    _safe_scalar_val,
    _unravel_flat_index,
)


def _tensor_leaf_witness(
    ref_t: torch.Tensor,
    cand_t: torch.Tensor,
    *,
    path: str,
    rtol: float,
    atol: float,
) -> dict[str, Any]:
    if tuple(ref_t.shape) != tuple(cand_t.shape):
        return {
            "path": path,
            "kind": "shape_mismatch",
            "shape_ref": list(ref_t.shape),
            "shape_cand": list(cand_t.shape),
            "passed": False,
            "max_abs_diff": None,
            "worst_abs_diff": None,
            "max_rel_diff": None,
            "max_norm_violation": float("inf"),
            "worst_index": None,
            "max_abs_index": None,
            "ref_value": None,
            "cand_value": None,
            "nan_count": 0,
            "inf_count": 0,
            "nonfinite_mismatch_count": 0,
            "fraction_failing": 1.0,
        }

    numel = int(ref_t.numel())
    r_cpu = ref_t.detach().cpu()
    c_cpu = cand_t.detach().cpu()
    if r_cpu.layout != torch.strided:
        r_cpu = r_cpu.to_dense()
    if c_cpu.layout != torch.strided:
        c_cpu = c_cpu.to_dense()
    if (r_cpu.dtype == torch.bool) != (c_cpu.dtype == torch.bool):
        w_idx = ([0] * r_cpu.ndim if r_cpu.ndim > 0 else []) if numel > 0 else None
        r_v0 = _safe_scalar_val(r_cpu.reshape(-1)[0].item()) if numel > 0 else None
        c_v0 = _safe_scalar_val(c_cpu.reshape(-1)[0].item()) if numel > 0 else None
        return {
            "path": path,
            "kind": "dtype_mismatch",
            "shape": list(r_cpu.shape),
            "dtype_ref": str(ref_t.dtype),
            "dtype_cand": str(cand_t.dtype),
            "numel": numel,
            "passed": False,
            "max_abs_diff": None,
            "worst_abs_diff": None,
            "max_rel_diff": None,
            "max_norm_violation": float("inf"),
            "worst_index": w_idx,
            "max_abs_index": None,
            "ref_value": r_v0,
            "cand_value": c_v0,
            "nan_count": 0,
            "inf_count": 0,
            "nonfinite_mismatch_count": 0,
            "underflow_flush_count": 0,
            "fraction_failing": 1.0,
            "sign_flipped": False,
        }

    if numel == 0:
        return {
            "path": path,
            "kind": "tensor",
            "shape": list(ref_t.shape),
            "dtype_ref": str(ref_t.dtype),
            "dtype_cand": str(cand_t.dtype),
            "numel": 0,
            "passed": True,
            "max_abs_diff": 0.0,
            "worst_abs_diff": 0.0,
            "max_rel_diff": 0.0,
            "max_norm_violation": 0.0,
            "median_abs_diff": 0.0,
            "p99_abs_diff": 0.0,
            "worst_index": None,
            "max_abs_index": None,
            "ref_value": None,
            "cand_value": None,
            "nan_count": 0,
            "inf_count": 0,
            "nonfinite_mismatch_count": 0,
            "underflow_flush_count": 0,
            "fraction_failing": 0.0,
            "sign_flipped": False,
        }

    if r_cpu.dtype == torch.bool and c_cpu.dtype == torch.bool:
        diff_mask = r_cpu != c_cpu
        n_fail = int(diff_mask.sum().item())
        w_idx: list[int] | None = None
        r_v: Any = None
        c_v: Any = None
        has_zero_ref_mismatch = False
        if n_fail > 0:
            zero_ref_mm = (~r_cpu) & c_cpu
            has_zero_ref_mismatch = bool(zero_ref_mm.any().item())
            pick_mask = zero_ref_mm if has_zero_ref_mismatch else diff_mask
            flat_i = int(pick_mask.reshape(-1).nonzero(as_tuple=False)[0].item())
            coord = [int(i) for i in _unravel_flat_index(flat_i, tuple(r_cpu.shape))]
            w_idx = coord
            r_v = bool(r_cpu.reshape(-1)[flat_i].item())
            c_v = bool(c_cpu.reshape(-1)[flat_i].item())
        nv = float("inf") if n_fail > 0 else 0.0
        max_rel_b = (float("inf") if has_zero_ref_mismatch else 1.0) if n_fail > 0 else 0.0
        n_zeros = numel - n_fail
        med_abs_b = 1.0 if (numel // 2) >= n_zeros and n_fail > 0 else 0.0
        p99_abs_b = 1.0 if _p99_index0(numel) >= n_zeros and n_fail > 0 else 0.0
        return {
            "path": path,
            "kind": "bool_tensor",
            "shape": list(r_cpu.shape),
            "dtype_ref": str(ref_t.dtype),
            "dtype_cand": str(cand_t.dtype),
            "numel": numel,
            "passed": n_fail == 0,
            "max_abs_diff": 1.0 if n_fail > 0 else 0.0,
            "worst_abs_diff": 1.0 if n_fail > 0 else 0.0,
            "max_rel_diff": max_rel_b,
            "max_norm_violation": nv,
            "median_abs_diff": med_abs_b,
            "p99_abs_diff": p99_abs_b,
            "worst_index": w_idx,
            "max_abs_index": w_idx,
            "ref_value": r_v,
            "cand_value": c_v,
            "nan_count": 0,
            "inf_count": 0,
            "nonfinite_mismatch_count": 0,
            "n_fail_finite": int(n_fail),
            "underflow_flush_count": 0,
            "fraction_failing": _fmt_fraction_failing(n_fail, numel),
            "sign_flipped": False,
        }

    if getattr(r_cpu, "is_quantized", False):
        r_cpu = r_cpu.dequantize().to(torch.float64)
    if getattr(c_cpu, "is_quantized", False):
        c_cpu = c_cpu.dequantize().to(torch.float64)

    r_is_int = (not r_cpu.is_floating_point()) and (not r_cpu.is_complex())
    c_is_int = (not c_cpu.is_floating_point()) and (not c_cpu.is_complex())

    # Exact integer OR large-integer mixed int/float tensor comparison without float64 precision truncation
    if r_is_int and c_is_int:
        r_flat = r_cpu.reshape(-1)
        c_flat = c_cpu.reshape(-1)
        if (r_cpu.dtype == torch.uint64 or c_cpu.dtype == torch.uint64) and (r_cpu.dtype != c_cpu.dtype):
            u_t = r_flat if r_cpu.dtype == torch.uint64 else c_flat
            s_t = c_flat if r_cpu.dtype == torch.uint64 else r_flat
            neq_mask = (s_t < 0) | (u_t != s_t.clamp(min=0).to(torch.uint64))
        else:
            neq_mask = r_flat != c_flat
        neq_idxs = neq_mask.nonzero(as_tuple=False).reshape(-1)
        n_neq = int(neq_idxs.numel())
        if n_neq == 0:
            return {
                "path": path,
                "kind": "int_tensor",
                "shape": list(r_cpu.shape),
                "dtype_ref": str(ref_t.dtype),
                "dtype_cand": str(cand_t.dtype),
                "numel": numel,
                "passed": True,
                "max_abs_diff": 0.0,
                "worst_abs_diff": 0.0,
                "max_rel_diff": 0.0,
                "max_norm_violation": 0.0,
                "median_abs_diff": 0.0,
                "p99_abs_diff": 0.0,
                "worst_index": [0] * r_cpu.ndim if r_cpu.ndim > 0 else [],
                "max_abs_index": [0] * r_cpu.ndim if r_cpu.ndim > 0 else [],
                "ref_value": int(r_flat[0].item()),
                "cand_value": int(c_flat[0].item()),
                "nan_count": 0,
                "inf_count": 0,
                "nonfinite_mismatch_count": 0,
                "underflow_flush_count": 0,
                "fraction_failing": 0.0,
                "sign_flipped": False,
            }
        atol_frac = Fraction(float(atol))
        rtol_frac = Fraction(float(rtol))
        n_fail = 0
        max_abs_int = 0
        max_rel_val = 0.0
        max_norm_frac: Fraction | None = Fraction(0)
        worst_norm_flat = int(neq_idxs[0].item())
        worst_abs_flat = worst_norm_flat
        worst_abs_int_at_norm = 0
        all_diffs_exact: list[int] | None = None
        safe_int64 = (
            r_cpu.dtype != torch.uint64
            and c_cpu.dtype != torch.uint64
            and (r_cpu.dtype != torch.int64 or (int(r_flat.min().item()) >= -(2**52) and int(r_flat.max().item()) <= (2**52)))
            and (c_cpu.dtype != torch.int64 or (int(c_flat.min().item()) >= -(2**52) and int(c_flat.max().item()) <= (2**52)))
        )
        scan_idxs = neq_idxs.tolist()
        for fi in scan_idxs:
            rv = int(r_flat[fi].item())
            cv = int(c_flat[fi].item())
            ad_int = abs(cv - rv)
            tol_frac = atol_frac + rtol_frac * Fraction(abs(rv))
            passes_elem = Fraction(ad_int) <= tol_frac
            if not passes_elem:
                n_fail += 1
            if ad_int > max_abs_int:
                max_abs_int = ad_int
                worst_abs_flat = fi
            if rv != 0:
                rel_v = _safe_float_inf(Fraction(ad_int, abs(rv)))
                if rel_v > max_rel_val:
                    max_rel_val = rel_v
            elif ad_int > 0:
                max_rel_val = float("inf")
            if not passes_elem and tol_frac <= 0:
                if max_norm_frac is not None:
                    max_norm_frac = None
                    worst_norm_flat = fi
                    worst_abs_int_at_norm = ad_int
            elif max_norm_frac is not None and tol_frac > 0:
                nv_frac = Fraction(ad_int) / tol_frac
                if nv_frac > max_norm_frac:
                    max_norm_frac = nv_frac
                    worst_norm_flat = fi
                    worst_abs_int_at_norm = ad_int
        if worst_norm_flat == int(neq_idxs[0].item()) and worst_abs_int_at_norm == 0:
            worst_abs_int_at_norm = abs(int(c_flat[worst_norm_flat].item()) - int(r_flat[worst_norm_flat].item()))

        if safe_int64:
            all_abs_t = torch.abs(r_flat.to(torch.int64) - c_flat.to(torch.int64)).to(torch.float64)
            med_abs_i = float(torch.kthvalue(all_abs_t, numel // 2 + 1).values.item())
            p99_abs_i = float(torch.kthvalue(all_abs_t, _p99_index0(numel) + 1).values.item())
        else:
            all_diffs_exact = sorted(abs(int(c_flat[fi].item()) - int(r_flat[fi].item())) for fi in scan_idxs)
            zeros_n = numel - n_neq
            def _exact_int_q(q_rank: int) -> float:
                if q_rank < zeros_n:
                    return 0.0
                return _safe_float_inf(all_diffs_exact[q_rank - zeros_n])
            med_abs_i = _exact_int_q(numel // 2)
            p99_abs_i = _exact_int_q(_p99_index0(numel))

        if max_norm_frac is None:
            max_norm_val = float("inf")
        else:
            max_norm_val = _safe_float_inf(max_norm_frac)
            if n_fail > 0 and max_norm_val <= 1.0:
                max_norm_val = math.nextafter(1.0, float("inf"))
        coord_norm = [int(i) for i in _unravel_flat_index(worst_norm_flat, tuple(r_cpu.shape))]
        coord_abs = [int(i) for i in _unravel_flat_index(worst_abs_flat, tuple(r_cpu.shape))]
        r_s = int(r_flat[worst_norm_flat].item())
        c_s = int(c_flat[worst_norm_flat].item())
        return {
            "path": path,
            "kind": "int_tensor",
            "shape": list(r_cpu.shape),
            "dtype_ref": str(ref_t.dtype),
            "dtype_cand": str(cand_t.dtype),
            "numel": numel,
            "passed": n_fail == 0,
            "max_abs_diff": _safe_float_inf(max_abs_int),
            "worst_abs_diff": _safe_float_inf(worst_abs_int_at_norm),
            "max_rel_diff": max_rel_val,
            "max_norm_violation": max_norm_val,
            "median_abs_diff": med_abs_i,
            "p99_abs_diff": p99_abs_i,
            "worst_index": coord_norm,
            "max_abs_index": coord_abs,
            "ref_value": r_s,
            "cand_value": c_s,
            "nan_count": 0,
            "inf_count": 0,
            "nonfinite_mismatch_count": 0,
            "n_fail_finite": int(n_fail),
            "underflow_flush_count": 0,
            "fraction_failing": _fmt_fraction_failing(n_fail, numel),
            "sign_flipped": bool((r_s > 0 and c_s < 0) or (r_s < 0 and c_s > 0)),
        }

    # Mixed (integer vs floating-point/complex) comparison with >52-bit or uint64 integers: use exact Fraction elementwise
    if r_is_int != c_is_int:
        int_t = r_cpu if r_is_int else c_cpu
        needs_exact_mix = bool(
            int_t.dtype == torch.uint64
            or (int_t.dtype == torch.int64 and (int(int_t.min().item()) < -(2**52) or int(int_t.max().item()) > (2**52)))
        )
        if needs_exact_mix:
            r_flat = r_cpu.reshape(-1)
            c_flat = c_cpu.reshape(-1)
            atol_frac = Fraction(float(atol))
            rtol_frac = Fraction(float(rtol))
            n_fail = 0
            n_bad_nf = 0
            if c_cpu.is_complex():
                nan_c = int((torch.isnan(c_flat.real) | torch.isnan(c_flat.imag)).sum().item())
                inf_c = int((torch.isinf(c_flat.real) | torch.isinf(c_flat.imag)).sum().item())
            elif not c_is_int:
                nan_c = int(torch.isnan(c_flat).sum().item())
                inf_c = int(torch.isinf(c_flat).sum().item())
            else:
                nan_c, inf_c = 0, 0
            if r_cpu.is_complex():
                ref_nan_c = int((torch.isnan(r_flat.real) | torch.isnan(r_flat.imag)).sum().item())
                ref_inf_c = int((torch.isinf(r_flat.real) | torch.isinf(r_flat.imag)).sum().item())
            elif not r_is_int:
                ref_nan_c = int(torch.isnan(r_flat).sum().item())
                ref_inf_c = int(torch.isinf(r_flat).sum().item())
            else:
                ref_nan_c, ref_inf_c = 0, 0
            max_abs_f = 0.0
            max_abs_sq: Fraction | None = Fraction(0)
            max_rel_f = 0.0
            max_norm_frac: Fraction | None = Fraction(0)
            worst_flat = 0
            worst_abs_flat = 0
            worst_abs_at = 0.0
            all_ad_f: list[float] = []
            for fi in range(numel):
                rv_raw = r_flat[fi].item()
                cv_raw = c_flat[fi].item()
                rv_re = float(rv_raw.real) if isinstance(rv_raw, complex) else (int(rv_raw) if r_is_int else float(rv_raw))
                rv_im = float(rv_raw.imag) if isinstance(rv_raw, complex) else 0.0
                cv_re = float(cv_raw.real) if isinstance(cv_raw, complex) else (int(cv_raw) if c_is_int else float(cv_raw))
                cv_im = float(cv_raw.imag) if isinstance(cv_raw, complex) else 0.0
                if not (math.isfinite(rv_re) and math.isfinite(rv_im) and math.isfinite(cv_re) and math.isfinite(cv_im)):
                    n_bad_nf += 1
                    n_fail += 1
                    max_abs_f = float("inf")
                    max_abs_sq = None
                    max_rel_f = float("inf")
                    max_norm_frac = None
                    if n_bad_nf == 1:
                        worst_flat = fi
                        worst_abs_flat = fi
                        worst_abs_at = float("inf")
                    all_ad_f.append(float("inf"))
                    continue
                ad_sq = Fraction(0)
                r_sq = Fraction(0)
                if rv_im == 0.0 and cv_im == 0.0:
                    rf_fr = Fraction(rv_re)
                    cf_fr = Fraction(cv_re)
                    ad_fr = abs(cf_fr - rf_fr)
                    ad_sq = ad_fr * ad_fr
                    r_abs_fr = abs(rf_fr)
                    r_sq = r_abs_fr * r_abs_fr
                    tol_fr = atol_frac + rtol_frac * r_abs_fr
                    ok_el = ad_fr <= tol_fr
                    ad_fl = _safe_float_inf(ad_fr)
                else:
                    dr = Fraction(cv_re) - Fraction(rv_re)
                    di = Fraction(cv_im) - Fraction(rv_im)
                    ad_sq = dr * dr + di * di
                    rv_re_fr = Fraction(rv_re)
                    rv_im_fr = Fraction(rv_im)
                    r_sq = rv_re_fr * rv_re_fr + rv_im_fr * rv_im_fr
                    # Exact rational test for sqrt(ad_sq) <= atol_frac + rtol_frac * sqrt(r_sq)
                    a2 = atol_frac * atol_frac
                    rt2_r = (rtol_frac * rtol_frac) * r_sq
                    if atol_frac == 0:
                        ok_el = ad_sq <= rt2_r
                    elif rtol_frac == 0:
                        ok_el = ad_sq <= a2
                    else:
                        d_expr = ad_sq - a2 - rt2_r
                        if d_expr <= 0:
                            ok_el = True
                        else:
                            ok_el = (d_expr * d_expr) <= (Fraction(4) * a2 * rt2_r)
                    with localcontext() as dctx:
                        dctx.prec = 80
                        ad_dec = (Decimal(ad_sq.numerator) / Decimal(ad_sq.denominator)).sqrt() if ad_sq > 0 else Decimal(0)
                        rm_dec = (Decimal(r_sq.numerator) / Decimal(r_sq.denominator)).sqrt() if r_sq > 0 else Decimal(0)
                        tol_dec = Decimal(atol_frac.numerator) / Decimal(atol_frac.denominator) + (
                            (Decimal(rtol_frac.numerator) / Decimal(rtol_frac.denominator)) * rm_dec
                        )
                        ad_fl = float(ad_dec)
                        if not math.isfinite(ad_fl):
                            ad_fl = float("inf")
                        ad_fr = Fraction(ad_dec) if ad_dec.is_finite() else None  # type: ignore[assignment]
                        r_abs_fr = Fraction(rm_dec) if rm_dec.is_finite() else Fraction(0)
                        tol_fr = Fraction(tol_dec) if tol_dec.is_finite() else Fraction(0)
                        # Ensure exact monotonicity when ok_el is False vs Decimal conversion
                        if not ok_el and tol_dec > 0 and ad_dec > 0:
                            nv_dec = ad_dec / tol_dec
                            nv_fr_exact = Fraction(nv_dec) if nv_dec.is_finite() else None
                            if nv_fr_exact is not None and nv_fr_exact <= 1:
                                nv_fr_exact = Fraction(math.nextafter(1.0, float("inf")))
                            ad_fr = (nv_fr_exact * tol_fr) if (nv_fr_exact is not None and tol_fr > 0) else ad_fr  # type: ignore[assignment]
                all_ad_f.append(ad_fl)
                if not ok_el:
                    n_fail += 1
                if max_abs_sq is not None and ad_sq > max_abs_sq:
                    max_abs_sq = ad_sq
                    max_abs_f = ad_fl
                    worst_abs_flat = fi
                if r_abs_fr > 0:
                    rl_v = _safe_float_inf(ad_fr / r_abs_fr) if ad_fr is not None else float("inf")
                    if rl_v > max_rel_f:
                        max_rel_f = rl_v
                elif r_sq > 0 and ad_sq > 0:
                    with localcontext() as dctx:
                        dctx.prec = 80
                        ad_dec_r = (Decimal(ad_sq.numerator) / Decimal(ad_sq.denominator)).sqrt()
                        rm_dec_r = (Decimal(r_sq.numerator) / Decimal(r_sq.denominator)).sqrt()
                        rl_v = float(ad_dec_r / rm_dec_r)
                        if rl_v > max_rel_f:
                            max_rel_f = rl_v
                elif r_sq == 0 and ad_sq > 0:
                    max_rel_f = float("inf")
                if not ok_el and tol_fr <= 0:
                    if max_norm_frac is not None:
                        max_norm_frac = None
                        worst_flat = fi
                        worst_abs_at = ad_fl
                elif max_norm_frac is not None and tol_fr > 0 and ad_fr is not None:
                    nv_fr = ad_fr / tol_fr
                    if not ok_el and nv_fr <= 1:
                        nv_fr = Fraction(math.nextafter(1.0, float("inf")))
                    if nv_fr > max_norm_frac:
                        max_norm_frac = nv_fr
                        worst_flat = fi
                        worst_abs_at = ad_fl
            max_nv_out = float("inf") if max_norm_frac is None else _safe_float_inf(max_norm_frac)
            if n_fail > 0 and max_nv_out <= 1.0:
                max_nv_out = math.nextafter(1.0, float("inf"))
            all_ad_f.sort()
            r_w = r_flat[worst_flat].item()
            c_w = c_flat[worst_flat].item()
            sf_mix = bool(
                (not isinstance(r_w, complex))
                and (not isinstance(c_w, complex))
                and math.isfinite(float(r_w))
                and math.isfinite(float(c_w))
                and ((r_w > 0 and c_w < 0) or (r_w < 0 and c_w > 0))
            )
            return {
                "path": path,
                "kind": "tensor",
                "shape": list(r_cpu.shape),
                "dtype_ref": str(ref_t.dtype),
                "dtype_cand": str(cand_t.dtype),
                "numel": numel,
                "passed": n_fail == 0,
                "max_abs_diff": max_abs_f,
                "worst_abs_diff": worst_abs_at,
                "max_rel_diff": max_rel_f,
                "max_norm_violation": max_nv_out,
                "median_abs_diff": all_ad_f[numel // 2],
                "p99_abs_diff": all_ad_f[_p99_index0(numel)],
                "worst_index": [int(i) for i in _unravel_flat_index(worst_flat, tuple(r_cpu.shape))],
                "max_abs_index": [int(i) for i in _unravel_flat_index(worst_abs_flat, tuple(r_cpu.shape))],
                "ref_value": _safe_scalar_val(r_w),
                "cand_value": _safe_scalar_val(c_w),
                "nan_count": nan_c,
                "inf_count": inf_c,
                "ref_nan_count": ref_nan_c,
                "ref_inf_count": ref_inf_c,
                "nonfinite_mismatch_count": n_bad_nf,
                "n_fail_finite": max(0, n_fail - n_bad_nf),
                "underflow_flush_count": 0,
                "fraction_failing": _fmt_fraction_failing(n_fail, numel),
                "sign_flipped": sf_mix,
            }

    return _floating_witness(
        r_cpu, c_cpu, ref_t.dtype, cand_t.dtype, path=path, rtol=rtol, atol=atol
    )


def _floating_witness(
    reference: torch.Tensor,
    candidate: torch.Tensor,
    ref_dtype: torch.dtype,
    cand_dtype: torch.dtype,
    *,
    path: str,
    rtol: float,
    atol: float,
) -> dict[str, Any]:
    """Fuse real and complex reductions; refine only ambiguous pairs as rationals."""
    complex_values: bool = reference.is_complex() or candidate.is_complex()
    dtype: torch.dtype = torch.complex128 if complex_values else torch.float64
    r: torch.Tensor = reference.to(dtype).resolve_conj().resolve_neg().reshape(-1).contiguous()
    c: torch.Tensor = candidate.to(dtype).resolve_conj().resolve_neg().reshape(-1).contiguous()
    count: int = reference.numel()
    tiny: float = float(torch.finfo(cand_dtype).tiny) if cand_dtype.is_floating_point else 0.0

    def refine(rr: float, ri: float, cr: float, ci: float) -> tuple[bool, float, float, float]:
        if complex_values:
            return _exact_fraction_tol_check_complex(
                Fraction(rr), Fraction(ri), Fraction(cr), Fraction(ci), Fraction(atol), Fraction(rtol)
            )
        return _exact_fraction_tol_check_real(Fraction(rr), Fraction(cr), Fraction(atol), Fraction(rtol))

    summary: witness.Result = witness.compare(
        _double_buffer(r), _double_buffer(c), complex_values, rtol, atol,
        tiny, _p99_index0(count), refine
    )
    failed: int = summary.n_fail_finite + summary.nonfinite_mismatch_count
    ref_value: float | complex = r[summary.worst_index].item()
    cand_value: float | complex = c[summary.worst_index].item()
    shape: tuple[int, ...] = tuple(reference.shape)
    sign_flip: bool = (
        isinstance(ref_value, float)
        and isinstance(cand_value, float)
        and math.isfinite(ref_value)
        and math.isfinite(cand_value)
        and (ref_value < 0 < cand_value or cand_value < 0 < ref_value)
    )
    return {
        "path": path,
        "kind": "tensor",
        "shape": list(shape),
        "dtype_ref": str(ref_dtype),
        "dtype_cand": str(cand_dtype),
        "numel": count,
        "passed": failed == 0,
        "max_abs_diff": summary.max_abs_diff,
        "worst_abs_diff": summary.worst_abs_diff,
        "max_rel_diff": summary.max_rel_diff,
        "max_norm_violation": summary.max_norm_violation,
        "median_abs_diff": summary.median_abs_diff,
        "p99_abs_diff": summary.tail_abs_diff,
        "worst_index": list(_unravel_flat_index(summary.worst_index, shape)),
        "max_abs_index": list(_unravel_flat_index(summary.max_abs_index, shape)),
        "ref_value": _safe_scalar_val(ref_value),
        "cand_value": _safe_scalar_val(cand_value),
        "nan_count": summary.nan_count,
        "inf_count": summary.inf_count,
        "ref_nan_count": summary.ref_nan_count,
        "ref_inf_count": summary.ref_inf_count,
        "nonfinite_mismatch_count": summary.nonfinite_mismatch_count,
        "ref_finite_cand_nonfinite_count": summary.ref_finite_cand_nonfinite_count,
        "n_fail_finite": summary.n_fail_finite,
        "underflow_flush_count": summary.underflow_flush_count,
        "fraction_failing": _fmt_fraction_failing(failed, count),
        "sign_flipped": sign_flip,
    }
