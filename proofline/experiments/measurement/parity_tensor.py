"""Parity of PyTorch tensor metadata, gradients and bounded numerical chunks."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from proofline._native import parity
from proofline.experiments.buffers import _double_buffer
from proofline.experiments.measurement.frozen import (
    _FrozenTensor,
)
from proofline.experiments.measurement.inspection import (
    _iter_instance_attr_items,
    _object_has_custom_instance_attrs_or_slots,
)
from proofline.experiments.measurement.storage import (
    _device_matches_target,
)

if TYPE_CHECKING:
    from .parity import TreeComparison


def _compare_tensor_leaf(
    ctx: TreeComparison,
    r_t: torch.Tensor,
    c_t: torch.Tensor,
    r_dev: str,
    c_dev: str,
    r_cattrs: tuple[tuple[str, Any], ...],
    c_cattrs: tuple[tuple[str, Any], ...],
    t_path: str,
    *,
    t_skip_device_check: bool,
    t_exact_scalar_keys: bool = False,
) -> bool | None:
    ctx.stats.n_tensors += 1
    ctx.stats.unique_tensor_pairs_compared += 1
    if not t_skip_device_check:
        if ctx.require_device_match and r_dev != c_dev:
            ctx.stats.fail(f"device mismatch at {t_path}: baseline={r_dev} vs candidate={c_dev}")
            return
        if ctx.expected_device is not None:
            if not _device_matches_target(r_dev, ctx.expected_device) or not _device_matches_target(
                c_dev, ctx.expected_device
            ):
                ctx.stats.fail(
                    f"output device escaped target {ctx.expected_device} at {t_path}: baseline={r_dev}, candidate={c_dev}"
                )
                return
    if tuple(r_t.shape) != tuple(c_t.shape):
        ctx.stats.fail(f"shape mismatch at {t_path}: baseline={tuple(r_t.shape)} vs candidate={tuple(c_t.shape)}")
        return
    if ctx.require_dtype_match and r_t.dtype != c_t.dtype:
        ctx.stats.fail(f"dtype mismatch at {t_path}: baseline={r_t.dtype} vs candidate={c_t.dtype}")
        return
    if (
        (r_t.is_complex() != c_t.is_complex())
        or (r_t.is_floating_point() != c_t.is_floating_point())
        or ((r_t.dtype == torch.bool) != (c_t.dtype == torch.bool))
    ):
        ctx.stats.fail(f"dtype category mismatch at {t_path}: baseline={r_t.dtype} vs candidate={c_t.dtype}")
        return
    if r_cattrs or c_cattrs:
        if [k for k, _ in r_cattrs] != [k for k, _ in c_cattrs]:
            ctx.stats.fail(
                f"tensor custom_attrs keys mismatch at {t_path}: {[k for k, _ in r_cattrs]} vs {[k for k, _ in c_cattrs]}"
            )
            return
        for (ak, rv_a), (_, cv_a) in zip(r_cattrs, c_cattrs):
            ctx.walk(rv_a, cv_a, f"{t_path}.<attr:{ak}>", exact_scalar_keys=t_exact_scalar_keys)
    if r_t.numel() == 0:
        return
    ctx.stats.n_elements_compared += int(r_t.numel())
    r_sub, c_sub = r_t, c_t
    if r_sub.numel() > 1 and r_sub.layout == torch.strided and c_sub.layout == torch.strided:
        rsh, rst = r_sub.shape, r_sub.stride()
        csh, cst = c_sub.shape, c_sub.stride()
        if rsh == csh:
            for ax_z, (d_s, sr_v, sc_v) in enumerate(zip(rsh, rst, cst)):
                if d_s > 1 and sr_v == 0 and sc_v == 0:
                    r_sub = r_sub.narrow(ax_z, 0, 1)
                    c_sub = c_sub.narrow(ax_z, 0, 1)
    return _compare_chunks(ctx, r_sub, c_sub, t_path)


def _compare_chunks(ctx: TreeComparison, rv: torch.Tensor, cv: torch.Tensor, t_path: str) -> bool:
    if rv.numel() > 2 * ctx.chunk_elements:
        for ax_c, d_sz in enumerate(rv.shape):
            if d_sz > 1:
                sub_st = max(1, rv.numel() // d_sz)
                step_c = max(1, ctx.chunk_elements // sub_st)
                if step_c < d_sz:
                    for off_c in range(0, d_sz, step_c):
                        ln_c = min(step_c, d_sz - off_c)
                        if not _compare_chunks(
                            ctx, rv.narrow(ax_c, off_c, ln_c), cv.narrow(ax_c, off_c, ln_c), t_path
                        ):
                            return False
                    return True
    rc = rv.detach().cpu()
    cc = cv.detach().cpu()

    if rc.dtype == torch.bool or not (rc.is_floating_point() or rc.is_complex()):
        if not bool(torch.equal(rc, cc)):
            ctx.stats.fail(f"exact integer/bool mismatch at {t_path} (dtype={rc.dtype})")
            return False
        return True

    if rc.is_complex():
        return _complex_chunk(ctx, rc, cc, t_path)
    # The v2 report contract normalizes relative errors at a 1e-12 denominator
    # floor. Feed CPU doubles to one scan without allocating diff grids.
    scan: parity.Result = parity.compare(
        _double_buffer(rc.to(torch.float64)),
        _double_buffer(cc.to(torch.float64)),
        ctx.rtol,
        ctx.atol,
        1e-12,
    )
    if not scan.finite_inputs:
        ctx.stats.has_nan_or_inf = True
        ctx.stats.fail(f"non-finite (NaN/Inf) float output at {t_path}")
        return False
    if not math.isfinite(scan.max_absolute):
        ctx.stats.diff_overflow = True
        ctx.stats.fail(f"float difference overflow (finite extreme values) at {t_path}")
        return False
    ctx.stats.max_abs_diff = max(ctx.stats.max_abs_diff, scan.max_absolute)
    if not math.isfinite(scan.max_relative):
        ctx.stats.diff_overflow = True
        ctx.stats.fail(f"float relative difference overflow at {t_path}")
        return False
    ctx.stats.max_rel_diff = max(ctx.stats.max_rel_diff, scan.max_relative)
    if math.isfinite(scan.max_normalized):
        ctx.stats.max_norm_violation = max(ctx.stats.max_norm_violation, scan.max_normalized)
    else:
        ctx.stats.norm_violation_inf = True
    if not scan.close:
        ctx.stats.fail(
            f"allclose failed at {t_path} (max_abs={scan.max_absolute:.4g}, rtol={ctx.rtol}, atol={ctx.atol})"
        )
    return scan.close


def _complex_chunk(ctx: TreeComparison, rc: torch.Tensor, cc: torch.Tensor, t_path: str) -> bool:
    if not (
        bool(torch.isfinite(rc.real).all())
        and bool(torch.isfinite(rc.imag).all())
        and bool(torch.isfinite(cc.real).all())
        and bool(torch.isfinite(cc.imag).all())
    ):
        ctx.stats.has_nan_or_inf = True
        ctx.stats.fail(f"non-finite (NaN/Inf) complex output at {t_path}")
        return False
    r64 = rc.to(torch.complex128)
    c64 = cc.to(torch.complex128)
    re_big = (r64.real.abs() > 1e150) | (c64.real.abs() > 1e150)
    im_big = (r64.imag.abs() > 1e150) | (c64.imag.abs() > 1e150)
    t_q = torch.tensor(0.25, dtype=torch.float64)
    t_1 = torch.tensor(1.0, dtype=torch.float64)
    re_sc = torch.where(re_big, t_q, t_1)
    im_sc = torch.where(im_big, t_q, t_1)
    dre_sc = (c64.real * re_sc - r64.real * re_sc).abs()
    dim_sc = (c64.imag * im_sc - r64.imag * im_sc).abs()
    if not (bool(torch.isfinite(dre_sc).all()) and bool(torch.isfinite(dim_sc).all())):
        ctx.stats.diff_overflow = True
        ctx.stats.fail(f"complex difference overflow at {t_path}")
        return False
    dre_full = torch.where(re_big, dre_sc * 4.0, dre_sc)
    dim_full = torch.where(im_big, dim_sc * 4.0, dim_sc)
    diff_big = (dre_full > 1e150) | (dim_full > 1e150) | (~torch.isfinite(dre_full)) | (~torch.isfinite(dim_full))
    dre_norm = torch.where(diff_big, torch.where(re_big, dre_sc, dre_sc * 0.25), dre_full)
    dim_norm = torch.where(diff_big, torch.where(im_big, dim_sc, dim_sc * 0.25), dim_full)
    diff_sc_m = torch.hypot(dre_norm, dim_norm)
    diff_full = torch.where(diff_big, diff_sc_m * 4.0, diff_sc_m)
    if not (bool(torch.isfinite(diff_sc_m).all()) and bool(torch.isfinite(diff_full).all())):
        ctx.stats.diff_overflow = True
        ctx.stats.fail(f"complex abs difference overflow at {t_path}")
        return False
    cur_abs = float(diff_full.max().item())
    r_big = (r64.real.abs() > 1e150) | (r64.imag.abs() > 1e150)
    r_sc_t = torch.where(r_big, t_q, t_1)
    ref_sc = torch.hypot(r64.real * r_sc_t, r64.imag * r_sc_t)
    if not bool(torch.isfinite(ref_sc).all()):
        ctx.stats.diff_overflow = True
        ctx.stats.fail(f"complex modulus overflow at {t_path}")
        return False
    ref_full = torch.where(r_big, ref_sc * 4.0, ref_sc)
    t_atol = torch.tensor(float(ctx.atol), dtype=torch.float64)
    t_rtol = torch.tensor(float(ctx.rtol), dtype=torch.float64)
    tol_full = t_atol + t_rtol * ref_full
    use_sc_cmp = r_big & (ctx.rtol > 0.0) & (diff_big | (~torch.isfinite(tol_full)))
    diff_sc = torch.where(use_sc_cmp, torch.where(diff_big, diff_sc_m, diff_full * 0.25), diff_full)
    tol_sc = torch.where(use_sc_cmp, t_atol * 0.25 + t_rtol * ref_sc, tol_full)
    rel_den = torch.where(
        r_big,
        torch.maximum(ref_sc, torch.tensor(0.25e-12, dtype=torch.float64)),
        torch.maximum(ref_sc, torch.tensor(1e-12, dtype=torch.float64)),
    )
    d_for_rel = torch.where(r_big, torch.where(diff_big, diff_sc_m, diff_full * 0.25), diff_full)
    cur_rel = float((d_for_rel / rel_den).max().item())
    if math.isfinite(cur_abs):
        ctx.stats.max_abs_diff = max(ctx.stats.max_abs_diff, cur_abs)
    else:
        ctx.stats.diff_overflow = True
        ctx.stats.fail(f"complex abs difference overflow at {t_path}")
        return False
    if math.isfinite(cur_rel):
        ctx.stats.max_rel_diff = max(ctx.stats.max_rel_diff, cur_rel)
    else:
        ctx.stats.diff_overflow = True
        ctx.stats.fail(f"complex relative difference overflow at {t_path}")
        return False
    nz_c = diff_sc > 0
    if bool(nz_c.any()):
        if bool((nz_c & (tol_sc <= 0)).any()):
            ctx.stats.norm_violation_inf = True
        else:
            nv_c = float((diff_sc[nz_c] / tol_sc[nz_c]).max().item())
            if math.isfinite(nv_c):
                ctx.stats.max_norm_violation = max(ctx.stats.max_norm_violation, nv_c)
            else:
                ctx.stats.norm_violation_inf = True
    if not bool((diff_sc <= tol_sc).all()):
        ctx.stats.fail(
            f"complex allclose failed at {t_path} (max_abs={cur_abs:.4g}, rtol={ctx.rtol}, atol={ctx.atol})"
        )
        return False
    return True


def compare_tensor(
    ctx: TreeComparison, r: Any, c: Any, path: str, skip_device_check: bool, exact_scalar_keys: bool
) -> None:
    r_is_t = isinstance(r, _FrozenTensor) or torch.is_tensor(r)
    c_is_t = isinstance(c, _FrozenTensor) or torch.is_tensor(c)
    if not (r_is_t and c_is_t):
        ctx.stats.fail(f"type mismatch at {path}: {type(r).__name__} vs {type(c).__name__}")
        return
    r_is_param = r.orig_is_parameter if isinstance(r, _FrozenTensor) else (type(r) is nn.Parameter)
    c_is_param = c.orig_is_parameter if isinstance(c, _FrozenTensor) else (type(c) is nn.Parameter)
    if r_is_param != c_is_param:
        ctx.stats.fail(f"tensor Parameter class mismatch at {path}: {r_is_param} vs {c_is_param}")
        return
    r_req_grad = r.orig_requires_grad if isinstance(r, _FrozenTensor) else bool(r.requires_grad)
    c_req_grad = c.orig_requires_grad if isinstance(c, _FrozenTensor) else bool(c.requires_grad)
    if r_req_grad != c_req_grad:
        ctx.stats.fail(f"tensor requires_grad mismatch at {path}: {r_req_grad} vs {c_req_grad}")
        return
    r_is_conj = r.orig_is_conj if isinstance(r, _FrozenTensor) else bool(r.is_conj())
    c_is_conj = c.orig_is_conj if isinstance(c, _FrozenTensor) else bool(c.is_conj())
    if r_is_conj != c_is_conj:
        ctx.stats.fail(f"tensor is_conj mismatch at {path}: {r_is_conj} vs {c_is_conj}")
        return
    r_is_neg = r.orig_is_neg if isinstance(r, _FrozenTensor) else bool(r.is_neg())
    c_is_neg = c.orig_is_neg if isinstance(c, _FrozenTensor) else bool(c.is_neg())
    if r_is_neg != c_is_neg:
        ctx.stats.fail(f"tensor is_neg mismatch at {path}: {r_is_neg} vs {c_is_neg}")
        return
    r_dev = r.orig_device if isinstance(r, _FrozenTensor) else str(r.device)
    c_dev = c.orig_device if isinstance(c, _FrozenTensor) else str(c.device)
    r_t = r.tensor if isinstance(r, _FrozenTensor) else r
    c_t = c.tensor if isinstance(c, _FrozenTensor) else c
    r_cattrs = (
        r.custom_attrs
        if isinstance(r, _FrozenTensor)
        else (
            tuple(
                (str(ak), av)
                for ak, av in sorted(
                    _iter_instance_attr_items(r, skip_nn_internal=False), key=lambda kv: str(kv[0])
                )
            )
            if _object_has_custom_instance_attrs_or_slots(r)
            else ()
        )
    )
    c_cattrs = (
        c.custom_attrs
        if isinstance(c, _FrozenTensor)
        else (
            tuple(
                (str(ak), av)
                for ak, av in sorted(
                    _iter_instance_attr_items(c, skip_nn_internal=False), key=lambda kv: str(kv[0])
                )
            )
            if _object_has_custom_instance_attrs_or_slots(c)
            else ()
        )
    )
    _compare_tensor_leaf(
        ctx,
        r_t,
        c_t,
        r_dev,
        c_dev,
        r_cattrs,
        c_cattrs,
        path,
        t_skip_device_check=skip_device_check,
        t_exact_scalar_keys=exact_scalar_keys,
    )
    r_grad = r.orig_grad if isinstance(r, _FrozenTensor) else r.grad
    c_grad = c.orig_grad if isinstance(c, _FrozenTensor) else c.grad
    if (r_grad is None) != (c_grad is None):
        ctx.stats.fail(f"tensor grad presence mismatch at {path}: {r_grad is not None} vs {c_grad is not None}")
        return
    if r_grad is not None:
        ctx.walk(
            r_grad,
            c_grad,
            f"{path}.grad",
            skip_device_check=skip_device_check,
            exact_scalar_keys=exact_scalar_keys,
        )
    return
