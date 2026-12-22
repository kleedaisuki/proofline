"""Probe suspect layers by substituting inputs or outputs."""

from __future__ import annotations

import collections
import dataclasses
import enum
import math
import sys
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn

from proofline.experiments.errors.activation import (
    _cast_activation_tree_to,
    _tree_primary_dtype,
)
from proofline.experiments.errors.arrays import (
    _CAST_FAILED,
)
from proofline.experiments.errors.capture import (
    _NO_REF_ACT,
    _call_model_with_example,
    _iter_named_modules_static,
    _sync_device,
)
from proofline.experiments.errors.equality import (
    _trees_bit_exact_equal,
)
from proofline.experiments.errors.inspection import (
    _is_custom_attr_obj,
    _is_genuine_trusted_class,
    _is_plain_record_obj,
    _iter_slot_values,
    _safe_dc_field,
    _type_is_any,
)
from proofline.experiments.errors.policy import policy
from proofline.experiments.errors.snapshot import (
    _to_cpu_detached_tree,
)
from proofline.experiments.errors.trees import (
    _aggregate_witnesses,
    _collect_tree_witnesses,
)
from proofline.experiments.measurement.runtime import (
    _isolated_rng_context,
    _strict_fp32_precision,
)


def _tree_all_fp32(val: Any) -> bool:
    seen_flt = [False]
    seen_ids: set[int] = set()
    np_mod = sys.modules.get("numpy")

    def _walk_extra(obj_x: Any, skip_names: set[str] | None = None) -> bool:
        try:
            extra_d = object.__getattribute__(obj_x, "__dict__")
        except AttributeError:
            extra_d = None
        if isinstance(extra_d, dict):
            for ek, ev in extra_d.items():
                if skip_names and ek in skip_names:
                    continue
                if not _walk(ev):
                    return False
        for sname, sv in _iter_slot_values(obj_x, skip=skip_names):
            if not _walk(sv):
                return False
        return True

    def _walk(x: Any) -> bool:
        if torch.is_tensor(x):
            if getattr(x, "is_quantized", False):
                seen_flt[0] = True
                return False
            if x.is_floating_point():
                seen_flt[0] = True
                return x.dtype == torch.float32
            if x.is_complex():
                seen_flt[0] = True
                return x.dtype == torch.complex64
            return True
        if isinstance(x, (float, complex)):
            # Python float/complex leaves are IEEE FP64, not FP32.
            return False
        if np_mod is not None and isinstance(x, np_mod.ndarray):
            if x.dtype.names:
                xid = id(x)
                if xid in seen_ids:
                    return True
                seen_ids.add(xid)
                return all(_walk(x[fn_f]) for fn_f in x.dtype.names)
            if np_mod.issubdtype(x.dtype, np_mod.floating):
                seen_flt[0] = True
                return bool(x.dtype == np_mod.float32)
            if np_mod.issubdtype(x.dtype, np_mod.complexfloating):
                seen_flt[0] = True
                return bool(x.dtype == np_mod.complex64)
            if x.dtype.hasobject:
                xid = id(x)
                if xid in seen_ids:
                    return True
                seen_ids.add(xid)
                return all(_walk(e) for e in x.flat)
            return bool(x.dtype.kind in ("i", "u", "b", "S", "U"))
        if np_mod is not None and isinstance(x, np_mod.generic):
            if isinstance(x, np_mod.void) and x.dtype.names:
                xid = id(x)
                if xid in seen_ids:
                    return True
                seen_ids.add(xid)
                return all(_walk(x[fn_f]) for fn_f in x.dtype.names)
            if np_mod.issubdtype(x.dtype, np_mod.floating):
                seen_flt[0] = True
                return bool(x.dtype == np_mod.float32)
            if np_mod.issubdtype(x.dtype, np_mod.complexfloating):
                seen_flt[0] = True
                return bool(x.dtype == np_mod.complex64)
            return bool(x.dtype.kind in ("i", "u", "b", "S", "U"))
        if isinstance(x, (tuple, list, set, frozenset, collections.deque)):
            xid = id(x)
            if xid in seen_ids:
                return True
            seen_ids.add(xid)
            if not all(_walk(e) for e in x):
                return False
            if not _type_is_any(x, (tuple, list, set, frozenset, collections.deque)):
                return _walk_extra(x)
            return True
        if isinstance(x, dict):
            if isinstance(x, collections.defaultdict) and x.default_factory is not None:
                return False
            xid = id(x)
            if xid in seen_ids:
                return True
            seen_ids.add(xid)
            if not all(_walk(k) and _walk(v) for k, v in x.items()):
                return False
            if type(x) is not dict:
                return _walk_extra(x)
            return True
        if dataclasses.is_dataclass(x) and not isinstance(x, type):
            xid = id(x)
            if xid in seen_ids:
                return True
            seen_ids.add(xid)
            _dc_m = object()
            dc_field_names: set[str] = set()
            for f in dataclasses.fields(type(x)):
                dc_field_names.add(f.name)
                fv = _safe_dc_field(x, f.name, _dc_m)
                if fv is not _dc_m and not _walk(fv):
                    return False
            return _walk_extra(x, dc_field_names)
        if _is_plain_record_obj(x) or _is_custom_attr_obj(x):
            xid = id(x)
            if xid in seen_ids:
                return True
            seen_ids.add(xid)
            return _walk_extra(x)
        if x is None or _type_is_any(x, (bool, int, str, bytes, bytearray, range, type(Ellipsis), type(NotImplemented))):
            return True
        if isinstance(x, enum.Enum) and not isinstance(x, (float, complex)):
            return True
        if isinstance(x, Path) and _is_genuine_trusted_class(type(x)):
            return True
        return False

    ok_w = _walk(val)
    return bool(seen_flt[0] and ok_w)


def _score_intervention(
    sub_agg: dict[str, Any],
    *,
    sub_has_struct: bool,
    orig_abs_diff: float | None,
    orig_norm_violation: float,
    orig_nonfinite_mismatch_count: int,
    orig_n_fail_finite: int,
    rtol: float,
    atol: float,
    threshold: float,
) -> tuple[bool, float | None, float | None]:
    """Judge raw reduction before rounding to the two-decimal report precision."""
    new_abs_opt = sub_agg.get("max_abs_diff")
    new_abs: float | None = float(new_abs_opt) if new_abs_opt is not None else None
    post_norm = sub_agg["max_norm_violation"]
    post_nf_mm = int(sub_agg["nonfinite_mismatch_count"])
    orig_nf_mm = int(orig_nonfinite_mismatch_count)
    post_fin_fail = int(sub_agg.get("n_fail_finite") or 0)
    orig_fin_fail = int(orig_n_fail_finite)
    nf_red_pct: float | None = (
        round(max(0.0, min(100.0, 100.0 * (1.0 - (float(post_nf_mm) / float(orig_nf_mm))))), 2)
        if orig_nf_mm > 0
        else None
    )

    if (not sub_agg["passed"]) and sub_has_struct:
        red_pct: float | None = 0.0
        culprit_ver = False
    elif (not sub_agg["passed"]) and post_nf_mm > 0:
        orig_tot_fail = orig_nf_mm + orig_fin_fail
        post_tot_fail = post_nf_mm + post_fin_fail
        if orig_nf_mm > 0 and post_nf_mm < orig_nf_mm and orig_tot_fail > 0 and post_tot_fail < orig_tot_fail:
            raw_nf_red = max(0.0, min(100.0, 100.0 * (1.0 - (float(post_tot_fail) / float(orig_tot_fail)))))
            red_pct = round(raw_nf_red, 2)
            culprit_ver = bool(raw_nf_red >= threshold)
        else:
            red_pct = 0.0
            culprit_ver = False
    elif (not sub_agg["passed"]) and (new_abs is None or not math.isfinite(new_abs)):
        red_pct = 0.0
        culprit_ver = False
    elif math.isfinite(orig_norm_violation) and orig_norm_violation > 0.0 and math.isfinite(post_norm):
        raw_red_pct = max(0.0, min(100.0, 100.0 * (1.0 - (post_norm / orig_norm_violation))))
        red_pct = round(raw_red_pct, 2)
        culprit_ver = bool(sub_agg["passed"] or raw_red_pct >= threshold)
    elif not math.isfinite(orig_norm_violation):
        if sub_agg["passed"]:
            red_pct = 100.0
            culprit_ver = True
        elif math.isfinite(post_norm) and post_norm <= 1.0:
            red_pct = 100.0
            culprit_ver = True
        elif orig_nf_mm > 0 and post_nf_mm == 0 and math.isfinite(post_norm):
            # Nonfinite mismatches were eliminated, but finite error still exceeds tolerance: do NOT claim 100% reduction or verify culprit
            red_pct = None
            culprit_ver = False
        elif (
            rtol == 0.0
            and atol == 0.0
            and orig_abs_diff is not None
            and math.isfinite(orig_abs_diff)
            and orig_abs_diff > 0.0
            and new_abs is not None
            and math.isfinite(new_abs)
        ):
            raw_red_pct = max(0.0, min(100.0, 100.0 * (1.0 - (new_abs / orig_abs_diff))))
            red_pct = round(raw_red_pct, 2)
            culprit_ver = bool(raw_red_pct >= threshold)
        else:
            red_pct = 0.0
            culprit_ver = False
    else:
        red_pct = 0.0
        culprit_ver = bool(sub_agg["passed"])
    return culprit_ver, red_pct, nf_red_pct


def _run_causal_substitution_probe(
    make_fresh_cand: Callable[[], nn.Module],
    make_fresh_inp: Callable[[], Any],
    ref_out_cpu: Any,
    target_path: str,
    target_occ_idx: int,
    ref_activation_cpu: Any,
    *,
    dev_obj: torch.device,
    dev_idx: int,
    seed: int,
    orig_abs_diff: float | None,
    orig_norm_violation: float,
    orig_nonfinite_mismatch_count: int = 0,
    orig_n_fail_finite: int = 0,
    rtol: float,
    atol: float,
    ref_raw_in_cpu: Any = _NO_REF_ACT,
    incoming_exact_match: bool = True,
    target_pre_occ_idx: int | None = None,
    target_is_root: bool = False,
    make_fresh_ref: Callable[[], nn.Module] | None = None,
    make_fresh_ref_inp: Callable[[], Any] | None = None,
    ref_pre_occ_idx: int | None = None,
) -> dict[str, Any] | None:
    if ref_activation_cpu is _NO_REF_ACT:
        return None
    threshold: float = policy().causal_reduction_pct
    eff_pre_occ = target_occ_idx if (target_pre_occ_idx is None or int(target_pre_occ_idx) < 0) else int(target_pre_occ_idx)
    eff_ref_pre_occ = eff_pre_occ if (ref_pre_occ_idx is None or int(ref_pre_occ_idx) < 0) else int(ref_pre_occ_idx)

    def _attempt(cast_dtype: bool) -> tuple[Any, bool, bool, str | None, bool]:
        cand_mod = make_fresh_cand()
        cand_inp = make_fresh_inp()
        target_mod = None
        for nm, sub in _iter_named_modules_static(cand_mod):
            if (nm == "") if target_is_root else (nm != "" and nm == target_path):
                target_mod = sub
                break
        if target_mod is None:
            return None, False, False, None, False
        call_box = [0]
        pre_box = [0]
        entry_stack: list[int] = []
        fired = [False]
        cast_failed_box = [False]
        cast_label: list[str | None] = [None]
        all_fp32_box = [False]

        def _pre_track(_m: nn.Module, _args: tuple[Any, ...]) -> None:
            entry_stack.append(pre_box[0])
            pre_box[0] += 1

        def _sub_hook(_m: nn.Module, _args: tuple[Any, ...], output: Any) -> Any:
            cur_occ = call_box[0]
            call_box[0] += 1
            cur_pre = entry_stack.pop() if entry_stack else -1
            if cur_occ != target_occ_idx or fired[0]:
                return output
            if target_pre_occ_idx is not None and int(target_pre_occ_idx) >= 0 and cur_pre >= 0 and cur_pre != eff_pre_occ:
                return output
            sub_act = _cast_activation_tree_to(ref_activation_cpu, output, cast_dtype=cast_dtype)
            if sub_act is _CAST_FAILED:
                cast_failed_box[0] = True
                return output
            fired[0] = True
            cast_label[0] = _tree_primary_dtype(sub_act)
            all_fp32_box[0] = _tree_all_fp32(sub_act)
            return sub_act

        h_pre = target_mod.register_forward_pre_hook(_pre_track)
        try:
            h = target_mod.register_forward_hook(_sub_hook)
        except Exception:
            h_pre.remove()
            raise
        try:
            with _isolated_rng_context(dev_obj, dev_idx, seed=seed):
                with torch.no_grad():
                    sub_out = _call_model_with_example(cand_mod, cand_inp)
                _sync_device(dev_obj)
            return sub_out, fired[0], cast_failed_box[0], cast_label[0], all_fp32_box[0]
        finally:
            h.remove()
            h_pre.remove()

    used_cast_fallback = False
    is_fp32_sub = False
    cast_lbl: str | None = None
    cast_failed = False
    try:
        sub_out, fired, cast_failed, cast_lbl, is_fp32_sub = _attempt(cast_dtype=False)
        if (not fired) and cast_failed:
            used_cast_fallback = True
            sub_out, fired, cast_failed, cast_lbl, is_fp32_sub = _attempt(cast_dtype=True)
    except Exception as exc_fp32:
        used_cast_fallback = True
        try:
            sub_out, fired, cast_failed, cast_lbl, is_fp32_sub = _attempt(cast_dtype=True)
        except Exception as exc_cast:
            return {
                "module_path": target_path,
                "occ_idx": target_occ_idx,
                "is_root": bool(target_is_root),
                "substituted_with": "fp32_reference_activation",
                "fp32_preserved": False,
                "post_substitution_passed": False,
                "post_substitution_max_abs_diff": None,
                "post_substitution_norm_violation": None,
                "post_substitution_nonfinite_mismatch_count": None,
                "nonfinite_mismatch_reduction_pct": None,
                "error_reduction_pct": None,
                "causal_culprit_verified": False,
                "probe_failed": True,
                "probe_error": f"fp32_attempt={type(exc_fp32).__name__}: {exc_fp32}; cast_fallback={type(exc_cast).__name__}: {exc_cast}",
            }
    fp32_preserved = bool((not used_cast_fallback) and is_fp32_sub)

    if not fired:
        return {
            "module_path": target_path,
            "occ_idx": target_occ_idx,
            "is_root": bool(target_is_root),
            "substituted_with": "fp32_reference_activation",
            "fp32_preserved": False,
            "post_substitution_passed": False,
            "post_substitution_max_abs_diff": None,
            "post_substitution_norm_violation": None,
            "post_substitution_nonfinite_mismatch_count": None,
            "nonfinite_mismatch_reduction_pct": None,
            "error_reduction_pct": None,
            "causal_culprit_verified": False,
            "probe_failed": True,
            "probe_error": (
                "activation_cast_failed: incompatible activation structure or unsupported container type"
                if cast_failed
                else f"output_hook_not_triggered:path={target_path},occ={target_occ_idx}"
            ),
        }

    sub_cpu = _to_cpu_detached_tree(sub_out)
    sub_list = _collect_tree_witnesses(ref_out_cpu, sub_cpu, path="out", rtol=rtol, atol=atol)
    sub_agg = _aggregate_witnesses(sub_list)
    new_abs_opt = sub_agg.get("max_abs_diff")
    new_abs: float | None = float(new_abs_opt) if new_abs_opt is not None else None
    post_norm = sub_agg["max_norm_violation"]
    sub_has_struct = any(w.get("kind") in ("shape_mismatch", "structural_mismatch", "dtype_mismatch") for w in sub_list)
    post_nf_mm = int(sub_agg["nonfinite_mismatch_count"])
    culprit_ver: bool
    red_pct: float | None
    nf_red_pct: float | None
    culprit_ver, red_pct, nf_red_pct = _score_intervention(
        sub_agg,
        sub_has_struct=sub_has_struct,
        orig_abs_diff=orig_abs_diff,
        orig_norm_violation=orig_norm_violation,
        orig_nonfinite_mismatch_count=orig_nonfinite_mismatch_count,
        orig_n_fail_finite=orig_n_fail_finite,
        rtol=rtol,
        atol=atol,
        threshold=threshold,
    )

    # Controlled Direct Effect check: when incoming activations were NOT bit-exact (`not incoming_exact_match`),
    # verify via `do(in_L = ref_in_L)` that layer L itself caused the error rather than merely amplifying
    # a sub-tolerance upstream discrepancy.
    upstream_explains_error = False
    post_in_sub_passed: bool | None = None
    in_sub_with: str | None = None
    in_fp32_preserved: bool | None = None
    in_probe_failed = False
    in_probe_err: str | None = None
    if culprit_ver and (not incoming_exact_match):
        if ref_raw_in_cpu is _NO_REF_ACT or not (isinstance(ref_raw_in_cpu, tuple) and len(ref_raw_in_cpu) == 2):
            in_probe_failed = True
            in_probe_err = "missing_reference_input_snapshot"
            in_fp32_preserved = False
            culprit_ver = False
        else:
            ref_in_args_cpu, ref_in_kw_cpu = ref_raw_in_cpu
            in_cast_lbl_box: list[str | None] = [None]
            in_injected_fp32_box: list[bool] = [False]
            in_cast_corrupt_box: list[str | None] = [None]
            in_cast_underflow_box: list[bool] = [False]
            in_cast_cpu_box: list[Any] = [None]
            in_cast_exact_box: list[bool] = [True]

            def _attempt_in_sub(cast_in_dt: bool) -> tuple[Any, bool]:
                cm = make_fresh_cand()
                ci = make_fresh_inp()
                tm = None
                for nm, sub in _iter_named_modules_static(cm):
                    if (nm == "") if target_is_root else (nm != "" and nm == target_path):
                        tm = sub
                        break
                if tm is None:
                    nonlocal in_probe_err
                    in_probe_err = f"target_module_not_found:{target_path}"
                    return None, False
                cb = [0]
                in_fired = [False]

                def _pre_sub_kw(_m: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
                    nonlocal in_probe_err
                    cur_o = cb[0]
                    cb[0] += 1
                    if cur_o != eff_pre_occ or in_fired[0]:
                        return None
                    if in_cast_lbl_box[0] is None:
                        in_cast_lbl_box[0] = _tree_primary_dtype(args) or _tree_primary_dtype(kwargs)
                    s_pair = _cast_activation_tree_to(
                        (ref_in_args_cpu, ref_in_kw_cpu),
                        (args, dict(kwargs)),
                        cast_dtype=cast_in_dt,
                    )
                    if s_pair is _CAST_FAILED or not (isinstance(s_pair, tuple) and len(s_pair) == 2):
                        in_probe_err = "reference_input_cast_failed"
                        return None
                    sa, sk = s_pair
                    in_all_fp32 = _tree_all_fp32((sa, sk))
                    try:
                        cast_cpu_pair = _to_cpu_detached_tree((sa, sk))
                        in_cast_cpu_box[0] = cast_cpu_pair
                        in_cast_exact_box[0] = bool(
                            _trees_bit_exact_equal(
                                (ref_in_args_cpu, ref_in_kw_cpu),
                                cast_cpu_pair,
                                ignore_float_dtype=True,
                                allow_matching_nan=True,
                            )
                        )
                        cast_in_agg = _aggregate_witnesses(
                            _collect_tree_witnesses(
                                (ref_in_args_cpu, ref_in_kw_cpu),
                                cast_cpu_pair,
                                path="in",
                                rtol=0.0,
                                atol=0.0,
                            )
                        )
                        if int(cast_in_agg.get("nonfinite_mismatch_count") or 0) > 0:
                            in_cast_corrupt_box[0] = "input_cast_introduced_nonfinite"
                        if int(cast_in_agg.get("underflow_flush_count") or 0) > 0:
                            in_cast_underflow_box[0] = True
                    except Exception:
                        in_cast_exact_box[0] = False
                        in_cast_corrupt_box[0] = "input_cast_verification_failed"
                    in_injected_fp32_box[0] = bool(
                        in_all_fp32
                        and in_cast_exact_box[0]
                        and in_cast_corrupt_box[0] is None
                        and (not in_cast_underflow_box[0])
                    )
                    in_fired[0] = True
                    return sa, sk

                try:
                    hh = tm.register_forward_pre_hook(_pre_sub_kw, with_kwargs=True)
                except TypeError:
                    # Legacy pre-hooks cannot observe or replace keyword arguments; fail closed instead of leaving kwargs unneutralized.
                    in_probe_err = "kwargs_pre_hook_unavailable"
                    return None, False
                try:
                    with _isolated_rng_context(dev_obj, dev_idx, seed=seed):
                        with torch.no_grad():
                            out_in = _call_model_with_example(cm, ci)
                        _sync_device(dev_obj)
                    return out_in, in_fired[0]
                finally:
                    hh.remove()

            in_out_res: Any = None
            in_ok_fired = False
            # Always preserve the suspect layer's runtime input dtype (`cast_in_dt=True`) so a weightless
            # low-precision op (e.g. BF16 Sin) is never silently promoted to FP32 and falsely exonerated.
            try:
                in_out_res, in_ok_fired = _attempt_in_sub(cast_in_dt=True)
            except Exception as exc_in_cast:
                in_probe_err = f"{type(exc_in_cast).__name__}: {exc_in_cast}"
                in_ok_fired = False
            in_fp32_preserved = bool(in_ok_fired and in_injected_fp32_box[0])
            if in_ok_fired:
                in_probe_err = None
                if in_fp32_preserved:
                    in_sub_with = "fp32_reference_input"
                else:
                    in_sub_with = f"reference_input_cast_to_{in_cast_lbl_box[0] or cast_lbl or 'cand_dtype'}"
            if not in_ok_fired:
                # Could not neutralize upstream inputs to isolate direct effect -> fail closed
                in_probe_failed = True
                if in_probe_err is None:
                    in_probe_err = f"input_pre_hook_not_triggered:occ={eff_pre_occ}"
                culprit_ver = False
            elif in_cast_corrupt_box[0] is not None:
                # Casting reference input to candidate runtime dtype overflowed / introduced nonfinite values -> fail closed
                in_probe_failed = True
                in_probe_err = in_cast_corrupt_box[0]
                culprit_ver = False
            else:
                in_sub_cpu = _to_cpu_detached_tree(in_out_res)
                in_sub_ws = _collect_tree_witnesses(ref_out_cpu, in_sub_cpu, path="out", rtol=rtol, atol=atol)
                in_sub_agg = _aggregate_witnesses(in_sub_ws)
                post_in_sub_passed = bool(in_sub_agg["passed"])
                in_sub_norm = float(in_sub_agg["max_norm_violation"])
                in_sub_nf_mm = int(in_sub_agg.get("nonfinite_mismatch_count") or 0)
                in_sub_has_struct = any(
                    w.get("kind") in ("shape_mismatch", "structural_mismatch", "dtype_mismatch") for w in in_sub_ws
                )
                if post_in_sub_passed or (math.isfinite(in_sub_norm) and in_sub_norm <= 1.0):
                    upstream_explains_error = True
                    culprit_ver = False
                elif not math.isfinite(in_sub_norm):
                    if (
                        (orig_nonfinite_mismatch_count == 0 and math.isfinite(orig_norm_violation))
                        or (in_sub_has_struct and orig_nonfinite_mismatch_count > 0)
                        or in_sub_nf_mm > orig_nonfinite_mismatch_count
                        or in_cast_underflow_box[0]
                    ):
                        in_probe_failed = True
                        in_probe_err = "input_substitution_produced_nonfinite_or_structural_error"
                        culprit_ver = False
                    elif orig_nonfinite_mismatch_count > 0 and in_sub_nf_mm < orig_nonfinite_mismatch_count:
                        up_nf_red = 100.0 * (1.0 - (in_sub_nf_mm / orig_nonfinite_mismatch_count))
                        rem_nf_red = 100.0 * (1.0 - (post_nf_mm / in_sub_nf_mm)) if in_sub_nf_mm > 0 else 0.0
                        if up_nf_red >= threshold and rem_nf_red < threshold:
                            upstream_explains_error = True
                            culprit_ver = False
                elif orig_nonfinite_mismatch_count > 0 and in_sub_nf_mm == 0:
                    direct_rem_red_nf = (
                        100.0 * (1.0 - (post_norm / in_sub_norm))
                        if (math.isfinite(post_norm) and math.isfinite(in_sub_norm) and in_sub_norm > 0.0)
                        else 0.0
                    )
                    if direct_rem_red_nf < threshold:
                        upstream_explains_error = True
                        culprit_ver = False
                elif (
                    math.isfinite(orig_norm_violation)
                    and orig_norm_violation > 0.0
                    and math.isfinite(in_sub_norm)
                    and math.isfinite(post_norm)
                ):
                    up_red = 100.0 * (1.0 - (in_sub_norm / orig_norm_violation))
                    direct_rem_red = 100.0 * (1.0 - (post_norm / in_sub_norm)) if in_sub_norm > 0.0 else 0.0
                    if up_red >= threshold and direct_rem_red < threshold:
                        upstream_explains_error = True
                        culprit_ver = False
                # Counterfactual quantization control: when casting ref_in to the candidate's low-precision
                # runtime dtype altered finite values (`in_cast_exact_box[0] is False`), evaluate the strict
                # FP32 reference model with the EXACT SAME quantized input value (`fp32(cast(ref_in))`) so a
                # pure amplifier (e.g. BF16 Linear(w=10) amplifying 1.001->1.0 input rounding) is exonerated
                # rather than falsely certified as a causal culprit.
                if culprit_ver and (not in_fp32_preserved) and (not in_cast_exact_box[0]):
                    if make_fresh_ref is None or make_fresh_ref_inp is None or in_cast_cpu_box[0] is None:
                        in_probe_failed = True
                        in_probe_err = "input_cast_precision_loss_unverified"
                        culprit_ver = False
                    else:
                        ref_q_fired = [False]
                        ref_q_out: Any = None
                        ref_q_err: str | None = None
                        try:
                            rm_q = make_fresh_ref()
                            ri_q = make_fresh_ref_inp()
                            tm_rq = None
                            for nm_rq, sub_rq in _iter_named_modules_static(rm_q):
                                if (nm_rq == "") if target_is_root else (nm_rq != "" and nm_rq == target_path):
                                    tm_rq = sub_rq
                                    break
                            if tm_rq is None:
                                ref_q_err = f"ref_quant_target_not_found:{target_path}"
                            else:
                                cb_rq = [0]

                                def _pre_sub_ref_q(_m: nn.Module, r_args: tuple[Any, ...], r_kw: dict[str, Any]) -> Any:
                                    nonlocal ref_q_err
                                    cur_rq = cb_rq[0]
                                    cb_rq[0] += 1
                                    if cur_rq != eff_ref_pre_occ or ref_q_fired[0]:
                                        return None
                                    s_rq = _cast_activation_tree_to(
                                        in_cast_cpu_box[0],
                                        (r_args, dict(r_kw)),
                                        cast_dtype=True,
                                    )
                                    if s_rq is _CAST_FAILED or not (isinstance(s_rq, tuple) and len(s_rq) == 2):
                                        ref_q_err = "ref_quant_input_cast_failed"
                                        return None
                                    ref_q_fired[0] = True
                                    return s_rq[0], s_rq[1]

                                hh_rq = tm_rq.register_forward_pre_hook(_pre_sub_ref_q, with_kwargs=True)
                                try:
                                    with _isolated_rng_context(dev_obj, dev_idx, seed=seed):
                                        with _strict_fp32_precision(dev_obj):
                                            with torch.no_grad():
                                                ref_q_out = _call_model_with_example(rm_q, ri_q)
                                            _sync_device(dev_obj)
                                finally:
                                    hh_rq.remove()
                        except Exception as exc_rq:
                            ref_q_err = f"{type(exc_rq).__name__}: {exc_rq}"
                            ref_q_fired[0] = False
                        if not ref_q_fired[0]:
                            in_probe_failed = True
                            in_probe_err = ref_q_err or "ref_quant_input_control_not_triggered"
                            culprit_ver = False
                        else:
                            ref_q_cpu = _to_cpu_detached_tree(ref_q_out)
                            direct_agg = _aggregate_witnesses(
                                _collect_tree_witnesses(ref_q_cpu, in_sub_cpu, path="out", rtol=rtol, atol=atol)
                            )
                            quant_agg = _aggregate_witnesses(
                                _collect_tree_witnesses(ref_out_cpu, ref_q_cpu, path="out", rtol=rtol, atol=atol)
                            )
                            dir_norm = float(direct_agg["max_norm_violation"])
                            q_norm = float(quant_agg["max_norm_violation"])
                            if bool(direct_agg["passed"]) or (math.isfinite(dir_norm) and dir_norm <= 1.0):
                                upstream_explains_error = True
                                culprit_ver = False
                            elif not bool(quant_agg["passed"]):
                                if math.isfinite(in_sub_norm) and in_sub_norm > 0.0 and math.isfinite(dir_norm) and dir_norm <= (1.0 - threshold / 100.0) * in_sub_norm:
                                    upstream_explains_error = True
                                    culprit_ver = False
                                elif (
                                    math.isfinite(in_sub_norm)
                                    and in_sub_norm > 0.0
                                    and math.isfinite(q_norm)
                                    and math.isfinite(dir_norm)
                                    and dir_norm > 2.0 * q_norm
                                    and q_norm < 0.25 * in_sub_norm
                                ):
                                    pass
                                else:
                                    in_probe_failed = True
                                    in_probe_err = (
                                        "input_cast_quantization_nonfinite_in_reference"
                                        if (not math.isfinite(q_norm))
                                        else "input_cast_quantization_confounded"
                                    )
                                    culprit_ver = False

    if fp32_preserved:
        sub_with = "fp32_reference_activation"
    elif used_cast_fallback:
        sub_with = f"reference_activation_cast_to_{cast_lbl or 'cand_dtype'}"
    else:
        sub_with = f"reference_activation_{cast_lbl or _tree_primary_dtype(ref_activation_cpu) or 'preserved'}"
    return {
        "module_path": target_path,
        "is_root": bool(target_is_root),
        "occ_idx": target_occ_idx,
        "substituted_with": sub_with,
        "fp32_preserved": fp32_preserved,
        "post_substitution_passed": bool(sub_agg["passed"]),
        "post_substitution_max_abs_diff": new_abs,
        "post_substitution_norm_violation": post_norm,
        "post_substitution_nonfinite_mismatch_count": post_nf_mm,
        "nonfinite_mismatch_reduction_pct": nf_red_pct,
        "error_reduction_pct": red_pct,
        "upstream_input_explains_error": upstream_explains_error,
        "post_input_substitution_passed": post_in_sub_passed,
        "input_substituted_with": in_sub_with,
        "input_fp32_preserved": in_fp32_preserved,
        "input_probe_failed": in_probe_failed,
        "input_probe_error": in_probe_err,
        "causal_culprit_verified": culprit_ver,
        "probe_failed": False,
        "probe_error": None,
    }
