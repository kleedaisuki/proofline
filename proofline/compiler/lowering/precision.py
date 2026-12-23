"""Precision for fx_triton_codegen."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from proofline.compiler.lowering.types import _VALID_DTYPE_KEYS
from proofline.hardware.devices import _dtype_key, dtype_bytes


def _infer_quant_mode(cfg: Mapping[str, Any], dtype_key: str, fuse_fp8: bool) -> str:
    qm = cfg.get("quant_mode")
    if isinstance(qm, str) and qm.strip():
        return qm.strip().lower()
    rid = str(cfg.get("recipe_id") or "").strip().lower()
    if "fp8_e4m3_block" in rid or "fp8_block" in rid or dtype_key == "fp8_block":
        return "fp8_block128"
    if "mxfp8" in rid or dtype_key == "mxfp8":
        return "mxfp8_b32"
    if "fp8" in rid or dtype_key == "fp8":
        return "fp8_block128" if fuse_fp8 else "fp8_tensor"
    if "nvfp4" in rid or dtype_key == "nvfp4":
        return "nvfp4_b16"
    if "mxfp4" in rid or dtype_key == "mxfp4":
        return "mxfp4_b32"
    if "mxfp6" in rid or dtype_key == "mxfp6":
        return "mxfp6_b32"
    if "w4a8" in rid or dtype_key == "w4a8":
        return "w4a8_g128"
    if "w4a16" in rid or dtype_key == "w4a16":
        return "w4a16_g128"
    if "w8a16" in rid or dtype_key == "w8a16":
        return "w8a16_g128"
    if "int8" in rid or dtype_key == "int8":
        return "int8_w8a8"
    if fuse_fp8:
        return "fp8_block128"
    return "none"


def _is_fp8_precision(dtype_key: str, quant_mode: str, recipe_id: str | None) -> bool:
    rid = str(recipe_id or "").lower()
    qm = str(quant_mode or "").lower()
    return (
        dtype_key in ("fp8", "fp8_block", "mxfp8", "w4a8")
        or "fp8" in qm
        or "fp8" in rid
        or "w4a8" in qm
    )


def _extract_layer_precision_map(
    mixed_precision_plan: Mapping[str, Any] | None,
    max_rel_error: float | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None]:
    """Extract per-layer precision overrides from a `solve_mixed_precision_pareto` plan or direct map."""
    if mixed_precision_plan is None:
        return {}, None
    if not isinstance(mixed_precision_plan, Mapping):
        raise ValueError(
            f"mixed_precision_plan must be a mapping or None, got {type(mixed_precision_plan).__name__}"
        )

    def _from_assignments(assigns: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for item in assigns:
            if not isinstance(item, Mapping):
                continue
            lname = str(item.get("layer") or item.get("name") or "").strip()
            if not lname:
                continue
            ov = item.get("autoopt_override")
            merged: dict[str, Any] = {}
            if isinstance(ov, Mapping):
                merged.update(ov)
            for k in (
                "recipe_id",
                "label",
                "dtype",
                "weight_dtype",
                "act_dtype",
                "fp32_accum",
                "allow_tf32",
                "fast_math_sfu",
                "quant_mode",
                "block_size",
            ):
                if k in item and item[k] is not None and k not in merged:
                    merged[k] = item[k]
            out[lname] = merged
        return out

    # Case 1: Full report from `solve_mixed_precision_pareto`
    if "mixed_precision_solutions" in mixed_precision_plan or mixed_precision_plan.get("kind") == "mixed_precision_pareto":
        chosen: Mapping[str, Any] | None = None
        req = mixed_precision_plan.get("requested_budget")
        if isinstance(req, Mapping) and req.get("feasible"):
            chosen = req
        else:
            sols = [
                s
                for s in (mixed_precision_plan.get("mixed_precision_solutions") or [])
                if isinstance(s, Mapping) and s.get("feasible") and s.get("layer_assignments")
            ]
            if sols:
                if max_rel_error is not None:
                    elig = [s for s in sols if float(s.get("max_rel_error", math.inf)) <= max_rel_error + 1e-15]
                    chosen = min(elig, key=lambda s: float(s.get("t_total_us", math.inf))) if elig else sols[0]
                else:
                    chosen = min(sols, key=lambda s: float(s.get("t_total_us", math.inf)))
        if chosen is not None:
            lmap = _from_assignments(chosen.get("layer_assignments") or [])
            meta = {
                "source": "mixed_precision_pareto",
                "selected_max_rel_error": chosen.get("max_rel_error"),
                "n_layers_assigned": len(lmap),
                "t_total_us": chosen.get("t_total_us"),
                "speedup_vs_fp32_x": chosen.get("speedup_vs_fp32_x"),
            }
            return lmap, meta
        return {}, {"source": "mixed_precision_pareto", "selected_max_rel_error": None, "n_layers_assigned": 0}

    # Case 2: Single solution dict with `layer_assignments`
    if "layer_assignments" in mixed_precision_plan and isinstance(mixed_precision_plan["layer_assignments"], Sequence):
        lmap = _from_assignments(mixed_precision_plan["layer_assignments"])
        meta = {
            "source": "layer_assignments",
            "selected_max_rel_error": mixed_precision_plan.get("max_rel_error"),
            "n_layers_assigned": len(lmap),
        }
        return lmap, meta

    # Case 3: Direct mapping `{layer_name: {dtype, fp32_accum, allow_tf32, fast_math_sfu, quant_mode, ...}}`
    lmap = {}
    for k, v in mixed_precision_plan.items():
        if isinstance(v, Mapping):
            lmap[str(k)] = dict(v)
    meta = {"source": "direct_layer_map", "n_layers_assigned": len(lmap)}
    return lmap, meta


def _resolve_group_precision(
    module_names: Sequence[str],
    fx_node_names: Sequence[str],
    base_dtype: str,
    layer_prec_map: Mapping[str, Mapping[str, Any]],
    *,
    fuse_fp8_epilogue: bool,
    is_gemm: bool,
    is_reduction: bool,
    max_rel_error: float | None,
) -> dict[str, Any]:
    raw: dict[str, Any] = {}
    matched_key: str | None = None
    for cand in (*module_names, *fx_node_names, "*"):
        if cand in layer_prec_map:
            raw = dict(layer_prec_map[cand])
            matched_key = cand
            break

    eff_dtype = _dtype_key(raw["dtype"]) if isinstance(raw.get("dtype"), str) and raw["dtype"].strip() else base_dtype
    if eff_dtype not in _VALID_DTYPE_KEYS:
        eff_dtype = base_dtype

    recipe_id = str(raw["recipe_id"]) if raw.get("recipe_id") is not None else None
    if "fp32_accum" in raw and raw["fp32_accum"] is not None:
        fp32_accum = bool(raw["fp32_accum"])
    else:
        fp32_accum = eff_dtype != "fp16_accum"

    if "allow_tf32" in raw and raw["allow_tf32"] is not None:
        allow_tf32: bool | None = bool(raw["allow_tf32"])
    elif eff_dtype == "tf32":
        allow_tf32 = True
    elif eff_dtype == "fp32":
        allow_tf32 = False
    else:
        allow_tf32 = None

    if "fast_math_sfu" in raw and raw["fast_math_sfu"] is not None:
        fast_math_sfu = bool(raw["fast_math_sfu"])
    elif "*" in layer_prec_map and "fast_math_sfu" in layer_prec_map["*"]:
        fast_math_sfu = bool(layer_prec_map["*"]["fast_math_sfu"])
    else:
        fast_math_sfu = bool(is_reduction and max_rel_error is not None and max_rel_error >= 1e-4)

    quant_mode = _infer_quant_mode(raw, eff_dtype, fuse_fp8_epilogue and is_gemm)
    fp8_ep = bool(is_gemm and (fuse_fp8_epilogue or _is_fp8_precision(eff_dtype, quant_mode, recipe_id)))

    weight_dtype = str(raw.get("weight_dtype") or eff_dtype)
    act_dtype = str(raw.get("act_dtype") or eff_dtype)

    return {
        "dtype": eff_dtype,
        "weight_dtype": weight_dtype,
        "act_dtype": act_dtype,
        "fp32_accum": fp32_accum,
        "allow_tf32": allow_tf32,
        "fast_math_sfu": fast_math_sfu,
        "quant_mode": quant_mode,
        "fuse_fp8_epilogue": fp8_ep,
        "recipe_id": recipe_id,
        "matched_layer": matched_key,
        "source": "mixed_precision_plan" if matched_key is not None else "default",
    }


def _elem_bytes_for_role(prec: Mapping[str, Any], role: str) -> float:
    dt = str(prec.get("dtype", "bf16"))
    if role == "weight":
        wdt = _dtype_key(prec.get("weight_dtype") or dt)
        if dt in ("w4a16", "w4a8"):
            return 0.515625
        if dt == "w8a16":
            return 1.015625
        if dt in ("fp8_block", "mxfp8", "mxfp6", "nvfp4", "mxfp4"):
            return float(dtype_bytes(dt))
        return float(dtype_bytes(wdt if wdt in _VALID_DTYPE_KEYS else dt))
    if role == "act":
        if dt in ("w4a16", "w8a16"):
            return 2.0
        if dt == "w4a8":
            return 1.03125
        if dt in ("fp8_block", "mxfp8", "mxfp6", "nvfp4", "mxfp4"):
            return float(dtype_bytes(dt))
        adt = _dtype_key(prec.get("act_dtype") or dt)
        return float(dtype_bytes(adt if adt in _VALID_DTYPE_KEYS else dt))
    # output tensor (standard high-precision activation output unless FP8 epilogue writes FP8+scales)
    if dt in ("fp32", "tf32", "fp64"):
        return float(dtype_bytes(dt))
    return 2.0
