"""Numerical error bounds, statistical estimates and workload lowering."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any

from proofline._native.precision import Prediction
from proofline._native.precision_noise import NoisePolicy, RecipeNoise, estimate_noise
from proofline.config import settings
from proofline.discovery.alg_discover import check_algebraic_stability
from proofline.discovery.precision_policy import (
    AccuracyRecipe,
    Cost,
    Noise,
    noise_policy,
    search_policy,
)
from proofline.discovery.precision_probes import (
    Calibration,
    ProbeFormats,
    calibration,
    probe_formats,
)
from proofline.evidence._fp_bounds import _FP_FORMAT_PARAMS, infer_fp_error_bound
from proofline.evidence.formats import ALIASES
from proofline.hardware.devices import GPU, dtype_bytes


def _sqnr_db_from_rel_err(rel_err: float | None) -> float | None:
    if rel_err is None or not math.isfinite(rel_err):
        return None
    if rel_err <= 1e-12:
        return 240.0
    return round(max(-60.0, -20.0 * math.log10(rel_err)), 2)


@dataclass(frozen=True, slots=True)
class RecipeError:
    rms: float | None
    worst_case: float | None
    sqnr_db: float | None
    cliff_reasons: tuple[str, ...]

    @property
    def overflow_risk(self) -> bool:
        return bool(self.cliff_reasons)


@dataclass(frozen=True, slots=True)
class _Bound:
    cliff_reasons: tuple[str, ...]
    amplification: float
    rounding_error: float | None


def _recipe_bound(
    recipe: AccuracyRecipe,
    cost: Cost,
    *,
    reduction_len: int,
    input_bound: float,
    outlier_ratio: float,
    condition_number: float,
    head_dim: int | None,
    policy: Calibration,
    formats: ProbeFormats,
    infer: Callable[..., dict[str, Any]],
) -> _Bound:
    """Resolve overflow and rounding evidence from the configured reference model."""
    fam: str = cost.family
    k_len = max(1, int(reduction_len))
    b_in = float(input_bound)
    cliff_reasons: list[str] = []
    worst_case_rel_err: float | None = None

    # 1. Sound inductive FP overflow & worst-case bound via `_fp_bounds.py`
    # Map extended formats to their underlying IEEE/OCP FP format for range/cliff checks
    def _to_fp_bounds_dtype(dt: str) -> str:
        if dt in ALIASES:
            return ALIASES[dt]
        return ALIASES[formats.bound_proxies.get(dt, "bf16")]

    w_dt_b = _to_fp_bounds_dtype(recipe.weight_dtype)
    a_dt_b = _to_fp_bounds_dtype(recipe.act_dtype)
    # Pick the narrower format for worst-case rounding check
    primary_dt = w_dt_b if _FP_FORMAT_PARAMS[w_dt_b]["u"] >= _FP_FORMAT_PARAMS[a_dt_b]["u"] else a_dt_b

    # Direct dynamic-range cliff checks for unscaled native float formats
    if recipe.block_size == 0:
        for role, dt_name in (("activation", recipe.act_dtype), ("weight", recipe.weight_dtype)):
            if dt_name in _FP_FORMAT_PARAMS:
                max_v = float(_FP_FORMAT_PARAMS[dt_name]["max_val"])
                if b_in > max_v:
                    cliff_reasons.append(
                        f"{dt_name.upper()}_{role.upper()}_OVERFLOW(|x|={b_in:g}>{max_v:g})"
                    )
    else:
        # Block-scaled formats normalize each block into the local grid; only extreme FP32/E4M3 scale exponents overflow
        max_scale: float = float(_FP_FORMAT_PARAMS["fp16"]["max_val"])
        if recipe.scale_dtype == "fp16" and b_in > max_scale:
            cliff_reasons.append(f"FP16_SCALE_OVERFLOW(|x|={b_in:g}>{max_scale:g})")
        elif (
            recipe.scale_dtype == "e4m3"
            and b_in > _FP_FORMAT_PARAMS["fp8_e4m3"]["max_val"] * formats.e2m1_levels[-1]
        ):
            # NVFP4 uses a 2-level scale (FP32 tensor scale * FP8 E4M3 block scale), safe unless tensor scale overflows
            if b_in > policy.global_scale_limit:
                cliff_reasons.append("NVFP4_GLOBAL_SCALE_OVERFLOW")

    # FP16 accumulator overflow check (dot product / reduction sum can exceed 65504 even when inputs are O(1)!)
    if recipe.accum_dtype == "fp16":
        max_fp16 = float(_FP_FORMAT_PARAMS["fp16"]["max_val"])
        # Typical magnitude of dot product ~ sqrt(K) * sigma^2; worst-case ~ K * b^2; for realistic activations sigma ~ b / outlier_ratio
        sigma_est = b_in / max(1.0, min(outlier_ratio, policy.accumulator_crest_limit))
        typical_sum = math.sqrt(float(k_len)) * (sigma_est * sigma_est)
        worst_sum = float(k_len) * (b_in * b_in)
        if fam in ("reduction", "rmsnorm", "layernorm"):
            typical_sum = float(k_len) * (
                sigma_est * sigma_est
            )  # sum of squares is strictly positive -> O(K)!
        elif fam == "softmax":
            # Shifted softmax accumulates sum(exp(x - max(x))) in [1, k_len]
            typical_sum = float(k_len) * policy.softmax_mean
            worst_sum = float(k_len)
        if typical_sum > max_fp16 * policy.accumulator_headroom or (
            b_in >= policy.accumulator_worst_case_from and worst_sum > max_fp16
        ):
            cliff_reasons.append(
                f"FP16_ACCUM_OVERFLOW_RISK(est_sum={typical_sum:.1f}, worst={worst_sum:.1f}>{max_fp16:g})"
            )

    # Call `_fp_bounds.infer_fp_error_bound` on effective output/accumulation format
    # Note: FP8/FP4 GEMMs accumulate in FP32 and write BF16/FP16 outputs (or block-scaled FP8 with FP32 scales);
    # input dynamic-range overflow for unscaled FP8/FP16 is already checked strictly above.
    # Rounding bounds use integral tiles; the RMS model uses effective average depth.
    tile: int = cost.accumulator_tile
    out_fp_dt = (
        "fp32"
        if recipe.out_bytes >= 4.0
        else (
            "fp16"
            if recipe.act_dtype == "fp16"
            else ("fp8_e4m3" if (recipe.out_bytes < 1.5 and recipe.block_size == 0) else "bf16")
        )
    )
    if fam == "attention":
        fp_kind = "flash_attention"
    elif fam in ("layernorm", "rmsnorm"):
        fp_kind = "layernorm"
    elif fam == "reduction":
        fp_kind = "reduction"
    elif fam == "softmax":
        fp_kind = "online_softmax"
    else:
        fp_kind = "gemm"
    fp_red_len: int = (k_len + tile - 1) // tile if recipe.accum_dtype == "fp16" else k_len
    if recipe.block_size > 0:
        eff_b = min(b_in, float(_FP_FORMAT_PARAMS[out_fp_dt]["max_val"]) * policy.accumulator_headroom)
    elif fp_kind == "gemm" and recipe.accum_dtype == "fp32" and out_fp_dt == "fp16":
        # Neural GEMM weights are O(1/sqrt(K))-normalized, not all +b_in; bound relative rounding without
        # triggering unnormalized K*b^2 output-overflow false positives (input overflow |x|>65504 is gated above).
        eff_b = min(
            b_in,
            max(
                policy.normalized_weight_floor,
                math.sqrt(
                    float(_FP_FORMAT_PARAMS["fp16"]["max_val"])
                    * policy.accumulator_headroom
                    / max(1, fp_red_len)
                ),
            ),
        )
    else:
        eff_b = b_in
    if not cliff_reasons:
        try:
            fp_res = infer(
                fp_kind,
                dtype=out_fp_dt,
                accum_dtype=recipe.accum_dtype,
                reduction_len=fp_red_len,
                input_bound=max(eff_b, policy.minimum_bound),
                approx_exp=recipe.fast_math_sfu,
                head_dim=head_dim if fp_kind == "flash_attention" else None,
            )
            if fp_res["may_overflow"] or not fp_res["domain_valid"]:
                issue_str = str(fp_res.get("domain_issue") or "FP_BOUNDS_DOMAIN_OVERFLOW")
                is_narrow_out_overflow = (
                    fam == "reduction"
                    and out_fp_dt in ("fp16", "fp8_e4m3")
                    and recipe.block_size == 0
                    and bool(fp_res["may_overflow"])
                    and "overflow" in issue_str.lower()
                )
                if recipe.accum_dtype == "fp16" or is_narrow_out_overflow:
                    cliff_reasons.append(issue_str)
            else:
                rtol_v = fp_res.get("rtol")
                atol_v = fp_res.get("atol")
                max_y = max(abs(float(fp_res["lo"] or 0.0)), abs(float(fp_res["hi"] or 0.0)), 1e-12)
                if rtol_v is not None and atol_v is not None:
                    worst_case_rel_err = float(rtol_v) + float(atol_v) / max_y
        except ValueError:
            pass

    # 2. Algebraic stability check via `alg_discover.check_algebraic_stability`
    alg_amp = 1.0
    if recipe.approx_alg not in ("direct", "low_rank_svd", "kv_quant"):
        st_alg = check_algebraic_stability(
            recipe.approx_alg,
            dtype=primary_dt if primary_dt in ("fp32", "bf16", "fp16", "fp8_e4m3", "tf32") else "bf16",
            matrix_size=k_len,
            condition_number=condition_number,
            fp32_accum=(recipe.accum_dtype == "fp32"),
            max_rel_error_budget=1.0,
        )
        alg_amp = float(st_alg["amplification_factor"])
        if st_alg["overflow_risk"] or float(st_alg["estimated_rel_error"]) >= policy.unstable_error:
            cliff_reasons.append(f"{recipe.approx_alg.upper()}_OVERFLOW_OR_BLOWUP(amp={alg_amp:.0f}x)")

    return _Bound(tuple(cliff_reasons), alg_amp, worst_case_rel_err)


def evaluate_recipe_errors(
    recipes: Sequence[AccuracyRecipe],
    cost: Cost,
    *,
    reduction_len: int,
    input_bound: float,
    outlier_ratio: float,
    condition_number: float | None = None,
    sparsity_calibrated: bool = False,
    head_dim: int | None = None,
) -> list[RecipeError]:
    """Bind the host's formal evidence to a single native statistical study."""
    noise: Noise = noise_policy()
    policy: Calibration = calibration()
    formats: ProbeFormats = probe_formats()
    if condition_number is None:
        condition_number = float(settings("pareto")["condition_number"])
    # Many recipes use the same accumulator/output path. Keep the evidence
    # local to one workload and configuration so overlays never share bounds.
    infer: Callable[..., dict[str, Any]] = cache(infer_fp_error_bound)
    bounds: list[_Bound] = []
    inputs: list[RecipeNoise] = []
    sparse: float = noise.calibrated_sparse_rms if sparsity_calibrated else noise.sparse_rms
    special: float = float(_FP_FORMAT_PARAMS["fp32"]["u"])
    quantized: tuple[str, ...] = formats.quantized_operands
    for recipe in recipes:
        bound: _Bound = _recipe_bound(
            recipe, cost, reduction_len=reduction_len, input_bound=input_bound,
            outlier_ratio=outlier_ratio, condition_number=condition_number, head_dim=head_dim,
            policy=policy, formats=formats, infer=infer,
        )
        bounds.append(bound)
        scale: float = 1.0
        if recipe.scale_dtype == "e8m0":
            scale = noise.e8m0_multiplier
        elif recipe.scale_dtype == "e4m3" and recipe.block_size <= policy.e4m3_block:
            scale = noise.e4m3_multiplier
        elif 0 < recipe.block_size <= policy.small_block:
            scale = noise.small_block_multiplier
        rank: float | None = None
        if recipe.approx_alg == "low_rank_svd" and recipe.rank_ratio is not None:
            rank = max(policy.rank_min, min(policy.rank_max, recipe.rank_ratio))
        inputs.append(
            RecipeNoise(
                weight=(noise.operand_rms[recipe.weight_dtype], recipe.weight_dtype in quantized),
                activation=(noise.operand_rms[recipe.act_dtype], recipe.act_dtype in quantized),
                block_size=recipe.block_size,
                scale_multiplier=scale,
                rotate=recipe.hadamard_rotation,
                accumulator_roundoff=_FP_FORMAT_PARAMS[recipe.accum_dtype]["u"],
                special_roundoff=special if recipe.fast_math_sfu else 0.0,
                kv_only=recipe.approx_alg == "kv_quant",
                amplification=bound.amplification,
                sparse_rms=sparse if recipe.sparse_24 else 0.0,
                retained_rank_ratio=rank,
                rounding_bound=bound.rounding_error,
            )
        )
    study: NoisePolicy = NoisePolicy(
        reduction=max(1, reduction_len),
        accumulation_tile=cost.accumulator_tile,
        outlier_ratio=outlier_ratio,
        crest=noise.crest,
        tensor_penalty=noise.tensor_penalty,
        block_penalty=noise.block_penalty,
        svd_tail_scale=noise.svd_tail_scale,
        svd_decay=noise.svd_decay,
        envelope_min=policy.envelope_min,
        envelope_max=policy.envelope_max,
        envelope_scale=policy.envelope_scale,
    )
    return [
        RecipeError(None, None, None, bound.cliff_reasons)
        if bound.cliff_reasons
        else RecipeError(
            float(f"{estimate.rms:.6g}"),
            float(f"{estimate.envelope:.6g}"),
            _sqnr_db_from_rel_err(estimate.rms),
            (),
        )
        for estimate, bound in zip(estimate_noise(study, cost.variance, inputs), bounds, strict=True)
    ]


# ---------------------------------------------------------------------------
# 3. 5-Wall Operator Latency Evaluator per Recipe
# ---------------------------------------------------------------------------


def _evaluate_latencies(
    recipes: Sequence[AccuracyRecipe],
    cost: Cost,
    gpu: GPU,
    spec: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Submit one frame per candidate, sharing the operation's numerical model."""
    shape: tuple[float, ...] = tuple(spec.get(key, default) for key, default in cost.shape.items())
    step: float = (
        gpu.tau_graph if spec.get("use_cuda_graph", search_policy().use_cuda_graph) else gpu.eager_tau
    )
    scalar_peak: float = gpu.peak_flops("fp32")
    special_peak: float = gpu.sfu_flops()
    rows: list[tuple[tuple[float, ...], float, float]] = []
    for recipe in recipes:
        rank: int = 0
        if recipe.approx_alg == "low_rank_svd" and recipe.rank_ratio and cost.family in ("gemm", "mlp"):
            rank = max(1, round(min(spec["n"], spec["k"]) * recipe.rank_ratio))
        kv_bytes: float = recipe.weight_bytes
        if recipe.kv_dtype is not None:
            kv_bytes = max(kv_bytes, dtype_bytes(recipe.kv_dtype))
        frame: tuple[float, ...] = (
            *shape,
            recipe.weight_bytes,
            recipe.act_bytes,
            recipe.out_bytes,
            kv_bytes,
            rank,
            recipe.approx_alg == "winograd_f2x2_3x3",
            recipe.approx_alg == "winograd_f4x4_3x3",
            gpu.peak_flops(recipe.compute_dtype, sparse_24=recipe.sparse_24),
            scalar_peak,
            recipe.accum_dtype == "fp16",
        )
        special_rate: float = special_peak * (gpu.sfu_approx_multiplier if recipe.fast_math_sfu else 1.0)
        rows.append((frame, special_rate, recipe.quant_overhead_ratio))

    predictions: list[Prediction] = cost.model.predict(rows, gpu.BW, step)
    return [
        _latency_report(recipe, estimate, gpu)
        for recipe, estimate in zip(recipes, predictions, strict=True)
    ]


def _latency_report(recipe: AccuracyRecipe, estimate: Prediction, gpu: GPU) -> dict[str, Any]:
    times: dict[str, float] = {
        "compute": estimate.compute,
        "memory": estimate.memory,
        "sfu": estimate.sfu,
        "serial": estimate.serial,
    }
    native: bool = not (
        (recipe.compute_dtype in ("fp8", "fp8_block", "mxfp8", "mxfp6", "w4a8") and not gpu.supports_fp8)
        or (recipe.compute_dtype in ("nvfp4", "mxfp4") and not gpu.supports_fp4)
        or (recipe.sparse_24 and gpu.sparse_24_multiplier <= 1.0)
    )
    return {
        "t_total_us": round(estimate.total * 1e6, 4),
        "t_compute_us": round(estimate.compute * 1e6, 4),
        "t_memory_us": round(estimate.memory * 1e6, 4),
        "t_sfu_us": round(estimate.sfu * 1e6, 4),
        "t_serial_us": round(estimate.serial * 1e6, 4),
        "t_overhead_us": round(estimate.overhead * 1e6, 4),
        "binding": max(times, key=times.__getitem__),
        "w_gflop": round(estimate.work / 1e9, 6),
        "q_mb": round(estimate.traffic / 1e6, 6),
        "hw_native": native,
    }
