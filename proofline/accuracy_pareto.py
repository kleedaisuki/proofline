"""
accuracy_pareto -- Error-Bounded Precision & Approximation Pareto Optimizer (Zero-GPU).

Bridges Proofline's 5-wall Roofline latency model (`devices.py`), sound inductive
floating-point round-off & overflow engine (`_fp_bounds.py`), algebraic stability
verifier (`alg_discover.py`), and CPU reference fake-quantization simulation to answer:

  1. Single-operator Pareto (`analyze_operator_pareto`):
     Given an operator (GEMM, Attention, Conv2d, Reduction/RMSNorm/Softmax, MLP, MoE),
     target GPU, input dynamic range / outlier ratio, and optional error budget `eps`,
     enumerate precision + micro-scaling + fast-math + sparsity + algorithmic approximation
     recipes, flag overflow/conditioning cliffs, and return the non-dominated
     (latency_us, error) Pareto frontier + optimal recipe per error regime.

  2. Whole-model per-layer mixed-precision knapsack (`solve_mixed_precision_pareto`):
     Given a PyTorch `nn.Module` + calibration `sample_input` + target GPU + error
     budget(s), measure per-layer output sensitivity `s_i` and per-layer recipe error
     `e_i(p)` on CPU against FP32 reference, solve the Multiple-Choice Knapsack Problem
     (MCKP) with inter-layer cast boundary cost, and verify end-to-end mixed-precision
     error on CPU with automatic tightening if nonlinear layer coupling exceeds `eps`.

Epistemic provenance is strictly separated on every result:
  - `DERIVED`: sound inductive worst-case overflow/domain bounds from `_fp_bounds.py`
    and analytic conditioning bounds from `alg_discover.py`
  - `DERIVED_STATISTICAL`: zero-data analytical RMS / SQNR quantization noise estimates
  - `MEASURED_CPU_REF`: empirical CPU fake-quant / simulated-accum errors against FP32
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Mapping, Sequence

from ._fp_bounds import _FP_FORMAT_PARAMS, infer_fp_error_bound
from ._utils import (
    sanitize_json as _sanitize_json,
    strict_bool as _strict_bool,
    strict_float as _strict_float,
    strict_int as _strict_int,
)
from .alg_discover import check_algebraic_stability
from .devices import GPU, dtype_bytes, parse_device_spec

DEFAULT_ERROR_BUDGETS: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 5e-2, 1e-1)
PARETO_OP_FAMILIES: tuple[str, ...] = (
    "gemm",
    "attention",
    "conv2d",
    "reduction",
    "rmsnorm",
    "layernorm",
    "softmax",
    "mlp",
    "moe",
)


def _resolve_gpu(gpu: str | GPU) -> GPU:
    if isinstance(gpu, bool) or not isinstance(gpu, (str, GPU)):
        raise ValueError(f"gpu must be a GPU instance or preset/profile string, got {type(gpu).__name__}: {gpu!r}")
    if isinstance(gpu, str):
        raw = gpu.strip()
        m = re.match(r"^(\d+)\s*[xX*]\s*(.+)$", raw)
        if m and int(m.group(1)) != 1:
            raise ValueError(f"accuracy_pareto targets a single GPU, got multi-GPU/zero-GPU spec {gpu!r}")
    dev, count = parse_device_spec(gpu)
    if count != 1:
        raise ValueError(f"accuracy_pareto targets a single GPU, got multi-GPU spec {gpu!r}")
    return dev


def _validate_budgets(
    error_budgets: Sequence[float] | None,
    max_rel_error: float | None,
    min_sqnr_db: float | None,
    *,
    default_budgets: Sequence[float],
) -> tuple[list[float], float | None]:
    if error_budgets is not None:
        if isinstance(error_budgets, (str, bytes)):
            raise ValueError(f"error_budgets must be a sequence of positive floats, got {type(error_budgets).__name__}")
        budgets = [_strict_float(b, "error_budget", min_val=0.0, exclusive_min=True) for b in error_budgets]
    else:
        budgets = list(default_budgets)
    query_budget: float | None = None
    if max_rel_error is not None:
        query_budget = _strict_float(max_rel_error, "max_rel_error", min_val=0.0, exclusive_min=True)
    if min_sqnr_db is not None:
        sq_eps = _rel_err_from_sqnr_db(_strict_float(min_sqnr_db, "min_sqnr_db", min_val=-20.0, max_val=240.0))
        query_budget = sq_eps if query_budget is None else min(query_budget, sq_eps)
    if query_budget is not None and all(abs(b - query_budget) > 1e-15 for b in budgets):
        budgets.append(query_budget)
    budgets.sort()
    return budgets, query_budget


def _normalize_operator_spec(
    fam: str,
    shape_kwargs: Mapping[str, Any],
) -> tuple[dict[str, Any], int, int | None, int]:
    """Validate operator shape kwargs upfront and return (normalized_spec, reduction_len, head_dim, kernel_size)."""
    raw = dict(shape_kwargs)
    use_graph = _strict_bool(raw.get("use_cuda_graph", True), "use_cuda_graph")
    norm: dict[str, Any] = dict(raw)
    norm["use_cuda_graph"] = use_graph

    if fam in ("gemm", "mlp"):
        m = _strict_int(raw.get("m", 256), "m", min_val=1)
        n = _strict_int(raw.get("n", 4096), "n", min_val=1)
        k = _strict_int(raw.get("k", 4096), "k", min_val=1)
        batch = _strict_int(raw.get("batch", 1), "batch", min_val=1)
        norm.update({"m": m, "n": n, "k": k, "batch": batch})
        return norm, k, None, 3

    if fam == "moe":
        tok_raw = raw["total_tokens"] if "total_tokens" in raw else raw.get("m", 128)
        tokens = _strict_int(tok_raw, "total_tokens", min_val=1)
        top_k = _strict_int(raw.get("top_k_experts", 8), "top_k_experts", min_val=1)
        num_e = _strict_int(raw.get("num_experts", 64), "num_experts", min_val=1)
        if top_k > num_e:
            raise ValueError(f"top_k_experts ({top_k}) must be <= num_experts ({num_e})")
        hid_raw = raw["hidden_dim"] if "hidden_dim" in raw else raw.get("k", 4096)
        hidden = _strict_int(hid_raw, "hidden_dim", min_val=1)
        ffn_raw = raw["ffn_dim"] if "ffn_dim" in raw else raw.get("n", 14336)
        ffn = _strict_int(ffn_raw, "ffn_dim", min_val=1)
        norm.update({
            "total_tokens": tokens,
            "top_k_experts": top_k,
            "num_experts": num_e,
            "hidden_dim": hidden,
            "ffn_dim": ffn,
        })
        return norm, hidden, None, 3

    if fam == "attention":
        batch = _strict_int(raw.get("batch", 1), "batch", min_val=1)
        hq = _strict_int(raw.get("num_q_heads", 32), "num_q_heads", min_val=1)
        hkv_default = min(8, hq)
        hkv = _strict_int(raw.get("num_kv_heads", hkv_default), "num_kv_heads", min_val=1)
        q_len = _strict_int(raw.get("q_len", 1024), "q_len", min_val=1)
        kv_len = _strict_int(raw.get("kv_len", 4096), "kv_len", min_val=1)
        hd = _strict_int(raw.get("head_dim", 128), "head_dim", min_val=1)
        causal = _strict_bool(raw.get("causal", True), "causal")
        norm.update({
            "batch": batch,
            "num_q_heads": hq,
            "num_kv_heads": hkv,
            "q_len": q_len,
            "kv_len": kv_len,
            "head_dim": hd,
            "causal": causal,
        })
        return norm, kv_len, hd, 3

    if fam == "conv2d":
        batch = _strict_int(raw.get("batch", 1), "batch", min_val=1)
        c_in = _strict_int(raw.get("c_in", 256), "c_in", min_val=1)
        c_out = _strict_int(raw.get("c_out", 256), "c_out", min_val=1)
        h = _strict_int(raw.get("h", 64), "h", min_val=1)
        w = _strict_int(raw.get("w", 64), "w", min_val=1)
        kh = _strict_int(raw.get("kernel_size", 3), "kernel_size", min_val=1)
        groups = _strict_int(raw.get("groups", 1), "groups", min_val=1)
        if c_in % groups != 0 or c_out % groups != 0:
            raise ValueError(f"c_in ({c_in}) and c_out ({c_out}) must be divisible by groups ({groups})")
        norm.update({
            "batch": batch,
            "c_in": c_in,
            "c_out": c_out,
            "h": h,
            "w": w,
            "kernel_size": kh,
            "groups": groups,
        })
        return norm, (c_in // groups) * kh * kh, None, kh

    # reduction / rmsnorm / layernorm / softmax
    if "num_rows" in raw:
        rows = _strict_int(raw["num_rows"], "num_rows", min_val=1)
    elif "rows" in raw:
        rows = _strict_int(raw["rows"], "rows", min_val=1)
    else:
        rows = _strict_int(raw.get("m", 4096), "num_rows", min_val=1)
    if "hidden_dim" in raw:
        dim = _strict_int(raw["hidden_dim"], "hidden_dim", min_val=1)
    elif "hidden" in raw:
        dim = _strict_int(raw["hidden"], "hidden", min_val=1)
    else:
        dim = _strict_int(raw.get("k", 4096), "hidden_dim", min_val=1)
    norm.update({"num_rows": rows, "hidden_dim": dim})
    return norm, dim, None, 3


def _sqnr_db_from_rel_err(rel_err: float | None) -> float | None:
    if rel_err is None or not math.isfinite(rel_err):
        return None
    if rel_err <= 1e-12:
        return 240.0
    return round(max(-60.0, -20.0 * math.log10(rel_err)), 2)


def _rel_err_from_sqnr_db(sqnr_db: float) -> float:
    return 10.0 ** (-float(sqnr_db) / 20.0)


# ---------------------------------------------------------------------------
# 1. Precision / Micro-Scaling / Approximation Recipe Catalog
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AccuracyRecipe:
    recipe_id: str
    label: str
    category: str  # "baseline" | "lossless_or_near" | "low_precision" | "micro_scaled" | "approx_alg"
    weight_dtype: str
    act_dtype: str
    accum_dtype: str  # "fp32" | "fp16"
    compute_dtype: str  # key accepted by GPU.peak_flops
    weight_bytes: float
    act_bytes: float
    out_bytes: float
    block_size: int = 0  # 0 = per-tensor / IEEE native; >0 = micro-scaling group/block size
    scale_dtype: str | None = None
    sparse_24: bool = False
    fast_math_sfu: bool = False
    approx_alg: str = "direct"
    rank_ratio: float | None = None
    kv_dtype: str | None = None
    hadamard_rotation: bool = False
    quant_overhead_ratio: float = 0.0  # extra dynamic quant/rotation memory+compute tax fraction
    notes: str = ""

    def to_autoopt_override(self, *, tol_rtol: float | None = None, tol_atol: float | None = None) -> dict[str, Any]:
        ov: dict[str, Any] = {
            "dtype": self.compute_dtype,
            "weight_dtype": self.weight_dtype,
            "act_dtype": self.act_dtype,
            "fp32_accum": self.accum_dtype == "fp32",
            "allow_tf32": self.compute_dtype == "tf32",
            "fast_math_sfu": self.fast_math_sfu,
            "sparse_24": self.sparse_24,
            "block_size": self.block_size,
            "approx_alg": self.approx_alg,
            "hadamard_rotation": self.hadamard_rotation,
            "recipe_id": self.recipe_id,
        }
        if self.rank_ratio is not None:
            ov["rank_ratio"] = self.rank_ratio
        if self.kv_dtype is not None:
            ov["kv_dtype"] = self.kv_dtype
        if tol_rtol is not None:
            ov["tol_rtol"] = tol_rtol
        if tol_atol is not None:
            ov["tol_atol"] = tol_atol
        return ov


_GEMM_RECIPES: tuple[AccuracyRecipe, ...] = (
    AccuracyRecipe("fp32", "FP32 (IEEE)", "baseline", "fp32", "fp32", "fp32", "fp32", 4.0, 4.0, 4.0, notes="Exact IEEE FP32 reference"),
    AccuracyRecipe("tf32", "TF32 (FP32-acc)", "lossless_or_near", "tf32", "tf32", "fp32", "tf32", 4.0, 4.0, 4.0, notes="10-bit mantissa Tensor Core; FP32 dynamic range"),
    AccuracyRecipe("fp16_fp32acc", "FP16 (FP32-acc)", "lossless_or_near", "fp16", "fp16", "fp32", "fp16", 2.0, 2.0, 2.0, notes="10-bit mantissa, max_val=65504, safe FP32 accumulation"),
    AccuracyRecipe("bf16_fp32acc", "BF16 (FP32-acc)", "low_precision", "bf16", "bf16", "fp32", "bf16", 2.0, 2.0, 2.0, notes="7-bit mantissa, FP32 exponent range (no overflow cliff)"),
    AccuracyRecipe("fp16_fp16acc", "FP16 (FP16-acc)", "low_precision", "fp16", "fp16", "fp16", "fp16_accum", 2.0, 2.0, 2.0, notes="2x Tensor Core throughput on RTX 4090/5090; watch K*b^2 > 65504 overflow"),
    AccuracyRecipe("w8a16_g128", "W8A16 (g128)", "low_precision", "int8", "bf16", "fp32", "w8a16", 1.0 + 2.0 / 128.0, 2.0, 2.0, block_size=128, scale_dtype="fp16", quant_overhead_ratio=0.02, notes="Weight-only INT8; cuts weight HBM 2x with minimal accuracy loss"),
    AccuracyRecipe("int8_w8a8", "INT8 W8A8", "low_precision", "int8", "int8", "fp32", "int8", 1.0 + 2.0 / 128.0, 1.0 + 4.0 / 128.0, 2.0, block_size=128, scale_dtype="fp32", quant_overhead_ratio=0.04, notes="Row/group INT8 Tensor Core; sensitive to activation outliers without smoothing"),
    AccuracyRecipe("fp8_e4m3_tensor", "FP8 E4M3 (per-tensor)", "low_precision", "fp8_e4m3", "fp8_e4m3", "fp32", "fp8", 1.0, 1.0, 2.0, block_size=0, scale_dtype="fp32", quant_overhead_ratio=0.02, notes="Per-tensor FP8 E4M3; max_val=448 cliff if unscaled or high outlier kurtosis"),
    AccuracyRecipe("fp8_e4m3_block128", "FP8 E4M3 (1x128 block)", "micro_scaled", "fp8_e4m3", "fp8_e4m3", "fp32", "fp8_block", 1.03125, 1.03125, 2.0, block_size=128, scale_dtype="fp32", quant_overhead_ratio=0.03, notes="DeepSeek-V3 style 1x128 tile-scaled FP8; suppresses outlier channels"),
    AccuracyRecipe("mxfp8_b32", "MXFP8 (block-32 E8M0)", "micro_scaled", "fp8_e4m3", "fp8_e4m3", "fp32", "mxfp8", 1.03125, 1.03125, 2.0, block_size=32, scale_dtype="e8m0", quant_overhead_ratio=0.025, notes="OCP MXFP8 with per-32 shared exponent scale"),
    AccuracyRecipe("mxfp6_b32", "MXFP6 (block-32 E8M0)", "micro_scaled", "mxfp6", "mxfp6", "fp32", "mxfp6", 0.78125, 0.78125, 2.0, block_size=32, scale_dtype="e8m0", quant_overhead_ratio=0.03, notes="6-bit micro-scaled float; 25% less bandwidth than FP8 with 2x finer grid than FP4"),
    AccuracyRecipe("w4a16_g128", "W4A16 (g128)", "low_precision", "int4", "bf16", "fp32", "w4a16", 0.5 + 2.0 / 128.0, 2.0, 2.0, block_size=128, scale_dtype="fp16", quant_overhead_ratio=0.04, notes="Weight-only 4-bit (AWQ/GPTQ); ~3.6x decode weight bandwidth reduction"),
    AccuracyRecipe("w4a8_g128", "W4A8 (INT4xFP8 g128)", "micro_scaled", "int4", "fp8_e4m3", "fp32", "w4a8", 0.5 + 2.0 / 128.0, 1.03125, 2.0, block_size=128, scale_dtype="fp16", quant_overhead_ratio=0.05, notes="4-bit weights + 8-bit activations; accelerates both compute & decode HBM"),
    AccuracyRecipe("nvfp4_b16", "NVFP4 (block-16 E4M3)", "micro_scaled", "fp4", "fp4", "fp32", "nvfp4", 0.5625, 0.5625, 2.0, block_size=16, scale_dtype="e4m3", quant_overhead_ratio=0.04, notes="Blackwell NVFP4: E2M1 + per-16 FP8 E4M3 scale; native 4x TF on B200/RTX5090"),
    AccuracyRecipe("nvfp4_b16_hadamard", "NVFP4 + Hadamard rot", "micro_scaled", "fp4", "fp4", "fp32", "nvfp4", 0.5625, 0.5625, 2.0, block_size=16, scale_dtype="e4m3", hadamard_rotation=True, quant_overhead_ratio=0.07, notes="Online Walsh-Hadamard rotation flattens outlier channels before NVFP4 quant"),
    AccuracyRecipe("mxfp4_b32", "MXFP4 (block-32 E8M0)", "micro_scaled", "fp4", "fp4", "fp32", "mxfp4", 0.53125, 0.53125, 2.0, block_size=32, scale_dtype="e8m0", quant_overhead_ratio=0.035, notes="OCP MXFP4: E2M1 + per-32 power-of-2 E8M0 scale"),
    AccuracyRecipe("bf16_sparse24", "BF16 + 2:4 Sparse", "approx_alg", "bf16", "bf16", "fp32", "bf16", 1.125, 2.0, 2.0, sparse_24=True, quant_overhead_ratio=0.02, notes="2:4 structured sparsity; 2x Sparse Tensor Core peak (requires sparse fine-tuning for low error)"),
    AccuracyRecipe("fp8_block128_sparse24", "FP8(1x128) + 2:4 Sparse", "approx_alg", "fp8_e4m3", "fp8_e4m3", "fp32", "fp8_block", 0.65625, 1.03125, 2.0, block_size=128, scale_dtype="fp32", sparse_24=True, quant_overhead_ratio=0.04, notes="Blockwise FP8 + 2:4 structured sparsity"),
    AccuracyRecipe("nvfp4_b16_sparse24", "NVFP4 + 2:4 Sparse", "approx_alg", "fp4", "fp4", "fp32", "nvfp4", 0.40625, 0.5625, 2.0, block_size=16, scale_dtype="e4m3", sparse_24=True, quant_overhead_ratio=0.05, notes="Blackwell NVFP4 + 2:4 structured sparsity"),
    AccuracyRecipe("bf16_lowrank_50", "BF16 Low-Rank (r=50%)", "approx_alg", "bf16", "bf16", "fp32", "bf16", 2.0, 2.0, 2.0, approx_alg="low_rank_svd", rank_ratio=0.5, notes="Truncated SVD / bottleneck factorization keeping top 50% singular rank"),
    AccuracyRecipe("bf16_lowrank_25", "BF16 Low-Rank (r=25%)", "approx_alg", "bf16", "bf16", "fp32", "bf16", 2.0, 2.0, 2.0, approx_alg="low_rank_svd", rank_ratio=0.25, notes="Aggressive truncated SVD keeping top 25% singular rank"),
)

_ATTENTION_RECIPES: tuple[AccuracyRecipe, ...] = (
    AccuracyRecipe("fp32_ieee", "FP32 (IEEE Softmax)", "baseline", "fp32", "fp32", "fp32", "fp32", 4.0, 4.0, 4.0, kv_dtype="fp32"),
    AccuracyRecipe("bf16_ieee", "BF16 (FP32-acc, IEEE exp)", "lossless_or_near", "bf16", "bf16", "fp32", "bf16", 2.0, 2.0, 2.0, kv_dtype="bf16"),
    AccuracyRecipe("fp16_ieee", "FP16 (FP32-acc, IEEE exp)", "lossless_or_near", "fp16", "fp16", "fp32", "fp16", 2.0, 2.0, 2.0, kv_dtype="fp16"),
    AccuracyRecipe("bf16_fast_exp", "BF16 + ex2.approx SFU", "lossless_or_near", "bf16", "bf16", "fp32", "bf16", 2.0, 2.0, 2.0, fast_math_sfu=True, kv_dtype="bf16", notes="Replaces IEEE exp with 2-ULP hardware ex2.approx.ftz"),
    AccuracyRecipe("fp16_fp16acc_fast_exp", "FP16(FP16-acc) + ex2.approx", "low_precision", "fp16", "fp16", "fp16", "fp16_accum", 2.0, 2.0, 2.0, fast_math_sfu=True, kv_dtype="fp16", notes="2x MMA on RTX 4090/5090 + fast SFU; watch PV FP16 overflow at long seq"),
    AccuracyRecipe("bf16_kv_fp8_fast_exp", "BF16 Q + FP8 KV + ex2.approx", "low_precision", "fp8_e4m3", "bf16", "fp32", "bf16", 1.03125, 2.0, 2.0, block_size=128, fast_math_sfu=True, approx_alg="kv_quant", kv_dtype="fp8_block", quant_overhead_ratio=0.03, notes="Halves decode KV cache HBM traffic with minimal attention error"),
    AccuracyRecipe("fp8_block128_fast_exp", "FP8 FA3 (1x128) + ex2.approx", "micro_scaled", "fp8_e4m3", "fp8_e4m3", "fp32", "fp8_block", 1.03125, 1.03125, 2.0, block_size=128, scale_dtype="fp32", fast_math_sfu=True, kv_dtype="fp8_block", quant_overhead_ratio=0.04, notes="FlashAttention-3 block-quantized FP8 QKV + fast exp2"),
    AccuracyRecipe("bf16_kv_int4_fast_exp", "BF16 Q + INT4 KV(g128) + ex2.approx", "approx_alg", "int4", "bf16", "fp32", "bf16", 0.515625, 2.0, 2.0, block_size=128, fast_math_sfu=True, approx_alg="kv_quant", kv_dtype="w4a16", quant_overhead_ratio=0.05, notes="4x KV cache HBM compression for long-context decode"),
    AccuracyRecipe("nvfp4_attn_fast_exp", "NVFP4 QKV (b16) + ex2.approx", "micro_scaled", "fp4", "fp4", "fp32", "nvfp4", 0.5625, 0.5625, 2.0, block_size=16, scale_dtype="e4m3", fast_math_sfu=True, kv_dtype="nvfp4", quant_overhead_ratio=0.06, notes="Blackwell FP4 attention QKV + fast exp2"),
)

_REDUCTION_RECIPES: tuple[AccuracyRecipe, ...] = (
    AccuracyRecipe("fp32_ieee", "FP32 (IEEE Welford/exp)", "baseline", "fp32", "fp32", "fp32", "fp32", 4.0, 4.0, 4.0),
    AccuracyRecipe("fp32_fast_sfu", "FP32 + .approx SFU", "lossless_or_near", "fp32", "fp32", "fp32", "fp32", 4.0, 4.0, 4.0, fast_math_sfu=True, notes="Hardware rsqrt.approx/ex2.approx (~2 ULP)"),
    AccuracyRecipe("fp16_fp32acc_ieee", "FP16 IO (FP32-acc IEEE)", "lossless_or_near", "fp16", "fp16", "fp32", "fp16", 2.0, 2.0, 2.0, notes="Halves HBM traffic vs FP32 while preserving FP32 accumulation"),
    AccuracyRecipe("bf16_fp32acc_ieee", "BF16 IO (FP32-acc IEEE)", "low_precision", "bf16", "bf16", "fp32", "bf16", 2.0, 2.0, 2.0),
    AccuracyRecipe("bf16_fp32acc_fast_sfu", "BF16 IO (FP32-acc + .approx)", "low_precision", "bf16", "bf16", "fp32", "bf16", 2.0, 2.0, 2.0, fast_math_sfu=True),
    AccuracyRecipe("fp16_fp16acc_fast_sfu", "FP16 IO (FP16-acc + .approx)", "low_precision", "fp16", "fp16", "fp16", "fp16", 2.0, 2.0, 2.0, fast_math_sfu=True, notes="Risky for large hidden_dim or variance sum-of-squares overflow"),
    AccuracyRecipe("fp8_io_fp32acc_fast_sfu", "FP8(1x128) IO + FP32-acc + .approx", "micro_scaled", "fp8_e4m3", "fp8_e4m3", "fp32", "fp8_block", 1.03125, 1.03125, 1.03125, block_size=128, fast_math_sfu=True, quant_overhead_ratio=0.04, notes="Fused block-FP8 output quant for memory-bound norm/softmax"),
)

_CONV_EXTRA_RECIPES: tuple[AccuracyRecipe, ...] = (
    AccuracyRecipe("bf16_winograd_f2x2", "BF16 + Winograd F(2x2,3x3)", "approx_alg", "bf16", "bf16", "fp32", "bf16", 2.0, 2.0, 2.0, approx_alg="winograd_f2x2_3x3", quant_overhead_ratio=0.06, notes="2.25x fewer mults for 3x3 conv; transform kappa ~4.6 (safe in FP32-acc)"),
    AccuracyRecipe("fp32_winograd_f4x4", "FP32 + Winograd F(4x4,3x3)", "approx_alg", "fp32", "fp32", "fp32", "fp32", 4.0, 4.0, 4.0, approx_alg="winograd_f4x4_3x3", quant_overhead_ratio=0.08, notes="4.0x fewer mults in FP32; transform kappa ~220 (safe in FP32)"),
    AccuracyRecipe("bf16_winograd_f4x4", "BF16 + Winograd F(4x4,3x3)", "approx_alg", "bf16", "bf16", "fp32", "bf16", 2.0, 2.0, 2.0, approx_alg="winograd_f4x4_3x3", quant_overhead_ratio=0.08, notes="Unsafe in BF16/FP16 due to ~220x Vandermonde error amplification"),
)


# ---------------------------------------------------------------------------
# 2. Channel 1: DERIVED Analytical Error, Cliff & Latency Models (Zero-Data)
# ---------------------------------------------------------------------------

_BASE_OPERAND_RMS: dict[str, float] = {
    "fp64": 2.0**-53 / math.sqrt(3.0),
    "fp32": 2.0**-24 / math.sqrt(3.0),
    "tf32": 2.0**-11 / math.sqrt(3.0),
    "fp16": 2.0**-11 / math.sqrt(3.0),
    "bf16": 2.0**-8 / math.sqrt(3.0),
    "int8": 0.0068,       # calibrated against exact g128 symmetric INT8 CPU fake-quant
    "fp8_e4m3": 0.026,    # calibrated against exact E4M3FN CPU fake-quant (~0.037 GEMM RMS)
    "fp8_e5m2": 0.055,
    "mxfp6": 0.053,       # calibrated against exact E3M2 block-32 CPU fake-quant (~0.075 GEMM RMS)
    "int4": 0.118,        # calibrated against exact g128 symmetric INT4 [-7, 7] (~0.119 W4A16 RMS)
    "fp4": 0.105,         # calibrated against exact E2M1 NVFP4/MXFP4 CPU fake-quant
}


def _operand_quant_rms(
    fmt: str,
    *,
    block_size: int,
    scale_dtype: str | None,
    outlier_ratio: float,
    hadamard_rotation: bool,
    reduction_dim: int,
) -> float:
    base = _BASE_OPERAND_RMS.get(fmt, 0.01)
    if fmt in ("fp64", "fp32", "tf32", "fp16", "bf16"):
        return base

    # Outlier / crest-factor amplification relative to standard Gaussian (crest ~ 3.5)
    eff_outlier = 3.5 if hadamard_rotation else max(3.5, float(outlier_ratio))
    excess = max(0.0, eff_outlier / 3.5 - 1.0)
    if block_size <= 0:
        # Per-tensor quantization suffers directly from outlier dynamic range stretching
        outlier_mult = 1.0 + 0.85 * excess
    else:
        # Micro-scaling localizes outlier impact to the fraction of elements sharing the block
        frac = min(1.0, math.sqrt(float(block_size) / max(float(reduction_dim), float(block_size))))
        outlier_mult = 1.0 + 0.35 * excess * frac

    # Scale granularity / format adjustment (E8M0 power-of-2 wastes up to ~1.25x dynamic range vs E4M3/FP16/FP32)
    scale_mult = 1.0
    if scale_dtype == "e8m0":
        scale_mult = 1.18
    elif scale_dtype == "e4m3" and block_size <= 16:
        scale_mult = 0.88
    elif block_size > 0 and block_size <= 32:
        scale_mult = 0.94

    # Slight K-averaging attenuation for unbiased zero-mean block quant on inner product
    return base * outlier_mult * scale_mult


def _evaluate_recipe_error_analytical(
    recipe: AccuracyRecipe,
    op_family: str,
    *,
    reduction_len: int,
    input_bound: float,
    outlier_ratio: float = 3.5,
    condition_number: float = 10.0,
    sparsity_calibrated: bool = False,
    head_dim: int | None = None,
) -> dict[str, Any]:
    """Compute dual-tier analytical error: sound `_fp_bounds` cliff/worst-case + statistical RMS/SQNR."""
    fam = op_family.strip().lower()
    k_len = max(1, int(reduction_len))
    b_in = float(input_bound)
    overflow_risk = False
    cliff_reasons: list[str] = []
    worst_case_rel_err: float | None = None

    # 1. Sound inductive FP overflow & worst-case bound via `_fp_bounds.py`
    # Map extended formats to their underlying IEEE/OCP FP format for range/cliff checks
    def _to_fp_bounds_dtype(dt: str) -> str:
        if dt in _FP_FORMAT_PARAMS:
            return dt
        if dt in ("int8", "mxfp6"):
            return "fp8_e4m3"
        if dt == "int4":
            return "fp4"
        return "bf16"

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
                    overflow_risk = True
                    cliff_reasons.append(f"{dt_name.upper()}_{role.upper()}_OVERFLOW(|x|={b_in:g}>{max_v:g})")
    else:
        # Block-scaled formats normalize each block into the local grid; only extreme FP32/E4M3 scale exponents overflow
        if recipe.scale_dtype == "fp16" and b_in > 65504.0:
            overflow_risk = True
            cliff_reasons.append(f"FP16_SCALE_OVERFLOW(|x|={b_in:g}>65504)")
        elif recipe.scale_dtype == "e4m3" and b_in > 448.0 * 6.0:
            # NVFP4 uses a 2-level scale (FP32 tensor scale * FP8 E4M3 block scale), safe unless tensor scale overflows
            if b_in > 1e30:
                overflow_risk = True
                cliff_reasons.append("NVFP4_GLOBAL_SCALE_OVERFLOW")

    # FP16 accumulator overflow check (dot product / reduction sum can exceed 65504 even when inputs are O(1)!)
    if recipe.accum_dtype == "fp16":
        max_fp16 = float(_FP_FORMAT_PARAMS["fp16"]["max_val"])
        # Typical magnitude of dot product ~ sqrt(K) * sigma^2; worst-case ~ K * b^2; for realistic activations sigma ~ b / outlier_ratio
        sigma_est = b_in / max(1.0, min(outlier_ratio, 4.0))
        typical_sum = math.sqrt(float(k_len)) * (sigma_est * sigma_est)
        worst_sum = float(k_len) * (b_in * b_in)
        if fam in ("reduction", "rmsnorm", "layernorm"):
            typical_sum = float(k_len) * (sigma_est * sigma_est)  # sum of squares is strictly positive -> O(K)!
        elif fam == "softmax":
            # Shifted softmax accumulates sum(exp(x - max(x))) in [1, k_len]
            typical_sum = float(k_len) * 0.5
            worst_sum = float(k_len)
        if typical_sum > max_fp16 * 0.5 or (b_in >= 4.0 and worst_sum > max_fp16):
            overflow_risk = True
            cliff_reasons.append(
                f"FP16_ACCUM_OVERFLOW_RISK(est_sum={typical_sum:.1f}, worst={worst_sum:.1f}>65504)"
            )

    # Call `_fp_bounds.infer_fp_error_bound` on effective output/accumulation format
    # Note: FP8/FP4 GEMMs accumulate in FP32 and write BF16/FP16 outputs (or block-scaled FP8 with FP32 scales);
    # input dynamic-range overflow for unscaled FP8/FP16 is already checked strictly above.
    # For Tensor Core ops (GEMM/MLP/MoE/Conv2d/Attention), hardware MMA accumulates K-tiles of 16 elements
    # internally so the outer sequential accumulation depth is ceil(K/16) (matching L525 `eff_k_steps`).
    is_tc_fam = fam in ("gemm", "mlp", "moe", "conv2d", "attention")
    out_fp_dt = (
        "fp32" if recipe.out_bytes >= 4.0
        else ("fp16" if recipe.act_dtype == "fp16" else ("fp8_e4m3" if (recipe.out_bytes < 1.5 and recipe.block_size == 0) else "bf16"))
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
    fp_red_len = max(1, (k_len + 15) // 16) if (is_tc_fam and recipe.accum_dtype == "fp16") else k_len
    if recipe.block_size > 0:
        eff_b = min(b_in, float(_FP_FORMAT_PARAMS[out_fp_dt]["max_val"]) * 0.5)
    elif fp_kind == "gemm" and recipe.accum_dtype == "fp32" and out_fp_dt == "fp16":
        # Neural GEMM weights are O(1/sqrt(K))-normalized, not all +b_in; bound relative rounding without
        # triggering unnormalized K*b^2 output-overflow false positives (input overflow |x|>65504 is gated above).
        eff_b = min(b_in, max(1e-3, math.sqrt(float(_FP_FORMAT_PARAMS["fp16"]["max_val"]) * 0.5 / max(1, fp_red_len))))
    else:
        eff_b = b_in
    if not overflow_risk:
        try:
            fp_res = infer_fp_error_bound(
                fp_kind,
                dtype=out_fp_dt,
                accum_dtype=recipe.accum_dtype,
                reduction_len=fp_red_len,
                input_bound=max(eff_b, 1e-6),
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
                    overflow_risk = True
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
        if st_alg["overflow_risk"] or float(st_alg["estimated_rel_error"]) >= 0.5:
            overflow_risk = True
            cliff_reasons.append(f"{recipe.approx_alg.upper()}_OVERFLOW_OR_BLOWUP(amp={alg_amp:.0f}x)")

    # 3. Statistical RMS relative error model (`DERIVED_STATISTICAL`)
    sig_w = _operand_quant_rms(
        recipe.weight_dtype,
        block_size=recipe.block_size,
        scale_dtype=recipe.scale_dtype,
        outlier_ratio=3.5,  # weights are typically smoother than activations
        hadamard_rotation=recipe.hadamard_rotation,
        reduction_dim=k_len,
    )
    sig_a = _operand_quant_rms(
        recipe.act_dtype,
        block_size=recipe.block_size,
        scale_dtype=recipe.scale_dtype,
        outlier_ratio=outlier_ratio,
        hadamard_rotation=recipe.hadamard_rotation,
        reduction_dim=k_len,
    )
    u_acc = float(_FP_FORMAT_PARAMS[recipe.accum_dtype]["u"])
    # Tensor Core MMA accumulates K-tiles of 16 elements internally; outer sequential accumulation sees K/16 steps
    eff_k_steps = max(1.0, float(k_len) / 16.0) if fam in ("gemm", "mlp", "moe", "conv2d", "attention") else float(k_len)
    sig_acc = math.sqrt(eff_k_steps / 6.0) * u_acc

    # Combine operand quantization + accumulation noise
    if fam in ("reduction", "rmsnorm", "layernorm", "softmax"):
        # Reductions have no weight tensor (except tiny 1D affine); IO quant + accum + SFU dominate
        sig_io = sig_a
        sig_sfu = (2.0 * float(_FP_FORMAT_PARAMS["fp32"]["u"])) if recipe.fast_math_sfu else 0.0
        rms_err = math.sqrt(sig_io * sig_io + sig_acc * sig_acc + sig_sfu * sig_sfu)
    elif fam == "attention":
        # QK^T + softmax + PV: both Q/K and P/V errors propagate; KV-only quant only perturbs K & V
        sig_sfu = (2.5 * float(_FP_FORMAT_PARAMS["fp32"]["u"])) if recipe.fast_math_sfu else 0.0
        if recipe.approx_alg == "kv_quant":
            # K & V are quantized (`weight_dtype`), Q stays in `act_dtype`
            rms_err = math.sqrt(1.5 * sig_w * sig_w + sig_a * sig_a + 2.0 * sig_acc * sig_acc + sig_sfu * sig_sfu)
        else:
            rms_err = math.sqrt(2.0 * sig_a * sig_a + 1.5 * sig_w * sig_w + 2.0 * sig_acc * sig_acc + sig_sfu * sig_sfu)
    else:
        # GEMM / Conv / MLP / MoE: for Y = A @ W, relative error variance ~ sig_w^2 + sig_a^2 + sig_acc^2
        # Micro-scaled block quant sees mild averaging benefit only across independent rounding, already calibrated in _BASE_OPERAND_RMS
        rms_err = math.sqrt(sig_w * sig_w + sig_a * sig_a + sig_acc * sig_acc)

    # Apply algebraic transform amplification (e.g. Winograd Vandermonde conditioning)
    if alg_amp > 1.0:
        rms_err *= alg_amp
        if worst_case_rel_err is not None:
            worst_case_rel_err *= alg_amp

    # Apply 2:4 structured sparsity truncation error
    if recipe.sparse_24:
        # Exact zero-shot 2-of-4 Gaussian pruning drops ~14.5% weight energy -> RMS rel err ~0.38;
        # after sparse fine-tuning / Wanda+LoRA calibration, residual error drops to ~0.07-0.10.
        sig_sp = 0.085 if sparsity_calibrated else 0.38
        rms_err = math.sqrt(rms_err * rms_err + sig_sp * sig_sp)
        if worst_case_rel_err is not None:
            worst_case_rel_err = max(worst_case_rel_err, sig_sp)

    # Apply low-rank SVD truncation error (assuming moderate power-law singular value spectrum sigma_i ~ i^-1.0)
    if recipe.approx_alg == "low_rank_svd" and recipe.rank_ratio is not None:
        r_frac = max(0.01, min(0.99, float(recipe.rank_ratio)))
        # For sigma_i ~ i^-1 on a realistic weight matrix, tail energy fraction ~ (1 - r_frac) / (1 + 2.5 * r_frac)
        tail_rms = math.sqrt(max(0.0, (1.0 - r_frac) / (1.0 + 3.0 * r_frac))) * 0.45
        rms_err = math.sqrt(rms_err * rms_err + tail_rms * tail_rms)
        if worst_case_rel_err is not None:
            worst_case_rel_err = max(worst_case_rel_err, tail_rms)

    # Ensure worst_case >= rms_err when finite and includes operand quantization envelope for sub-BF16 grids
    quant_fmts = ("int8", "fp8_e4m3", "fp8_e5m2", "mxfp6", "int4", "fp4")
    has_quant_operand = (recipe.weight_dtype in quant_fmts) or (recipe.act_dtype in quant_fmts)
    if not overflow_risk:
        if worst_case_rel_err is None:
            worst_case_rel_err = rms_err * max(2.0, min(16.0, math.sqrt(float(k_len)) * 0.25))
        elif has_quant_operand:
            worst_case_rel_err = worst_case_rel_err + math.sqrt(3.0) * rms_err
        else:
            worst_case_rel_err = max(worst_case_rel_err, rms_err)
    else:
        worst_case_rel_err = None

    return {
        "provenance": "DERIVED_STATISTICAL+DERIVED_CLIFF",
        "overflow_risk": bool(overflow_risk),
        "cliff_reasons": cliff_reasons,
        "typical_rms_rel_err": None if overflow_risk else float(f"{rms_err:.6g}"),
        "worst_case_rel_err": None if (overflow_risk or worst_case_rel_err is None) else float(f"{worst_case_rel_err:.6g}"),
        "est_sqnr_db": None if overflow_risk else _sqnr_db_from_rel_err(rms_err),
        "alg_amplification": round(alg_amp, 3),
    }


# ---------------------------------------------------------------------------
# 3. 5-Wall Operator Latency Evaluator per Recipe
# ---------------------------------------------------------------------------


def _evaluate_recipe_latency(
    recipe: AccuracyRecipe,
    op_family: str,
    gpu: GPU,
    spec: Mapping[str, Any],
) -> dict[str, Any]:
    fam = op_family.strip().lower()
    use_graph = _strict_bool(spec.get("use_cuda_graph", True), "use_cuda_graph")
    tau = gpu.tau_graph if use_graph else gpu.eager_tau

    w_flops = 0.0
    sfu_flops = 0.0
    q_bytes = 0.0
    s_stages = 1

    if fam in ("gemm", "mlp"):
        m = _strict_int(spec.get("m", 256), "m", min_val=1)
        n = _strict_int(spec.get("n", 4096), "n", min_val=1)
        k = _strict_int(spec.get("k", 4096), "k", min_val=1)
        batch = _strict_int(spec.get("batch", 1), "batch", min_val=1)
        mult_layers = 2 if fam == "mlp" else 1  # up + down proj for simple MLP
        if recipe.approx_alg == "low_rank_svd" and recipe.rank_ratio is not None:
            rank = max(1, int(round(min(n, k) * float(recipe.rank_ratio))))
            # Y = (X @ V_r) @ U_r^T: 2*M*K*r + 2*M*r*N FLOPs; weights = (K + N) * r
            w_flops = float(batch * mult_layers) * 2.0 * float(m) * float(rank) * float(k + n)
            q_act = float(batch * mult_layers) * float(m) * (float(k) * recipe.act_bytes + float(n) * recipe.out_bytes + 2.0 * float(rank) * recipe.act_bytes)
            q_w = float(mult_layers) * float(rank) * float(k + n) * recipe.weight_bytes
            s_stages = 2 * mult_layers
        else:
            w_flops = float(batch * mult_layers) * 2.0 * float(m) * float(n) * float(k)
            q_act = float(batch * mult_layers) * float(m) * (float(k) * recipe.act_bytes + float(n) * recipe.out_bytes)
            q_w = float(mult_layers) * float(k) * float(n) * recipe.weight_bytes
            s_stages = mult_layers
        q_bytes = q_act + q_w
        if fam == "mlp":
            sfu_flops = float(batch * m * n) * 4.0  # SiLU/GELU activation

    elif fam == "moe":
        tokens = _strict_int(spec.get("total_tokens", spec.get("m", 128)), "total_tokens", min_val=1)
        top_k = _strict_int(spec.get("top_k_experts", 8), "top_k_experts", min_val=1)
        num_e = _strict_int(spec.get("num_experts", 64), "num_experts", min_val=1)
        if top_k > num_e:
            raise ValueError(f"top_k_experts ({top_k}) must be <= num_experts ({num_e})")
        hidden = _strict_int(spec.get("hidden_dim", spec.get("k", 4096)), "hidden_dim", min_val=1)
        ffn = _strict_int(spec.get("ffn_dim", spec.get("n", 14336)), "ffn_dim", min_val=1)
        active_e = min(num_e, max(1, int(round(num_e * (1.0 - (1.0 - top_k / float(num_e)) ** tokens)))))
        # SwiGLU MoE: 3 projections (gate, up, down)
        w_flops = 3.0 * 2.0 * float(tokens * top_k) * float(hidden) * float(ffn)
        q_w = 3.0 * float(active_e) * float(hidden) * float(ffn) * recipe.weight_bytes
        q_act = float(tokens * top_k) * (float(hidden) * (recipe.act_bytes + recipe.out_bytes) + 2.0 * float(ffn) * recipe.act_bytes)
        q_bytes = q_w + q_act
        sfu_flops = float(tokens * top_k * ffn) * 4.0
        s_stages = 2

    elif fam == "attention":
        batch = _strict_int(spec.get("batch", 1), "batch", min_val=1)
        hq = _strict_int(spec.get("num_q_heads", 32), "num_q_heads", min_val=1)
        hkv = _strict_int(spec.get("num_kv_heads", min(8, hq)), "num_kv_heads", min_val=1)
        q_len = _strict_int(spec.get("q_len", 1024), "q_len", min_val=1)
        kv_len = _strict_int(spec.get("kv_len", 4096), "kv_len", min_val=1)
        hd = _strict_int(spec.get("head_dim", 128), "head_dim", min_val=1)
        causal = _strict_bool(spec.get("causal", True), "causal")
        causal_mult = 0.5 if (causal and q_len > 1 and q_len == kv_len) else 1.0
        w_flops = 4.0 * float(batch * hq) * float(q_len) * float(kv_len) * float(hd) * causal_mult
        # Softmax exp + rcp per (q, kv) score
        sfu_flops = 2.0 * float(batch * hq) * float(q_len) * float(kv_len) * causal_mult
        kv_b = (
            max(float(dtype_bytes(recipe.kv_dtype)), float(recipe.weight_bytes))
            if recipe.kv_dtype is not None
            else float(recipe.weight_bytes)
        )
        q_bytes = float(batch) * (
            float(hq * q_len * hd) * (recipe.act_bytes + recipe.out_bytes)
            + 2.0 * float(hkv * kv_len * hd) * kv_b
        )
        s_stages = 1

    elif fam == "conv2d":
        batch = _strict_int(spec.get("batch", 1), "batch", min_val=1)
        c_in = _strict_int(spec.get("c_in", 256), "c_in", min_val=1)
        c_out = _strict_int(spec.get("c_out", 256), "c_out", min_val=1)
        h = _strict_int(spec.get("h", 64), "h", min_val=1)
        w = _strict_int(spec.get("w", 64), "w", min_val=1)
        kh = _strict_int(spec.get("kernel_size", 3), "kernel_size", min_val=1)
        groups = _strict_int(spec.get("groups", 1), "groups", min_val=1)
        if c_in % groups != 0 or c_out % groups != 0:
            raise ValueError(f"c_in ({c_in}) and c_out ({c_out}) must be divisible by groups ({groups})")
        direct_flops = 2.0 * float(batch * h * w * c_out * (c_in // groups) * kh * kh)
        if recipe.approx_alg == "winograd_f2x2_3x3" and kh == 3 and groups == 1:
            w_flops = direct_flops / 2.25
        elif recipe.approx_alg == "winograd_f4x4_3x3" and kh == 3 and groups == 1:
            w_flops = direct_flops / 4.0
        else:
            w_flops = direct_flops
        q_bytes = (
            float(batch * h * w) * (float(c_in) * recipe.act_bytes + float(c_out) * recipe.out_bytes)
            + float(c_out * (c_in // groups) * kh * kh) * recipe.weight_bytes
        )
        s_stages = 1

    else:  # reduction / rmsnorm / layernorm / softmax
        rows = _strict_int(spec.get("num_rows", spec.get("rows", spec.get("m", 4096))), "num_rows", min_val=1)
        dim = _strict_int(spec.get("hidden_dim", spec.get("hidden", spec.get("k", 4096))), "hidden_dim", min_val=1)
        elems = float(rows * dim)
        w_flops = elems * (5.0 if fam == "softmax" else 4.0)
        sfu_flops = elems * (2.5 if fam == "softmax" else 0.5)
        q_bytes = elems * (recipe.act_bytes + recipe.out_bytes) + (float(dim) * 2.0 if fam in ("rmsnorm", "layernorm") else 0.0)
        s_stages = 1

    # Hardware throughput lookup
    is_tc_op = fam in ("gemm", "mlp", "moe", "attention", "conv2d")
    if is_tc_op:
        f_eff = gpu.peak_flops(recipe.compute_dtype, sparse_24=recipe.sparse_24)
    else:
        # Elementwise/reduction runs on CUDA/vector FP32/FP16 cores, not Tensor Cores
        f_eff = gpu.peak_flops("fp32") * (2.0 if recipe.accum_dtype == "fp16" else 1.0)

    sfu_rate = gpu.sfu_flops() * (gpu.sfu_approx_multiplier if recipe.fast_math_sfu else 1.0)

    t_comp_us = (w_flops / max(f_eff, 1.0)) * 1e6
    t_hbm_us = (q_bytes / max(gpu.BW, 1.0)) * 1e6
    t_sfu_us = (sfu_flops / max(sfu_rate, 1.0)) * 1e6 if sfu_flops > 0.0 else 0.0
    t_ser_us = float(s_stages) * tau * 1e6

    # Dynamic quantization / Hadamard / transform overhead (small additive tax on active bound)
    base_core_us = max(t_comp_us, t_hbm_us, t_sfu_us, t_ser_us)
    t_overhead_us = base_core_us * float(recipe.quant_overhead_ratio)
    t_total_us = base_core_us + t_overhead_us

    parts = {
        "compute": t_comp_us,
        "memory": t_hbm_us,
        "sfu": t_sfu_us,
        "serial": t_ser_us,
    }
    binding = max(parts, key=parts.get)

    # Check whether hardware natively accelerates the chosen precision (for transparency)
    hw_native = True
    if recipe.compute_dtype in ("fp8", "fp8_block", "mxfp8", "mxfp6", "w4a8") and not gpu.supports_fp8:
        hw_native = False
    if recipe.compute_dtype in ("nvfp4", "mxfp4") and not gpu.supports_fp4:
        hw_native = False
    if recipe.sparse_24 and gpu.sparse_24_multiplier <= 1.0:
        hw_native = False

    return {
        "t_total_us": round(t_total_us, 4),
        "t_compute_us": round(t_comp_us, 4),
        "t_memory_us": round(t_hbm_us, 4),
        "t_sfu_us": round(t_sfu_us, 4),
        "t_serial_us": round(t_ser_us, 4),
        "t_overhead_us": round(t_overhead_us, 4),
        "binding": binding,
        "w_gflop": round(w_flops / 1e9, 6),
        "q_mb": round(q_bytes / 1e6, 6),
        "hw_native": hw_native,
    }


# ---------------------------------------------------------------------------
# 4. Channel 2: MEASURED_CPU_REF Fake-Quantization & Empirical Error (0-GPU)
# ---------------------------------------------------------------------------

_E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _fake_quant_tensor_torch(
    x: Any,
    fmt: str,
    *,
    block_size: int = 0,
    scale_dtype: str | None = None,
    hadamard_rotation: bool = False,
) -> Any:
    """Pure-PyTorch CPU fake-quantizer matching IEEE/OCP bit grids (zero NumPy, zero GPU)."""
    import torch

    xf = x.detach().to(dtype=torch.float32)
    if fmt == "fp32":
        return xf
    if fmt == "bf16":
        return xf.to(torch.bfloat16).to(torch.float32)
    if fmt == "fp16":
        return xf.to(torch.float16).to(torch.float32)
    if fmt == "tf32":
        # Round-to-nearest-even truncation of bottom 13 mantissa bits of IEEE binary32
        bits = xf.contiguous().view(torch.int32)
        lsb = (bits >> 13) & 1
        rounded = bits + (0xFFF + lsb)
        tf32_bits = rounded & (~0x1FFF)
        out = tf32_bits.view(torch.float32)
        # Preserve Inf/NaN
        non_fin = ~torch.isfinite(xf)
        return torch.where(non_fin, xf, out)

    orig_shape = xf.shape
    flat = xf.reshape(-1)
    n_el = flat.numel()
    if n_el == 0:
        return xf

    # Optional fast deterministic block-16 Walsh-Hadamard rotation (orthogonal H^T H = I)
    rot_pad = 0
    if hadamard_rotation:
        h_blk = 16
        rot_pad = (-n_el) % h_blk
        if rot_pad:
            flat = torch.cat([flat, torch.zeros(rot_pad, dtype=torch.float32)])
        x_h = flat.view(-1, h_blk)
        # Apply 4 butterfly stages -> exact normalized H_16 / 4
        h = x_h
        for stride in (1, 2, 4, 8):
            h_pairs = h.view(-1, h_blk // (2 * stride), 2, stride)
            a_p = h_pairs[:, :, 0, :]
            b_p = h_pairs[:, :, 1, :]
            h = torch.cat([a_p + b_p, a_p - b_p], dim=-1).view(-1, h_blk)
        flat = (h * 0.25).reshape(-1)

    blk = n_el if block_size <= 0 else int(block_size)
    blk_pad = (-flat.numel()) % blk
    if blk_pad:
        flat_blk = torch.cat([flat, torch.zeros(blk_pad, dtype=torch.float32)])
    else:
        flat_blk = flat
    groups = flat_blk.view(-1, blk)

    def _quantize_e4m3_vals(v: Any) -> Any:
        # Approximate IEEE/OCP FP8 E4M3FN (3-bit mantissa, max 448.0, min normal 2^-6)
        v_clamped = torch.clamp(v, -448.0, 448.0)
        av = v_clamped.abs()
        zero_mask = av == 0.0
        exp = torch.floor(torch.log2(torch.clamp(av, min=2.0**-9)))
        exp = torch.clamp(exp, min=-6.0, max=8.0)
        step = torch.pow(2.0, exp - 3.0)
        q = torch.round(v_clamped / step) * step
        return torch.where(zero_mask, torch.zeros_like(q), torch.clamp(q, -448.0, 448.0))

    def _quantize_e3m2_vals(v: Any) -> Any:
        # OCP FP6 E3M2 (2-bit mantissa, max 28.0)
        v_clamped = torch.clamp(v, -28.0, 28.0)
        av = v_clamped.abs()
        zero_mask = av == 0.0
        exp = torch.clamp(torch.floor(torch.log2(torch.clamp(av, min=2.0**-4))), min=-2.0, max=4.0)
        step = torch.pow(2.0, exp - 2.0)
        q = torch.round(v_clamped / step) * step
        return torch.where(zero_mask, torch.zeros_like(q), torch.clamp(q, -28.0, 28.0))

    def _quantize_e2m1_vals(v: Any) -> Any:
        # Exact OCP/NVFP4 E2M1 levels: +/- {0, 0.5, 1, 1.5, 2, 3, 4, 6}
        levels = torch.tensor(_E2M1_LEVELS, dtype=torch.float32)
        sgn = torch.sign(v)
        av = torch.clamp(v.abs(), max=6.0)
        idx = torch.argmin((av.unsqueeze(-1) - levels).abs(), dim=-1)
        return sgn * levels[idx]

    def _quant_scale(raw_scale: Any) -> Any:
        s = torch.clamp(raw_scale, min=1e-12)
        if scale_dtype == "e8m0":
            return torch.pow(2.0, torch.ceil(torch.log2(s)))
        if scale_dtype == "e4m3":
            return torch.clamp(_quantize_e4m3_vals(s), min=2.0**-9)
        if scale_dtype == "fp16":
            return torch.clamp(s.to(torch.float16).to(torch.float32), min=1e-7)
        return s

    if fmt == "fp8_e4m3":
        if block_size <= 0:
            # Unscaled per-tensor direct E4M3 if values exceed 448 (clips/overflows realistically!) or delayed amax scaling
            amax = groups.abs().amax(dim=-1, keepdim=True)
            if float(amax.max()) > 448.0:
                # Realistic unscaled FP8 overflow/saturation cliff
                q_groups = _quantize_e4m3_vals(groups)
            else:
                sc = _quant_scale(amax / 448.0)
                q_groups = _quantize_e4m3_vals(groups / sc) * sc
        else:
            amax = groups.abs().amax(dim=-1, keepdim=True)
            sc = _quant_scale(amax / 448.0)
            q_groups = _quantize_e4m3_vals(groups / sc) * sc
    elif fmt == "mxfp6":
        amax = groups.abs().amax(dim=-1, keepdim=True)
        sc = _quant_scale(amax / 28.0)
        q_groups = _quantize_e3m2_vals(groups / sc) * sc
    elif fmt == "fp4":
        amax = groups.abs().amax(dim=-1, keepdim=True)
        sc = _quant_scale(amax / 6.0)
        q_groups = _quantize_e2m1_vals(groups / sc) * sc
    elif fmt == "int8":
        amax = groups.abs().amax(dim=-1, keepdim=True)
        sc = _quant_scale(amax / 127.0)
        q_groups = torch.clamp(torch.round(groups / sc), -127.0, 127.0) * sc
    elif fmt == "int4":
        amax = groups.abs().amax(dim=-1, keepdim=True)
        sc = _quant_scale(amax / 7.0)
        q_groups = torch.clamp(torch.round(groups / sc), -7.0, 7.0) * sc
    else:
        q_groups = groups

    out_flat = q_groups.reshape(-1)
    if blk_pad:
        out_flat = out_flat[:-blk_pad]

    # Inverse Walsh-Hadamard transform (H_16 is symmetric orthogonal -> same transform!)
    if hadamard_rotation:
        h_blk = 16
        h = out_flat.view(-1, h_blk)
        for stride in (1, 2, 4, 8):
            h_pairs = h.view(-1, h_blk // (2 * stride), 2, stride)
            a_p = h_pairs[:, :, 0, :]
            b_p = h_pairs[:, :, 1, :]
            h = torch.cat([a_p + b_p, a_p - b_p], dim=-1).view(-1, h_blk)
        out_flat = (h * 0.25).reshape(-1)
        if rot_pad:
            out_flat = out_flat[:-rot_pad]

    return out_flat.view(orig_shape)


def _apply_sparse_24_torch(w: Any) -> Any:
    """Exact 2:4 magnitude pruning on the last dimension (keeps top-2 of every 4 elements)."""
    import torch

    wf = w.detach().to(torch.float32)
    flat = wf.reshape(-1)
    pad = (-flat.numel()) % 4
    if pad:
        flat = torch.cat([flat, torch.zeros(pad, dtype=torch.float32)])
    g = flat.view(-1, 4)
    _, top_idx = torch.topk(g.abs(), k=2, dim=-1, largest=True, sorted=False)
    mask = torch.zeros_like(g)
    mask.scatter_(1, top_idx, 1.0)
    pruned = (g * mask).reshape(-1)
    if pad:
        pruned = pruned[:-pad]
    return pruned.view(wf.shape)


def _apply_low_rank_svd_torch(w: Any, rank_ratio: float) -> Any:
    import torch

    wf = w.detach().to(torch.float32)
    if wf.ndim != 2:
        return wf
    r = max(1, int(round(min(wf.shape[0], wf.shape[1]) * float(rank_ratio))))
    u, s, vh = torch.linalg.svd(wf, full_matrices=False)
    return (u[:, :r] * s[:r]) @ vh[:r, :]


def _matmul_fp16_accum_torch(a: Any, b: Any, chunk_k: int = 32) -> Any:
    """Simulate FP16-accumulated GEMM on CPU in K-chunks to capture real FP16 drift & overflow."""
    import torch

    k = a.shape[-1]
    acc = torch.zeros((*a.shape[:-1], b.shape[-1]), dtype=torch.float16)
    a16 = a.to(torch.float16)
    b16 = b.to(torch.float16)
    for k0 in range(0, k, chunk_k):
        k1 = min(k, k0 + chunk_k)
        # Compute chunk partial in float32 then cast + add in float16 (matches Tensor Core MMA FP16 accum)
        partial = torch.matmul(a16[..., k0:k1].to(torch.float32), b16[..., k0:k1, :].to(torch.float32)).to(torch.float16)
        acc = (acc + partial).to(torch.float16)
    return acc.to(torch.float32)


def _compute_empirical_metrics_torch(y_ref: Any, y_cand: Any) -> dict[str, Any]:
    import torch

    def _ovf_result() -> dict[str, Any]:
        return {
            "provenance": "MEASURED_CPU_REF",
            "overflow_detected": True,
            "max_abs_err": None,
            "max_rel_err": None,
            "rms_rel_err": None,
            "p99_rel_err": None,
            "sqnr_db": None,
            "cosine_sim": None,
        }

    ref_raw = y_ref.detach().reshape(-1)
    cand_raw = y_cand.detach().reshape(-1)
    if not bool(torch.isfinite(cand_raw).all().item()) or not bool(torch.isfinite(ref_raw).all().item()):
        return _ovf_result()
    # Compute norms and dot products in float64 to avoid spurious float32 squaring overflow on large finite tensors (~1e20..1e38)
    ref = ref_raw.to(torch.float64)
    cand = cand_raw.to(torch.float64)
    diff = (cand - ref).abs()
    ref_norm = float(torch.linalg.vector_norm(ref).item())
    diff_norm = float(torch.linalg.vector_norm(diff).item())
    cand_norm = float(torch.linalg.vector_norm(cand).item())
    rms_rel = diff_norm / max(ref_norm, 1e-12)
    denom = torch.clamp(ref.abs(), min=max(1e-6, ref_norm / max(math.sqrt(max(ref.numel(), 1)), 1.0) * 1e-3))
    rel_vec = diff / denom
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    max_rel = float(rel_vec.max().item()) if rel_vec.numel() else 0.0
    p99_rel = float(torch.quantile(rel_vec, 0.99).item()) if rel_vec.numel() else 0.0
    cos_denom = max(ref_norm * cand_norm, 1e-12)
    cos = float(torch.dot(ref, cand).item()) / cos_denom
    if not all(math.isfinite(v) for v in (ref_norm, diff_norm, cand_norm, rms_rel, max_abs, max_rel, p99_rel, cos)):
        return _ovf_result()
    cos = max(-1.0, min(1.0, cos))
    return {
        "provenance": "MEASURED_CPU_REF",
        "overflow_detected": False,
        "max_abs_err": float(f"{max_abs:.6g}"),
        "max_rel_err": float(f"{max_rel:.6g}"),
        "rms_rel_err": float(f"{rms_rel:.6g}"),
        "p99_rel_err": float(f"{p99_rel:.6g}"),
        "sqnr_db": _sqnr_db_from_rel_err(rms_rel),
        "cosine_sim": round(cos, 6),
    }


def _winograd_conv2d_3x3_torch(
    x: Any,
    w: Any,
    *,
    tile_m: int,
    recipe: AccuracyRecipe,
) -> Any:
    """Exact Winograd F(2x2,3x3) or F(4x4,3x3) 2D convolution on CPU with transform-domain fake-quant."""
    import torch
    import torch.nn.functional as F

    if tile_m == 2:
        bt = torch.tensor(
            [[1.0, 0.0, -1.0, 0.0], [0.0, 1.0, 1.0, 0.0], [0.0, -1.0, 1.0, 0.0], [0.0, 1.0, 0.0, -1.0]],
            dtype=torch.float32,
        )
        gm = torch.tensor(
            [[1.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
        )
        at = torch.tensor(
            [[1.0, 1.0, 1.0, 0.0], [0.0, 1.0, -1.0, -1.0]],
            dtype=torch.float32,
        )
    else:
        bt = torch.tensor(
            [
                [4.0, 0.0, -5.0, 0.0, 1.0, 0.0],
                [0.0, -4.0, -4.0, 1.0, 1.0, 0.0],
                [0.0, 4.0, -4.0, -1.0, 1.0, 0.0],
                [0.0, -2.0, -1.0, 2.0, 1.0, 0.0],
                [0.0, 2.0, -1.0, -2.0, 1.0, 0.0],
                [0.0, 4.0, 0.0, -5.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
        )
        gm = torch.tensor(
            [
                [0.25, 0.0, 0.0],
                [-1.0 / 6.0, -1.0 / 6.0, -1.0 / 6.0],
                [-1.0 / 6.0, 1.0 / 6.0, -1.0 / 6.0],
                [1.0 / 24.0, 1.0 / 12.0, 1.0 / 6.0],
                [1.0 / 24.0, -1.0 / 12.0, 1.0 / 6.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
        )
        at = torch.tensor(
            [
                [1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
                [0.0, 1.0, -1.0, 2.0, -2.0, 0.0],
                [0.0, 1.0, 1.0, 4.0, 4.0, 0.0],
                [0.0, 1.0, -1.0, 8.0, -8.0, 1.0],
            ],
            dtype=torch.float32,
        )

    alpha = tile_m + 2
    n_b, _c_in, h, w_sp = x.shape
    c_out = w.shape[0]
    pad_h = (-h) % tile_m
    pad_w = (-w_sp) % tile_m
    xp = F.pad(x, (1, 1 + pad_w, 1, 1 + pad_h))
    hp, wp = h + pad_h, w_sp + pad_w
    tiles = xp.unfold(2, alpha, tile_m).unfold(3, alpha, tile_m)  # (N, Cin, th, tw, alpha, alpha)

    u_tr = torch.einsum("ia,ocab,jb->ocij", gm, w, gm)
    v_tr = torch.einsum("ia,nchwab,jb->nchwij", bt, tiles, bt)
    u_q = _fake_quant_tensor_torch(u_tr, recipe.weight_dtype, block_size=recipe.block_size, scale_dtype=recipe.scale_dtype)
    v_q = _fake_quant_tensor_torch(v_tr, recipe.act_dtype, block_size=recipe.block_size, scale_dtype=recipe.scale_dtype)
    if recipe.accum_dtype == "fp16":
        m_tr = torch.einsum("ocij,nchwij->nohwij", u_q.to(torch.float16).to(torch.float32), v_q.to(torch.float16).to(torch.float32))
        m_tr = m_tr.to(torch.float16).to(torch.float32)
    else:
        m_tr = torch.einsum("ocij,nchwij->nohwij", u_q, v_q)
    y_tiles = torch.einsum("ia,nohwab,jb->nohwij", at, m_tr, at)
    return y_tiles.permute(0, 1, 2, 4, 3, 5).reshape(n_b, c_out, hp, wp)[:, :, :h, :w_sp]


def _simulate_operator_cpu(
    recipe: AccuracyRecipe,
    op_family: str,
    spec: Mapping[str, Any],
    *,
    input_bound: float,
    outlier_ratio: float,
    seed: int = 0,
) -> dict[str, Any]:
    """Run a fast, capped-size CPU FP32-vs-recipe empirical calibration probe (0 GPU)."""
    import torch
    import torch.nn.functional as F

    fam = op_family.strip().lower()
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))

    def _make_act(shape: tuple[int, ...]) -> Any:
        # Scale Gaussian so max magnitude tracks input_bound; inject evenly-spaced outlier channels when outlier_ratio > 4.5
        sigma = max(1e-4, float(input_bound) / max(3.5, float(outlier_ratio)))
        t = torch.randn(shape, generator=g, dtype=torch.float32) * sigma
        if outlier_ratio > 4.5 and t.shape[-1] >= 8:
            stride = min(32, t.shape[-1])
            t[..., ::stride] *= (float(outlier_ratio) / 3.5)
        return t

    if fam in ("gemm", "mlp", "moe"):
        m = min(int(spec.get("m", spec.get("total_tokens", 64))), 64)
        n = min(int(spec.get("n", spec.get("ffn_dim", 128))), 128)
        k = min(int(spec.get("k", spec.get("hidden_dim", 256))), 256)
        x = _make_act((m, k))
        w = torch.randn((k, n), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(float(k)))
        y_ref = x @ w

        xq = _fake_quant_tensor_torch(x, recipe.act_dtype, block_size=recipe.block_size, scale_dtype=recipe.scale_dtype, hadamard_rotation=recipe.hadamard_rotation)
        wq = w
        if recipe.sparse_24:
            wq = _apply_sparse_24_torch(wq.T).T
        if recipe.approx_alg == "low_rank_svd" and recipe.rank_ratio is not None:
            wq = _apply_low_rank_svd_torch(wq, recipe.rank_ratio)
        # Block-quantize and/or Hadamard-rotate weights along contraction axis K (last dim of w.T)
        wq = _fake_quant_tensor_torch(wq.T, recipe.weight_dtype, block_size=recipe.block_size, scale_dtype=recipe.scale_dtype, hadamard_rotation=recipe.hadamard_rotation).T

        if recipe.accum_dtype == "fp16":
            y_cand = _matmul_fp16_accum_torch(xq, wq)
        else:
            y_cand = xq @ wq
        return _compute_empirical_metrics_torch(y_ref, y_cand)

    if fam == "conv2d":
        groups_req = int(spec.get("groups", 1))
        c_in_req = int(spec.get("c_in", 256))
        c_out_req = int(spec.get("c_out", 256))
        groups = min(groups_req, 32)
        c_in_per_g = max(1, min(c_in_req // max(1, groups_req), max(1, 32 // groups)))
        c_out_per_g = max(1, min(c_out_req // max(1, groups_req), max(1, 32 // groups)))
        c_in = c_in_per_g * groups
        c_out = c_out_per_g * groups
        h = min(int(spec.get("h", 64)), 16)
        w_sp = min(int(spec.get("w", 64)), 16)
        kh = min(int(spec.get("kernel_size", 3)), 7)
        pad = kh // 2
        # Place outlier channels along feature channel dim C (NHWC -> NCHW)
        x = _make_act((1, h, w_sp, c_in)).permute(0, 3, 1, 2).contiguous()
        wt = torch.randn((c_out, c_in_per_g, kh, kh), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(float(c_in_per_g * kh * kh)))
        y_ref = F.conv2d(x, wt, padding=pad, groups=groups)

        if recipe.approx_alg in ("winograd_f2x2_3x3", "winograd_f4x4_3x3") and kh == 3 and groups == 1:
            tile_m = 2 if recipe.approx_alg == "winograd_f2x2_3x3" else 4
            y_cand = _winograd_conv2d_3x3_torch(x, wt, tile_m=tile_m, recipe=recipe)
            return _compute_empirical_metrics_torch(y_ref, y_cand)

        xq = _fake_quant_tensor_torch(
            x.permute(0, 2, 3, 1).contiguous(),
            recipe.act_dtype,
            block_size=recipe.block_size,
            scale_dtype=recipe.scale_dtype,
            hadamard_rotation=recipe.hadamard_rotation,
        ).permute(0, 3, 1, 2).contiguous()
        wq_2d = wt.reshape(c_out, -1)
        if recipe.sparse_24:
            wq_2d = _apply_sparse_24_torch(wq_2d)
        if recipe.approx_alg == "low_rank_svd" and recipe.rank_ratio is not None:
            wq_2d = _apply_low_rank_svd_torch(wq_2d, recipe.rank_ratio)
        wq = _fake_quant_tensor_torch(
            wq_2d,
            recipe.weight_dtype,
            block_size=recipe.block_size,
            scale_dtype=recipe.scale_dtype,
            hadamard_rotation=recipe.hadamard_rotation,
        ).reshape_as(wt)

        if recipe.accum_dtype == "fp16" and groups == 1:
            cols = F.unfold(xq, kernel_size=kh, padding=pad).transpose(1, 2)  # (1, H_out*W_out, Cin*kh*kh)
            y_flat = _matmul_fp16_accum_torch(cols, wq.reshape(c_out, -1).T)
            y_cand = y_flat.transpose(1, 2).reshape_as(y_ref)
        else:
            y_cand = F.conv2d(xq, wq, padding=pad, groups=groups)
            if recipe.accum_dtype == "fp16":
                y_cand = y_cand.to(torch.float16).to(torch.float32)
        return _compute_empirical_metrics_torch(y_ref, y_cand)

    if fam == "attention":
        q_l = min(int(spec.get("q_len", 32)), 32)
        kv_l = min(int(spec.get("kv_len", 128)), 128)
        hd = min(int(spec.get("head_dim", 64)), 64)
        scale = 1.0 / math.sqrt(float(hd))
        q = _make_act((q_l, hd))
        k = _make_act((kv_l, hd))
        v = _make_act((kv_l, hd))
        scores_ref = (q @ k.T) * scale
        p_ref = torch.softmax(scores_ref, dim=-1)
        y_ref = p_ref @ v

        qq = _fake_quant_tensor_torch(q, recipe.act_dtype, block_size=recipe.block_size, scale_dtype=recipe.scale_dtype)
        kq = _fake_quant_tensor_torch(k, recipe.weight_dtype, block_size=recipe.block_size, scale_dtype=recipe.scale_dtype)
        vq = _fake_quant_tensor_torch(v, recipe.weight_dtype, block_size=recipe.block_size, scale_dtype=recipe.scale_dtype)
        if recipe.accum_dtype == "fp16":
            sc = _matmul_fp16_accum_torch(qq, kq.T) * scale
        else:
            sc = (qq @ kq.T) * scale
        sc_shift = sc - sc.amax(dim=-1, keepdim=True)
        ex = torch.exp(sc_shift)
        if recipe.fast_math_sfu:
            # 2-ULP ex2.approx perturbation in FP32
            ex = ex * (1.0 + (torch.rand(ex.shape, generator=g) * 2.0 - 1.0) * (2.0 * 2.0**-24))
        p_cand = ex / torch.clamp(ex.sum(dim=-1, keepdim=True), min=1e-12)
        y_cand = _matmul_fp16_accum_torch(p_cand, vq) if recipe.accum_dtype == "fp16" else (p_cand @ vq)
        return _compute_empirical_metrics_torch(y_ref, y_cand)

    # reduction / rmsnorm / layernorm / softmax
    rows = min(int(spec.get("num_rows", spec.get("rows", spec.get("m", 32)))), 32)
    dim = min(int(spec.get("hidden_dim", spec.get("hidden", spec.get("k", 256)))), 256)
    x = _make_act((rows, dim))
    if fam == "softmax":
        y_ref = torch.softmax(x, dim=-1)
    elif fam == "layernorm":
        mu = x.mean(dim=-1, keepdim=True)
        var = ((x - mu) ** 2).mean(dim=-1, keepdim=True)
        y_ref = (x - mu) * torch.rsqrt(var + 1e-5)
    elif fam == "reduction":
        y_ref = x.sum(dim=-1, keepdim=True)
    else:
        rms = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-5)
        y_ref = x * rms

    xq = _fake_quant_tensor_torch(x, recipe.act_dtype, block_size=recipe.block_size, scale_dtype=recipe.scale_dtype)
    if fam == "softmax":
        s_in = xq.to(torch.float16) if recipe.accum_dtype == "fp16" else xq
        sh = s_in - s_in.amax(dim=-1, keepdim=True)
        ex = torch.exp(sh.to(torch.float32))
        if recipe.fast_math_sfu:
            ex = ex * (1.0 + (torch.rand(ex.shape, generator=g) * 2.0 - 1.0) * (2.0 * 2.0**-24))
        y_c = ex / torch.clamp(ex.sum(dim=-1, keepdim=True), min=1e-12)
    elif fam == "layernorm":
        acc = xq.to(torch.float16) if recipe.accum_dtype == "fp16" else xq
        mu = acc.mean(dim=-1, keepdim=True)
        var = ((acc - mu) * (acc - mu)).mean(dim=-1, keepdim=True)
        inv = torch.rsqrt(var.to(torch.float32) + 1e-5)
        if recipe.fast_math_sfu:
            inv = inv * (1.0 + (torch.rand(inv.shape, generator=g) * 2.0 - 1.0) * (2.0 * 2.0**-24))
        y_c = (acc.to(torch.float32) - mu.to(torch.float32)) * inv
    elif fam == "reduction":
        if recipe.accum_dtype == "fp16":
            y_c = xq.to(torch.float16).sum(dim=-1, keepdim=True, dtype=torch.float16).to(torch.float32)
        else:
            y_c = xq.sum(dim=-1, keepdim=True)
    else:
        acc = xq.to(torch.float16) if recipe.accum_dtype == "fp16" else xq
        sq_m = (acc * acc).mean(dim=-1, keepdim=True)
        inv = torch.rsqrt(sq_m.to(torch.float32) + 1e-5)
        if recipe.fast_math_sfu:
            inv = inv * (1.0 + (torch.rand(inv.shape, generator=g) * 2.0 - 1.0) * (2.0 * 2.0**-24))
        y_c = acc.to(torch.float32) * inv

    y_c = _fake_quant_tensor_torch(y_c, recipe.act_dtype, block_size=recipe.block_size, scale_dtype=recipe.scale_dtype)
    return _compute_empirical_metrics_torch(y_ref, y_c)


# ---------------------------------------------------------------------------
# 5. Single-Operator Error-Speedup Pareto Analyzer
# ---------------------------------------------------------------------------


def _select_recipes_for_family(
    op_family: str,
    *,
    include_sparse: bool = True,
    include_low_rank: bool = True,
    include_winograd: bool = True,
    kernel_size: int = 3,
) -> list[AccuracyRecipe]:
    fam = op_family.strip().lower()
    if fam == "attention":
        return list(_ATTENTION_RECIPES)
    if fam in ("reduction", "rmsnorm", "layernorm", "softmax"):
        return list(_REDUCTION_RECIPES)
    recipes = list(_GEMM_RECIPES)
    if not include_sparse:
        recipes = [r for r in recipes if not r.sparse_24]
    if not include_low_rank:
        recipes = [r for r in recipes if r.approx_alg != "low_rank_svd"]
    if fam == "conv2d" and include_winograd and int(kernel_size) == 3:
        recipes = [r for r in recipes if r.approx_alg != "low_rank_svd"] + list(_CONV_EXTRA_RECIPES)
    return recipes


def _extract_pareto_frontier(points: Sequence[dict[str, Any]], err_key: str) -> list[dict[str, Any]]:
    """Return 2D non-dominated frontier minimizing `(error, t_total_us)` sorted by ascending error."""
    safe = [p for p in points if (not p["overflow_risk"]) and p.get(err_key) is not None]
    safe.sort(key=lambda p: (float(p[err_key]), float(p["t_total_us"])))
    frontier: list[dict[str, Any]] = []
    best_lat = math.inf
    for p in safe:
        lat = float(p["t_total_us"])
        if lat < best_lat - 1e-9:
            frontier.append(p)
            best_lat = lat
    return frontier


def analyze_operator_pareto(
    op_family: str,
    gpu: str | GPU = "h100",
    *,
    input_bound: float = 6.0,
    outlier_ratio: float = 3.5,
    condition_number: float = 10.0,
    error_budgets: Sequence[float] | None = None,
    max_rel_error: float | None = None,
    min_sqnr_db: float | None = None,
    error_mode: str = "typical_rms",  # "typical_rms" | "worst_case" | "empirical_rms"
    verify_cpu: bool = False,
    sparsity_calibrated: bool = False,
    include_sparse: bool = True,
    include_low_rank: bool = True,
    include_winograd: bool = True,
    seed: int = 0,
    **shape_kwargs: Any,
) -> dict[str, Any]:
    """Compute the full Error-Speedup Pareto frontier for a single operator on a target GPU.

    Returns safe recipes, cliff-rejected recipes, the non-dominated Pareto frontier,
    and optimal recipe recommendations per error budget (ready to feed into `op_autoopt`).
    """
    if not isinstance(op_family, str):
        raise ValueError(f"op_family must be a string in {PARETO_OP_FAMILIES}, got {type(op_family).__name__}: {op_family!r}")
    fam = op_family.strip().lower()
    if fam not in PARETO_OP_FAMILIES:
        raise ValueError(f"op_family must be one of {PARETO_OP_FAMILIES}, got {op_family!r}")
    dev = _resolve_gpu(gpu)
    in_bnd = _strict_float(input_bound, "input_bound", min_val=0.0, exclusive_min=True)
    out_r = _strict_float(outlier_ratio, "outlier_ratio", min_val=1.0)
    cond = _strict_float(condition_number, "condition_number", min_val=1.0)
    _strict_bool(verify_cpu, "verify_cpu")
    _strict_bool(sparsity_calibrated, "sparsity_calibrated")
    _strict_bool(include_sparse, "include_sparse")
    _strict_bool(include_low_rank, "include_low_rank")
    _strict_bool(include_winograd, "include_winograd")
    seed_i = _strict_int(seed, "seed", min_val=0, max_val=(2**63 - 1))
    if not isinstance(error_mode, str):
        raise ValueError(f"error_mode must be a string, got {type(error_mode).__name__}: {error_mode!r}")
    mode = error_mode.strip().lower()
    if mode not in ("typical_rms", "worst_case", "empirical_rms"):
        raise ValueError(f"error_mode must be 'typical_rms', 'worst_case', or 'empirical_rms', got {error_mode!r}")
    if mode == "empirical_rms":
        verify_cpu = True

    budgets, query_budget = _validate_budgets(
        error_budgets,
        max_rel_error,
        min_sqnr_db,
        default_budgets=DEFAULT_ERROR_BUDGETS,
    )
    spec, red_len, head_dim, kernel_sz = _normalize_operator_spec(fam, shape_kwargs)

    recipes = _select_recipes_for_family(
        fam,
        include_sparse=include_sparse,
        include_low_rank=include_low_rank,
        include_winograd=include_winograd and (int(spec.get("groups", 1)) == 1),
        kernel_size=kernel_sz,
    )

    evaluated: list[dict[str, Any]] = []
    for rec in recipes:
        err = _evaluate_recipe_error_analytical(
            rec,
            fam,
            reduction_len=red_len,
            input_bound=in_bnd,
            outlier_ratio=out_r,
            condition_number=cond,
            sparsity_calibrated=sparsity_calibrated,
            head_dim=head_dim,
        )
        lat = _evaluate_recipe_latency(rec, fam, dev, spec)
        emp = (
            _simulate_operator_cpu(rec, fam, spec, input_bound=in_bnd, outlier_ratio=out_r, seed=seed_i)
            if verify_cpu
            else None
        )
        ovf = bool(err["overflow_risk"]) or bool(emp and emp.get("overflow_detected"))
        reasons = list(err["cliff_reasons"])
        if emp and emp.get("overflow_detected") and not err["overflow_risk"]:
            reasons.append("CPU_EMPIRICAL_NAN_OR_INF")

        active_err: float | None
        if ovf:
            active_err = None
        elif mode == "worst_case":
            active_err = err["worst_case_rel_err"]
        elif mode == "empirical_rms" and emp is not None:
            active_err = emp["rms_rel_err"]
        else:
            active_err = err["typical_rms_rel_err"]

        evaluated.append(
            {
                "recipe_id": rec.recipe_id,
                "label": rec.label,
                "category": rec.category,
                "weight_dtype": rec.weight_dtype,
                "act_dtype": rec.act_dtype,
                "accum_dtype": rec.accum_dtype,
                "compute_dtype": rec.compute_dtype,
                "block_size": rec.block_size,
                "sparse_24": rec.sparse_24,
                "fast_math_sfu": rec.fast_math_sfu,
                "approx_alg": rec.approx_alg,
                "hadamard_rotation": rec.hadamard_rotation,
                "hw_native": lat["hw_native"],
                "t_total_us": lat["t_total_us"],
                "t_compute_us": lat["t_compute_us"],
                "t_memory_us": lat["t_memory_us"],
                "t_sfu_us": lat["t_sfu_us"],
                "t_serial_us": lat["t_serial_us"],
                "binding": lat["binding"],
                "w_gflop": lat["w_gflop"],
                "q_mb": lat["q_mb"],
                "overflow_risk": ovf,
                "cliff_reasons": reasons,
                "typical_rms_rel_err": err["typical_rms_rel_err"],
                "worst_case_rel_err": err["worst_case_rel_err"],
                "est_sqnr_db": err["est_sqnr_db"],
                "empirical_cpu": emp,
                "active_error": active_err,
                "active_sqnr_db": _sqnr_db_from_rel_err(active_err),
                "notes": rec.notes,
                "autoopt_override": rec.to_autoopt_override(
                    tol_rtol=max(1e-5, float(active_err) * 2.5) if active_err is not None else None,
                    tol_atol=max(1e-5, float(active_err) * in_bnd * 2.5) if active_err is not None else None,
                ),
            }
        )

    fp32_pt = next((p for p in evaluated if p["recipe_id"].startswith("fp32")), evaluated[0])
    bf16_pt = next((p for p in evaluated if p["recipe_id"].startswith("bf16")), fp32_pt)
    fp32_us = max(float(fp32_pt["t_total_us"]), 1e-12)
    bf16_us = max(float(bf16_pt["t_total_us"]), 1e-12)
    for p in evaluated:
        t_u = max(float(p["t_total_us"]), 1e-12)
        p["speedup_vs_fp32_x"] = round(fp32_us / t_u, 4)
        p["speedup_vs_bf16_x"] = round(bf16_us / t_u, 4)

    frontier = _extract_pareto_frontier(evaluated, "active_error")
    frontier_ids = {p["recipe_id"] for p in frontier}
    for p in evaluated:
        p["on_pareto_frontier"] = p["recipe_id"] in frontier_ids

    cliff_rejected = [p for p in evaluated if p["overflow_risk"]]

    def _pick_for_budget(eps: float) -> dict[str, Any]:
        feasible = [
            p for p in evaluated
            if (not p["overflow_risk"]) and p["active_error"] is not None and float(p["active_error"]) <= eps
        ]
        if not feasible:
            return {
                "max_rel_error": eps,
                "min_sqnr_db": _sqnr_db_from_rel_err(eps),
                "feasible": False,
                "recommended_recipe_id": None,
                "label": None,
                "t_total_us": None,
                "speedup_vs_fp32_x": None,
                "speedup_vs_bf16_x": None,
                "active_error": None,
                "binding": None,
                "autoopt_override": None,
            }
        best = min(feasible, key=lambda p: (float(p["t_total_us"]), float(p["active_error"])))
        return {
            "max_rel_error": eps,
            "min_sqnr_db": _sqnr_db_from_rel_err(eps),
            "feasible": True,
            "recommended_recipe_id": best["recipe_id"],
            "label": best["label"],
            "t_total_us": best["t_total_us"],
            "speedup_vs_fp32_x": best["speedup_vs_fp32_x"],
            "speedup_vs_bf16_x": best["speedup_vs_bf16_x"],
            "active_error": best["active_error"],
            "worst_case_rel_err": best["worst_case_rel_err"],
            "est_sqnr_db": best["est_sqnr_db"],
            "binding": best["binding"],
            "hw_native": best["hw_native"],
            "autoopt_override": best["autoopt_override"],
        }

    regime_table = [_pick_for_budget(b) for b in budgets]
    requested = _pick_for_budget(query_budget) if query_budget is not None else None

    return _sanitize_json({
        "kind": "operator_accuracy_pareto",
        "op_family": fam,
        "device": dev.name,
        "arch": dev.arch,
        "error_mode": mode,
        "provenance": "MEASURED_CPU_REF+DERIVED_CLIFF" if verify_cpu else "DERIVED_STATISTICAL+DERIVED_CLIFF",
        "input_bound": in_bnd,
        "outlier_ratio": out_r,
        "reduction_len": red_len,
        "spec": spec,
        "fp32_baseline_us": round(fp32_us, 4),
        "bf16_baseline_us": round(bf16_us, 4),
        "n_recipes_evaluated": len(evaluated),
        "n_pareto_points": len(frontier),
        "n_cliff_rejected": len(cliff_rejected),
        "pareto_frontier": frontier,
        "cliff_rejected": cliff_rejected,
        "regime_recommendations": regime_table,
        "requested_budget": requested,
        "all_recipes": evaluated,
    })


# ---------------------------------------------------------------------------
# 6. Whole-Model Per-Layer Mixed-Precision Knapsack Solver (CPU Ref Verified)
# ---------------------------------------------------------------------------

_LAYER_MIXED_RECIPES: tuple[AccuracyRecipe, ...] = (
    AccuracyRecipe("fp32", "FP32", "baseline", "fp32", "fp32", "fp32", "fp32", 4.0, 4.0, 4.0),
    AccuracyRecipe("tf32", "TF32", "lossless_or_near", "tf32", "tf32", "fp32", "tf32", 4.0, 4.0, 4.0),
    AccuracyRecipe("fp16_fp32acc", "FP16(FP32-acc)", "lossless_or_near", "fp16", "fp16", "fp32", "fp16", 2.0, 2.0, 2.0),
    AccuracyRecipe("bf16_fp32acc", "BF16(FP32-acc)", "low_precision", "bf16", "bf16", "fp32", "bf16", 2.0, 2.0, 2.0),
    AccuracyRecipe("fp16_fp16acc", "FP16(FP16-acc)", "low_precision", "fp16", "fp16", "fp16", "fp16_accum", 2.0, 2.0, 2.0),
    AccuracyRecipe("w8a16_g128", "W8A16(g128)", "low_precision", "int8", "bf16", "fp32", "w8a16", 1.015625, 2.0, 2.0, block_size=128, scale_dtype="fp16", quant_overhead_ratio=0.02),
    AccuracyRecipe("fp8_e4m3_block128", "FP8(1x128)", "micro_scaled", "fp8_e4m3", "fp8_e4m3", "fp32", "fp8_block", 1.03125, 1.03125, 2.0, block_size=128, scale_dtype="fp32", quant_overhead_ratio=0.03),
    AccuracyRecipe("w4a16_g128", "W4A16(g128)", "low_precision", "int4", "bf16", "fp32", "w4a16", 0.515625, 2.0, 2.0, block_size=128, scale_dtype="fp16", quant_overhead_ratio=0.04),
    AccuracyRecipe("w4a8_g128", "W4A8(g128)", "micro_scaled", "int4", "fp8_e4m3", "fp32", "w4a8", 0.515625, 1.03125, 2.0, block_size=128, scale_dtype="fp16", quant_overhead_ratio=0.05),
    AccuracyRecipe("nvfp4_b16", "NVFP4(b16)", "micro_scaled", "fp4", "fp4", "fp32", "nvfp4", 0.5625, 0.5625, 2.0, block_size=16, scale_dtype="e4m3", quant_overhead_ratio=0.04),
)


def _solve_mckp_dp(
    layer_options: Sequence[Sequence[dict[str, Any]]],
    budget: float,
    *,
    buckets: int = 320,
) -> list[int] | None:
    """Exact discretized Multiple-Choice Knapsack DP minimizing sum_i T_i s.t. sum_i err_i <= budget.

    Uses conservative ceiling discretization of weighted errors so any DP solution is
    guaranteed to satisfy `sum_i err_i <= budget` (zero silent budget violations).
    """
    n = len(layer_options)
    if n == 0:
        return []
    if budget <= 0.0:
        return None

    # Fast check: minimum possible error sum
    min_err_sum = sum(min(float(o["weighted_err"]) for o in opts) for opts in layer_options)
    if min_err_sum > budget * (1.0 + 1e-12):
        return None

    b_max = max(32, int(buckets))
    # Map each option's error into integer bucket cost in [0, b_max] via ceiling so true sum <= budget
    scale = float(b_max) / float(budget)
    # dp[b] = (min_latency_us, exact_err_sum, choice_index_list)
    dp: dict[int, tuple[float, float, list[int]]] = {0: (0.0, 0.0, [])}

    for opts in layer_options:
        new_dp: dict[int, tuple[float, float, list[int]]] = {}
        for used_b, (cur_t, cur_e, cur_path) in dp.items():
            for idx, o in enumerate(opts):
                oe = float(o["weighted_err"])
                ot = float(o["t_total_us"])
                ne = cur_e + oe
                if ne > budget * (1.0 + 1e-12):
                    continue
                add_b = 0 if oe <= 0.0 else min(b_max, int(math.ceil(oe * scale - 1e-12)))
                nb = used_b + add_b
                if nb > b_max:
                    # Allow if exact sum `ne <= budget` despite rounding up intermediate buckets
                    nb = b_max
                nt = cur_t + ot
                prev = new_dp.get(nb)
                if prev is None or nt < prev[0] - 1e-12 or (abs(nt - prev[0]) <= 1e-12 and ne < prev[1]):
                    new_dp[nb] = (nt, ne, cur_path + [idx])
        if not new_dp:
            return None
        # Prune dominated buckets: keep strictly decreasing latency as bucket increases
        pruned: dict[int, tuple[float, float, list[int]]] = {}
        best_t = math.inf
        for bk in sorted(new_dp):
            cand = new_dp[bk]
            if cand[0] < best_t - 1e-12:
                pruned[bk] = cand
                best_t = cand[0]
        dp = pruned

    best_sol = min(dp.values(), key=lambda x: (x[0], x[1]))
    return best_sol[2]


def _run_module_with_layer_recipes_cpu(
    model: Any,
    sample_input: Any,
    layer_recipe_map: Mapping[str, AccuracyRecipe],
) -> Any:
    """Execute `model(sample_input)` on CPU with temporary fake-quant hooks (never mutates model weights)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    handles: list[Any] = []
    name_to_mod = dict(model.named_modules())

    def _make_hook(rec: AccuracyRecipe):
        def _hook(mod: Any, inputs: tuple[Any, ...], output: Any) -> Any:
            if not inputs or not torch.is_tensor(inputs[0]):
                return output
            x = inputs[0].detach().to(torch.float32)
            xq = _fake_quant_tensor_torch(
                x,
                rec.act_dtype,
                block_size=rec.block_size,
                scale_dtype=rec.scale_dtype,
                hadamard_rotation=rec.hadamard_rotation,
            )
            if isinstance(mod, nn.Linear):
                w = mod.weight.detach().to(torch.float32)
                if rec.sparse_24:
                    w = _apply_sparse_24_torch(w)
                wq = _fake_quant_tensor_torch(
                    w,
                    rec.weight_dtype,
                    block_size=rec.block_size,
                    scale_dtype=rec.scale_dtype,
                    hadamard_rotation=rec.hadamard_rotation,
                )
                if rec.accum_dtype == "fp16":
                    y = _matmul_fp16_accum_torch(xq, wq.T)
                else:
                    y = F.linear(xq, wq, None)
                if mod.bias is not None:
                    y = y + mod.bias.detach().to(torch.float32)
                return y.to(dtype=output.dtype) if torch.is_tensor(output) else y
            if isinstance(mod, nn.Conv2d):
                w = mod.weight.detach().to(torch.float32)
                if rec.sparse_24:
                    w = _apply_sparse_24_torch(w)
                wq = _fake_quant_tensor_torch(
                    w,
                    rec.weight_dtype,
                    block_size=rec.block_size,
                    scale_dtype=rec.scale_dtype,
                    hadamard_rotation=rec.hadamard_rotation,
                )
                b = mod.bias.detach().to(torch.float32) if mod.bias is not None else None
                y = F.conv2d(xq, wq, b, stride=mod.stride, padding=mod.padding, dilation=mod.dilation, groups=mod.groups)
                if rec.accum_dtype == "fp16":
                    y = y.to(torch.float16).to(torch.float32)
                return y.to(dtype=output.dtype) if torch.is_tensor(output) else y
            return output

        return _hook

    try:
        for lname, rec in layer_recipe_map.items():
            if rec.recipe_id == "fp32":
                continue
            mod = name_to_mod.get(lname)
            if mod is not None:
                handles.append(mod.register_forward_hook(_make_hook(rec)))
        with torch.no_grad():
            if isinstance(sample_input, tuple):
                return model(*sample_input)
            return model(sample_input)
    finally:
        for h in handles:
            h.remove()


def _extract_primary_tensor(out: Any) -> Any:
    import torch

    if torch.is_tensor(out):
        return out
    if isinstance(out, (tuple, list)):
        for item in out:
            if torch.is_tensor(item):
                return item
    if isinstance(out, Mapping):
        for item in out.values():
            if torch.is_tensor(item):
                return item
    raise ValueError(f"Model forward output contains no Tensor (got {type(out).__name__})")


def _materialize_sample_input_cpu(sample_input: Any, seed: int) -> Any:
    """Accept a Tensor, tuple of Tensors, shape tuple of ints, or tuple of shape tuples on CPU."""
    import torch

    if torch.is_tensor(sample_input):
        return sample_input
    if isinstance(sample_input, (tuple, list)) and len(sample_input) > 0:
        if all(not isinstance(d, bool) and isinstance(d, int) for d in sample_input):
            dims = tuple(_strict_int(d, "sample_input_dim", min_val=1) for d in sample_input)
            g_in = torch.Generator(device="cpu")
            g_in.manual_seed(int(seed))
            return torch.randn(dims, generator=g_in, dtype=torch.float32)
        if all(isinstance(item, (tuple, list)) and len(item) > 0 and all(not isinstance(d, bool) and isinstance(d, int) for d in item) for item in sample_input):
            g_in = torch.Generator(device="cpu")
            g_in.manual_seed(int(seed))
            return tuple(
                torch.randn(tuple(_strict_int(d, "sample_input_dim", min_val=1) for d in item), generator=g_in, dtype=torch.float32)
                for item in sample_input
            )
    return sample_input


def solve_mixed_precision_pareto(
    model: Any,
    sample_input: Any,
    gpu: str | GPU = "h100",
    *,
    error_budgets: Sequence[float] | None = None,
    max_rel_error: float | None = None,
    min_sqnr_db: float | None = None,
    verify_end_to_end_cpu: bool = True,
    auto_tighten: bool = True,
    include_cast_boundary_cost: bool = True,
    seed: int = 0,
) -> dict[str, Any]:
    """Solve per-layer mixed-precision MCKP against uniform precision on a PyTorch `nn.Module` (0 GPU).

    1. Runs one CPU FP32 reference forward pass capturing per-layer activations, dynamic range,
       outlier ratio, shapes, call counts (for weight-tied / multi-call layers), and baseline latency.
    2. Measures empirical per-layer sensitivity `s_i = ||dY_out|| / ||dY_i||` and actual
       per-layer recipe error `e_i(p)` on CPU against FP32 reference.
    3. Solves Multiple-Choice Knapsack (`min sum_i T_i(p_i) s.t. sum_i s_i * e_i(p_i) <= eps`)
       excluding any layer-recipe with overflow risk.
    4. Optionally verifies the composed mixed-precision model end-to-end on CPU and tightens
       any super-additive layer coupling until `measured_rms_rel_err <= eps`.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    dev = _resolve_gpu(gpu)
    _strict_bool(verify_end_to_end_cpu, "verify_end_to_end_cpu")
    _strict_bool(auto_tighten, "auto_tighten")
    _strict_bool(include_cast_boundary_cost, "include_cast_boundary_cost")
    seed_i = _strict_int(seed, "seed", min_val=0, max_val=(2**63 - 1))

    budgets, req_budget = _validate_budgets(
        error_budgets,
        max_rel_error,
        min_sqnr_db,
        default_budgets=(1e-3, 5e-3, 1e-2, 3e-2, 5e-2),
    )
    sample_input = _materialize_sample_input_cpu(sample_input, seed_i)

    # Step 1: Capture leaf Linear / Conv2d layers during FP32 reference forward (including multi-call / weight-tied counts)
    captured: list[dict[str, Any]] = []
    by_name: dict[str, dict[str, Any]] = {}
    handles: list[Any] = []

    def _cap_hook(lname: str):
        def _fn(mod: Any, inputs: tuple[Any, ...], output: Any) -> Any:
            if not inputs or not torch.is_tensor(inputs[0]) or not torch.is_tensor(output):
                return
            x = inputs[0].detach().to(torch.float32)
            y = output.detach().to(torch.float32)
            x64 = x.to(torch.float64).reshape(-1)
            max_x = float(x64.abs().max().item()) if x64.numel() else 0.0
            rms_x = float(torch.linalg.vector_norm(x64).item()) / math.sqrt(float(max(x64.numel(), 1))) if x64.numel() else 1e-12
            if not math.isfinite(max_x):
                max_x = 1e38
            outlier_r = max(1.0, max_x / max(rms_x, 1e-12)) if math.isfinite(rms_x) else 1.0
            if isinstance(mod, nn.Linear):
                m_rows = max(1, x.numel() // max(1, int(mod.in_features)))
                l_spec = {"m": m_rows, "n": int(mod.out_features), "k": int(mod.in_features), "batch": 1}
                kind = "gemm"
                red_len = int(mod.in_features)
            else:
                # Conv2d
                n_b, c_in, _, _ = x.shape
                _, c_out, h_out, w_out = y.shape
                kh = int(mod.kernel_size[0]) if isinstance(mod.kernel_size, tuple) else int(mod.kernel_size)
                grp = max(1, int(mod.groups))
                l_spec = {
                    "batch": int(n_b),
                    "c_in": int(c_in),
                    "c_out": int(c_out),
                    "h": int(h_out),
                    "w": int(w_out),
                    "kernel_size": kh,
                    "groups": grp,
                }
                kind = "conv2d"
                red_len = max(1, int(c_in) // grp) * kh * kh

            existing = by_name.get(lname)
            if existing is not None:
                existing["call_count"] += 1
                existing["call_specs"].append(l_spec)
                existing["out_elems"] += int(y.numel())
                existing["outlier_ratio"] = round(max(existing["outlier_ratio"], outlier_r), 3)
                if max_x > existing["input_bound"]:
                    existing["input_bound"] = max(max_x, 1e-6)
                    existing["x_ref"] = x
                    existing["y_ref"] = y
                return

            entry = {
                "name": lname,
                "module": mod,
                "kind": kind,
                "spec": l_spec,
                "call_count": 1,
                "call_specs": [l_spec],
                "reduction_len": red_len,
                "x_ref": x,
                "y_ref": y,
                "input_bound": max(max_x, 1e-6),
                "outlier_ratio": round(outlier_r, 3),
                "out_elems": int(y.numel()),
            }
            by_name[lname] = entry
            captured.append(entry)

        return _fn

    was_training = bool(getattr(model, "training", False))
    model.eval()
    try:
        try:
            for lname, mod in model.named_modules():
                if isinstance(mod, (nn.Linear, nn.Conv2d)):
                    handles.append(mod.register_forward_hook(_cap_hook(lname)))
            with torch.no_grad():
                y_ref_raw = model(*sample_input) if isinstance(sample_input, tuple) else model(sample_input)
            y_ref = _extract_primary_tensor(y_ref_raw).detach().to(torch.float32)
        finally:
            for h in handles:
                h.remove()

        if not captured:
            raise ValueError("No executed nn.Linear or nn.Conv2d layers found during model forward pass")

        ref_norm = max(float(torch.linalg.vector_norm(y_ref.to(torch.float64).reshape(-1)).item()), 1e-12)
        g_rng = torch.Generator(device="cpu")
        g_rng.manual_seed(seed_i)

        # Step 2: Measure per-layer output sensitivity s_i = ||dY_out||_2 / (||Y_out||_2 * delta_rel)
        # Note: hook fires on every call of weight-tied / multi-call modules, capturing compounded sensitivity.
        sensitivities: list[float] = []
        for layer in captured:
            mod = layer["module"]
            y_l = layer["y_ref"]
            y_l_norm = float(torch.linalg.vector_norm(y_l.to(torch.float64).reshape(-1)).item())
            noise = torch.randn(y_l.shape, generator=g_rng, dtype=torch.float32)
            n_norm = max(float(torch.linalg.vector_norm(noise.to(torch.float64).reshape(-1)).item()), 1e-12)
            delta_rel = 0.01
            pert = noise * ((y_l_norm * delta_rel) / n_norm) if math.isfinite(y_l_norm) else torch.zeros_like(noise)

            def _pert_hook(_m: Any, _inp: Any, out: Any) -> Any:
                if not torch.is_tensor(out):
                    return out
                if out.shape == pert.shape:
                    return out + pert.to(dtype=out.dtype)
                out_f = out.detach().to(torch.float64)
                o_norm = float(torch.linalg.vector_norm(out_f.reshape(-1)).item())
                if not math.isfinite(o_norm) or o_norm <= 0.0:
                    return out
                n_loc = torch.randn(out.shape, generator=g_rng, dtype=torch.float32)
                nl_norm = max(float(torch.linalg.vector_norm(n_loc.to(torch.float64).reshape(-1)).item()), 1e-12)
                p_loc = n_loc * ((o_norm * delta_rel) / nl_norm)
                return out + p_loc.to(dtype=out.dtype)

            h_p = mod.register_forward_hook(_pert_hook)
            try:
                with torch.no_grad():
                    y_p_raw = model(*sample_input) if isinstance(sample_input, tuple) else model(sample_input)
                y_p = _extract_primary_tensor(y_p_raw).detach().to(torch.float32)
            finally:
                h_p.remove()
            if not bool(torch.isfinite(y_p).all().item()) or not math.isfinite(ref_norm):
                s_i = 1e9
            else:
                dy = float(torch.linalg.vector_norm((y_p.to(torch.float64) - y_ref.to(torch.float64)).reshape(-1)).item()) / ref_norm
                s_i = 1e9 if not math.isfinite(dy) else min(1e9, max(1e-4, dy / delta_rel))
            sensitivities.append(s_i)
            layer["sensitivity"] = round(s_i, 4)

        # Step 3: Evaluate every candidate recipe on each layer (actual CPU fake-quant error + call_count-scaled GPU latency)
        recipe_by_id = {r.recipe_id: r for r in _LAYER_MIXED_RECIPES}
        layer_options: list[list[dict[str, Any]]] = []
        layer_summaries: list[dict[str, Any]] = []

        for idx_l, layer in enumerate(captured):
            mod = layer["module"]
            x_l = layer["x_ref"]
            y_l = layer["y_ref"]
            s_i = sensitivities[idx_l]
            call_count = int(layer["call_count"])
            call_specs = layer["call_specs"]
            uniform_call_shape = call_count == 1 or all(sp == call_specs[0] for sp in call_specs[1:])
            opts: list[dict[str, Any]] = []
            for rec in _LAYER_MIXED_RECIPES:
                an_err = _evaluate_recipe_error_analytical(
                    rec,
                    layer["kind"],
                    reduction_len=layer["reduction_len"],
                    input_bound=layer["input_bound"],
                    outlier_ratio=layer["outlier_ratio"],
                )
                if uniform_call_shape:
                    lat = _evaluate_recipe_latency(rec, layer["kind"], dev, layer["spec"])
                    t_layer_us = float(lat["t_total_us"]) * float(call_count)
                    binding = lat["binding"]
                else:
                    lats = [_evaluate_recipe_latency(rec, layer["kind"], dev, sp) for sp in call_specs]
                    t_layer_us = sum(float(lt["t_total_us"]) for lt in lats)
                    binding = max(lats, key=lambda lt: float(lt["t_total_us"]))["binding"]
                # Actual CPU fake-quant forward of this single layer
                xq = _fake_quant_tensor_torch(x_l, rec.act_dtype, block_size=rec.block_size, scale_dtype=rec.scale_dtype)
                w = mod.weight.detach().to(torch.float32)
                wq = _fake_quant_tensor_torch(w, rec.weight_dtype, block_size=rec.block_size, scale_dtype=rec.scale_dtype)
                if isinstance(mod, nn.Linear):
                    y_c = _matmul_fp16_accum_torch(xq, wq.T) if rec.accum_dtype == "fp16" else F.linear(xq, wq, None)
                    if mod.bias is not None:
                        y_c = y_c + mod.bias.detach().to(torch.float32)
                else:
                    b_t = mod.bias.detach().to(torch.float32) if mod.bias is not None else None
                    y_c = F.conv2d(xq, wq, b_t, stride=mod.stride, padding=mod.padding, dilation=mod.dilation, groups=mod.groups)
                    if rec.accum_dtype == "fp16":
                        y_c = y_c.to(torch.float16).to(torch.float32)
                emp = _compute_empirical_metrics_torch(y_l, y_c)
                emp_rms = emp.get("rms_rel_err")
                ovf = (
                    bool(an_err["overflow_risk"])
                    or bool(emp["overflow_detected"])
                    or emp_rms is None
                    or not math.isfinite(float(emp_rms))
                )
                if ovf:
                    continue
                layer_rms = float(emp_rms)
                opts.append(
                    {
                        "recipe_id": rec.recipe_id,
                        "label": rec.label,
                        "t_total_us": t_layer_us,
                        "binding": binding,
                        "layer_rms_rel_err": layer_rms,
                        "weighted_err": s_i * layer_rms,
                        "sqnr_db": emp["sqnr_db"],
                        "act_bytes": rec.act_bytes,
                    }
                )
            if not opts:
                raise ValueError(f"All precision recipes overflowed on layer {layer['name']!r}")
            # Sort options by ascending weighted_err (index 0 = most accurate, typically FP32)
            opts.sort(key=lambda o: (o["weighted_err"], o["t_total_us"]))
            layer_options.append(opts)
            layer_summaries.append(
                {
                    "layer": layer["name"],
                    "kind": layer["kind"],
                    "shape_spec": layer["spec"],
                    "call_count": call_count,
                    "input_bound": round(layer["input_bound"], 4),
                    "outlier_ratio": layer["outlier_ratio"],
                    "sensitivity": layer["sensitivity"],
                    "fp32_us": round(
                        next((o["t_total_us"] for o in opts if o["recipe_id"] == "fp32"), opts[0]["t_total_us"]),
                        4,
                    ),
                    "n_safe_recipes": len(opts),
                }
            )

        def _cast_boundary_us(chosen_opts: Sequence[dict[str, Any]]) -> float:
            if not include_cast_boundary_cost or len(chosen_opts) < 2:
                return 0.0
            extra_us = 0.0
            for i in range(len(chosen_opts) - 1):
                if chosen_opts[i]["recipe_id"] != chosen_opts[i + 1]["recipe_id"]:
                    # Fused epilogue cast/quant cost modeled as 15% of activation byte traffic at HBM BW (or minimal register tax)
                    act_b = float(captured[i]["out_elems"]) * max(float(chosen_opts[i]["act_bytes"]), float(chosen_opts[i + 1]["act_bytes"]))
                    extra_us += (0.15 * act_b / max(dev.BW, 1.0)) * 1e6
            return extra_us

        fp32_total_us = sum(ls["fp32_us"] for ls in layer_summaries)

        # Step 4: Evaluate Uniform-Precision Baselines (same recipe on every layer)
        uniform_results: list[dict[str, Any]] = []
        for rec in _LAYER_MIXED_RECIPES:
            rid = rec.recipe_id
            per_l = [next((o for o in opts if o["recipe_id"] == rid), None) for opts in layer_options]
            if any(o is None for o in per_l):
                continue
            t_u = sum(float(o["t_total_us"]) for o in per_l if o is not None)
            est_e = sum(float(o["weighted_err"]) for o in per_l if o is not None)
            emp_e2e: dict[str, Any] | None = None
            if verify_end_to_end_cpu:
                rmap = {captured[i]["name"]: rec for i in range(len(captured))}
                y_u = _extract_primary_tensor(_run_module_with_layer_recipes_cpu(model, sample_input, rmap))
                emp_e2e = _compute_empirical_metrics_torch(y_ref, y_u)
                u_rms = emp_e2e.get("rms_rel_err")
                if emp_e2e.get("overflow_detected") or u_rms is None or not math.isfinite(float(u_rms)):
                    continue
            eff_e = float(emp_e2e["rms_rel_err"]) if emp_e2e is not None else est_e
            uniform_results.append(
                {
                    "recipe_id": rid,
                    "label": rec.label,
                    "t_total_us": round(t_u, 4),
                    "speedup_vs_fp32_x": round(fp32_total_us / max(t_u, 1e-12), 4),
                    "predicted_err": float(f"{est_e:.6g}"),
                    "measured_e2e_rms_rel_err": emp_e2e["rms_rel_err"] if emp_e2e else None,
                    "measured_e2e_sqnr_db": emp_e2e["sqnr_db"] if emp_e2e else None,
                    "effective_err": float(f"{eff_e:.6g}"),
                }
            )

        # Step 5: Solve Mixed-Precision MCKP for each budget + CPU E2E verification & auto-tightening
        mixed_solutions: list[dict[str, Any]] = []
        for eps in budgets:
            # Best feasible uniform recipe at this budget
            feas_u = [u for u in uniform_results if float(u["effective_err"]) <= eps]
            best_u = min(feas_u, key=lambda u: float(u["t_total_us"])) if feas_u else None

            choice_idx = _solve_mckp_dp(layer_options, eps)
            if choice_idx is None:
                if best_u is not None:
                    u_rid = best_u["recipe_id"]
                    choice_idx = [
                        next(k for k, o in enumerate(layer_options[i]) if o["recipe_id"] == u_rid)
                        for i in range(len(captured))
                    ]
                else:
                    mixed_solutions.append(
                        {
                            "max_rel_error": eps,
                            "min_sqnr_db": _sqnr_db_from_rel_err(eps),
                            "feasible": False,
                            "t_total_us": None,
                            "speedup_vs_fp32_x": None,
                            "best_uniform_recipe_id": None,
                            "best_uniform_us": None,
                            "mixed_vs_uniform_speedup_x": None,
                            "layer_assignments": [],
                        }
                    )
                    continue

            tighten_steps = 0
            e2e_metrics: dict[str, Any] | None = None
            if verify_end_to_end_cpu:
                while True:
                    rmap = {captured[i]["name"]: recipe_by_id[layer_options[i][choice_idx[i]]["recipe_id"]] for i in range(len(captured))}
                    y_m = _extract_primary_tensor(_run_module_with_layer_recipes_cpu(model, sample_input, rmap))
                    e2e_metrics = _compute_empirical_metrics_torch(y_ref, y_m)
                    m_err = e2e_metrics.get("rms_rel_err")
                    if (
                        (not auto_tighten)
                        or (
                            (not e2e_metrics.get("overflow_detected"))
                            and m_err is not None
                            and math.isfinite(float(m_err))
                            and float(m_err) <= eps
                        )
                    ):
                        break
                    # Upgrade the layer with highest error reduction per microsecond of latency cost
                    best_upgrade: tuple[float, int, int] | None = None
                    for i in range(len(captured)):
                        ci = choice_idx[i]
                        if ci <= 0:
                            continue
                        cur_o = layer_options[i][ci]
                        for ni in range(ci - 1, -1, -1):
                            new_o = layer_options[i][ni]
                            err_drop = cur_o["weighted_err"] - new_o["weighted_err"]
                            lat_inc = max(1e-6, new_o["t_total_us"] - cur_o["t_total_us"])
                            if err_drop > 1e-12:
                                score = err_drop / lat_inc
                                if best_upgrade is None or score > best_upgrade[0]:
                                    best_upgrade = (score, i, ni)
                                break
                    if best_upgrade is None:
                        break
                    _, up_l, up_idx = best_upgrade
                    choice_idx[up_l] = up_idx
                    tighten_steps += 1

            chosen_opts = [layer_options[i][choice_idx[i]] for i in range(len(captured))]
            cast_us = _cast_boundary_us(chosen_opts)
            t_mix = sum(float(o["t_total_us"]) for o in chosen_opts) + cast_us
            pred_err = sum(float(o["weighted_err"]) for o in chosen_opts)

            # Ensure mixed solution never loses to a valid uniform baseline (monotone optimality guarantee!)
            mix_failed_e2e = verify_end_to_end_cpu and (
                e2e_metrics is None
                or bool(e2e_metrics.get("overflow_detected"))
                or e2e_metrics.get("rms_rel_err") is None
                or not math.isfinite(float(e2e_metrics["rms_rel_err"]))
                or float(e2e_metrics["rms_rel_err"]) > eps
            )
            if best_u is not None and (t_mix > float(best_u["t_total_us"]) + 1e-9 or (auto_tighten and mix_failed_e2e)):
                u_rid = best_u["recipe_id"]
                u_idx = [next(k for k, o in enumerate(layer_options[i]) if o["recipe_id"] == u_rid) for i in range(len(captured))]
                chosen_opts = [layer_options[i][u_idx[i]] for i in range(len(captured))]
                cast_us = 0.0
                t_mix = float(best_u["t_total_us"])
                pred_err = float(best_u["predicted_err"])
                if verify_end_to_end_cpu:
                    rmap = {captured[i]["name"]: recipe_by_id[u_rid] for i in range(len(captured))}
                    y_m = _extract_primary_tensor(_run_module_with_layer_recipes_cpu(model, sample_input, rmap))
                    e2e_metrics = _compute_empirical_metrics_torch(y_ref, y_m)

            verified_pass = True if not verify_end_to_end_cpu else (
                e2e_metrics is not None
                and (not e2e_metrics.get("overflow_detected"))
                and e2e_metrics.get("rms_rel_err") is not None
                and math.isfinite(float(e2e_metrics["rms_rel_err"]))
                and float(e2e_metrics["rms_rel_err"]) <= eps
            )
            mixed_solutions.append(
                {
                    "max_rel_error": eps,
                    "min_sqnr_db": _sqnr_db_from_rel_err(eps),
                    "feasible": bool(verified_pass),
                    "t_total_us": round(t_mix, 4),
                    "cast_boundary_us": round(cast_us, 4),
                    "speedup_vs_fp32_x": round(fp32_total_us / max(t_mix, 1e-12), 4),
                    "predicted_linear_err": float(f"{pred_err:.6g}"),
                    "measured_e2e_cpu": e2e_metrics,
                    "tighten_steps": tighten_steps,
                    "best_uniform_recipe_id": best_u["recipe_id"] if best_u else None,
                    "best_uniform_us": best_u["t_total_us"] if best_u else None,
                    "mixed_vs_uniform_speedup_x": round(float(best_u["t_total_us"]) / max(t_mix, 1e-12), 4) if best_u else None,
                    "layer_assignments": [
                        {
                            "layer": captured[i]["name"],
                            "recipe_id": chosen_opts[i]["recipe_id"],
                            "label": chosen_opts[i]["label"],
                            "call_count": captured[i]["call_count"],
                            "t_us": round(float(chosen_opts[i]["t_total_us"]), 4),
                            "layer_rms_rel_err": float(f"{chosen_opts[i]['layer_rms_rel_err']:.6g}"),
                            "sensitivity": captured[i]["sensitivity"],
                            "autoopt_override": recipe_by_id[chosen_opts[i]["recipe_id"]].to_autoopt_override(),
                        }
                        for i in range(len(captured))
                    ],
                }
            )
    finally:
        if was_training:
            model.train()

    req_sol = next((s for s in mixed_solutions if req_budget is not None and abs(s["max_rel_error"] - req_budget) <= 1e-15), None)
    return _sanitize_json({
        "kind": "mixed_precision_pareto",
        "device": dev.name,
        "arch": dev.arch,
        "provenance": "MEASURED_CPU_REF+ROOFLINE_MCKP",
        "n_layers": len(captured),
        "fp32_total_us": round(fp32_total_us, 4),
        "layers": layer_summaries,
        "uniform_baselines": uniform_results,
        "mixed_precision_solutions": mixed_solutions,
        "requested_budget": req_sol,
    })


def format_pareto_report(report: Mapping[str, Any]) -> str:
    """Concise human-readable table for operator or whole-model Error-Speedup Pareto results."""
    kind = str(report.get("kind", ""))
    lines: list[str] = []
    if kind == "operator_accuracy_pareto":
        lines.append(
            f"Proofline Accuracy-Speedup Pareto | op={report['op_family']} | gpu={report['device']} ({report['arch']}) | mode={report['error_mode']}"
        )
        lines.append(
            f"  Baselines: FP32={report['fp32_baseline_us']:.3f} us | BF16={report['bf16_baseline_us']:.3f} us | "
            f"Pareto={report['n_pareto_points']}/{report['n_recipes_evaluated']} | Cliffs={report['n_cliff_rejected']}"
        )
        lines.append("  Error Budget -> Optimal Recipe:")
        for r in report.get("regime_recommendations", []):
            if r["feasible"]:
                lines.append(
                    f"    eps <= {r['max_rel_error']:<7.1e} (SQNR>={r['min_sqnr_db']:>5.1f}dB) -> "
                    f"{r['label']:<26} {r['t_total_us']:>8.3f} us | {r['speedup_vs_fp32_x']:>5.2f}x vs FP32 | "
                    f"{r['speedup_vs_bf16_x']:>5.2f}x vs BF16 | err={r['active_error']:.2e} [{r['binding']}]"
                )
            else:
                lines.append(f"    eps <= {r['max_rel_error']:<7.1e} -> INFEASIBLE")
        if report.get("cliff_rejected"):
            lines.append("  Overflow / Conditioning Cliffs Blocked:")
            for c in report["cliff_rejected"][:5]:
                lines.append(f"    ! {c['label']:<26} -> {', '.join(c['cliff_reasons'])}")
        return "\n".join(lines)

    if kind == "mixed_precision_pareto":
        lines.append(
            f"Proofline Mixed-Precision Pareto | gpu={report['device']} ({report['arch']}) | layers={report['n_layers']} | FP32={report['fp32_total_us']:.3f} us"
        )
        for s in report.get("mixed_precision_solutions", []):
            if s["feasible"]:
                e2e = s.get("measured_e2e_cpu") or {}
                m_err = e2e.get("rms_rel_err")
                err_txt = f"{m_err:.2e}" if m_err is not None else f"~{s['predicted_linear_err']:.2e}"
                uni_txt = f"{s['mixed_vs_uniform_speedup_x']:.2f}x vs uniform({s['best_uniform_recipe_id']})" if s.get("mixed_vs_uniform_speedup_x") else "no uniform"
                lines.append(
                    f"  eps <= {s['max_rel_error']:<7.1e} -> {s['t_total_us']:>8.3f} us ({s['speedup_vs_fp32_x']:.2f}x vs FP32 | {uni_txt}) | e2e_err={err_txt}"
                )
            else:
                lines.append(f"  eps <= {s['max_rel_error']:<7.1e} -> INFEASIBLE")
        return "\n".join(lines)
    return str(report)
