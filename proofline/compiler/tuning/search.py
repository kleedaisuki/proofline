"""Search for op_autoopt."""

from __future__ import annotations

import dataclasses
import json
from typing import Any, Mapping

from proofline._utils import resolve_gpu as _resolve_gpu_shared
from proofline.compiler.forge.policy import TUNING
from proofline.config import effective_settings, load_config
from proofline.hardware.devices import GPU

AUTOOPT_MODES: tuple[str, ...] = ("family", "einsum", "egraph", "semiring")


_SCAFFOLD_KWARGS: frozenset[str] = frozenset(
    {
        "static_shapes",
        "m",
        "n",
        "k",
        "batch",
        "epilogue_ops",
        "num_q_heads",
        "num_kv_heads",
        "q_len",
        "kv_len",
        "head_dim",
        "causal",
        "op_kind",
        "num_rows",
        "hidden_dim",
        "recurrent_steps",
        "num_experts",
        "total_tokens",
        "top_k_experts",
        "ffn_dim",
        "skew_factor",
        "hbl_tile_hint",
    }
)


_PARETO_SHAPE_KWARGS: frozenset[str] = frozenset(
    {
        "m",
        "n",
        "k",
        "batch",
        "num_q_heads",
        "num_kv_heads",
        "q_len",
        "kv_len",
        "head_dim",
        "causal",
        "num_rows",
        "hidden_dim",
        "num_experts",
        "total_tokens",
        "top_k_experts",
        "ffn_dim",
        "c_in",
        "c_out",
        "h",
        "w",
        "kernel_size",
        "use_cuda_graph",
    }
)


_STABILITY_SUPPORTED_DTYPES: frozenset[str] = frozenset(
    {"fp32", "fp64", "bf16", "fp16", "fp8", "fp8_e4m3", "fp8_e5m2", "tf32"}
)


def _resolve_gpu(gpu: str | GPU | None) -> GPU:
    if gpu is None:
        gpu = effective_settings("autoopt")["gpu"]
    return _resolve_gpu_shared(gpu, single_only=True, caller="autoopt")


def _resolve_gpu_from_state(state: Mapping[str, Any]) -> GPU:
    gd = state.get("gpu_dict")
    if isinstance(gd, Mapping):
        valid_fields = {f.name for f in dataclasses.fields(GPU)}
        filtered = {k: v for k, v in gd.items() if k in valid_fields}
        return GPU(**filtered)
    key: str | None = state.get("gpu_spec")
    if key is None:
        key = load_config(discover=False).effective_settings("autoopt")["gpu"]
    return _resolve_gpu(key)


_GEMM: tuple[str, ...] = ("m", "n", "k", "batch")
_SHAPE_KEYS: dict[str, tuple[str, ...]] = {
    "gemm": _GEMM,
    "fused_mlp": _GEMM,
    "attention": ("batch", "num_q_heads", "num_kv_heads", "q_len", "kv_len", "head_dim"),
    "moe": ("num_experts", "total_tokens", "top_k_experts", "hidden_dim", "ffn_dim", "skew_factor"),
    "reduction": ("op_kind", "num_rows", "hidden_dim"),
    "recurrent_megakernel": ("num_rows", "hidden_dim", "recurrent_steps"),
}
_FORGE_KEYS: dict[str, str] = {
    "num_q_heads": "heads",
    "num_kv_heads": "kv_heads",
    "num_experts": "experts",
    "total_tokens": "tokens",
    "hidden_dim": "hidden",
    "ffn_dim": "ffn",
    "skew_factor": "skew",
    "num_rows": "rows",
    "recurrent_steps": "steps",
}


def _resolve_spec(spec: Mapping[str, Any], *, legacy: bool = False) -> dict[str, Any]:
    """Pin workload dimensions before pricing and saving an experiment.

    Older sessions stored only explicitly supplied dimensions; recover those
    omissions from package conventions rather than today's project settings.
    """
    resolve = load_config(discover=False).effective_settings if legacy else effective_settings
    defaults: dict[str, Any] = resolve("autoopt")
    result: dict[str, Any] = dict(spec)
    mode: str = str(result.setdefault("mode", defaults["mode"])).strip().lower()
    if mode == "family":
        family: str = str(result.setdefault("family", defaults["family"])).strip().lower()
        shape: dict[str, Any] = resolve("forge")
        for key in _SHAPE_KEYS.get(family, ()):
            result.setdefault(key, shape[_FORGE_KEYS.get(key, key)])
    elif mode == "egraph" and "expr" not in result:
        result.setdefault("preset", defaults["preset"])
    elif mode == "semiring":
        result.setdefault("kind", defaults["kind"])
    return result


_CONFIG_SIG_KEYS: tuple[str, ...] = (
    "strategy",
    "backend",
    "launch_mode",
    "max_regs_per_thread",
    "BLOCK_M",
    "BLOCK_N",
    "BLOCK_K",
    "Br",
    "Bc",
    "num_warps",
    "num_stages",
    "group_m",
    "split_k",
    "split_kv",
    "persistent",
    "warp_specialized",
    "swizzle_xor",
    "allow_tf32",
    "fp32_accum",
    "vectorize_128b",
    "coalesced_transpose",
    "fast_math_sfu",
    "quant_mode",
    "dtype",
    "recipe_id",
    "sparse_24",
    "block_size",
    "approx_alg",
    "hadamard_rotation",
    "regime",
    "expression",
    "optimal_chunk_size",
)


def _config_signature(cfg: Mapping[str, Any]) -> str:
    packed = {k: cfg[k] for k in _CONFIG_SIG_KEYS if k in cfg and cfg[k] is not None}
    return json.dumps(packed, sort_keys=True, separators=(",", ":"))


def _physical_config_signature(cfg: Mapping[str, Any]) -> str:
    packed = {k: cfg[k] for k in _CONFIG_SIG_KEYS if k != "strategy" and k in cfg and cfg[k] is not None}
    return json.dumps(packed, sort_keys=True, separators=(",", ":"))


def _step_down_reg_cliff(cur_regs: int) -> int:
    cliffs: tuple[int, ...] = TUNING["default"].register_cliffs
    for r in cliffs:
        if r < cur_regs:
            return r
    return cliffs[-1]


def _step_up_reg_cliff(cur_regs: int) -> int:
    cliffs: tuple[int, ...] = TUNING["default"].register_cliffs
    for r in reversed(cliffs):
        if r > cur_regs:
            return r
    return cliffs[0]


def _safe_stability_dtype(dtype: Any) -> str:
    s = str(dtype or "bf16").strip().lower()
    if s in _STABILITY_SUPPORTED_DTYPES:
        return s
    if s in ("fp16_accum", "fp16_acc", "fp16_fp16acc", "half_accum", "float16", "half"):
        return "fp16"
    if s in ("float32", "float"):
        return "fp32"
    if s in ("float64", "double"):
        return "fp64"
    if s in ("bfloat16",):
        return "bf16"
    if s in ("w8a16", "w4a16"):
        return "bf16"
    if s in ("fp8_block", "mxfp8", "mxfp6", "int8", "w4a8", "nvfp4", "mxfp4", "fp4", "int4"):
        return "fp8_e4m3"
    return "bf16"


def _map_family_to_pareto(fam: str, spec: Mapping[str, Any]) -> str:
    f = fam.strip().lower()
    if f == "gemm":
        return "gemm"
    if f == "fused_mlp":
        return "mlp"
    if f == "attention":
        return "attention"
    if f == "moe":
        return "moe"
    if f == "reduction":
        ok = str(spec.get("op_kind", "")).strip().lower()
        if ok == "softmax":
            return "softmax"
        if ok == "layernorm":
            return "layernorm"
        if ok in ("rmsnorm", "rmsnorm_residual_rope"):
            return "rmsnorm"
        return "reduction"
    return "reduction"
