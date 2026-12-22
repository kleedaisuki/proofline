"""Model/serving API shared by public imports and the lightweight command frontends."""

from __future__ import annotations

from proofline.serving.certificates import (
    emit_llm_trajectory_lean4_certificate,
    prove_hybrid_moe_offload_bound_z3,
    prove_llm_trajectory_z3,
    prove_moe_routing_bounds_z3,
)
from proofline.serving.dynamic import trace_dynamic_module_bounds
from proofline.serving.economics import (
    _scale_device_for_tp,
    analyze_serving_slo,
    compare_serving_economics,
)
from proofline.serving.generation import (
    _layer_param_breakdown,
    analyze_llm_generation,
    llm_quantization_sweep,
)
from proofline.serving.gguf import (
    _ggml_kv_bytes_per_elem,
    _ggml_tensor_payload_bytes,
    analyze_gguf_generation,
    inspect_gguf_header,
    scan_gguf_file,
)
from proofline.serving.headers import inspect_safetensors_header
from proofline.serving.models import (
    MODEL_PRESETS,
    LLMConfig,
    _find_cached_hf_config,
    deepseek_v3_config,
    llm_config_from_module,
    load_hf_config,
    qwen3_5_122b_a10b_config,
    qwen3_8_flash_next_config,
    resolve_llm_config,
)
from proofline.serving.quantization import (
    LLMQuantSpec,
    _coerce_quant_spec,
    quantization_formats,
)
from proofline.serving.routing import (
    MoELayerConfig,
    analyze_moe_offload_placement,
    analyze_moe_routing_bounds,
)

# Several independently versioned plan consumers import these lowering helpers.
__all__ = [
    "MODEL_PRESETS",
    "LLMConfig",
    "LLMQuantSpec",
    "MoELayerConfig",
    "_coerce_quant_spec",
    "_find_cached_hf_config",
    "_ggml_kv_bytes_per_elem",
    "_ggml_tensor_payload_bytes",
    "_layer_param_breakdown",
    "_scale_device_for_tp",
    "analyze_gguf_generation",
    "analyze_llm_generation",
    "analyze_moe_offload_placement",
    "analyze_moe_routing_bounds",
    "analyze_serving_slo",
    "compare_serving_economics",
    "deepseek_v3_config",
    "emit_llm_trajectory_lean4_certificate",
    "inspect_gguf_header",
    "inspect_safetensors_header",
    "llm_config_from_module",
    "llm_quantization_sweep",
    "load_hf_config",
    "prove_hybrid_moe_offload_bound_z3",
    "prove_llm_trajectory_z3",
    "prove_moe_routing_bounds_z3",
    "quantization_formats",
    "qwen3_5_122b_a10b_config",
    "qwen3_8_flash_next_config",
    "resolve_llm_config",
    "scan_gguf_file",
    "trace_dynamic_module_bounds",
]
