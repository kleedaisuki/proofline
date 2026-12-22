"""Proofline: Zero-GPU Roofline profiler & low-level GPU optimization planner for PyTorch."""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "2.2.0"

_EXPORTS_BY_MOD: dict[str, tuple[str, ...]] = {
    "loop_ir": (
        "parse_index_expr", "find_hbm_bottleneck_tensors", "eval_loop_ir_cpu", "format_ir",
        "free_indices", "output_index_order", "node_hash", "canonicalize_cse",
    ),
    "monoid_synth": (
        "discover_online_algorithm", "verify_monoid_z3", "solve_remat_min_cut",
        "discover_approximate_fallback", "format_monoid_report",
    ),
    "monoid_triton_emit": (
        "emit_monoid_triton_kernel", "verify_tiled_monoid_cpu", "format_monoid_emit_report",
    ),
    "accuracy_pareto": (
        "AccuracyRecipe", "PARETO_OP_FAMILIES", "analyze_operator_pareto",
        "format_pareto_report", "solve_mixed_precision_pareto",
    ),
    "advisor": ("GraphPrescription", "advise_gguf_graph", "advise_torch_graph", "diagnose", "print_graph_advice"),
    "alg_discover": (
        "EGRAPH_PRESETS", "ONLINE_MONOID_OPS", "SEMIRING_KINDS", "TensorEGraph",
        "analyze_semiring_and_recurrence", "check_algebraic_stability",
        "detect_recurrence_semiring_in_module", "discover_egraph_from_expr",
        "discover_egraph_rewrites", "discover_fx_rewrites", "format_discover_report",
        "solve_einsum_and_hbl_io", "solve_hbl_io_bound", "synthesize_einsum_kernel",
    ),
    "op_autoopt": (
        "AUTOOPT_MODES", "MultiFactorCalibrator", "OperatorOptSession", "auto_optimize_operator",
        "compile_and_extract_ptx_evidence", "emit_operator_bench_harness", "format_autoopt_report",
        "mutate_kernel_from_evidence",
    ),
    "arch_specs": (
        "ArchCapability", "allocated_regs_per_warp", "compute_littles_law_hiding",
        "compute_sm_occupancy", "get_arch_capability", "quantize_regs_per_thread",
        "recommend_async_pipeline_note",
    ),
    "autodiff_bounds": ("ComputeDAG", "OpNode", "dag_from_op", "dag_from_torch_module", "evaluate_dag_bounds"),
    "canonical": (
        "canonical_report", "canonicalize_dag", "evaluate_canonical_bounds",
        "optimize_fx_module", "trace_canonical_dag",
    ),
    "cluster_scale": (
        "CLUSTER_STORAGE_PRESETS", "CLUSTER_TOPOLOGY_PRESETS", "ClusterReliabilitySpec",
        "ClusterStorageSpec", "ClusterTopologySpec", "analyze_adaptive_depth_batching",
        "analyze_cluster_collective", "analyze_cluster_inference", "analyze_cluster_training",
        "cluster_latency_numbers", "format_cluster_latency_numbers", "format_cluster_report",
        "infer_cluster_storage", "infer_cluster_topology", "parse_cluster_training_log",
        "parse_flight_recorder", "parse_nccl_trace", "parse_serving_latency_log",
        "prove_cluster_training_z3", "recommend_cluster_training", "reconcile_cluster_evidence",
    ),
    "custom_ops": (
        "CustomModuleSpec", "CustomOpCost", "CustomOpSpec", "DynamicTracePolicy",
        "dynamic_trace_context", "intercept_custom_ops", "list_custom_ops",
        "register_custom_module", "register_custom_op", "unregister_custom_module",
        "unregister_custom_op",
    ),
    "devices": ("GPU", "GPU_PRESETS", "Cost", "DeviceSpec", "bound_by", "dtype_bytes", "parse_device_spec", "score"),
    "ecosystem": (
        "analyze_inductor_gap", "analyze_onnx_file", "emit_launch_configs",
        "format_profile_submission", "get_validation_scorecard", "inspect_onnx_file",
        "lint_triton_kernel", "parse_inductor_code",
    ),
    "distributed": (
        "INTERCONNECT_PRESETS", "InterconnectSpec", "ParallelStrategy", "analyze_collective",
        "analyze_distributed_llm", "analyze_distributed_module", "emit_distributed_lean4_certificate",
        "infer_interconnect", "prove_distributed_step_z3", "recommend_optimal_parallelism",
    ),
    "fusion_blueprint": ("KernelContract", "plan_fusion_blueprint"),
    "fx_triton_codegen": ("format_fx_codegen_report", "lower_fx_module_to_triton"),
    "graph_rewrites": ("RewriteGroup", "RewriteVariant", "enumerate_rewrite_candidates"),
    "hw_evidence": (
        "format_reconciliation_report", "inspect_inductor_cache", "parse_ncu_csv",
        "parse_sass_dump", "reconcile_hardware_evidence",
    ),
    "bench": ("attach_bench_to_plan", "benchmark_pair", "format_bench_report", "validate_bench_report"),
    "autoloop": (
        "OnlineResidualCalibrator", "OptimizationSession", "calibrate_for_autoloop",
        "diagnose_optimization_gap", "format_autoloop_report", "prune_and_rank_candidates",
    ),
    "error_locator": ("format_error_localization_report", "locate_operator_error"),
    "kernel_forge": (
        "forge_iterate", "format_forge_report", "plan_launch_strategy", "synthesize_kernel_scaffold",
        "HOST_LANGS", "DEVICE_BACKENDS", "compare_host_device_stacks", "format_host_device_report",
    ),
    "latency_bounds": ("phase_report", "print_phase_report", "trace_stages"),
    "layout_analyzer": (
        "analyze_dag_layouts", "analyze_smem_bank_conflicts", "analyze_warp_coalescing",
        "classify_tensor_layout", "max_legal_vector_width",
    ),
    "llm_moe": (
        "LLMConfig", "LLMQuantSpec", "MoELayerConfig", "analyze_gguf_generation",
        "analyze_llm_generation", "analyze_moe_offload_placement", "analyze_moe_routing_bounds",
        "analyze_serving_slo", "compare_serving_economics", "deepseek_v3_config",
        "emit_llm_trajectory_lean4_certificate", "inspect_gguf_header",
        "inspect_safetensors_header", "llm_config_from_module", "llm_quantization_sweep",
        "load_hf_config", "prove_hybrid_moe_offload_bound_z3", "prove_llm_trajectory_z3",
        "prove_moe_routing_bounds_z3", "qwen3_5_122b_a10b_config", "qwen3_8_flash_next_config",
        "scan_gguf_file", "trace_dynamic_module_bounds",
    ),
    "megakernel": ("analyze_inter_kernel_boundaries",),
    "meter": ("analyze", "compare_models", "print_compare"),
    "microarch": (
        "compare_hardware", "evaluate_microarch_dag", "fuse_stage_dag",
        "microarch_report", "print_hardware_compare",
    ),
    "non_gemm_solvers": (
        "solve_attention_schedule", "solve_fused_reduction_schedule", "solve_moe_grouped_gemm_schedule",
    ),
    "optimizer": ("format_optimization_plan", "optimize_module"),
    "precision": ("PrecisionSpec", "precision_pareto_sweep", "precision_sweep", "print_precision_sweep"),
    "ptx_perf": ("audit_ptx_performance", "inspect_inductor_kernels", "parse_ptxas_log"),
    "_fp_bounds": ("infer_fp_error_bound",),
    "ptx_verify": (
        "emit_tensorlean_spec", "parse_ptx_kernels",
        "run_tensorlean_bridge", "verify_ptx_kernel", "verify_triton_kernel",
    ),
    "recurrent_and_gap": (
        "analyze_recurrent_rollout", "attribute_from_profiler_trace",
        "profile_live_gap", "sweep_2d_phase_surface",
    ),
    "reporting": (
        "diff_reports", "format_diff_markdown", "render_blueprint_html_report",
        "render_cluster_html_report", "render_html_report", "render_optimize_html_report",
    ),
    "schedule_solver": ("prove_schedule_z3", "solve_2d_tile_pareto", "solve_gemm_schedule"),
    "training_and_concurrency": (
        "ConcurrentWorkloadSpec", "analyze_concurrent_workloads", "analyze_diffusion_generation",
        "analyze_grpo_step", "analyze_lora_training", "analyze_training_saturation",
        "emit_concurrent_lean4_certificate", "prove_concurrent_makespan_z3",
        "residual_gpu_envelope", "sweep_optimal_job_packing", "workload_from_llm",
        "workload_from_module",
    ),
    "formal_prover": (
        "derive_symbolic_bounds", "emit_canonical_lean4_certificate", "emit_lean4_certificate",
        "emit_rewrite_lean4_certificate", "prove_canonical_bound_z3", "prove_lower_bound_z3",
        "prove_microarch_bound_z3", "prove_rewrite_family_z3",
    ),
}

_LAZY_MAP: dict[str, str] = {sym: mod for mod, syms in _EXPORTS_BY_MOD.items() for sym in syms}
_OPTIONAL_MODS: frozenset[str] = frozenset({"formal_prover"})

__all__ = ["__version__", *_LAZY_MAP]


def __getattr__(name: str) -> Any:
    mod_name = _LAZY_MAP.get(name)
    if mod_name is not None:
        try:
            mod = importlib.import_module(f".{mod_name}", __name__)
        except ImportError as exc:
            if mod_name in _OPTIONAL_MODS:
                raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
            raise
        val = getattr(mod, name)
        globals()[name] = val
        return val
    if name in _EXPORTS_BY_MOD:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_MAP))
