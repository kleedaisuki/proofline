"""
megakernel -- Inter-Kernel Boundary Tax & Persistent Megakernel Analyzer.

Quantifies the four inter-kernel boundary overhead components of executing a multi-stage
forward `ComputeDAG` as sequential GPU kernels (under CUDA Graph replay vs eager dispatch)
and evaluates whether fusing the graph into a single Persistent Megakernel (persistent CTAs
pulling cross-stage tile work with fine-grained page/tile arrival semaphores, overlapping
Store-activations with Load-next-weights — inspired by Hazy Research's "Look Ma, No Bubbles!")
is resource-feasible and worthwhile on the target GPU.

Model invariants:
  - Enforces exact DAG validity (unique integer IDs, no missing parents, no self-loops or cycles)
    and rejects dtype mismatches between `dag.dtype` and requested `dtype`.
  - Enforces a conserved per-stage / per-edge byte and time ledger: producer activation stores
    can be L2-eliminated at most once across fan-out edges, consumer activation reloads are
    bounded by actual consumer read traffic `[Q_c - W_c - A_c]_+`, L2 time savings are derived
    strictly AFTER enforcing the global `Q_stage - Q_min_io` HBM cap, Store || Load overlap uses
    strict `min(rem_store_us, rem_load_us)` (never `+`), and all caps are evaluated BEFORE
    debiting balances so efficiency monotonicity is strictly preserved.
  - Separates observed vs recoverable tail-wave bubbles (strict serial 1-CTA chains recover 0
    tail-wave time) and keeps `t_atomic_sync_us` independent of `t_grid_drain_us` so sync-heavy
    megakernels honestly report negative signed gain.
  - Builds sequential and megakernel totals additively from non-negative physical terms (immune
    to catastrophic cancellation) and enforces `T_megakernel_est_us >= T_abs_floor_us` and
    `hbm_megakernel_mb >= Q_min_io_MB` on ALL paths.
  - Primary resource feasibility uses full static register-union pressure (no unconditional
    `setmaxnreg` discount) and explicitly reports both cross-CTA sequential SMEM reuse and
    same-CTA concurrent SMEM peak.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

from proofline.compiler.plans.ledger import Ledger, allocate_overlap
from proofline.compiler.plans.operators import (
    _INDEPENDENT_ELEMENTWISE_TOKENS as _INDEPENDENT_ELEMENTWISE_TOKENS,
)
from proofline.compiler.plans.operators import (
    _LAYOUT_CHANGING_POINTWISE_TOKENS as _LAYOUT_CHANGING_POINTWISE_TOKENS,
)
from proofline.compiler.plans.operators import (
    _NON_AFFINE_REDUCTION_TOKENS as _NON_AFFINE_REDUCTION_TOKENS,
)
from proofline.compiler.plans.operators import (
    _edge_streaming_tile_ready_frac as _edge_streaming_tile_ready_frac,
)
from proofline.compiler.plans.operators import (
    _edge_streaming_tile_ready_frac_exact as _edge_streaming_tile_ready_frac_exact,
)
from proofline.compiler.plans.operators import (
    _is_shape_preserving_reduction as _is_shape_preserving_reduction,
)
from proofline.compiler.plans.operators import (
    _norm_family_matches as _norm_family_matches,
)
from proofline.compiler.plans.operators import _op_family as _op_family
from proofline.compiler.plans.operators import (
    _resolve_instancenorm_channel_axis as _resolve_instancenorm_channel_axis,
)
from proofline.compiler.plans.operators import (
    _resolve_reduction_axis as _resolve_reduction_axis,
)
from proofline.compiler.plans.operators import (
    _resolve_reduction_spec as _resolve_reduction_spec,
)
from proofline.compiler.plans.policy import Launch, current_policy
from proofline.compiler.plans.quantities import (
    _assert_all_finite_tree,
    _fr_to_float,
    _req_exact_nonneg,
    _req_exact_pos,
    _req_finite_nonneg,
)
from proofline.compiler.plans.quantities import _opt_exact_nonneg as _opt_exact_nonneg
from proofline.compiler.plans.resources import (
    Resources,
    assess_resources,
    estimate_footprint,
)
from proofline.compiler.plans.stages import (
    Stages,
    build_stages,
)
from proofline.compiler.plans.stages import (
    _estimate_stage_act_and_weight_bytes_exact as _estimate_stage_act_and_weight_bytes_exact,
)
from proofline.compiler.plans.stages import _estimate_stage_ctas as _estimate_stage_ctas
from proofline.compiler.plans.timeline import timeline
from proofline.compiler.plans.topology import _validate_and_topo_sort_dag
from proofline.config import effective_settings
from proofline.graph.autodiff_bounds import ComputeDAG, evaluate_dag_bounds
from proofline.hardware.arch_specs import get_arch_capability
from proofline.hardware.devices import GPU, _dtype_key, parse_device_spec
from proofline.hardware.formats import NumericFormat, format_spec


def analyze_inter_kernel_boundaries(
    dag: ComputeDAG,
    device: GPU | str,
    *,
    dtype: str | None = None,
    blueprint: dict[str, Any] | None = None,
    t_abs_floor_us: float | None = None,
    max_regs_per_thread: int | None = None,
    overlap_efficiency: float | None = None,
    grid_drain_us_override: float | None = None,
) -> dict[str, Any]:
    """Decompose inter-kernel boundary overheads and evaluate Persistent Megakernel feasibility."""
    if not isinstance(dag, ComputeDAG):
        raise TypeError(f"dag must be a ComputeDAG instance, got {type(dag).__name__}")
    if isinstance(device, str):
        dev_obj, n_gpu = parse_device_spec(device)
        if n_gpu != 1:
            raise ValueError(
                f"analyze_inter_kernel_boundaries requires a single-GPU spec, got {device!r} ({n_gpu} GPUs)"
            )
    elif isinstance(device, GPU):
        dev_obj = device
    else:
        raise TypeError(f"device must be a GPU or single-GPU spec string, got {type(device).__name__}")

    defaults: dict[str, Any] = effective_settings("optimize")
    if dtype is None:
        dtype = defaults["dtype"]
    if max_regs_per_thread is None:
        max_regs_per_thread = defaults["max_regs"]
    if not isinstance(dtype, str) or not dtype.strip():
        raise ValueError(f"dtype must be a non-empty string, got {dtype!r}")
    dt_norm = dtype.strip().lower().removeprefix("torch.")
    spec: NumericFormat | None = format_spec(dt_norm)
    if spec is None:
        raise ValueError(f"Unsupported dtype={dtype!r} for megakernel analysis")
    dt_key: str = spec.name

    # Enforce strict dtype consistency with `dag.dtype` so byte counts and compute peaks never mix precisions!
    if dag.dtype is not None and str(dag.dtype).strip():
        dag_dt_norm = str(dag.dtype).strip().lower().removeprefix("torch.")
        if format_spec(dag_dt_norm) is None:
            raise ValueError(f"Unsupported dag.dtype={dag.dtype!r} in ComputeDAG")
        dag_dt_key = _dtype_key(dag_dt_norm)
        if dag_dt_key != dt_key:
            raise ValueError(
                f"dtype mismatch between ComputeDAG (dag.dtype={dag.dtype!r} -> {dag_dt_key!r}) "
                f"and requested dtype={dtype!r} ({dt_key!r}); rebuild DAG in target dtype"
            )

    b_wt_fr: Fraction = _req_exact_pos(spec.storage_bytes, "weight_dtype_bytes")
    b_act_fr: Fraction = _req_exact_pos(spec.activation_bytes, "activation_dtype_bytes")

    if (
        isinstance(max_regs_per_thread, bool)
        or not isinstance(max_regs_per_thread, int)
        or max_regs_per_thread < 1
        or max_regs_per_thread > 255
    ):
        raise ValueError(f"max_regs_per_thread must be an integer in [1, 255], got {max_regs_per_thread!r}")

    launch: Launch = current_policy().launch
    if overlap_efficiency is None:
        overlap_efficiency = launch.overlap_efficiency
    ov_eff_fr = _req_exact_nonneg(overlap_efficiency, "overlap_efficiency")
    if ov_eff_fr > 1:
        raise ValueError(f"overlap_efficiency must be in [0.0, 1.0], got {overlap_efficiency!r}")

    f_eff_fr = _req_exact_pos(dev_obj.peak_flops(dt_key), "device.peak_flops")
    bw_fr = _req_exact_pos(dev_obj.BW, "device.BW")
    tau_graph_fr = _req_exact_nonneg(dev_obj.tau_graph, "device.tau_graph") * Fraction(10**6)
    tau_eager_fr = _req_exact_nonneg(dev_obj.eager_tau, "device.eager_tau") * Fraction(10**6)
    tau_graph_us = _req_finite_nonneg(float(tau_graph_fr), "tau_graph_us")
    _req_finite_nonneg(float(tau_eager_fr), "tau_eager_us")
    if isinstance(dev_obj.sm_count, bool) or not isinstance(dev_obj.sm_count, int) or dev_obj.sm_count < 1:
        raise ValueError(f"device.sm_count must be an integer >= 1, got {dev_obj.sm_count!r}")
    sm_count = int(dev_obj.sm_count)
    l2_bytes_fr = _req_exact_nonneg(dev_obj.sram_bytes, "device.sram_bytes")

    if grid_drain_us_override is not None:
        t_grid_drain_us_fr = _req_exact_nonneg(grid_drain_us_override, "grid_drain_us_override")
    else:
        t_grid_drain_us_fr = _req_exact_nonneg(dev_obj.tau_grid_sync_us, "device.tau_grid_sync_us")
    t_grid_drain_us = float(t_grid_drain_us_fr)

    cap = get_arch_capability(dev_obj)
    smem_limit_kb_fr = _req_exact_nonneg(cap.max_smem_per_cta_kb, "cap.max_smem_per_cta_kb")
    smem_limit_kb = float(smem_limit_kb_fr)
    smem_limit_bytes = int(smem_limit_kb_fr * Fraction(1024))

    # Validate DAG structure AND ALL node numeric fields BEFORE calling external DAG evaluator!
    topo_nodes = _validate_and_topo_sort_dag(dag.nodes)
    n_stages = len(topo_nodes)
    w_nodes_fr: list[Fraction] = []
    q_nodes_fr: list[Fraction] = []
    q_hk_nodes_fr: list[Fraction] = []
    for idx_v, nd_v in enumerate(topo_nodes):
        w_nodes_fr.append(_req_exact_nonneg(nd_v.W_fwd, f"node[{idx_v}].W_fwd"))
        q_nodes_fr.append(_req_exact_nonneg(nd_v.Q_fwd, f"node[{idx_v}].Q_fwd"))
        q_hk_nodes_fr.append(_req_exact_nonneg(nd_v.Q_hk_fwd, f"node[{idx_v}].Q_hk_fwd"))
        _req_finite_nonneg(nd_v.tau_fwd, f"node[{idx_v}].tau_fwd")
        if nd_v.act_save_bytes is not None:
            _req_exact_nonneg(nd_v.act_save_bytes, f"node[{idx_v}].act_save_bytes")

    # Evaluate Roofline & compulsory HBM floors using the verified DAG AND exact rational byte/FLOP ledger
    ev_fwd = evaluate_dag_bounds(dag, dev_obj, phase="forward")
    dag_floor_fr = _req_exact_nonneg(ev_fwd["T_abs_floor_us"], "T_abs_floor_us")
    dag_in_b_fr = _req_exact_nonneg(dag.input_bytes, "dag.input_bytes")
    dag_out_b_fr = _req_exact_nonneg(dag.output_bytes, "dag.output_bytes")
    dag_param_b_fr = _req_exact_nonneg(dag.param_bytes, "dag.param_bytes")
    q_fwd_stage_tot_fr = sum(q_nodes_fr, Fraction(0))
    q_effective_stage_sum_fr = sum((max(qf, qh) for qf, qh in zip(q_nodes_fr, q_hk_nodes_fr)), Fraction(0))
    q_fwd_compulsory_fr = dag_in_b_fr + dag_out_b_fr + min(dag_param_b_fr, q_fwd_stage_tot_fr)
    q_fwd_hk_excess_fr = sum((max(Fraction(0), qh - qf) for qf, qh in zip(q_nodes_fr, q_hk_nodes_fr)), Fraction(0))
    q_fwd_hk_max_op_fr = max((qh for qf, qh in zip(q_nodes_fr, q_hk_nodes_fr) if qh > qf), default=Fraction(0))
    q_fwd_hk_tot_fr = max(q_fwd_compulsory_fr + q_fwd_hk_excess_fr, q_fwd_hk_max_op_fr)
    q_min_io_bytes_fr = max(q_fwd_compulsory_fr, q_fwd_hk_tot_fr)
    q_stage_eff_bytes_fr = max(q_min_io_bytes_fr, q_effective_stage_sum_fr)
    _fr_to_float(q_min_io_bytes_fr / Fraction(10**6), "q_min_io_mb")
    q_stage_eff_mb = _fr_to_float(q_stage_eff_bytes_fr / Fraction(10**6), "q_stage_eff_mb")

    w_tot_fr = sum(w_nodes_fr, Fraction(0))
    active_roofline_floor_fr = max(
        (w_tot_fr / f_eff_fr) * Fraction(10**6),
        (q_min_io_bytes_fr / bw_fr) * Fraction(10**6),
    )
    _fr_to_float(active_roofline_floor_fr, "active_roofline_floor_us")
    floor_fr = max(dag_floor_fr, active_roofline_floor_fr)
    if t_abs_floor_us is not None:
        floor_fr = max(floor_fr, _req_exact_nonneg(t_abs_floor_us, "t_abs_floor_us"))
    floor_us = _fr_to_float(floor_fr, "floor_us")

    # Independent atomic tile-arrival sync cost per dependent boundary (NEVER clamped to grid drain!)
    t_atomic_sync_us_fr = _req_exact_nonneg(dev_obj.tau_cluster_sync_us, "device.tau_cluster_sync_us")
    if not cap.has_cluster_dsm:
        t_atomic_sync_us_fr = max(t_atomic_sync_us_fr, Fraction(str(launch.sync_floor_us)))
    t_atomic_sync_us = _fr_to_float(t_atomic_sync_us_fr, "t_atomic_sync_us")

    backend_supported = bool(
        cap.occupancy_model_supported and str(cap.vendor).strip().lower() in ("nvidia", "amd") and smem_limit_kb > 0.0
    )

    if n_stages < 2:
        small_fams: list[str] = []
        small_regs = 0
        if n_stages == 1:
            n0 = topo_nodes[0]
            fam0 = _op_family(n0)
            small_fams.append(fam0)
            _, small_regs = estimate_footprint(fam0, smem_limit_kb)
            w0_fr = w_nodes_fr[0]
            q0_fr = max(q_nodes_fr[0], q_hk_nodes_fr[0])
            t_single_active_fr = max(w0_fr / f_eff_fr, q0_fr / bw_fr) * Fraction(10**6)
            t_seq_g_fr = max(floor_fr, max(active_roofline_floor_fr, t_single_active_fr) + tau_graph_fr)
            t_seq_e_fr = max(floor_fr, max(active_roofline_floor_fr, t_single_active_fr) + tau_eager_fr)
        else:
            t_seq_g_fr = floor_fr
            t_seq_e_fr = floor_fr
        t_seq_g = _fr_to_float(t_seq_g_fr, "single_stage_t_seq_graph_us")
        t_seq_e = _fr_to_float(t_seq_e_fr, "single_stage_t_seq_eager_us")
        rep_small = {
            "applicable": False,
            "model": dag.name,
            "device": dev_obj.name,
            "arch": cap.arch,
            "dtype": dt_key,
            "n_stages": n_stages,
            "n_boundaries": 0,
            "n_dep_boundaries": 0,
            "megakernel_feasible": False,
            "regime": "single_or_empty_stage",
            "infeasibility_reasons": ["fewer_than_2_stages_no_inter_kernel_boundary"],
            "t_abs_floor_us": round(floor_us, 3),
            "t_abs_floor_us_raw": floor_us,
            "t_seq_graph_us": round(t_seq_g, 3),
            "t_seq_graph_us_raw": t_seq_g,
            "t_seq_eager_us": round(t_seq_e, 3),
            "t_megakernel_est_us": round(max(floor_us, t_seq_g), 3),
            "t_megakernel_est_us_raw": max(floor_us, t_seq_g),
            "hbm_seq_mb": round(q_stage_eff_mb, 3),
            "hbm_megakernel_mb": round(q_stage_eff_mb, 3),
            "hbm_megakernel_mb_raw": q_stage_eff_mb,
            "l2_handoff_saved_mb": 0.0,
            "signed_net_gain_us": 0.0,
            "signed_net_gain_us_raw": 0.0,
            "signed_net_gain_sign": 0,
            "net_recoverable_us": 0.0,
            "boundary_tax_share_pct": 0.0,
            "est_speedup_vs_seq_graph_x": None,
            "est_speedup_vs_seq_eager_x": None,
            "boundary_tax_breakdown_us": {
                "graph_launch_overhead_us": 0.0,
                "eager_launch_overhead_us": 0.0,
                "grid_drain_and_sync_us": 0.0,
                "observed_tail_wave_bubble_us": 0.0,
                "recoverable_tail_wave_bubble_us": 0.0,
                "unrecoverable_tail_wave_bubble_us": 0.0,
                "final_stage_tail_wave_bubble_us": 0.0,
                "l2_handoff_time_saved_us": 0.0,
                "store_load_overlap_recoverable_us": 0.0,
                "megakernel_atomic_sync_overhead_us": 0.0,
                "total_gross_recoverable_us": 0.0,
            },
            "edge_overlaps": [],
            "edge_overlaps_truncated": False,
            "edge_overlaps_total": 0,
            "grid_drain_sensitivity_us": {"0.5x": 0.0, "1.0x": 0.0, "2.0x": 0.0},
            "resource_wall": {
                "backend_supported": backend_supported,
                "smem_mode": "cross_cta_sequential_reuse",
                "smem_feasible": backend_supported,
                "same_cta_concurrent_smem_kb": None,
                "same_cta_concurrent_feasible": None,
                "same_cta_concurrent_smem_source": "unavailable_fewer_than_2_stages",
                "regs_feasible": True,
                "unified_smem_kb": 0.0,
                "smem_limit_per_cta_kb": round(smem_limit_kb, 2),
                "unified_regs_per_thread": 0,
                "heuristic_peak_regs_per_thread": small_regs,
                "blueprint_peak_regs_per_thread": None,
                "regs_source": "single_stage_heuristic" if n_stages == 1 else "unavailable_empty_dag",
                "warp_specialized_opt_regs_per_thread": None,
                "reg_budget_per_thread": min(max_regs_per_thread, cap.max_regs_per_thread_hw),
                "distinct_op_families": small_fams,
                "has_setmaxnreg": bool(cap.has_setmaxnreg),
                "resident_ctas_per_sm": 0,
                "est_occupancy_pct": 0.0,
            },
            "timeline_stages": [],
            "timeline_truncated": False,
            "timeline_total_stages": 0,
            "timeline_visual_scaled": False,
            "timeline_seq_scale": 1.0,
            "timeline_mega_scale": 1.0,
            "recommendation": "Graph has fewer than 2 sequential stages; no inter-kernel boundary tax to recover.",
            "evidence_tier": "ESTIMATED",
        }
        _assert_all_finite_tree(rep_small)
        return rep_small

    stages: Stages = build_stages(
        topo_nodes,
        sm_count,
        w_nodes_fr,
        q_nodes_fr,
        q_hk_nodes_fr,
        b_act_fr,
        b_wt_fr,
        f_eff_fr,
        bw_fr,
    )
    n_boundaries: int = stages.n_boundaries
    n_dep_boundaries: int = stages.n_dep_boundaries
    # Component 1 & 2 exact rational overheads (verified finite on float64 export)
    graph_launch_ov_fr = Fraction(n_boundaries) * tau_graph_fr
    eager_launch_ov_fr = Fraction(n_boundaries) * tau_eager_fr
    grid_drain_ov_fr = Fraction(n_dep_boundaries) * t_grid_drain_us_fr
    graph_launch_overhead_us = _fr_to_float(graph_launch_ov_fr, "graph_launch_overhead_us")
    eager_launch_overhead_us = _fr_to_float(eager_launch_ov_fr, "eager_launch_overhead_us")
    grid_drain_and_sync_us = _fr_to_float(grid_drain_ov_fr, "grid_drain_and_sync_us")

    ledger: Ledger = allocate_overlap(
        stages,
        bw_fr,
        l2_bytes_fr,
        q_min_io_bytes_fr,
        q_stage_eff_bytes_fr,
        active_roofline_floor_fr,
        ov_eff_fr,
        launch,
    )
    # Pure exact-rational ledger helper shared by primary run and sensitivity sweep (zero early float() rounding)
    atomic_sync_fr = Fraction(n_dep_boundaries) * t_atomic_sync_us_fr
    atomic_sync_overhead_us = _fr_to_float(atomic_sync_fr, "atomic_sync_overhead_us")

    def _eval_ledger(gd_per_dep_fr: Fraction) -> tuple[float, float, float, float, float, int]:
        gd_tot_fr = Fraction(n_dep_boundaries) * gd_per_dep_fr
        _fr_to_float(gd_tot_fr, "grid_drain_and_sync_us")
        raw_sq_g_fr = ledger.active_seq_fr + Fraction(n_stages) * tau_graph_fr + gd_tot_fr + ledger.obs_tail_fr
        raw_sq_e_fr = ledger.active_seq_fr + Fraction(n_stages) * tau_eager_fr + gd_tot_fr + ledger.obs_tail_fr
        raw_mg_fr = ledger.active_mega_fr + tau_graph_fr + atomic_sync_fr + ledger.unrec_tail_fr
        t_sq_g_fr = max(floor_fr, raw_sq_g_fr)
        t_sq_e_fr = max(floor_fr, raw_sq_e_fr)
        t_mg_fr = max(floor_fr, raw_mg_fr)
        signed_gain_fr = t_sq_g_fr - t_mg_fr
        gross_rec_fr = graph_launch_ov_fr + gd_tot_fr + ledger.rec_tail_fr + ledger.total_active_ov_fr
        t_sq_g = _fr_to_float(t_sq_g_fr, "t_seq_graph_us")
        t_sq_e = _fr_to_float(t_sq_e_fr, "t_seq_eager_us")
        t_mg = _fr_to_float(t_mg_fr, "t_megakernel_est_us")
        signed_gain = _fr_to_float(signed_gain_fr, "signed_net_gain_us")
        gross_rec = _fr_to_float(gross_rec_fr, "gross_recoverable_us")
        gain_sign = 1 if signed_gain_fr > 0 else (-1 if signed_gain_fr < 0 else 0)
        return t_sq_g, t_sq_e, t_mg, signed_gain, gross_rec, gain_sign

    try:
        (
            t_seq_graph_us,
            t_seq_eager_us,
            t_megakernel_est_us,
            signed_net_gain_us,
            gross_recoverable_us,
            signed_gain_sign,
        ) = _eval_ledger(t_grid_drain_us_fr)
    except OverflowError as exc:
        raise ValueError(f"Megakernel timing ledger overflowed float64: {exc}") from exc
    if not all(
        math.isfinite(v)
        for v in (t_seq_graph_us, t_seq_eager_us, t_megakernel_est_us, signed_net_gain_us, gross_recoverable_us)
    ):
        raise ValueError("Megakernel timing ledger produced non-finite latency totals")
    net_recoverable_us = max(0.0, signed_net_gain_us)
    # Division-first percentage to prevent `100.0 * 1e307` overflow!
    boundary_tax_share_pct = (
        min(100.0, (gross_recoverable_us / t_seq_graph_us) * 100.0) if t_seq_graph_us > 0.0 else 0.0
    )

    resources: Resources = assess_resources(
        stages,
        ledger.ordered_parents_by_stage,
        blueprint,
        dev_obj,
        cap,
        smem_limit_kb,
        smem_limit_bytes,
        max_regs_per_thread,
        backend_supported,
        signed_gain_sign,
        signed_net_gain_us,
        launch,
    )

    def _round_legacy_ratio(v: float, nd: int = 2) -> float:
        r = round(v, nd)
        return v if (v > 0.0 and r == 0.0) else r

    _raw_sp_g = (
        (t_seq_graph_us / t_megakernel_est_us)
        if (resources.megakernel_feasible and t_megakernel_est_us > 0.0)
        else None
    )
    est_speedup_graph_x = (
        _round_legacy_ratio(_raw_sp_g, 2) if (_raw_sp_g is not None and math.isfinite(_raw_sp_g)) else None
    )
    _raw_sp_e = (
        (t_seq_eager_us / t_megakernel_est_us)
        if (resources.megakernel_feasible and t_megakernel_est_us > 0.0)
        else None
    )
    est_speedup_eager_x = (
        _round_legacy_ratio(_raw_sp_e, 2) if (_raw_sp_e is not None and math.isfinite(_raw_sp_e)) else None
    )

    sp_label = (
        f"est. {est_speedup_graph_x:.2f}x over CUDA Graph"
        if est_speedup_graph_x is not None
        else "speedup n/a (zero/non-finite denominator)"
    )

    if not backend_supported:
        regime = "unsupported_backend"
        recommendation = (
            f"Target device {dev_obj.name} ({cap.vendor}/{cap.arch}) does not support persistent GPU CTA megakernels."
        )
    elif not (resources.smem_feasible and resources.regs_feasible and resources.resident_ctas >= 1):
        regime = "infeasible_resource_pressure"
        recommendation = (
            "Persistent megakernel is resource-infeasible on this target "
            f"({'; '.join(resources.infeasibility_reasons)}). Split into 2+ smaller fused kernels or reduce per-stage tile footprint."
        )
    elif signed_gain_sign <= 0:
        regime = "sync_overhead_dominated_no_gain"
        recommendation = (
            f"Persistent megakernel sync overhead yields signed gain {signed_net_gain_us:.2f} us; "
            "keep sequential CUDA Graph execution."
        )
    elif (
        _raw_sp_g is None
        or not math.isfinite(_raw_sp_g)
        or boundary_tax_share_pct < launch.min_tax_pct
        or _raw_sp_g < launch.min_speedup
    ):
        regime = "compute_saturated_marginal_gain"
        recommendation = (
            f"Boundary tax is only {boundary_tax_share_pct:.1f}% of sequential graph latency ({sp_label}); persistent megakernel "
            "engineering complexity is unlikely to pay off. Prefer torch.compile + CUDA Graph + per-kernel tile tuning."
        )
    elif boundary_tax_share_pct >= launch.high_tax_pct:
        regime = "small_batch_boundary_dominated"
        ws_note = (
            f"Architecture supports `setmaxnreg` (optional warp-specialized budget ~{resources.warp_spec_opt_regs} regs/thr if explicit producer/consumer warpgroups are engineered)."
            if cap.has_setmaxnreg
            else f"No `setmaxnreg` on {cap.arch}; cap per-stage register live ranges tightly (<= {resources.reg_budget} regs/thr) to avoid register spills."
        )
        recommendation = (
            f"High inter-kernel boundary tax ({boundary_tax_share_pct:.1f}% of sequential graph latency; {sp_label}). "
            f"Favorable candidate for a Persistent Megakernel with fine-grained tile-arrival semaphores overlapping "
            f"Store-activations || Load-next-weights. {ws_note}"
        )
    else:
        regime = "moderate_boundary_tax"
        recommendation = (
            f"Moderate inter-kernel boundary tax ({boundary_tax_share_pct:.1f}% of sequential graph latency; {sp_label}). "
            "Evaluate CUDA Graph + multi-op Triton fusion before committing to a full persistent megakernel."
        )

    # Sensitivity analysis using the EXACT SAME pure `_eval_ledger` (catches fsum OverflowError!)
    sens_map: dict[str, float | None] = {}
    for mult_lbl, mult_fr in (("0.5x", Fraction(1, 2)), ("1.0x", Fraction(1)), ("2.0x", Fraction(2))):
        gd_m_fr = t_grid_drain_us_fr * mult_fr
        try:
            _fr_to_float(gd_m_fr, "sensitivity_grid_drain")
            ts_m, _te_m, tm_m, sg_m, _gr_m, _gs_m = _eval_ledger(gd_m_fr)
        except (OverflowError, ValueError):
            sens_map[mult_lbl] = None
            continue
        if not (math.isfinite(ts_m) and math.isfinite(tm_m) and math.isfinite(sg_m)):
            sens_map[mult_lbl] = None
        else:
            sens_map[mult_lbl] = round(sg_m, 3)

    result = {
        "applicable": True,
        "model": dag.name,
        "device": dev_obj.name,
        "arch": cap.arch,
        "dtype": dt_key,
        "n_stages": n_stages,
        "n_boundaries": n_boundaries,
        "n_dep_boundaries": n_dep_boundaries,
        "megakernel_feasible": resources.megakernel_feasible,
        "regime": regime,
        "infeasibility_reasons": resources.infeasibility_reasons,
        "t_abs_floor_us": round(floor_us, 3),
        "t_abs_floor_us_raw": floor_us,
        "t_seq_graph_us": round(t_seq_graph_us, 3),
        "t_seq_graph_us_raw": t_seq_graph_us,
        "t_seq_eager_us": round(t_seq_eager_us, 3),
        "t_megakernel_est_us": round(t_megakernel_est_us, 3),
        "t_megakernel_est_us_raw": t_megakernel_est_us,
        "hbm_seq_mb": round(q_stage_eff_mb, 3),
        "hbm_megakernel_mb": round(ledger.hbm_megakernel_mb, 3),
        "hbm_megakernel_mb_raw": ledger.hbm_megakernel_mb,
        "l2_handoff_saved_mb": round(ledger.l2_handoff_saved_mb, 3),
        "signed_net_gain_us": round(signed_net_gain_us, 3),
        "signed_net_gain_us_raw": signed_net_gain_us,
        "signed_net_gain_sign": signed_gain_sign,
        "net_recoverable_us": round(net_recoverable_us, 3),
        "boundary_tax_share_pct": round(boundary_tax_share_pct, 2),
        "est_speedup_vs_seq_graph_x": est_speedup_graph_x,
        "est_speedup_vs_seq_eager_x": est_speedup_eager_x,
        "boundary_tax_breakdown_us": {
            "graph_launch_overhead_us": round(graph_launch_overhead_us, 3),
            "eager_launch_overhead_us": round(eager_launch_overhead_us, 3),
            "grid_drain_and_sync_us": round(grid_drain_and_sync_us, 3),
            "observed_tail_wave_bubble_us": round(ledger.observed_tail_wave_us, 3),
            "recoverable_tail_wave_bubble_us": round(ledger.recoverable_tail_wave_us, 3),
            "unrecoverable_tail_wave_bubble_us": round(ledger.unrecoverable_tail_wave_us, 3),
            "final_stage_tail_wave_bubble_us": round(ledger.final_stage_tail_wave_us, 3),
            "l2_handoff_time_saved_us": round(ledger.l2_handoff_time_saved_us, 3),
            "store_load_overlap_recoverable_us": round(ledger.pure_store_load_overlap_us, 3),
            "megakernel_atomic_sync_overhead_us": round(atomic_sync_overhead_us, 3),
            "total_gross_recoverable_us": round(gross_recoverable_us, 3),
        },
        "edge_overlaps": ledger.edge_overlap_records[:32],
        "edge_overlaps_truncated": len(ledger.edge_overlap_records) > 32,
        "edge_overlaps_total": len(ledger.edge_overlap_records),
        "grid_drain_sensitivity_us": sens_map,
        "resource_wall": {
            "backend_supported": backend_supported,
            "smem_mode": "cross_cta_sequential_reuse",
            "smem_feasible": resources.smem_feasible,
            "unified_smem_kb": round(resources.unified_smem_kb, 2),
            "same_cta_concurrent_smem_kb": round(resources.same_cta_concurrent_smem_kb, 2)
            if resources.same_cta_concurrent_smem_kb is not None
            else None,
            "same_cta_concurrent_feasible": resources.same_cta_concurrent_feasible,
            "same_cta_concurrent_smem_source": resources.dual_smem_source,
            "smem_limit_per_cta_kb": round(smem_limit_kb, 2),
            "regs_feasible": resources.regs_feasible,
            "unified_regs_per_thread": resources.unified_regs_per_thread,
            "heuristic_peak_regs_per_thread": resources.heur_max_stage_regs,
            "blueprint_peak_regs_per_thread": max(resources.bp_kernel_regs) if resources.bp_kernel_regs else None,
            "regs_source": resources.regs_source,
            "warp_specialized_opt_regs_per_thread": resources.warp_spec_opt_regs,
            "reg_budget_per_thread": resources.reg_budget,
            "distinct_op_families": stages.distinct_families,
            "has_setmaxnreg": bool(cap.has_setmaxnreg),
            "resident_ctas_per_sm": resources.resident_ctas,
            "est_occupancy_pct": round(resources.est_occ_pct, 2),
        },
        **timeline(
            stages.stage_records,
            ledger,
            tau_graph_us,
            t_grid_drain_us,
            t_atomic_sync_us,
            t_seq_graph_us,
            t_megakernel_est_us,
        ),
        "recommendation": recommendation,
        "evidence_tier": "ESTIMATED",
    }
    _assert_all_finite_tree(result)
    return result
