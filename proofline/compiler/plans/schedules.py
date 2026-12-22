"""Select unique kernel signatures and bind candidate schedules back to graph instances."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Generator
from dataclasses import dataclass
from typing import Any

import torch.nn as nn

from proofline._utils import opt_finite_nonneg as _opt_finite_nonneg
from proofline.compiler.plans.manifest import _validate_blueprint_completeness
from proofline.compiler.plans.policy import Search, current_policy
from proofline.graph.autodiff_bounds import ComputeDAG
from proofline.hardware.devices import GPU
from proofline.scheduling.non_gemm_solvers import (
    solve_attention_schedule,
    solve_fused_reduction_schedule,
)
from proofline.scheduling.schedule_solver import solve_gemm_schedule

VALID_DEPTHS = ("graph", "kernel", "warp", "instruction")
_DEPTH_RANK = {d: i for i, d in enumerate(VALID_DEPTHS)}

# Exact allowlist of pure shape-preserving pointwise ops eligible as GEMM epilogue candidates
# (NEVER substring matching like `"add" in name`, which falsely matched `scatter_add`/`index_add`!)
_STRICT_EPILOGUE_OP_NAMES = frozenset(
    {
        "add",
        "add_",
        "sub",
        "sub_",
        "mul",
        "mul_",
        "gelu",
        "silu",
        "relu",
        "relu_",
        "sigmoid",
        "tanh",
        "leaky_relu",
        "elu",
        "hardswish",
        "hardsigmoid",
        "clamp",
        "clamp_",
    }
)


# Exact allowlist of forward-only row-wise reduction op names (no substring matching!)
_EXACT_RMSNORM_OPS = frozenset({"rms_norm"})
_EXACT_LAYERNORM_OPS = frozenset({"native_layer_norm", "layer_norm"})
_EXACT_SOFTMAX_OPS = frozenset({"_softmax", "softmax"})


def _detect_gemm_epilogue_candidates(dag: ComputeDAG) -> dict[int, list[str]]:
    """Find shape-preserving single-consumer pointwise ops downstream of dense GEMM/1x1-Conv nodes.

    Returns *candidates* only — actual epilogue fusion still requires layout, aliasing, and
    training activation-save verification.
    """
    by_id = {n.id: n for n in dag.nodes}
    children: dict[int, list[int]] = {n.id: [] for n in dag.nodes}
    for n in dag.nodes:
        for pid in n.parents:
            if pid in children:
                children[pid].append(n.id)

    epilogues: dict[int, list[str]] = {}
    for n in dag.nodes:
        if n.kind not in ("gemm", "conv"):
            continue
        base_out_shape = n.attrs.get("out_shape")
        chain_ops: list[str] = []
        if n.attrs.get("has_bias", False):
            chain_ops.append("bias")
        cur_id = n.id
        visited: set[int] = {cur_id}
        for _ in range(4):
            ch = children.get(cur_id, [])
            if len(ch) != 1:
                break
            nxt = by_id.get(ch[0])
            if nxt is None or nxt.id in visited:
                break
            visited.add(nxt.id)
            nm_low = nxt.name.lower()
            # Strictly require pointwise/elementwise kind + exact allowlisted op name + shape preservation
            if nxt.kind not in ("pointwise", "elementwise"):
                break
            if nm_low not in _STRICT_EPILOGUE_OP_NAMES:
                break
            nxt_out_shape = nxt.attrs.get("out_shape")
            # Strictly require BOTH shapes present and identical
            if base_out_shape is None or nxt_out_shape is None or tuple(nxt_out_shape) != tuple(base_out_shape):
                break
            chain_ops.append(nxt.name)
            cur_id = nxt.id
        if chain_ops:
            epilogues[n.id] = chain_ops
    return epilogues


@contextlib.contextmanager
def _aligned_eval_mode(model: nn.Module, eval_mode: bool) -> Generator[None, None, None]:
    """Temporarily set uniform eval/train mode and restore EVERY submodule's `.training` flag non-recursively (handles shared modules!)."""
    orig_modes = [(subm, bool(subm.training)) for subm in model.modules()]
    try:
        model.train(not eval_mode)
        yield
    finally:
        # Assign `.training` directly per unique module so shared submodules (e.g. frozen BN) are never overwritten by another parent!
        for subm, orig_tr in orig_modes:
            subm.training = orig_tr


@dataclass(frozen=True)
class Schedules:
    dag_work_valid: bool
    raw_dag_has_work: bool
    blueprint_summary: dict[str, Any] | None
    bp_raw: dict[str, Any] | None
    bp_val_info: dict[str, Any]
    gemm_coverage_info: dict[str, Any] | None
    kernel_schedules: list[dict[str, Any]]
    non_gemm_schedules: dict[str, Any] | None
    schedule_assignments: list[dict[str, Any]]


def plan_schedules(
    model: nn.Module,
    example_input: Any,
    raw_dag: ComputeDAG,
    device: GPU,
    *,
    dtype: str,
    eff_eval_mode: bool,
    include_backward: bool,
    max_regs_per_thread: int,
    memory_budget_mb: float | None,
    phase_scope: str,
    recompute_policy: str,
    top_k: int,
    d_rank: int,
    plan_fusion_blueprint: Callable[..., dict[str, Any]],
) -> Schedules:
    search: Search = current_policy().search
    # 2. Kernel layer: fusion blueprint + competitive dense-GEMM / exact 1x1-Conv schedule solver
    blueprint_summary: dict[str, Any] | None = None
    kernel_schedules: list[dict[str, Any]] = []
    schedule_assignments: list[dict[str, Any]] = []
    skipped_non_gemm_convs: list[dict[str, Any]] = []
    bp_raw: dict[str, Any] | None = None

    all_dag_op_ids = {int(n.id) for n in raw_dag.nodes}
    invalid_work_dag_op_ids: set[int] = set()
    required_dag_op_ids: set[int] = set()
    for nd_w in raw_dag.nodes:
        wf_v = _opt_finite_nonneg(getattr(nd_w, "W_fwd", None))
        qf_v = _opt_finite_nonneg(getattr(nd_w, "Q_fwd", None))
        if wf_v is None or qf_v is None:
            invalid_work_dag_op_ids.add(int(nd_w.id))
        elif wf_v > 0.0 or qf_v > 0.0:
            required_dag_op_ids.add(int(nd_w.id))
    raw_dag_has_work = (len(required_dag_op_ids) > 0) or (len(invalid_work_dag_op_ids) > 0)
    dag_work_valid = len(invalid_work_dag_op_ids) == 0
    bp_val_info: dict[str, Any] = _validate_blueprint_completeness(
        None,
        include_backward=include_backward,
        raw_dag_has_work=raw_dag_has_work,
        required_dag_op_ids=required_dag_op_ids,
        all_dag_op_ids=all_dag_op_ids,
        invalid_dag_op_ids=invalid_work_dag_op_ids,
    )

    if d_rank >= _DEPTH_RANK["kernel"]:
        with _aligned_eval_mode(model, eff_eval_mode):
            bp_raw = plan_fusion_blueprint(
                model,
                example_input,
                gpu=device,
                dtype=dtype,
                eval_mode=eff_eval_mode,
                include_backward=include_backward,
                recompute_policy=recompute_policy,
                memory_budget_mb=memory_budget_mb,
                max_regs_per_thread=max_regs_per_thread,
            )
        bp_val_info = _validate_blueprint_completeness(
            bp_raw,
            include_backward=include_backward,
            raw_dag_has_work=raw_dag_has_work,
            eval_mode=eff_eval_mode,
            required_dag_op_ids=required_dag_op_ids,
            all_dag_op_ids=all_dag_op_ids,
            invalid_dag_op_ids=invalid_work_dag_op_ids,
        )
        _bp_phase_raw = bp_raw.get("phase") if isinstance(bp_raw, dict) else None
        _bp_phase_eff = _bp_phase_raw if (isinstance(_bp_phase_raw, str) and _bp_phase_raw.strip()) else phase_scope
        _decl_n_ops_bp = bp_raw.get("n_ops_unfused") if isinstance(bp_raw, dict) else None
        # Persist externally verified covered-op count when external DAG proved completeness
        if _decl_n_ops_bp is None and bp_val_info["manifest_complete"]:
            _pub_n_ops_unfused: Any = int(bp_val_info.get("n_covered_ops", 0))
            _n_ops_source = "verified_from_dag"
        else:
            _pub_n_ops_unfused = _decl_n_ops_bp
            _n_ops_source = "declared" if _decl_n_ops_bp is not None else "missing"
        blueprint_summary = {
            "status": bp_raw.get("status") if isinstance(bp_raw, dict) else None,
            "phase": _bp_phase_eff,
            "eval_mode": bp_raw.get("eval_mode")
            if (isinstance(bp_raw, dict) and isinstance(bp_raw.get("eval_mode"), bool))
            else eff_eval_mode,
            "trace_error": bp_raw.get("trace_error") if isinstance(bp_raw, dict) else None,
            "generated": bp_val_info["generated"],
            "manifest_complete": bp_val_info["manifest_complete"],
            "completeness_errors": bp_val_info["completeness_errors"],
            "partial_opportunities_only": bp_val_info["partial_only"],
            "n_infeasible_kernels": bp_val_info["n_infeasible_kernels"],
            "feasible": bp_val_info["whole_plan_feasible"],
            "n_ops_unfused": _pub_n_ops_unfused,
            "n_ops_unfused_source": _n_ops_source,
            "n_kernels_fused": bp_raw.get("n_kernels_fused") if isinstance(bp_raw, dict) else None,
            "HBM_unfused_MB": bp_raw.get("HBM_unfused_MB") if isinstance(bp_raw, dict) else None,
            **(
                {"HBM_unfused_MB_raw": bp_raw.get("HBM_unfused_MB_raw")}
                if (isinstance(bp_raw, dict) and "HBM_unfused_MB_raw" in bp_raw)
                else {}
            ),
            "HBM_fused_MB": bp_raw.get("HBM_fused_MB") if isinstance(bp_raw, dict) else None,
            **(
                {"HBM_fused_MB_raw": bp_raw.get("HBM_fused_MB_raw")}
                if (isinstance(bp_raw, dict) and "HBM_fused_MB_raw" in bp_raw)
                else {}
            ),
            "HBM_reduction_x": bp_raw.get("HBM_reduction_x") if isinstance(bp_raw, dict) else None,
            "T_unfused_est_us": bp_raw.get("T_unfused_est_us") if isinstance(bp_raw, dict) else None,
            **(
                {"T_unfused_est_us_raw": bp_raw.get("T_unfused_est_us_raw")}
                if (isinstance(bp_raw, dict) and "T_unfused_est_us_raw" in bp_raw)
                else {}
            ),
            "T_fused_est_us": bp_raw.get("T_fused_est_us") if isinstance(bp_raw, dict) else None,
            **(
                {"T_fused_est_us_raw": bp_raw.get("T_fused_est_us_raw")}
                if (isinstance(bp_raw, dict) and "T_fused_est_us_raw" in bp_raw)
                else {}
            ),
            "est_speedup_x": bp_raw.get("est_speedup_x")
            if (isinstance(bp_raw, dict) and bp_val_info["whole_plan_feasible"])
            else None,
            "training_step_summary": (
                dict(bp_raw["training_step_summary"])
                if (isinstance(bp_raw, dict) and isinstance(bp_raw.get("training_step_summary"), dict))
                else (bp_raw.get("training_step_summary") if isinstance(bp_raw, dict) else None)
            ),
            "kernels": bp_raw.get("kernels", []) if isinstance(bp_raw, dict) else [],
            "backward_kernels": bp_raw.get("backward_kernels", []) if isinstance(bp_raw, dict) else [],
            "eval_cached_subgraphs": bp_raw.get("eval_cached_subgraphs", []) if isinstance(bp_raw, dict) else [],
            "warnings": bp_raw.get("warnings", []) if isinstance(bp_raw, dict) else [],
        }

        epilogue_map = _detect_gemm_epilogue_candidates(raw_dag)
        # Strictly filter to dense GEMM and exact 1x1 dense (groups==1, stride==1, padding==0, non-depthwise, non-transposed) Conv!
        eligible_gemm_nodes: list[tuple[Any, int, int, int, int]] = []

        def _is_all_int_val(raw_sp: Any, expected: int) -> bool:
            if isinstance(raw_sp, bool):
                return False
            if isinstance(raw_sp, int):
                return raw_sp == expected
            if isinstance(raw_sp, (tuple, list)) and len(raw_sp) > 0:
                return all(isinstance(v, int) and not isinstance(v, bool) and v == expected for v in raw_sp)
            return False

        for nd in raw_dag.nodes:
            if nd.kind == "gemm" and all(k in nd.attrs for k in ("m", "n", "k")):
                eligible_gemm_nodes.append(
                    (nd, int(nd.attrs.get("batch", 1)), int(nd.attrs["m"]), int(nd.attrs["n"]), int(nd.attrs["k"]))
                )
            elif nd.kind == "conv":
                req_dims = ("batch", "h_out", "w_out", "c_out", "c_in")
                missing_dims = [
                    k
                    for k in req_dims
                    if k not in nd.attrs or isinstance(nd.attrs.get(k), bool) or not isinstance(nd.attrs.get(k), int)
                ]
                raw_groups = nd.attrs.get("groups")
                raw_kh = nd.attrs.get("kh")
                raw_kw = nd.attrs.get("kw")
                raw_stride = nd.attrs.get("stride")
                raw_padding = nd.attrs.get("padding")
                is_dw = nd.attrs.get("is_depthwise")
                is_tr = nd.attrs.get("transposed")
                exact_1x1_dense = (
                    not missing_dims
                    and isinstance(raw_groups, int)
                    and not isinstance(raw_groups, bool)
                    and raw_groups == 1
                    and isinstance(raw_kh, int)
                    and not isinstance(raw_kh, bool)
                    and raw_kh == 1
                    and isinstance(raw_kw, int)
                    and not isinstance(raw_kw, bool)
                    and raw_kw == 1
                    and _is_all_int_val(raw_stride, 1)
                    and _is_all_int_val(raw_padding, 0)
                    and is_dw is False
                    and is_tr is False
                )
                if exact_1x1_dense:
                    m_v = int(nd.attrs["batch"]) * int(nd.attrs["h_out"]) * int(nd.attrs["w_out"])
                    n_v = int(nd.attrs["c_out"])
                    k_v = int(nd.attrs["c_in"])
                    eligible_gemm_nodes.append((nd, 1, m_v, n_v, k_v))
                else:
                    missing_f = missing_dims + [
                        k
                        for k, v in (
                            ("groups", raw_groups),
                            ("kh", raw_kh),
                            ("kw", raw_kw),
                            ("stride", raw_stride),
                            ("padding", raw_padding),
                            ("is_depthwise", is_dw),
                            ("transposed", is_tr),
                        )
                        if v is None
                    ]
                    skipped_non_gemm_convs.append(
                        {
                            "node_id": nd.id,
                            "op": nd.name,
                            "groups": raw_groups,
                            "kernel_size": [raw_kh, raw_kw],
                            "stride": raw_stride,
                            "padding": raw_padding,
                            "is_depthwise": is_dw,
                            "transposed": is_tr,
                            "missing_metadata": missing_f,
                            "reason": (
                                f"Incomplete conv metadata (missing: {', '.join(missing_f)})."
                                if missing_f
                                else "Strided/padded, grouped/depthwise, transposed, or spatial k>1 conv is not modeled as direct 1x1 dense GEMM."
                            ),
                        }
                    )

        def _valid_w_fwd(node_obj: Any) -> float:
            w = _opt_finite_nonneg(getattr(node_obj, "W_fwd", None))
            return w if w is not None else 0.0

        invalid_w_fwd_nodes = sum(
            1 for item in eligible_gemm_nodes if _opt_finite_nonneg(getattr(item[0], "W_fwd", None)) is None
        )
        eligible_gemm_nodes.sort(key=lambda item: _valid_w_fwd(item[0]), reverse=True)
        schedule_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        # Scale-normalized FLOP summation prevents overflow when sum(W_fwd) > 1.8e308!
        max_gemm_w = max((_valid_w_fwd(item[0]) for item in eligible_gemm_nodes), default=0.0)
        tot_gemm_flops_norm = (
            math.fsum((_valid_w_fwd(item[0]) / max_gemm_w) for item in eligible_gemm_nodes) if max_gemm_w > 0.0 else 0.0
        )
        covered_flops_norm = 0.0
        feasible_assigned_nodes = 0
        attempted_assigned_nodes = 0
        attempted_shape_dims: set[tuple[int, int, int, int]] = set()
        feasible_shape_dims: set[tuple[int, int, int, int]] = set()

        for nd, b_v, m_v, n_v, k_v in eligible_gemm_nodes:
            eps = tuple(epilogue_map.get(nd.id, ()))
            sig = (b_v, m_v, n_v, k_v, eps)
            if sig not in schedule_cache:
                if len(schedule_cache) >= search.gemm_signatures:
                    continue
                sched = solve_gemm_schedule(
                    m_v,
                    n_v,
                    k_v,
                    batch=b_v,
                    dtype=dtype,
                    device=device,
                    epilogue_ops=eps,
                    top_k=top_k,
                    target_name=f"{nd.name}(id={nd.id})",
                    max_regs_per_thread=max_regs_per_thread,
                )
                sched["node_id"] = nd.id
                sched["instance_node_ids"] = [nd.id]
                sched["instance_count"] = 1
                schedule_cache[sig] = sched
                kernel_schedules.append(sched)
            else:
                schedule_cache[sig]["instance_node_ids"].append(nd.id)
                schedule_cache[sig]["instance_count"] += 1
            best_s = schedule_cache[sig].get("best_schedule")
            attempted_assigned_nodes += 1
            attempted_shape_dims.add((b_v, m_v, n_v, k_v))
            if best_s is not None:
                feasible_assigned_nodes += 1
                feasible_shape_dims.add((b_v, m_v, n_v, k_v))
                if max_gemm_w > 0.0:
                    covered_flops_norm += _valid_w_fwd(nd) / max_gemm_w
            schedule_assignments.append(
                {
                    "node_id": nd.id,
                    "op": nd.name,
                    "shape_signature": [b_v, m_v, n_v, k_v],
                    "feasible": bool(best_s is not None),
                    "best_schedule_kind": best_s["schedule_kind"] if best_s else None,
                    "est_effective_us": best_s["est_effective_us"] if best_s else None,
                    "split_k_workspace_mib": best_s["split_k_workspace_mib"] if best_s else None,
                }
            )

        feasible_unique_sigs = sum(1 for ks in kernel_schedules if ks.get("best_schedule") is not None)
        gemm_coverage_info = {
            "total_eligible_gemm_nodes": len(eligible_gemm_nodes),
            "attempted_unique_shapes": len(attempted_shape_dims),
            "feasible_unique_shapes": len(feasible_shape_dims),
            "attempted_unique_schedule_signatures": len(kernel_schedules),
            "feasible_unique_schedule_signatures": feasible_unique_sigs,
            "unique_shapes_solved": len(feasible_shape_dims),
            "attempted_gemm_nodes": attempted_assigned_nodes,
            "assigned_gemm_nodes": feasible_assigned_nodes,
            "feasible_assigned_gemm_nodes": feasible_assigned_nodes,
            "invalid_w_fwd_nodes": invalid_w_fwd_nodes,
            "flops_coverage_pct": (
                None
                if invalid_w_fwd_nodes > 0
                else (
                    round((covered_flops_norm / tot_gemm_flops_norm) * 100.0, 1)
                    if (tot_gemm_flops_norm > 0.0 and math.isfinite(covered_flops_norm / tot_gemm_flops_norm))
                    else (100.0 if not eligible_gemm_nodes else 0.0)
                )
            ),
            "skipped_non_gemm_convs": skipped_non_gemm_convs,
        }

        # Auto-solve non-GEMM hotspots present in DAG: SDPA/Attention and exact forward Norm/Softmax reductions
        attn_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        attn_schedules: list[dict[str, Any]] = []
        red_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        red_schedules: list[dict[str, Any]] = []
        skipped_non_gemm_ops: list[dict[str, Any]] = []
        for nd in raw_dag.nodes:
            attrs = nd.attrs or {}
            if nd.kind == "sdpa":
                raw_has_mask = attrs.get("has_attn_mask")
                if raw_has_mask is not False:
                    skipped_non_gemm_ops.append(
                        {
                            "node_id": nd.id,
                            "op": nd.name,
                            "reason": (
                                "custom_attn_mask_not_modeled_in_standard_flash_solver"
                                if raw_has_mask is True
                                else "unknown_or_invalid_attn_mask_metadata"
                            ),
                        }
                    )
                    continue
                if "dropout_p" not in attrs:
                    skipped_non_gemm_ops.append(
                        {"node_id": nd.id, "op": nd.name, "reason": "unknown_sdpa_dropout_metadata"}
                    )
                    continue
                drop_p = _opt_finite_nonneg(attrs.get("dropout_p"))
                if drop_p is None or drop_p != 0.0:
                    skipped_non_gemm_ops.append(
                        {
                            "node_id": nd.id,
                            "op": nd.name,
                            "reason": f"sdpa_dropout_nonzero_or_invalid({attrs.get('dropout_p')!r})",
                        }
                    )
                    continue
                req_keys = ("batch", "h_q", "n_q", "n_kv", "d_qk")
                if not all(
                    k in attrs and isinstance(attrs[k], int) and not isinstance(attrs[k], bool) and attrs[k] > 0
                    for k in req_keys
                ):
                    skipped_non_gemm_ops.append(
                        {"node_id": nd.id, "op": nd.name, "reason": "incomplete_sdpa_shape_metadata"}
                    )
                    continue
                raw_hkv = attrs.get("inferred_h_kv") if attrs.get("inferred_h_kv") is not None else attrs.get("h_kv")
                raw_dv = attrs.get("d_v")
                raw_causal = attrs.get("is_causal")
                if (
                    raw_hkv is None
                    or isinstance(raw_hkv, bool)
                    or not isinstance(raw_hkv, int)
                    or raw_hkv <= 0
                    or raw_dv is None
                    or isinstance(raw_dv, bool)
                    or not isinstance(raw_dv, int)
                    or raw_dv <= 0
                    or not isinstance(raw_causal, bool)
                ):
                    skipped_non_gemm_ops.append(
                        {"node_id": nd.id, "op": nd.name, "reason": "incomplete_sdpa_kv_or_causal_metadata"}
                    )
                    continue
                b_a, hq_a, hkv_a = int(attrs["batch"]), int(attrs["h_q"]), int(raw_hkv)
                nq_a, nkv_a, dqk_a, dv_a = int(attrs["n_q"]), int(attrs["n_kv"]), int(attrs["d_qk"]), int(raw_dv)
                if hq_a % hkv_a != 0:
                    skipped_non_gemm_ops.append(
                        {"node_id": nd.id, "op": nd.name, "reason": f"indivisible_gqa_heads(hq={hq_a},hkv={hkv_a})"}
                    )
                    continue
                sig_a = (b_a, hq_a, hkv_a, nq_a, nkv_a, dqk_a, dv_a, raw_causal, False, 0.0)
                if sig_a in attn_cache:
                    attn_cache[sig_a]["instance_node_ids"].append(nd.id)
                    attn_cache[sig_a]["instance_count"] += 1
                elif len(attn_schedules) < search.attention_signatures:
                    sched_a = solve_attention_schedule(
                        batch=b_a,
                        num_q_heads=hq_a,
                        num_kv_heads=hkv_a,
                        q_len=nq_a,
                        kv_len=nkv_a,
                        head_dim=dqk_a,
                        v_head_dim=dv_a,
                        causal=raw_causal,
                        dtype=dtype,
                        # The trace holds dense Q/K/V with one execution dtype.
                        # A standalone decode template cannot change their layout.
                        kv_dtype=None,
                        mla_kv_lora_rank=None,
                        paged_kv_block_size=None,
                        device=device,
                        top_k=top_k,
                        max_regs_per_thread=max_regs_per_thread,
                        target_name=f"{nd.name}(id={nd.id})",
                    )
                    sched_a["node_id"] = nd.id
                    sched_a["instance_node_ids"] = [nd.id]
                    sched_a["instance_count"] = 1
                    attn_cache[sig_a] = sched_a
                    attn_schedules.append(sched_a)
                else:
                    skipped_non_gemm_ops.append(
                        {"node_id": nd.id, "op": nd.name, "reason": "exceeded_unique_attention_cap"}
                    )
            else:
                nm_low = nd.name.lower()
                red_kind: str | None = None
                if nm_low in _EXACT_RMSNORM_OPS:
                    red_kind = "rmsnorm"
                elif nm_low in _EXACT_LAYERNORM_OPS:
                    red_kind = "layernorm"
                elif nm_low in _EXACT_SOFTMAX_OPS:
                    if attrs.get("is_last_dim") is not True:
                        skipped_non_gemm_ops.append(
                            {"node_id": nd.id, "op": nd.name, "reason": "non_last_dim_or_unknown_softmax_axis"}
                        )
                        continue
                    red_kind = "softmax"
                if red_kind is not None:
                    out_sh = attrs.get("out_shape") or (attrs.get("in_shapes") or (None,))[0]
                    if not isinstance(out_sh, (tuple, list)) or len(out_sh) < 1:
                        skipped_non_gemm_ops.append({"node_id": nd.id, "op": nd.name, "reason": "missing_tensor_shape"})
                        continue
                    dims_int = [int(d) for d in out_sh]
                    if any(d <= 0 for d in dims_int):
                        skipped_non_gemm_ops.append(
                            {"node_id": nd.id, "op": nd.name, "reason": "non_positive_tensor_dim"}
                        )
                        continue
                    if red_kind in ("rmsnorm", "layernorm"):
                        norm_sh = attrs.get("normalized_shape")
                        if not isinstance(norm_sh, (tuple, list)) or len(norm_sh) < 1 or len(norm_sh) > len(dims_int):
                            skipped_non_gemm_ops.append(
                                {"node_id": nd.id, "op": nd.name, "reason": "missing_normalized_shape_metadata"}
                            )
                            continue
                        norm_dims = [int(d) for d in norm_sh]
                        if dims_int[-len(norm_dims) :] != norm_dims:
                            skipped_non_gemm_ops.append(
                                {"node_id": nd.id, "op": nd.name, "reason": "normalized_shape_mismatch"}
                            )
                            continue
                        h_dim = 1
                        for d_v in norm_dims:
                            h_dim *= d_v
                        n_rows = 1
                        for d_v in dims_int[: -len(norm_dims)]:
                            n_rows *= d_v
                    else:
                        h_dim = dims_int[-1]
                        n_rows = 1
                        for d_v in dims_int[:-1]:
                            n_rows *= d_v
                    sig_r = (red_kind, n_rows, h_dim)
                    if sig_r in red_cache:
                        red_cache[sig_r]["instance_node_ids"].append(nd.id)
                        red_cache[sig_r]["instance_count"] += 1
                    elif len(red_schedules) < search.reduction_signatures:
                        sched_r = solve_fused_reduction_schedule(
                            num_rows=n_rows,
                            hidden_dim=h_dim,
                            op_kind=red_kind,
                            dtype=dtype,
                            device=device,
                            top_k=top_k,
                            max_regs_per_thread=max_regs_per_thread,
                            target_name=f"{nd.name}(id={nd.id})",
                        )
                        sched_r["node_id"] = nd.id
                        sched_r["instance_node_ids"] = [nd.id]
                        sched_r["instance_count"] = 1
                        red_cache[sig_r] = sched_r
                        red_schedules.append(sched_r)
                    else:
                        skipped_non_gemm_ops.append(
                            {"node_id": nd.id, "op": nd.name, "reason": "exceeded_unique_reduction_cap"}
                        )
        non_gemm_schedules: dict[str, Any] | None = {
            "attention": attn_schedules,
            "reduction": red_schedules,
            "skipped_non_gemm_ops": skipped_non_gemm_ops,
        }
    else:
        gemm_coverage_info = None
        non_gemm_schedules = None

    return Schedules(
        dag_work_valid=dag_work_valid,
        raw_dag_has_work=raw_dag_has_work,
        blueprint_summary=blueprint_summary,
        bp_raw=bp_raw,
        bp_val_info=bp_val_info,
        gemm_coverage_info=gemm_coverage_info,
        kernel_schedules=kernel_schedules,
        non_gemm_schedules=non_gemm_schedules,
        schedule_assignments=schedule_assignments,
    )
