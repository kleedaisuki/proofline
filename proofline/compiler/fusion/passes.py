"""Fusion planning: passes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch.nn as nn

from proofline.compiler.fusion.contracts import KernelContract
from proofline.graph.autodiff_bounds import (
    ComputeDAG,
    OpNode,
)
from proofline.hardware.devices import GPU


@dataclass(frozen=True, slots=True)
class BackwardProblem:
    contracts: list[KernelContract]
    fwd_meta_list: list[dict[str, Any]]
    by_id: dict[int, OpNode]
    roles: dict[int, tuple[str, int]]
    eval_inv_ids: set[int]
    node_to_out_kidx: dict[int, int]
    cut_edges: list[dict[str, Any]]
    device: GPU
    b_elem: float
    dtype: str
    recompute_policy: str
    memory_budget_mb: float | None
    max_regs_per_thread: int
    output_node_ids: set[int]
    diff_output_node_ids: Sequence[int] | None
    input_grad_policy: str


@dataclass(frozen=True, slots=True)
class Resources:
    bw: float
    f_alu: float
    f_sfu: float
    f_tc: float
    hbm_fast_bytes: float
    l2_b: float
    max_warps_sm: float
    reg_file_words: int
    safe_dt: str | None
    smem_limit_b: float
    tau_g: float


@dataclass(frozen=True, slots=True)
class Liveness:
    live_cotangents_for_kernel: Callable[[int], tuple[list[str], float]]
    node_live_dw: Callable[[OpNode], bool]
    node_live_dx: Callable[[OpNode], bool]
    dw_kid_of: dict[int, str | None]
    dx_kid_of: dict[int, str | None]
    dx_terminal_kid_of: dict[int, str | None]
    externalized_pids: set[int]
    fa_operand_prods_of: dict[int, dict[str, Any]]
    grad_cut_edge_keys: set[tuple[int, int, int]]
    live_knodes_of: dict[int, list[OpNode]]
    n_fwd: int
    prep_kid_of: dict[int, str | None]


@dataclass(frozen=True, slots=True)
class Primals:
    add_bwd_buffer_primal: Callable[[str, tuple[Any, ...], str, float], None]
    get_ext_tid: Callable[[dict[str, Any]], str]
    producer_recompute_profile: Callable[[int], tuple[str, str, bool, bool, float, float]]
    bwd_buf_input_labels: dict[str, list[str]]
    bwd_buf_read_bytes: dict[str, float]
    cand_map: dict[str, dict[str, Any]]
    cand_order: list[str]
    fwd_extra_writes: dict[int, list[tuple[str, float]]]


@dataclass(frozen=True, slots=True)
class Retention:
    collect_replay_closure: Callable[[int, set[str], set[str]], dict[str, Any]]
    entry_by_tid: dict[str, dict[str, Any]]
    memory_budget_exceeded: bool
    orig_direct_consumers: dict[str, set[str]]
    planned_entries: list[dict[str, Any]]


@dataclass(frozen=True, slots=True)
class Replay:
    bwd_recompute_flops: dict[str, float]
    bwd_recompute_labels: dict[str, list[str]]
    bwd_saved_input_labels: dict[str, list[str]]
    bwd_saved_read_bytes: dict[str, float]
    bwd_store_all_read_bytes: dict[str, float]
    replay_edges: list[dict[str, Any]]
    replay_kernels_map: dict[str, dict[str, Any]]
    replay_raw_work: dict[str, dict[str, float]]


@dataclass(frozen=True, slots=True)
class ForwardTotals:
    tot_hbm_after: float
    tot_hbm_before: float
    tot_t_after: float
    tot_t_before: float


@dataclass(frozen=True, slots=True)
class FanIn:
    dx_output_labels_for_knodes: Callable[[list[OpNode], KernelContract], tuple[list[str], float, bool]]
    fwd_k_fanin_info: dict[int, list[tuple[str, int, float]]]
    fwd_tensor_consumers: dict[tuple[str, str], list[dict[str, Any]]]


@dataclass(frozen=True, slots=True)
class Gradients:
    bwd_cut_edges: list[dict[str, Any]]
    bwd_kernels: list[dict[str, Any]]
    bwd_raw_work: dict[str, dict[str, float]]
    dw_param_producers: dict[int, list[tuple[dict[str, Any], float]]]
    dw_rolled_gated_only_fk: set[int]
    dw_train_params_by_kid: dict[str, dict[int, float]]


@dataclass(frozen=True, slots=True)
class ForwardProblem:
    model: nn.Module
    dag: ComputeDAG
    nodes: list[OpNode]
    by_id: dict[int, OpNode]
    roles: dict[int, tuple[str, int]]
    output_node_ids: set[int]
    mutated_external_node_ids: set[int]
    warnings_list: list[str]
    eval_mode: bool
    include_backward: bool
    device: GPU
    dtype: str
    b_elem: float
    f_tc: float
    f_alu: float
    bw: float
    tau_g: float
    l2_b: float
    max_regs_per_thread: int
    max_halo_radius: int | None
    max_halo_overhead_pct: float
    memory_budget_mb: float | None
    recompute_policy: str
    phase: str
    emit_tensorlean: bool


@dataclass(frozen=True, slots=True)
class Partition:
    active_nodes: list[OpNode]
    eval_inv_ids: set[int]
    raw_groups: list[tuple[str, list[OpNode], dict[str, Any] | None]]


@dataclass(frozen=True, slots=True)
class ForwardPlan:
    cache_consumer_edges: list[tuple[int, int]]
    cache_read_bytes_total: float
    contracts: list[KernelContract]
    extra_internal_cut_edges: list[dict[str, Any]]
    fwd_meta_list: list[dict[str, Any]]
    node_to_gidx: dict[int, int]
    node_to_in_kidx: dict[int, int]
    node_to_out_kidx: dict[int, int]


@dataclass(frozen=True, slots=True)
class Boundary:
    cut_edges: list[dict[str, Any]]
    eval_cached: list[dict[str, Any]]


@dataclass(frozen=True, slots=True)
class StepCost:
    any_infeasible: bool
    backward_kernels: list[dict[str, Any]]
    bwd_cut_edges: list[dict[str, Any]]
    est_speedup_x: float
    hbm_red_x: float
    saved_activations: list[dict[str, Any]]
    status: str
    tot_hbm_after: float
    tot_hbm_before: float
    tot_t_after: float
    tot_t_before: float
    training_step_summary: dict[str, Any] | None


@dataclass(frozen=True, slots=True)
class AdjointGroup:
    """Live gradient I/O and branch costs of one non-attention contract."""

    fk_idx: int
    kid: str
    fkc: KernelContract
    fmeta: dict[str, Any]
    g_kind: str
    knodes: list[OpNode]
    dx_kid: str | None
    dw_kid: str | None
    op_ids: list[int]
    live_cots: list[str]
    seen_train_params_k: dict[int, float]
    dx_has_ext_grad_out: bool
    dx_out_labels: list[str]
    fanin_items: list[tuple[str, int, float]]
    fanin_extra_launches: int
    w_dx_raw: float
    w_dw_raw: float
    out_b_tot: float
    param_read_b: float
    grad_param_b: float
    seen_in_b: float
    dx_grad_out_b: float
    fanin_fused_extra_hbm: float
    fanin_add_flops: float
    fanin_unfused_extra_hbm: float
