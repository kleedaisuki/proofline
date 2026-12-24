"""
formal_prover -- Non-circular Z3 SMT + SymPy + Lean 4 L1 formal lower-bound prover.

Implements the strict three-way L1 boundary:
  1. Unconditional L1 Floor (`prove_unconditional_l1_z3`, `emit_unconditional_l1_lean4`):
     Schedule-invariant physical laws ONLY:
       - Per-node mixed-precision shared Tensor Core conservation (with optional TC->ALU offload)
       - Mixed-precision vector ALU + multi-class SFU emulation (exact Farkas duality)
       - Simultaneous unified K-tier memory hierarchy conservation (GPU, CPU 3-level, Apple Silicon)
         including pigeonhole capacity spill and Theorem 5.1 multi-op Hong-Kung / SDPA I/O
       - Exact reverse-mode AD DAG causality (no artificial global fwd/bwd barrier)
       - Convex fractional activation recovery LP (0 <= r_i <= 1) in training
  2. Schedule-Conditioned L1 Bound (`prove_schedule_l1_z3`, `emit_schedule_l1_lean4`):
     Explicitly parameterized by `ScheduleSpec`:
       - Heterogeneous & homogeneous SM Pigeonhole CTA Wave Quantization
       - Split-K, Stream-K, cross-stage concurrency, SMEM occupancy feasibility
       - Transposable weight-stationary TPU MXU padding and Split-K merge barriers
  3. Equivalence-Class L1 Floor (`prove_equivalence_l1_z3`, `prove_rewrite_family_z3`):
     Explicitly parameterized by `EquivalenceContract` covering `fixed_dag`, `exact_cse`,
     `algebraic` (matrix-chain reassociation with exact bottom-up AD work), `frozen_weights`
     (PR #10 LoRA folding), and `decode_steps` (PR #10 autoregressive KV-cache reuse).

All Z3 proofs use exact rational arithmetic (`z3.Q`) with zero-slack refutation (`T < T*` UNSAT)
and exact tightness witness (`T == T*` SAT). All Lean 4 certificates are standalone `import Std`
operational per-tick proofs verified under `lean -DwarningAsError=true`.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from z3 import ArithRef, BoolRef

try:
    import sympy as sp
except ImportError:  # pragma: no cover - optional [formal] dependency
    sp = None  # type: ignore[assignment]

try:
    import z3
except ImportError:  # pragma: no cover - optional [formal] dependency
    z3 = None  # type: ignore[assignment]

from proofline.compiler.canonical import canonicalize_dag, evaluate_canonical_bounds
from proofline.compiler.graph_rewrites import (
    RewriteGroup,
    enumerate_equivalence_candidates,
)
from proofline.graph.autodiff_bounds import ComputeDAG, evaluate_dag_bounds
from proofline.graph.ir import OpNode
from proofline.graph.l1_contracts import (
    EquivalenceContract,
    L1Certificate,
    ScheduleSpec,
    ceil_int,
    classify_node_units_exact,
    device_alu_flops,
    device_memory_tiers,
    device_sfu_ops_per_sec,
    device_tc_flops,
    exact_ad_critical_path_ps,
    floor_int,
    heterogeneous_pigeonhole_wave_work,
    rat_ceil_int,
    rat_floor_int,
    resolve_node_precision,
)
from proofline.graph.lean_utils import find_lean_bin as _find_lean_bin  # noqa: F401 (legacy import)
from proofline.graph.lean_utils import safe_lean_ident as _safe_ident
from proofline.graph.lean_utils import write_and_verify_lean
from proofline.graph.phase import Phase
from proofline.graph.storage import StorageLayout, storage_layout
from proofline.graph.trace import require_complete_dag
from proofline.hardware.devices import GPU, _dtype_key, dtype_bytes
from proofline.hardware.memory_tier import (
    CacheRegime,
    ResolvedInterface,
    resolve_interfaces,
)
from proofline.hardware.microarch import (
    evaluate_microarch_dag,
    fuse_stage_dag,
    spill_bandwidth_bps,
)
from proofline.hardware.microarch_policy import current_policy

_GIB = float(1024**3)
_PS_PER_S = 10**12
_NS_PER_S = 10**9
_PS_PER_US = 10**6
_PS_PER_NS = 10**3


def _require_z3() -> None:
    if z3 is None:
        raise ImportError("z3-solver is required for Z3 proofs; install `proofline[formal]`.")


def _q(num: int, den: int = 1) -> Any:
    """Exact arbitrary-precision Z3 rational `num / den` (zero float rounding)."""
    _require_z3()
    if den <= 0:
        raise ValueError(f"Denominator must be positive, got {den}")
    return z3.Q(int(num), int(den))


def _q_frac(frac: Fraction) -> Any:
    _require_z3()
    return z3.Q(int(frac.numerator), int(frac.denominator))


def _r(val: float, scale: float = 1.0) -> Any:
    """Legacy helper retained for compatibility; always emits exact `z3.Q` via Fraction."""
    _require_z3()
    if not math.isfinite(val):
        raise ValueError(f"Non-finite Z3 value: {val!r}")
    if scale != 1.0:
        return z3.Q(int(math.floor(max(val, 0.0) * scale)), 1)
    frac = Fraction(float(val)).limit_denominator(10**12)
    return z3.Q(frac.numerator, frac.denominator)


def _assert_certifiable_dag(dag: ComputeDAG) -> None:
    """Reject incomplete traces or unverified signature-heuristic custom ops before formal certification."""
    require_complete_dag(dag)
    auto_ops = dag.notes.get("auto_inferred_ops")
    if isinstance(auto_ops, dict):
        unverified = [
            k for k, v in auto_ops.items() if isinstance(v, str) and v.endswith("signature_synthesis")
        ]
        if unverified:
            raise ValueError(
                f"Cannot formally certify DAG containing signature-guessed opaque op(s) {unverified}; "
                "supply an explicit CustomOpSpec or sibling *_ref implementation."
            )
    for n in dag.nodes:
        if n.attrs.get("unverified_signature_heuristic"):
            raise ValueError(
                f"Cannot formally certify DAG containing unverified heuristic op {n.name!r}; "
                "supply an explicit CustomOpSpec or sibling *_ref implementation."
            )


# ---------------------------------------------------------------------------
# Exact Boundary Bytes, Theorem 5.1 K-Tier Hong-Kung / SDPA I/O & AD Helpers
# ---------------------------------------------------------------------------


def _dag_storage_layout(dag: ComputeDAG) -> StorageLayout | None:
    """Resolve optional requested-vs-traced StorageLayout (e.g. fp8/w4a16/w4a8/nvfp4)."""
    width = dag.notes.get("trace_width")
    dtype_key = dag.notes.get("dtype_key")
    if width is None or not dtype_key:
        return None
    return storage_layout(dtype_key, dag.dtype, int(width))


def _dag_boundary_bytes(dag: ComputeDAG, mode: Phase) -> dict[str, int]:
    """Exact integer boundary & gradient-mask byte totals, honoring StorageLayout scaling (fixes B10)."""
    layout = _dag_storage_layout(dag)
    w_scale = float(layout.weight_scale) if layout is not None else 1.0
    a_scale = float(layout.activation_scale) if layout is not None else 1.0

    in_b = floor_int(float(dag.input_bytes) * a_scale)
    out_b = floor_int(float(dag.output_bytes) * a_scale)
    param_b = floor_int(float(dag.param_bytes) * w_scale)

    def _scaled_node_q(node: OpNode) -> int:
        if w_scale == 1.0 and a_scale == 1.0:
            return floor_int(node.Q_fwd)
        p_read = (
            sum(node.attrs["param_root_bytes"].values())
            if "param_root_bytes" in node.attrs
            else float(node.attrs.get("param_bytes", 0.0))
        )
        p_clamped = min(float(node.Q_fwd), max(0.0, float(p_read)))
        a_part = max(0.0, float(node.Q_fwd) - p_clamped)
        return floor_int(p_clamped * w_scale + a_part * a_scale)

    fwd_traffic = sum(_scaled_node_q(n) for n in dag.nodes)

    all_parent_ids: set[int] = set()
    for n in dag.nodes:
        all_parent_ids.update(n.parents)
    roots = [n for n in dag.nodes if not n.parents]
    leaves = [n for n in dag.nodes if n.id not in all_parent_ids]

    has_dx = any(n.requires_grad_in for n in dag.nodes)
    has_dw = any(n.requires_grad_param or n.W_bwd_dw > 0.0 for n in dag.nodes)
    has_grad = has_dx or has_dw

    raw_diff_in = getattr(dag, "diff_input_bytes", None)
    if raw_diff_in is None:
        raw_diff_in = dag.notes.get("diff_input_bytes")
    has_explicit_gb = bool(
        dag.notes.get("has_grad_boundary")
        or (raw_diff_in is not None and float(raw_diff_in) > 0.0)
        or (getattr(dag, "trainable_param_bytes", 0.0) > 0.0)
        or (getattr(dag, "diff_output_bytes", 0.0) > 0.0)
    )
    if has_explicit_gb and raw_diff_in is not None:
        diff_in_b = floor_int(float(raw_diff_in) * a_scale)
    elif roots and all(n.requires_grad_in for n in roots):
        diff_in_b = in_b
    else:
        diff_in_b = 0

    raw_train_p = getattr(dag, "trainable_param_bytes", None)
    if raw_train_p is None:
        raw_train_p = dag.notes.get("trainable_param_bytes")
    if has_explicit_gb and raw_train_p is not None:
        train_param_b = floor_int(float(raw_train_p) * w_scale)
    elif not has_dw:
        train_param_b = 0
    else:
        non_train_p = sum(
            floor_int(float(n.attrs.get("param_bytes", 0.0)) * w_scale)
            for n in dag.nodes
            if not n.requires_grad_param and float(n.attrs.get("param_bytes", 0.0)) > 0.0
        )
        if non_train_p == 0:
            train_param_b = param_b
        else:
            train_p_nodes = sum(
                floor_int(float(n.attrs.get("param_bytes", 0.0)) * w_scale)
                for n in dag.nodes
                if n.requires_grad_param
            )
            train_param_b = min(param_b, train_p_nodes)

    raw_diff_out = getattr(dag, "diff_output_bytes", None)
    if raw_diff_out is None:
        raw_diff_out = dag.notes.get("diff_output_bytes")
    if has_explicit_gb and raw_diff_out is not None:
        diff_out_b = floor_int(float(raw_diff_out) * a_scale)
    elif not has_grad:
        diff_out_b = 0
    elif leaves and all(n.requires_grad_in or n.requires_grad_param for n in leaves):
        diff_out_b = out_b
    else:
        diff_out_b = min(
            out_b,
            sum(
                floor_int(float(n.attrs.get("out_bytes", 0.0)) * a_scale)
                for n in leaves
                if n.requires_grad_in or n.requires_grad_param
            ),
        )

    is_pers = False
    is_bwd = mode is not Phase.FORWARD
    eff_param_read = param_b if is_pers else min(param_b, fwd_traffic)
    q_reads = in_b + eff_param_read + (diff_out_b if (is_bwd and has_grad) else 0)
    q_writes = out_b + ((train_param_b + diff_in_b) if (is_bwd and has_grad) else 0)

    return {
        "in_bytes": in_b,
        "out_bytes": out_b,
        "param_bytes": param_b,
        "fwd_traffic": fwd_traffic,
        "diff_in_bytes": diff_in_b,
        "trainable_param_bytes": train_param_b,
        "diff_out_bytes": diff_out_b,
        "has_grad": 1 if has_grad else 0,
        "q_reads": q_reads,
        "q_writes": q_writes,
    }


def _sdpa_f_seg_exact(L: float, d_out: float, d_eff_sq: float) -> float:
    """Exact segment-capacity upper bound for SDPA (matches `graph.cpp:sdpa_f_seg_exact`)."""
    if L <= 0.0 or d_out <= 0.0 or d_eff_sq <= 0.0 or not math.isfinite(L):
        return 0.0

    def _eval_u(u: float) -> float:
        r = max(0.0, L - u)
        fused = (d_out * r * r) / (4.0 * d_eff_sq)
        mat = min(d_out * u, 0.5 * r * math.sqrt(max(0.0, u)))
        return fused + mat

    u_sw = max(0.0, min(L, L + 2.0 * d_out * d_out - 2.0 * d_out * math.sqrt(L + d_out * d_out)))
    best = max(_eval_u(0.0), _eval_u(u_sw), _eval_u(L))
    u_hi = L / 3.0
    if u_sw < u_hi:
        l_32 = L * math.sqrt(L)
        kappa = (d_out * math.sqrt(L)) / (4.0 * d_eff_sq)

        def _h(y: float) -> float:
            one_m = 1.0 - y * y
            return l_32 * (kappa * one_m * one_m + 0.5 * one_m * y)

        def _hp(y: float) -> float:
            y2 = y * y
            return l_32 * (-4.0 * kappa * y * (1.0 - y2) + 0.5 * (1.0 - 3.0 * y2))

        lo = math.sqrt(max(0.0, u_sw / L))
        hi = 1.0 / math.sqrt(3.0)
        if _hp(lo) > 0.0:
            for _ in range(48):
                mid = 0.5 * (lo + hi)
                if _hp(mid) > 0.0:
                    lo = mid
                else:
                    hi = mid
            best = max(best, _h(0.5 * (lo + hi)))
    # Conservative 1 + 1e-12 multiplier on f_seg ensures r = work / f_seg never overestimates.
    return best * (1.0 + 1e-12)


def _node_elem_bytes(
    node: OpNode,
    device: GPU,
    dag_dtype: str,
    *,
    layout: StorageLayout | None = None,
) -> tuple[float, float, float]:
    """Per-node (b_a, b_b, b_c) operand byte widths, honoring StorageLayout (fixes B11)."""
    prec = resolve_node_precision(node, device, dag_dtype)
    default_b = float(max(1, int(math.ceil(dtype_bytes(prec.compute_dtype)))))
    in_el = prec.elem_bytes_in
    b_a = float(in_el[0]) if len(in_el) >= 1 and in_el[0] > 0 else default_b
    b_b = float(in_el[1]) if len(in_el) >= 2 and in_el[1] > 0 else b_a
    b_c = float(prec.elem_bytes_out) if prec.elem_bytes_out > 0 else default_b
    if layout is not None and (layout.weight_scale != 1.0 or layout.activation_scale != 1.0):
        has_param = bool(node.attrs.get("param_bytes", 0.0) or node.attrs.get("param_root_bytes"))
        b_a *= float(layout.activation_scale)
        b_b *= float(layout.weight_scale if has_param else layout.activation_scale)
        b_c *= float(layout.activation_scale)
    return b_a, b_b, b_c


def _tier_hk_bytes(
    nodes: Sequence[OpNode],
    iface: ResolvedInterface,
    mode: Phase,
    device: GPU,
    dag_dtype: str,
    is_warm: bool,
    *,
    persistent_internal: bool = False,
    layout: StorageLayout | None = None,
) -> int:
    """Theorem 5.1 multi-operator superadditive Hong-Kung / SDPA I/O lower bound [bytes] on `iface`."""
    m_dom_raw = iface.capacity_below_domain
    if not math.isfinite(m_dom_raw) or m_dom_raw <= 0.0:
        return 0
    # Conservative ceiling on fast capacity ensures we NEVER overestimate tiled spill!
    m_dom = float(ceil_int(m_dom_raw))
    p_eff = max(1.0, float(iface.effective_domains))
    include_bwd = mode is not Phase.FORWARD
    is_pers = False
    n_nodes = len(nodes)

    best_q = 0.0
    for s in (m_dom, 2.0 * m_dom, 4.0 * m_dom):
        r_sum = 0.0
        L = m_dom + s
        for idx, node in enumerate(nodes):
            is_internal = persistent_internal and (idx + 1 < n_nodes)
            if node.kind == "gemm":
                m = float(node.attrs.get("m", 0) or 0)
                n = float(node.attrs.get("n", 0) or 0)
                k = float(node.attrs.get("k", 0) or 0)
                batch = float(node.attrs.get("batch", 1) or 1)
                if m > 0.0 and n > 0.0 and k > 0.0 and batch > 0.0:
                    b_a, b_b, b_c = _node_elem_bytes(node, device, dag_dtype, layout=layout)
                    b_prod = math.sqrt(b_a * b_b * b_c)
                    aliased = bool(node.attrs.get("aliased_ab", False))
                    out_mat = bool(node.attrs.get("output_materialized", True)) and not is_internal
                    w_mul = batch * m * n * k
                    # Forward segment ratio
                    if out_mat:
                        if aliased:
                            f_seg = (2.0 * math.sqrt(2.0) / (min(b_a, b_b) * math.sqrt(b_c))) * ((L / 3.0) ** 1.5)
                        else:
                            f_seg = (1.0 / b_prod) * ((L / 3.0) ** 1.5)
                    else:
                        part_m = 2.0 if aliased else 1.0
                        comp_m = 4.0 if aliased else 1.0
                        f_part = part_m * (((m_dom + L) / 3.0) ** 1.5) / b_prod
                        f_comp = comp_m * (L * L) / (4.0 * k * b_a * b_b)
                        f_seg = f_part + f_comp
                    if f_seg > 0.0:
                        r_sum += w_mul / f_seg
                    # Backward segment ratio
                    if include_bwd and (node.requires_grad_in or node.requires_grad_param):
                        if aliased:
                            b_mult = 1.0
                        else:
                            b_mult = (1.0 if node.requires_grad_in else 0.0) + (
                                1.0 if node.requires_grad_param else 0.0
                            )
                        f_seg_b = (1.0 / b_prod) * ((L / 3.0) ** 1.5)
                        if f_seg_b > 0.0 and b_mult > 0.0:
                            r_sum += (b_mult * w_mul) / f_seg_b
            elif node.kind == "sdpa":
                n_q = float(node.attrs.get("n_q", node.attrs.get("m", 0)) or 0)
                n_k = float(node.attrs.get("n_kv", node.attrs.get("n", 0)) or 0)
                b_heads = float(node.attrs.get("b_heads", 1) or 1)
                d_q = float(node.attrs.get("d_qk", node.attrs.get("d", 0)) or 0)
                d_v = float(node.attrs.get("d_v", d_q) or d_q)
                if n_q > 0.0 and n_k > 0.0 and b_heads > 0.0 and d_q > 0.0 and d_v > 0.0:
                    b_a, b_b, b_c = _node_elem_bytes(node, device, dag_dtype, layout=layout)
                    b_min = min(b_a, b_b, b_c)
                    causal = bool(node.attrs.get("is_causal", False))
                    if not causal:
                        pairs_h = n_q * n_k
                    elif n_q <= n_k:
                        pairs_h = 0.5 * n_q * (n_q + 1.0)
                    else:
                        pairs_h = n_k * n_q - 0.5 * n_k * (n_k - 1.0)
                    n_pairs = b_heads * pairs_h
                    l_words = L / b_min
                    d_eff_sq = (d_q + d_v) ** 2 if d_v <= d_q else 4.0 * d_q * d_v
                    f_seg = _sdpa_f_seg_exact(l_words, d_v, d_eff_sq)
                    if f_seg > 0.0:
                        r_sum += (n_pairs * d_v) / f_seg
                    if include_bwd and node.requires_grad_in:
                        d_out_b = d_v + 2.0 * d_q
                        d_q_b = 2.0 * d_q + d_v
                        d_k_b = 2.0 * d_q + 2.0 * d_v
                        d_dqdk_sq = (2.0 * d_q + d_v) ** 2
                        d_eff_b = min(d_q_b * d_k_b, d_dqdk_sq + d_eff_sq)
                        f_seg_b = _sdpa_f_seg_exact(l_words, d_out_b, d_eff_b)
                        if f_seg_b > 0.0:
                            r_sum += (n_pairs * d_out_b) / f_seg_b
        if r_sum > 0.0:
            if p_eff == 1.0:
                q_s = s * (math.ceil(r_sum) - 1.0) - (m_dom if is_warm else 0.0)
            else:
                q_s = s * r_sum - (s + (m_dom if is_warm else 0.0)) * p_eff
            if q_s > best_q:
                best_q = q_s

    # Honor explicit scalar Q_hk on hand-built legacy nodes lacking geometric shapes.
    if iface.tier_class == "main_memory":
        mono_fwd_max = 0.0
        mono_bwd_max = 0.0
        for node in nodes:
            has_geom = (node.kind == "gemm" and (node.attrs.get("m", 0) or 0) > 0) or (
                node.kind == "sdpa" and (node.attrs.get("n_q", node.attrs.get("m", 0)) or 0) > 0
            )
            if not has_geom:
                if node.Q_hk_fwd > node.Q_fwd:
                    mono_fwd_max = max(mono_fwd_max, float(node.Q_hk_fwd))
                if include_bwd and (node.requires_grad_in or node.requires_grad_param) and node.Q_hk_bwd > node.Q_bwd_store:
                    mono_bwd_max = max(mono_bwd_max, float(node.Q_hk_bwd))
        if mono_fwd_max > 0.0 or mono_bwd_max > 0.0:
            best_q = max(best_q, mono_fwd_max + (mono_bwd_max if is_pers else 0.0), mono_bwd_max)

    return floor_int(best_q)


def _resolve_tier_residency(
    ifaces: Sequence[ResolvedInterface],
    cache_regime: CacheRegime,
    tier_residency: CacheRegime | Sequence[CacheRegime] | None,
) -> tuple[CacheRegime, ...]:
    if isinstance(tier_residency, str):
        if tier_residency not in ("cold", "warm"):
            raise ValueError(f"invalid cache_regime/tier_residency {tier_residency!r}")
        cache_regime = tier_residency
        tier_residency = None
    if tier_residency is not None:
        if len(tier_residency) != len(ifaces):
            raise ValueError(
                f"tier_residency length ({len(tier_residency)}) must match active interfaces ({len(ifaces)})"
            )
        out: list[CacheRegime] = []
        for iface, reg in zip(ifaces, tier_residency):
            if iface.tier_class == "host_interconnect":
                out.append("warm")
            elif not iface.persists_below:
                out.append("cold")
            else:
                out.append(reg)
        return tuple(out)
    out = []
    for iface in ifaces:
        if iface.tier_class == "host_interconnect":
            out.append("warm")
        elif cache_regime == "warm" and iface.persists_below:
            out.append("warm")
        else:
            out.append("cold")
    return tuple(out)


def _add_exact_ad_dag_constraints(
    ctx_add: Callable[[BoolRef, str], None],
    nodes: Sequence[OpNode],
    dag_notes: Mapping[str, Any],
    mode: Phase,
    tau_launch_ps: int,
    T_ps: Any,
    *,
    single_scalar_loss: bool = False,
) -> None:
    """Axiom [A4]: Exact reverse-mode AD DAG causality with zero bogus global barrier (fixes B9)."""
    n_nodes = len(nodes)
    if n_nodes == 0:
        return
    id_to_idx: dict[int, int] = {node.id: i for i, node in enumerate(nodes)}
    parents: list[tuple[int, ...]] = [
        tuple(id_to_idx[p] for p in dict.fromkeys(node.parents) if p in id_to_idx)
        for node in nodes
    ]
    children: list[list[int]] = [[] for _ in range(n_nodes)]
    for i, ps in enumerate(parents):
        for p in ps:
            children[p].append(i)

    s_fwd = [z3.Real(f"s_fwd_{i}") for i in range(n_nodes)]
    e_fwd = [z3.Real(f"e_fwd_{i}") for i in range(n_nodes)]
    for i, node in enumerate(nodes):
        ctx_add(s_fwd[i] >= 0, f"fwd_start_ge0_{i}")
        ctx_add(e_fwd[i] <= T_ps, f"fwd_end_le_T_{i}")
        step_ps = floor_int(node.tau_fwd) * tau_launch_ps
        ctx_add(e_fwd[i] - s_fwd[i] >= _q(step_ps), f"fwd_step_{i}")
        for p in parents[i]:
            ctx_add(s_fwd[i] >= e_fwd[p], f"fwd_dep_{p}_to_{i}")

    if mode is Phase.FORWARD:
        return

    raw_diff_outs = dag_notes.get("diff_output_node_ids")
    if isinstance(raw_diff_outs, (list, tuple)) and raw_diff_outs:
        diff_outs = {id_to_idx[nid] for nid in raw_diff_outs if nid in id_to_idx}
    else:
        diff_outs = {
            i
            for i, nd in enumerate(nodes)
            if (nd.requires_grad_in or nd.requires_grad_param) and not children[i]
        }

    loss_join: Any = None
    if single_scalar_loss and diff_outs:
        loss_join = z3.Real("ad_loss_join_ps")
        ctx_add(loss_join >= 0, "ad_loss_join_ge0")
        for o in sorted(diff_outs):
            ctx_add(loss_join >= e_fwd[o], f"ad_loss_join_after_out_{o}")

    s_dx: dict[int, Any] = {}
    e_dx: dict[int, Any] = {}
    for i, node in enumerate(nodes):
        if node.requires_grad_in:
            s_dx[i] = z3.Real(f"s_dx_{i}")
            e_dx[i] = z3.Real(f"e_dx_{i}")
            step_bwd = floor_int(node.tau_bwd) * tau_launch_ps
            ctx_add(s_dx[i] >= e_fwd[i], f"dx_after_fwd_{i}")
            ctx_add(e_dx[i] - s_dx[i] >= _q(step_bwd), f"dx_step_{i}")
            ctx_add(e_dx[i] <= T_ps, f"dx_end_le_T_{i}")
            if loss_join is not None and i in diff_outs:
                ctx_add(s_dx[i] >= loss_join, f"dx_after_loss_join_{i}")

    for i, node in enumerate(nodes):
        if i in s_dx:
            for c in children[i]:
                if c in e_dx:
                    ctx_add(s_dx[i] >= e_dx[c], f"dx_rev_dep_{c}_to_{i}")
        if node.requires_grad_param:
            s_dw_i = z3.Real(f"s_dw_{i}")
            e_dw_i = z3.Real(f"e_dw_{i}")
            step_dw = floor_int(node.tau_bwd) * tau_launch_ps
            if step_dw == 0 and tau_launch_ps > 0:
                step_dw = tau_launch_ps
            ctx_add(s_dw_i >= e_fwd[i], f"dw_after_fwd_{i}")
            ctx_add(e_dw_i - s_dw_i >= _q(step_dw), f"dw_step_{i}")
            ctx_add(e_dw_i <= T_ps, f"dw_end_le_T_{i}")
            if loss_join is not None and i in diff_outs:
                ctx_add(s_dw_i >= loss_join, f"dw_after_loss_join_{i}")
            for c in children[i]:
                if c in e_dx:
                    ctx_add(s_dw_i >= e_dx[c], f"dw_rev_dep_{c}_to_{i}")


def _extract_dominant_wall(
    core: Sequence[str],
    wall_ps: Mapping[str, Fraction],
) -> str:
    """Identify dominant wall consistently from exact wall times and unsat core."""
    if any("offload_pigeonhole_ceiling" in c for c in core):
        return "pcie_offload"
    if any("sched_wave" in c or "sched_mxu" in c for c in core):
        return "sched_wave"
    if wall_ps:
        best_name, best_val = max(wall_ps.items(), key=lambda kv: kv[1])
        if best_val > 0:
            return best_name
    for label in core:
        if label.startswith("tier_"):
            return "tier:" + label[len("tier_") :]
        if "tc_mixed" in label:
            return "tc_mixed"
        if "sfu" in label or "alu" in label:
            return "alu_sfu_farkas"
        if "fwd_step" in label or "dx_step" in label or "dw_step" in label:
            return "ad_serial"
    return "compute"


# ---------------------------------------------------------------------------
# 1. Unconditional L1 Formal Prover (Non-Circular, Exact-Rational QF_LRA)
# ---------------------------------------------------------------------------


def prove_unconditional_l1_z3(
    dag: ComputeDAG,
    device: GPU,
    phase: str = "fwd",
    *,
    cache_regime: CacheRegime = "cold",
    tier_residency: Sequence[CacheRegime] | None = None,
    single_scalar_loss: bool = False,
    allow_tc_alu_offload: bool = False,
    allow_sfu_emulation: bool = True,
    allow_tf32: bool = False,
    allow_fp16_accum: bool = True,
    kv_cache_bytes: int = 0,
    usable_vram_fraction: float = 1.0,
    param_copies: float | None = None,
    spill_transfers: int | None = None,
    include_host_spill: bool = True,
    target_us: float | None = None,
    contract: EquivalenceContract | None = None,
) -> L1Certificate:
    """First-principles unconditional L1 formal lower bound via exact-rational Z3 QF_LRA.

    Never reads precomputed `T_*_us` from evaluators; every constraint comes strictly from
    per-node unit demands, unified K-tier memory cuts, exact AD DAG edges, and convex
    fractional activation recovery.
    """
    _assert_certifiable_dag(dag)
    _require_z3()
    mode: Phase = Phase.parse(phase)
    eq_contract = contract or EquivalenceContract(semantics="fixed_dag")
    tau_launch_ps = floor_int(float(device.tau_graph) * 1e12)

    tiers = device_memory_tiers(
        device,
        usable_fraction=usable_vram_fraction,
        include_host_spill=include_host_spill,
    )
    raw_ifaces = resolve_interfaces(tiers, allow_peer_bypass=True)
    ifaces = tuple(i for i in raw_ifaces if i.bandwidth_bps > 0.0 and math.isfinite(i.bandwidth_bps))
    residency = _resolve_tier_residency(ifaces, cache_regime, tier_residency)

    # Per-node exact unit & precision classification
    node_units = [
        classify_node_units_exact(
            node,
            device,
            dag.dtype,
            mode,
            allow_tf32=allow_tf32,
            allow_fp16_accum=allow_fp16_accum,
        )
        for node in dag.nodes
    ]
    tc_formats = sorted({u["precision"].compute_dtype for u in node_units if u["w_tc"] > 0})
    alu_formats = sorted({u["precision"].compute_dtype for u in node_units if u["w_alu"] > 0})
    tc_rates = {
        p: ceil_int(device_tc_flops(device, p, allow_fp16_accum=allow_fp16_accum))
        for p in tc_formats
    }
    alu_rates = {q: ceil_int(device_alu_flops(device, q)) for q in alu_formats}
    fp32_rate = ceil_int(device_alu_flops(device, "fp32"))
    sfu_rate = ceil_int(device_sfu_ops_per_sec(device))

    # Aggregate SFU classes by exact integer emulation cost c_k
    sfu_by_cost: dict[int, int] = {}
    for u in node_units:
        for c_k, n_k in u["sfu_classes"]:
            if n_k > 0:
                sfu_by_cost[int(c_k)] = sfu_by_cost.get(int(c_k), 0) + int(n_k)
    sfu_classes = sorted(sfu_by_cost.items(), reverse=True)

    # Boundary & VRAM capacity bytes
    bnds = _dag_boundary_bytes(dag, mode)
    kv_b = max(0, int(kv_cache_bytes))
    is_train = mode is not Phase.FORWARD
    if param_copies is not None:
        req_vram_bytes = floor_int(float(param_copies) * bnds["param_bytes"]) + kv_b + bnds["in_bytes"] + bnds["out_bytes"]
    else:
        req_vram_bytes = (
            bnds["param_bytes"]
            + (bnds["trainable_param_bytes"] if is_train else 0)
            + kv_b
            + max(bnds["in_bytes"], bnds["out_bytes"])
        )
    usable_vram_bytes = ceil_int(
        float(device.usable_vram_bytes(0.0, usable_vram_fraction))
        if hasattr(device, "usable_vram_bytes")
        else float(device.vram_gb) * _GIB * usable_vram_fraction
    )
    eff_spill_transfers = (
        1 if not is_train else (max(1, int(spill_transfers)) if spill_transfers is not None else 1)
    )

    # Checkpointable activations for convex fractional recovery LP (Bug B8)
    use_recovery_lp = mode is Phase.TRAIN_REMAT
    remat_items: list[tuple[int, int, int, bool, str]] = []
    if use_recovery_lp:
        for idx, (node, u) in enumerate(zip(dag.nodes, node_units)):
            sb = floor_int(node.act_save_bytes)
            rw = floor_int(node.remat_flops)
            if sb > 0 and rw > 0 and (node.requires_grad_in or node.requires_grad_param):
                remat_items.append(
                    (idx, sb, rw, u["precision"].uses_tensor_core, u["precision"].compute_dtype)
                )

    # Precompute exact per-tier compulsory & Theorem 5.1 HK/SDPA I/O demands
    tier_meta: list[dict[str, Any]] = []
    for iface, reg in zip(ifaces, residency):
        bw_bps = ceil_int(iface.bandwidth_bps)
        m_agg = ceil_int(iface.capacity_below_aggregate) if math.isfinite(iface.capacity_below_aggregate) else 0
        if iface.tier_class == "host_interconnect":
            tier_meta.append(
                {
                    "iface": iface,
                    "regime": reg,
                    "bw_bps": bw_bps,
                    "m_agg": usable_vram_bytes,
                    "q_comp": 0,
                    "q_hk": 0,
                    "is_host": True,
                }
            )
            continue
        if reg == "warm" and iface.persists_below:
            q_comp = max(0, bnds["q_reads"] - m_agg) + max(0, bnds["q_writes"] - m_agg)
        else:
            q_comp = bnds["q_reads"] + bnds["q_writes"]
        q_hk = _tier_hk_bytes(
            dag.nodes,
            iface,
            mode,
            device,
            dag.dtype,
            is_warm=(reg == "warm" and iface.persists_below),
            persistent_internal=False,
            layout=_dag_storage_layout(dag),
        )
        tier_meta.append(
            {
                "iface": iface,
                "regime": reg,
                "bw_bps": bw_bps,
                "m_agg": m_agg,
                "q_comp": q_comp,
                "q_hk": q_hk,
                "is_host": False,
            }
        )

    def _build_constraints(ctx_add: Callable[[BoolRef, str], None]) -> Any:
        T_ps = z3.Real("T_uncond_ps")
        ctx_add(T_ps >= 0, "non_negative_makespan")

        # Fractional activation recovery variables r_i in [0, 1]
        r_vars: dict[int, Any] = {}
        remat_tc_by_fmt: dict[str, list[Any]] = {}
        remat_alu_by_fmt: dict[str, list[Any]] = {}
        act_store_terms: list[Any] = []
        for idx, sb, rw, uses_tc, dt in remat_items:
            rv = z3.Real(f"remat_frac_{idx}")
            ctx_add(rv >= 0, f"remat_ge0_{idx}")
            ctx_add(rv <= 1, f"remat_le1_{idx}")
            r_vars[idx] = rv
            if uses_tc:
                if dt not in tc_rates:
                    tc_rates[dt] = ceil_int(device_tc_flops(device, dt, allow_fp16_accum=allow_fp16_accum))
                remat_tc_by_fmt.setdefault(dt, []).append(rv * _q(rw))
            else:
                if dt not in alu_rates:
                    alu_rates[dt] = ceil_int(device_alu_flops(device, dt))
                remat_alu_by_fmt.setdefault(dt, []).append(rv * _q(rw))
            act_store_terms.append((_q(1) - rv) * _q(2 * sb))

        # [A1] Mixed-precision shared Tensor Core conservation
        all_tc_fmts = sorted(set(tc_formats) | set(remat_tc_by_fmt.keys()))
        tc_time_terms: list[Any] = []
        tc_offload_alu_terms: list[Any] = []
        for p in all_tc_fmts:
            node_ws: list[Any] = []
            for idx, u in enumerate(node_units):
                if u["w_tc"] > 0 and u["precision"].compute_dtype == p:
                    wi = z3.Real(f"w_tc_{idx}_{p}")
                    ctx_add(wi >= _q(u["w_tc"]), f"node_tc_req_{idx}")
                    node_ws.append(wi)
            node_ws.extend(remat_tc_by_fmt.get(p, ()))
            w_p = z3.Real(f"w_tc_fmt_{p}")
            ctx_add(w_p >= (z3.Sum(node_ws) if node_ws else _q(0)), f"sum_tc_fmt_{p}")
            if allow_tc_alu_offload:
                z_p = z3.Real(f"tc_to_alu_{p}")
                ctx_add(z_p >= 0, f"tc_offload_ge0_{p}")
                ctx_add(z_p <= w_p, f"tc_offload_le_w_{p}")
                tc_time_terms.append((w_p - z_p) * _q(_PS_PER_S, tc_rates[p]))
                f_alu_p = ceil_int(device_alu_flops(device, p))
                tc_offload_alu_terms.append(z_p * _q(_PS_PER_S, f_alu_p))
            else:
                tc_time_terms.append(w_p * _q(_PS_PER_S, tc_rates[p]))
        if tc_time_terms:
            ctx_add(z3.Sum(tc_time_terms) <= T_ps, "uncond_tc_mixed_ceiling")

        # [A2] Mixed-precision vector ALU + multi-class SFU emulation (Farkas exact LP)
        all_alu_fmts = sorted(set(alu_formats) | set(remat_alu_by_fmt.keys()))
        alu_time_terms: list[Any] = list(tc_offload_alu_terms)
        for q in all_alu_fmts:
            node_ws = []
            for idx, u in enumerate(node_units):
                if u["w_alu"] > 0 and u["precision"].compute_dtype == q:
                    wi = z3.Real(f"w_alu_{idx}_{q}")
                    ctx_add(wi >= _q(u["w_alu"]), f"node_alu_req_{idx}")
                    node_ws.append(wi)
            node_ws.extend(remat_alu_by_fmt.get(q, ()))
            w_q = z3.Real(f"w_alu_fmt_{q}")
            ctx_add(w_q >= (z3.Sum(node_ws) if node_ws else _q(0)), f"sum_alu_fmt_{q}")
            alu_time_terms.append(w_q * _q(_PS_PER_S, alu_rates[q]))

        if sfu_classes and allow_sfu_emulation:
            y_vars: list[Any] = []
            emu_terms: list[Any] = []
            for k_idx, (c_k, n_k) in enumerate(sfu_classes):
                yk = z3.Real(f"sfu_hw_{k_idx}")
                ctx_add(yk >= 0, f"sfu_hw_ge0_{k_idx}")
                ctx_add(yk <= _q(n_k), f"sfu_hw_le_n_{k_idx}")
                y_vars.append(yk)
                emu_terms.append((_q(n_k) - yk) * _q(c_k * _PS_PER_S, fp32_rate))
            ctx_add(z3.Sum(y_vars) * _q(_PS_PER_S, sfu_rate) <= T_ps, "uncond_sfu_hw_ceiling")
            ctx_add(z3.Sum(alu_time_terms + emu_terms) <= T_ps, "uncond_alu_sfu_farkas_ceiling")
        else:
            if alu_time_terms:
                ctx_add(z3.Sum(alu_time_terms) <= T_ps, "uncond_alu_ceiling")
            tot_sfu = sum(n_k for _, n_k in sfu_classes)
            if tot_sfu > 0:
                ctx_add(_q(tot_sfu * _PS_PER_S, sfu_rate) <= T_ps, "uncond_sfu_strict_ceiling")

        # [A3] Simultaneous K-tier memory hierarchy conservation
        for t_idx, tm in enumerate(tier_meta):
            iface: ResolvedInterface = tm["iface"]
            bw_bps: int = tm["bw_bps"]
            if tm["is_host"]:
                spill_v = z3.Real("vram_spill_bytes")
                ctx_add(spill_v >= 0, "non_negative_spill")
                ctx_add(spill_v >= _q(req_vram_bytes - usable_vram_bytes), "pigeonhole_vram_overflow")
                ctx_add(
                    _q(eff_spill_transfers) * spill_v * _q(_PS_PER_S, bw_bps) <= T_ps,
                    "offload_pigeonhole_ceiling",
                )
            else:
                q_l = z3.Real(f"q_tier_{t_idx}_{iface.level_name}")
                if act_store_terms:
                    act_spill = z3.Real(f"q_act_spill_{t_idx}")
                    ctx_add(act_spill >= 0, f"act_spill_ge0_{t_idx}")
                    ctx_add(
                        act_spill >= z3.Sum(act_store_terms) - _q(2 * tm["m_agg"]),
                        f"act_spill_def_{t_idx}",
                    )
                    ctx_add(q_l >= _q(tm["q_comp"]) + act_spill, f"tier_comp_{iface.level_name}")
                else:
                    ctx_add(q_l >= _q(tm["q_comp"]), f"tier_comp_{iface.level_name}")
                if tm["q_hk"] > 0:
                    ctx_add(q_l >= _q(tm["q_hk"]), f"tier_hk_{iface.level_name}")
                ctx_add(q_l * _q(_PS_PER_S, bw_bps) <= T_ps, f"tier_{iface.level_name}")

        # [A4] Exact reverse-mode AD DAG causality
        _add_exact_ad_dag_constraints(
            ctx_add,
            dag.nodes,
            dag.notes,
            mode,
            tau_launch_ps,
            T_ps,
            single_scalar_loss=single_scalar_loss,
        )
        return T_ps

    # Step 1: Optimize for exact rational minimum T_star_ps
    opt = z3.Optimize()
    T_opt = _build_constraints(lambda c, _n: opt.add(c))
    opt.minimize(T_opt)
    if opt.check() != z3.sat:
        raise RuntimeError("Z3 Optimize failed on unconditional L1 constraints")
    opt_model = opt.model()
    t_star_frac: Fraction = opt_model[T_opt].as_fraction()

    # Step 2: Zero-slack refutation check (or external target_us mutation test!)
    ref_solver = z3.Solver()
    ref_solver.set(unsat_core=True)
    T_ref = _build_constraints(ref_solver.assert_and_track)
    if target_us is not None:
        ref_frac = Fraction(float(target_us)).limit_denominator(10**12) * _PS_PER_US
    else:
        ref_frac = t_star_frac

    if ref_frac > 0:
        ref_solver.assert_and_track(T_ref < _q_frac(ref_frac), "claim_beating_unconditional_l1")
        ref_res = ref_solver.check()
        core = [str(x) for x in ref_solver.unsat_core()] if ref_res == z3.unsat else []
    else:
        ref_res = z3.unsat
        core = ["zero_cost_graph"]

    # Step 3: Exact witness tightness check at T == ref_frac
    wit_solver = z3.Solver()
    T_wit = _build_constraints(lambda c, _n: wit_solver.add(c))
    wit_solver.add(T_wit == _q_frac(ref_frac))
    wit_res = wit_solver.check()

    # Compute exact per-tier & per-wall times for reporting
    per_tier_us: dict[str, float] = {}
    wall_ps: dict[str, Fraction] = {}
    for tm in tier_meta:
        iface = tm["iface"]
        if tm["is_host"]:
            spill_b = max(0, req_vram_bytes - usable_vram_bytes)
            t_p = Fraction(eff_spill_transfers * spill_b * _PS_PER_S, tm["bw_bps"])
            per_tier_us[iface.level_name] = float(t_p) / _PS_PER_US
            wall_ps["pcie_offload"] = t_p
        else:
            q_eff = max(tm["q_comp"], tm["q_hk"])
            t_p = Fraction(q_eff * _PS_PER_S, tm["bw_bps"])
            per_tier_us[iface.level_name] = float(t_p) / _PS_PER_US
            wall_ps[f"tier:{iface.level_name}"] = t_p

    t_tc_ps = sum(
        (
            Fraction(
                sum(u["w_tc"] for u in node_units if u["precision"].compute_dtype == p) * _PS_PER_S,
                tc_rates[p],
            )
            for p in tc_formats
        ),
        Fraction(0),
    )
    wall_ps["tc_mixed"] = t_tc_ps
    ad_ps = Fraction(exact_ad_critical_path_ps(dag, mode, tau_launch_ps, single_scalar_loss=single_scalar_loss))
    wall_ps["ad_serial"] = ad_ps

    t_final_frac = ref_frac if target_us is not None else t_star_frac
    dom_wall = _extract_dominant_wall(core, wall_ps)
    if dom_wall == "tier:host_pcie" or dom_wall == "tier:nvme_swap":
        dom_wall = "pcie_offload"

    return L1Certificate(
        bound_kind="unconditional",
        equivalence=eq_contract,
        schedule=None,
        tier_residency=residency,
        T_floor_us=float(t_final_frac) / _PS_PER_US,
        T_floor_exact_rat=(t_final_frac.numerator, t_final_frac.denominator),
        T_floor_ps_int=rat_floor_int(t_final_frac),
        dominant_wall=dom_wall,
        per_tier_us=per_tier_us,
        proven=(ref_res == z3.unsat) and (wit_res == z3.sat),
        z3_refutation_unsat=(ref_res == z3.unsat),
        z3_tight_witness_sat=(wit_res == z3.sat),
        unsat_core=core,
        details={
            "T_opt_us": float(t_star_frac) / _PS_PER_US,
            "T_opt_exact_rat": (t_star_frac.numerator, t_star_frac.denominator),
            "tc_formats": tc_formats,
            "alu_formats": alu_formats,
            "sfu_classes": sfu_classes,
            "ad_crit_ps": int(ad_ps),
            "req_vram_bytes": req_vram_bytes,
            "usable_vram_bytes": usable_vram_bytes,
            "spill_bytes": max(0, req_vram_bytes - usable_vram_bytes),
            "spill_transfers": eff_spill_transfers,
            "boundary_bytes": bnds,
            "tier_demands": [
                {
                    "level_name": tm["iface"].level_name,
                    "tier_class": tm["iface"].tier_class,
                    "regime": tm["regime"],
                    "bw_bps": tm["bw_bps"],
                    "q_comp": tm["q_comp"],
                    "q_hk": tm["q_hk"],
                    "q_req": (
                        eff_spill_transfers * max(0, req_vram_bytes - usable_vram_bytes)
                        if tm["is_host"]
                        else max(tm["q_comp"], tm["q_hk"])
                    ),
                }
                for tm in tier_meta
            ],
            "tc_work_by_fmt": {
                p: sum(u["w_tc"] for u in node_units if u["precision"].compute_dtype == p)
                for p in tc_formats
            },
            "tc_rates": tc_rates,
            "alu_work_by_fmt": {
                q: sum(u["w_alu"] for u in node_units if u["precision"].compute_dtype == q)
                for q in alu_formats
            },
            "alu_rates": alu_rates,
            "fp32_rate": fp32_rate,
            "sfu_rate": sfu_rate,
        },
    )


# ---------------------------------------------------------------------------
# 2. Schedule-Conditioned L1 Formal Prover (Pigeonhole Wave + SMEM + Split-K)
# ---------------------------------------------------------------------------


def _stage_cta_wave_spec(
    node: OpNode,
    w_tc_total: int,
    device: GPU,
    schedule: ScheduleSpec,
    *,
    dag_name: str = "",
) -> dict[str, Any]:
    """Compute exact per-SM pigeonhole work & CTA metadata for one matrix stage under `schedule`."""
    n_sm = max(1, int(getattr(device, "sm_count", 1)))
    mxu_dim = int(getattr(device, "mxu_dim", 0) or 0)
    batch = max(1, int(node.attrs.get("batch", 1) or 1))
    m = int(node.attrs.get("m", 0) or 0)
    n = int(node.attrs.get("n", 0) or 0)
    k = int(node.attrs.get("k", 0) or 0)
    if (m <= 0 or n <= 0 or k <= 0) and node.kind == "gemm":
        match = re.search(r"gemm_(\d+)x(\d+)x(\d+)x(\d+)", dag_name or node.name)
        if match:
            batch, m, n, k = (int(match.group(i)) for i in range(1, 5))
    w_fwd = max(1, floor_int(node.W_fwd))
    scale_num = w_tc_total
    scale_den = w_fwd

    # TPU weight-stationary transposable MXU padding (fixes Bug B6)
    if mxu_dim > 0 and schedule.apply_mxu_padding and m > 0 and n > 0 and k > 0:
        d = mxu_dim
        sublane = 8
        k_tiles = (k + d - 1) // d
        n_tiles = (n + d - 1) // d
        m_tiles = (m + d - 1) // d
        m_sub = sublane * ((m + sublane - 1) // sublane)
        n_sub = sublane * ((n + sublane - 1) // sublane)
        pad_normal = 2 * batch * (d * d) * k_tiles * n_tiles * m_sub
        pad_trans = 2 * batch * (d * d) * k_tiles * m_tiles * n_sub
        w_mxu_fwd = max(2 * batch * m * n * k, min(pad_normal, pad_trans))
        w_mxu_tot = (w_mxu_fwd * scale_num) // scale_den
        return {
            "kind": "mxu",
            "n_cta": 1,
            "n_sm": 1,
            "sm_max_work": w_mxu_tot,
            "w_min": w_mxu_tot,
            "split_k": 1,
            "stream_k": False,
            "partial_bytes": 0,
            "raw_ctas": [w_mxu_tot],
        }

    b_m, b_n, b_k = schedule.tile_for(node.id)
    b_m = max(1, int(b_m))
    b_n = max(1, int(b_n))
    b_k = max(1, int(b_k))
    split_k = schedule.split_k_for(node.id)
    is_sk = schedule.is_stream_k(node.id)

    if m <= 0 or n <= 0 or k <= 0:
        sm_work = (w_tc_total + n_sm - 1) // n_sm
        return {
            "kind": "fallback",
            "n_cta": n_sm,
            "n_sm": n_sm,
            "sm_max_work": sm_work,
            "w_min": w_tc_total // n_sm,
            "split_k": 1,
            "stream_k": is_sk,
            "partial_bytes": 0,
            "raw_ctas": [w_tc_total // n_sm] * n_sm,
        }

    if is_sk:
        m_cnt = (m + b_m - 1) // b_m
        n_cnt = (n + b_n - 1) // b_n
        k_cnt = max(1, (k + b_k - 1) // b_k)
        n_tiles_tot = batch * m_cnt * n_cnt * k_cnt
        w_tile = w_tc_total // max(1, n_tiles_tot)
        tiles_per_sm = (n_tiles_tot + n_sm - 1) // n_sm
        sm_max_work = max((w_tc_total + n_sm - 1) // n_sm, tiles_per_sm * w_tile)
        return {
            "kind": "stream_k",
            "n_cta": n_tiles_tot,
            "n_sm": n_sm,
            "sm_max_work": sm_max_work,
            "w_min": w_tile,
            "split_k": 1,
            "stream_k": True,
            "partial_bytes": 0,
            "raw_ctas": [],
        }

    # Exact heterogeneous edge-tile geometry + Split-K slices
    full_m, rem_m = divmod(m, b_m)
    full_n, rem_n = divmod(n, b_n)
    k_base, k_rem = divmod(k, split_k)
    m_buckets = [(b_m, full_m)] + ([(rem_m, 1)] if rem_m > 0 else [])
    n_buckets = [(b_n, full_n)] + ([(rem_n, 1)] if rem_n > 0 else [])
    k_buckets = ([(k_base + 1, k_rem)] if k_rem > 0 else []) + (
        [(k_base, split_k - k_rem)] if (split_k - k_rem) > 0 and k_base > 0 else []
    )

    # Expand CTA work buckets (<= 8 distinct work values!)
    work_counts: dict[int, int] = {}
    n_cta = 0
    for tm, cm in m_buckets:
        if cm <= 0:
            continue
        for tn, cn in n_buckets:
            if cn <= 0:
                continue
            for tk, ck in k_buckets:
                if ck <= 0 or tk <= 0:
                    continue
                cnt = batch * cm * cn * ck
                w_fwd_cta = 2 * tm * tn * tk
                w_cta = (w_fwd_cta * scale_num) // scale_den
                if w_cta > 0:
                    work_counts[w_cta] = work_counts.get(w_cta, 0) + cnt
                    n_cta += cnt

    sorted_buckets = sorted(work_counts.items(), key=lambda kv: kv[0], reverse=True)
    if n_cta <= 4096:
        raw_ctas: list[int] = []
        for w_val, cnt in sorted_buckets:
            raw_ctas.extend([w_val] * cnt)
        sm_max_work = heterogeneous_pigeonhole_wave_work(raw_ctas, n_sm)
        w_min = raw_ctas[-1] if raw_ctas else 0
    else:
        # Exact grouped pigeonhole over sorted_buckets (fast O(1) for huge grids)
        w_max = sorted_buckets[0][0]
        w_min = sorted_buckets[-1][0]
        total_w = sum(w * c for w, c in sorted_buckets)
        waves_min = (n_cta + n_sm - 1) // n_sm
        sm_max_work = max((total_w + n_sm - 1) // n_sm, waves_min * w_min, w_max)
        # Also test full-tile prefix (largest bucket alone)
        full_cnt = sorted_buckets[0][1]
        if full_cnt > 0:
            full_waves = (full_cnt + n_sm - 1) // n_sm
            sm_max_work = max(sm_max_work, full_waves * w_max)
        raw_ctas = []

    partial_bytes = (2 * split_k * batch * m * n * 4) if split_k > 1 else 0
    return {
        "kind": "fixed_tile",
        "n_cta": n_cta,
        "n_sm": n_sm,
        "sm_max_work": sm_max_work,
        "w_min": w_min,
        "split_k": split_k,
        "stream_k": False,
        "partial_bytes": partial_bytes,
        "raw_ctas": raw_ctas,
    }


def prove_schedule_l1_z3(
    dag: ComputeDAG,
    device: GPU,
    schedule: ScheduleSpec,
    phase: str = "fwd",
    *,
    cache_regime: CacheRegime = "cold",
    tier_residency: Sequence[CacheRegime] | None = None,
    single_scalar_loss: bool = False,
    allow_tf32: bool = False,
    allow_fp16_accum: bool = True,
    kv_cache_bytes: int = 0,
    param_copies: float | None = None,
    spill_transfers: int | None = None,
    target_us: float | None = None,
) -> L1Certificate:
    """Schedule-Conditioned L1 formal lower bound parameterized by `ScheduleSpec`.

    Certifies SM Pigeonhole CTA wave quantization (heterogeneous & homogeneous), Split-K
    partial-buffer traffic and merge barriers, Stream-K, cross-stage concurrency, TPU MXU
    transposable padding, and SMEM occupancy feasibility.
    """
    _assert_certifiable_dag(dag)
    _require_z3()
    fused = fuse_stage_dag(dag)
    mode = Phase.parse(phase)

    # First check SMEM/RF occupancy feasibility
    sm_smem_cap = ceil_int(
        max(
            float(getattr(device, "smem_per_sm_kb", 64.0)) * 1024.0,
            float(getattr(device, "sm_sram_bytes", 0.0)),
        )
    )
    infeasible_stages: list[int] = [
        sid for sid, req in schedule.smem_per_cta_bytes.items() if int(req) > sm_smem_cap
    ]
    if infeasible_stages:
        return L1Certificate(
            bound_kind="schedule_conditioned",
            equivalence=EquivalenceContract(semantics="fixed_dag"),
            schedule=schedule,
            tier_residency=(),
            T_floor_us=math.inf,
            T_floor_exact_rat=(0, 1),
            T_floor_ps_int=0,
            dominant_wall="infeasible_smem_occupancy",
            per_tier_us={},
            proven=False,
            z3_refutation_unsat=False,
            z3_tight_witness_sat=False,
            unsat_core=["infeasible_smem_occupancy"],
            details={
                "schedule_feasible": False,
                "infeasible_stages": infeasible_stages,
                "sm_smem_cap_bytes": sm_smem_cap,
            },
        )

    # Compute unconditional baseline facts & per-node unit breakdown
    base_cert = prove_unconditional_l1_z3(
        fused,
        device,
        phase=mode.value,
        cache_regime=cache_regime,
        tier_residency=tier_residency,
        single_scalar_loss=single_scalar_loss,
        allow_tc_alu_offload=False,
        allow_sfu_emulation=schedule.allow_sfu_emulation,
        allow_tf32=allow_tf32,
        allow_fp16_accum=allow_fp16_accum,
        kv_cache_bytes=kv_cache_bytes,
        usable_vram_fraction=schedule.usable_vram_fraction,
        param_copies=param_copies,
        spill_transfers=spill_transfers,
    )

    n_sm = max(1, int(getattr(device, "sm_count", 1)))
    tau_launch_ps = floor_int(float(device.tau_graph) * 1e12)
    tau_grid_sync_ps = floor_int(float(getattr(device, "tau_grid_sync_us", 2.0)) * 1e6)
    split_k_barrier_ps = min(tau_grid_sync_ps, tau_launch_ps) if (tau_grid_sync_ps > 0 and tau_launch_ps > 0) else max(tau_grid_sync_ps, tau_launch_ps)

    node_units = [
        classify_node_units_exact(
            node,
            device,
            fused.dtype,
            mode,
            allow_tf32=allow_tf32,
            allow_fp16_accum=allow_fp16_accum,
        )
        for node in fused.nodes
    ]
    stage_waves: list[dict[str, Any]] = []
    extra_splitk_bytes = 0
    for idx, (node, u) in enumerate(zip(fused.nodes, node_units)):
        if u["w_tc"] > 0:
            ws = _stage_cta_wave_spec(node, u["w_tc"], device, schedule, dag_name=fused.name)
            dt = u["precision"].compute_dtype
            f_tc = ceil_int(device_tc_flops(device, dt, allow_fp16_accum=allow_fp16_accum))
            f_alu = ceil_int(device_alu_flops(device, dt))
            if ws["kind"] == "mxu":
                t_mxu_ps = Fraction(ws["sm_max_work"] * _PS_PER_S, f_tc)
                t_vpu_ps = Fraction(u["w_tc"] * _PS_PER_S, f_alu) if f_alu > 0 else t_mxu_ps
                t_wave_ps = min(t_mxu_ps, t_vpu_ps)
            else:
                # Per-SM peak rate is F_tc / n_sm => T >= sm_max_work * n_sm / F_tc
                t_wave_ps = Fraction(ws["sm_max_work"] * n_sm * _PS_PER_S, f_tc)
            extra_splitk_bytes += ws["partial_bytes"]
            stage_waves.append(
                {
                    "idx": idx,
                    "node_id": node.id,
                    "dtype": dt,
                    "f_tc": f_tc,
                    "t_wave_ps": t_wave_ps,
                    "merge_ps": split_k_barrier_ps if (ws["split_k"] > 1 and not ws["stream_k"]) else 0,
                    **ws,
                }
            )

    # Rebuild full primitive Z3 model + schedule axioms [S1, S2] (zero circularity!)
    base_details = base_cert.details
    tc_rates: dict[str, int] = dict(base_details["tc_rates"])
    alu_rates: dict[str, int] = dict(base_details["alu_rates"])
    fp32_rate: int = int(base_details["fp32_rate"])
    sfu_rate: int = int(base_details["sfu_rate"])
    sfu_classes: list[tuple[int, int]] = list(base_details["sfu_classes"])
    tier_demands: list[dict[str, Any]] = list(base_details["tier_demands"])

    def _build_sched_constraints(ctx_add: Callable[[BoolRef, str], None]) -> Any:
        T_ps = z3.Real("T_sched_ps")
        ctx_add(T_ps >= 0, "non_negative_makespan")

        # [A1] Mixed-precision TC
        tc_terms = [
            _q(w_p * _PS_PER_S, tc_rates[p])
            for p, w_p in base_details["tc_work_by_fmt"].items()
            if w_p > 0
        ]
        if tc_terms:
            ctx_add(z3.Sum(tc_terms) <= T_ps, "uncond_tc_mixed_ceiling")

        # [A2] ALU + SFU (respecting schedule.allow_sfu_emulation)
        alu_terms = [
            _q(w_q * _PS_PER_S, alu_rates[q])
            for q, w_q in base_details["alu_work_by_fmt"].items()
            if w_q > 0
        ]
        if sfu_classes and schedule.allow_sfu_emulation:
            y_vars = []
            emu_terms = []
            for k_idx, (c_k, n_k) in enumerate(sfu_classes):
                yk = z3.Real(f"sched_sfu_hw_{k_idx}")
                ctx_add(yk >= 0, f"sched_sfu_ge0_{k_idx}")
                ctx_add(yk <= _q(n_k), f"sched_sfu_le_n_{k_idx}")
                y_vars.append(yk)
                emu_terms.append((_q(n_k) - yk) * _q(c_k * _PS_PER_S, fp32_rate))
            ctx_add(z3.Sum(y_vars) * _q(_PS_PER_S, sfu_rate) <= T_ps, "uncond_sfu_hw_ceiling")
            ctx_add(z3.Sum(alu_terms + emu_terms) <= T_ps, "uncond_alu_sfu_farkas_ceiling")
        else:
            if alu_terms:
                ctx_add(z3.Sum(alu_terms) <= T_ps, "uncond_alu_ceiling")
            tot_sfu = sum(n_k for _, n_k in sfu_classes)
            if tot_sfu > 0:
                ctx_add(_q(tot_sfu * _PS_PER_S, sfu_rate) <= T_ps, "sched_sfu_strict_ceiling")

        # [A3] K-tier memory + Split-K partial buffer traffic on L2/shared cache
        for td in tier_demands:
            q_req = int(td["q_req"])
            if extra_splitk_bytes > 0 and td["tier_class"] == "shared_cache":
                q_req += extra_splitk_bytes
            if td["tier_class"] == "host_interconnect":
                ctx_add(_q(q_req * _PS_PER_S, td["bw_bps"]) <= T_ps, "offload_pigeonhole_ceiling")
            elif q_req > 0:
                ctx_add(_q(q_req * _PS_PER_S, td["bw_bps"]) <= T_ps, f"tier_{td['level_name']}")

        # [A4] Exact AD DAG causality
        _add_exact_ad_dag_constraints(
            ctx_add,
            fused.nodes,
            fused.notes,
            mode,
            tau_launch_ps,
            T_ps,
            single_scalar_loss=single_scalar_loss,
        )

        # [S1 & S2] Schedule-conditioned SM Pigeonhole Wave Quantization
        if stage_waves:
            if schedule.cross_stage_concurrent:
                # Pool all CTAs of independent stages sharing the same dtype into one pigeonhole cut.
                by_dt: dict[str, list[dict[str, Any]]] = {}
                for sw in stage_waves:
                    by_dt.setdefault(sw["dtype"], []).append(sw)
                conc_terms = []
                for dt, sw_list in by_dt.items():
                    f_tc = sw_list[0]["f_tc"]
                    if all(sw["raw_ctas"] for sw in sw_list):
                        pooled = [w for sw in sw_list for w in sw["raw_ctas"]]
                        sm_work = heterogeneous_pigeonhole_wave_work(pooled, n_sm)
                        conc_terms.append(_q(sm_work * n_sm * _PS_PER_S, f_tc))
                    else:
                        tot_sm = sum(sw["t_wave_ps"] for sw in sw_list)
                        conc_terms.append(_q_frac(tot_sm))
                if conc_terms:
                    ctx_add(z3.Sum(conc_terms) <= T_ps, "sched_wave_concurrent_pigeonhole")
            else:
                # Sequential stage wave slots: e_w[s] - s_w[s] >= T_wave[s] + merge_ps, e_w[s] <= s_w[s+1]
                prev_end = _q(0)
                for k_idx, sw in enumerate(stage_waves):
                    s_w = z3.Real(f"s_wave_{k_idx}")
                    e_w = z3.Real(f"e_wave_{k_idx}")
                    ctx_add(s_w >= prev_end, f"sched_wave_seq_{k_idx}")
                    ctx_add(e_w <= T_ps, f"sched_wave_le_T_{k_idx}")
                    req_ps = sw["t_wave_ps"] + Fraction(sw["merge_ps"])
                    tag = f"sched_mxu_stage_{k_idx}" if sw["kind"] == "mxu" else f"sched_wave_pigeonhole_{k_idx}"
                    ctx_add(e_w - s_w >= _q_frac(req_ps), tag)
                    prev_end = e_w
        return T_ps

    opt = z3.Optimize()
    T_opt = _build_sched_constraints(lambda c, _n: opt.add(c))
    opt.minimize(T_opt)
    if opt.check() != z3.sat:
        raise RuntimeError("Z3 Optimize failed on schedule-conditioned L1 constraints")
    t_star_frac: Fraction = opt.model()[T_opt].as_fraction()

    ref_frac = (
        Fraction(float(target_us)).limit_denominator(10**12) * _PS_PER_US
        if target_us is not None
        else t_star_frac
    )
    ref_solver = z3.Solver()
    ref_solver.set(unsat_core=True)
    T_ref = _build_sched_constraints(ref_solver.assert_and_track)
    if ref_frac > 0:
        ref_solver.assert_and_track(T_ref < _q_frac(ref_frac), "claim_beating_schedule_l1")
        ref_res = ref_solver.check()
        core = [str(x) for x in ref_solver.unsat_core()] if ref_res == z3.unsat else []
    else:
        ref_res = z3.unsat
        core = ["zero_cost_graph"]

    wit_solver = z3.Solver()
    T_wit = _build_sched_constraints(lambda c, _n: wit_solver.add(c))
    wit_solver.add(T_wit == _q_frac(ref_frac))
    wit_res = wit_solver.check()

    wave_total_ps = sum((sw["t_wave_ps"] + Fraction(sw["merge_ps"]) for sw in stage_waves), Fraction(0))
    wall_ps = {
        **{f"tier:{k}": Fraction(int(round(v * _PS_PER_US))) for k, v in base_cert.per_tier_us.items()},
        "sched_wave": wave_total_ps,
    }
    t_final_frac = ref_frac if target_us is not None else t_star_frac
    return L1Certificate(
        bound_kind="schedule_conditioned",
        equivalence=EquivalenceContract(semantics="fixed_dag"),
        schedule=schedule,
        tier_residency=base_cert.tier_residency,
        T_floor_us=float(t_final_frac) / _PS_PER_US,
        T_floor_exact_rat=(t_final_frac.numerator, t_final_frac.denominator),
        T_floor_ps_int=rat_floor_int(t_final_frac),
        dominant_wall=_extract_dominant_wall(core, wall_ps),
        per_tier_us=dict(base_cert.per_tier_us),
        proven=(ref_res == z3.unsat) and (wit_res == z3.sat),
        z3_refutation_unsat=(ref_res == z3.unsat),
        z3_tight_witness_sat=(wit_res == z3.sat),
        unsat_core=core,
        details={
            "schedule_feasible": True,
            "T_uncond_floor_us": base_cert.T_floor_us,
            "T_wave_total_us": float(wave_total_ps) / _PS_PER_US,
            "stage_waves": [
                {
                    "idx": sw["idx"],
                    "node_id": sw["node_id"],
                    "kind": sw["kind"],
                    "n_cta": sw["n_cta"],
                    "n_sm": sw["n_sm"],
                    "sm_max_work": sw["sm_max_work"],
                    "w_min": sw["w_min"],
                    "f_tc": sw["f_tc"],
                    "split_k": sw["split_k"],
                    "stream_k": sw["stream_k"],
                    "t_wave_us": float(sw["t_wave_ps"]) / _PS_PER_US,
                }
                for sw in stage_waves
            ],
            "extra_splitk_bytes": extra_splitk_bytes,
            "base_details": base_details,
        },
    )


# ---------------------------------------------------------------------------
# 3. Equivalence-Class L1 Formal Prover (R_exact + PR #10 Rewrites, B14-B18)
# ---------------------------------------------------------------------------


def prove_equivalence_l1_z3(
    dag: ComputeDAG,
    device: GPU,
    contract: EquivalenceContract | None = None,
    phase: str = "fwd",
    *,
    cache_regime: CacheRegime = "cold",
    tier_residency: Sequence[CacheRegime] | None = None,
    single_scalar_loss: bool = False,
    allow_sfu_emulation: bool = True,
    allow_tf32: bool = False,
    allow_fp16_accum: bool = True,
    rewrite_policy: str | None = None,
    target_us: float | None = None,
) -> L1Certificate:
    """Exact equivalence-class L1 floor T_L1^E(G) = inf_{G' in [G]_E} T_L1^uncond(G').

    Fixes B14 (no `q_base + sum(dq)` basis mismatch), B15 (pairwise-disjoint groups),
    B16 (explicit DAG causality preserving parallel critical path), B17 (exact bottom-up
    AD backward work on matrix chains), and B18 (PR #10 frozen LoRA & KV-cache decode).
    """
    _assert_certifiable_dag(dag)
    _require_z3()
    eq = contract or EquivalenceContract(semantics="algebraic")
    mode = Phase.parse(phase)
    fused = fuse_stage_dag(dag)

    if eq.semantics == "fixed_dag" and eq.decode_steps == 1 and not eq.frozen_weights:
        base = prove_unconditional_l1_z3(
            fused,
            device,
            phase=mode.value,
            cache_regime=cache_regime,
            tier_residency=tier_residency,
            single_scalar_loss=single_scalar_loss,
            allow_sfu_emulation=allow_sfu_emulation,
            allow_tf32=allow_tf32,
            allow_fp16_accum=allow_fp16_accum,
            target_us=target_us,
            contract=eq,
        )
        return L1Certificate(
            bound_kind="equivalence_class",
            equivalence=eq,
            schedule=None,
            tier_residency=base.tier_residency,
            T_floor_us=base.T_floor_us,
            T_floor_exact_rat=base.T_floor_exact_rat,
            T_floor_ps_int=base.T_floor_ps_int,
            dominant_wall=base.dominant_wall,
            per_tier_us=base.per_tier_us,
            proven=base.proven,
            z3_refutation_unsat=base.z3_refutation_unsat,
            z3_tight_witness_sat=base.z3_tight_witness_sat,
            unsat_core=base.unsat_core,
            details={**base.details, "n_rewrite_groups": 0, "selected_rewrites": {}, "prescriptions": []},
        )

    groups: list[RewriteGroup] = enumerate_equivalence_candidates(
        fused, device, eq, phase=mode.value, rewrite_policy=rewrite_policy
    )
    traj_groups = [g for g in groups if g.rule == "decode_kv_cache"]
    dag_groups = [g for g in groups if g.rule != "decode_kv_cache"]

    tiers = device_memory_tiers(device, usable_fraction=1.0, include_host_spill=True)
    raw_ifaces = resolve_interfaces(tiers, allow_peer_bypass=True)
    ifaces = tuple(i for i in raw_ifaces if i.bandwidth_bps > 0.0 and math.isfinite(i.bandwidth_bps))
    residency = _resolve_tier_residency(ifaces, cache_regime, tier_residency)
    tau_launch_ps = floor_int(float(device.tau_graph) * 1e12)
    usable_vram_bytes = ceil_int(
        float(device.usable_vram_bytes(0.0, 1.0))
        if hasattr(device, "usable_vram_bytes")
        else float(device.vram_gb) * _GIB
    )

    # Trajectory-level autoregressive KV-cache decode equivalence (PR #10 decode_steps > 1)
    if traj_groups:
        tg = traj_groups[0]
        f_tc = ceil_int(device_tc_flops(device, fused.dtype, allow_fp16_accum=allow_fp16_accum))
        main_bw = ceil_int(float(device.BW))
        host_bw = ceil_int(spill_bandwidth_bps(device))

        def _build_traj(ctx_add: Callable[[BoolRef, str], None]) -> tuple[Any, list[Any], Any]:
            T_ps = z3.Real("T_equiv_traj_ps")
            ctx_add(T_ps >= 0, "non_negative_makespan")
            bvars = [z3.Bool(f"traj_{idx}") for idx in range(len(tg.candidates))]
            ctx_add(z3.PbEq([(bv, 1) for bv in bvars], 1), "choose_one_traj")
            w_terms, q_terms, s_terms, ret_terms = [], [], [], []
            for bv, cand in zip(bvars, tg.candidates):
                w_terms.append(z3.If(bv, _q(floor_int(cand.W_flops)), _q(0)))
                q_terms.append(z3.If(bv, _q(floor_int(cand.Q_bytes)), _q(0)))
                s_terms.append(z3.If(bv, _q(floor_int(cand.S_steps) * tau_launch_ps), _q(0)))
                ret_terms.append(z3.If(bv, _q(floor_int(cand.param_bytes + cand.retained_bytes)), _q(0)))
            w_tot = z3.Sum(w_terms)
            q_tot = z3.Sum(q_terms)
            ctx_add(w_tot * _q(_PS_PER_S, f_tc) <= T_ps, "traj_compute_ceiling")
            ctx_add(q_tot * _q(_PS_PER_S, main_bw) <= T_ps, "traj_hbm_ceiling")
            ctx_add(z3.Sum(s_terms) <= T_ps, "traj_serial_ceiling")
            spill_v = z3.Real("traj_vram_spill")
            ctx_add(spill_v >= 0, "traj_spill_ge0")
            ctx_add(spill_v >= z3.Sum(ret_terms) - _q(usable_vram_bytes), "traj_vram_overflow")
            ctx_add(spill_v * _q(_PS_PER_S, host_bw) <= T_ps, "offload_pigeonhole_ceiling")
            return T_ps, bvars, w_tot

        opt = z3.Optimize()
        T_opt, bvars_opt, _ = _build_traj(lambda c, _n: opt.add(c))
        opt.minimize(T_opt)
        if opt.check() != z3.sat:
            raise RuntimeError("Z3 Optimize failed on decode trajectory equivalence")
        model = opt.model()
        t_star_frac = model[T_opt].as_fraction()
        chosen_idx = next(
            (i for i, bv in enumerate(bvars_opt) if z3.is_true(model.evaluate(bv, model_completion=True))),
            0,
        )
        chosen = tg.candidates[chosen_idx]

        ref_frac = (
            Fraction(float(target_us)).limit_denominator(10**12) * _PS_PER_US
            if target_us is not None
            else t_star_frac
        )
        ref_solver = z3.Solver()
        ref_solver.set(unsat_core=True)
        T_ref, _, _ = _build_traj(ref_solver.assert_and_track)
        if ref_frac > 0:
            ref_solver.assert_and_track(T_ref < _q_frac(ref_frac), "claim_beating_equiv_traj")
            ref_res = ref_solver.check()
            core = [str(x) for x in ref_solver.unsat_core()] if ref_res == z3.unsat else []
        else:
            ref_res = z3.unsat
            core = ["zero_cost_graph"]
        wit_solver = z3.Solver()
        T_wit, _, _ = _build_traj(lambda c, _n: wit_solver.add(c))
        wit_solver.add(T_wit == _q_frac(ref_frac))
        wit_res = wit_solver.check()

        return L1Certificate(
            bound_kind="equivalence_class",
            equivalence=eq,
            schedule=None,
            tier_residency=residency,
            T_floor_us=float(ref_frac) / _PS_PER_US,
            T_floor_exact_rat=(ref_frac.numerator, ref_frac.denominator),
            T_floor_ps_int=rat_floor_int(ref_frac),
            dominant_wall=_extract_dominant_wall(core, {}),
            per_tier_us={"hbm": float(floor_int(chosen.Q_bytes)) / main_bw * 1e6},
            proven=(ref_res == z3.unsat) and (wit_res == z3.sat),
            z3_refutation_unsat=(ref_res == z3.unsat),
            z3_tight_witness_sat=(wit_res == z3.sat),
            unsat_core=core,
            details={
                "n_rewrite_groups": len(traj_groups),
                "selected_rewrites": {tg.group_id: chosen.variant},
                "prescriptions": (
                    [
                        {
                            "op": tg.op_label,
                            "rule": tg.rule,
                            "variant": chosen.variant,
                            "count": 1,
                            "delta_us": round(
                                max(
                                    0.0,
                                    max(tg.baseline.W_flops / f_tc, tg.baseline.Q_bytes / main_bw) * 1e6
                                    - float(t_star_frac) / _PS_PER_US,
                                ),
                                4,
                            ),
                            "total_delta_us": round(
                                max(
                                    0.0,
                                    max(tg.baseline.W_flops / f_tc, tg.baseline.Q_bytes / main_bw) * 1e6
                                    - float(t_star_frac) / _PS_PER_US,
                                ),
                                4,
                            ),
                            "reason": chosen.reason,
                        }
                    ]
                    if chosen.variant != tg.baseline.variant
                    else []
                ),
                "W_rewrite_flops": floor_int(chosen.W_flops),
                "Q_rewrite_bytes": floor_int(chosen.Q_bytes),
                "S_rewrite_steps": floor_int(chosen.S_steps),
                "retained_kv_bytes": floor_int(chosen.retained_bytes),
            },
        )

    # DAG-level pairwise-disjoint equivalence groups
    nodes_by_id: dict[int, OpNode] = {n.id: n for n in fused.nodes}
    claimed_ids: set[int] = set()
    node_to_group: dict[int, int] = {}
    for g_idx, g in enumerate(dag_groups):
        for nid in g.node_ids:
            if nid in claimed_ids:
                raise AssertionError(f"Overlapping rewrite groups on node {nid} in {g.group_id}")
            claimed_ids.add(nid)
            node_to_group[nid] = g_idx

    unclaimed_nodes = [n for n in fused.nodes if n.id not in claimed_ids]
    unclaimed_units = [
        classify_node_units_exact(
            n, device, fused.dtype, mode, allow_tf32=allow_tf32, allow_fp16_accum=allow_fp16_accum
        )
        for n in unclaimed_nodes
    ]
    group_precs = [
        resolve_node_precision(
            nodes_by_id[g.node_ids[0]],
            device,
            fused.dtype,
            allow_tf32=allow_tf32,
            allow_fp16_accum=allow_fp16_accum,
        )
        for g in dag_groups
    ]

    tc_formats = sorted(
        {u["precision"].compute_dtype for u in unclaimed_units if u["w_tc"] > 0}
        | {gp.compute_dtype for gp in group_precs if gp.uses_tensor_core}
    )
    alu_formats = sorted(
        {u["precision"].compute_dtype for u in unclaimed_units if u["w_alu"] > 0}
        | {gp.compute_dtype for gp in group_precs if not gp.uses_tensor_core}
    )
    tc_rates = {
        p: ceil_int(device_tc_flops(device, p, allow_fp16_accum=allow_fp16_accum))
        for p in tc_formats
    }
    alu_rates = {q: ceil_int(device_alu_flops(device, q)) for q in alu_formats}
    fp32_rate = ceil_int(device_alu_flops(device, "fp32"))
    sfu_rate = ceil_int(device_sfu_ops_per_sec(device))
    sfu_by_cost: dict[int, int] = {}
    for u in unclaimed_units:
        for c_k, n_k in u["sfu_classes"]:
            if n_k > 0:
                sfu_by_cost[int(c_k)] = sfu_by_cost.get(int(c_k), 0) + int(n_k)
    sfu_classes = sorted(sfu_by_cost.items(), reverse=True)

    bnds = _dag_boundary_bytes(fused, mode)
    is_train = mode is not Phase.FORWARD
    sum_group_base_params = sum(floor_int(g.baseline.param_bytes) for g in dag_groups)
    # Handle weight-shared parameter deduplication cleanly
    unclaimed_param_base = max(0, bnds["param_bytes"] - sum_group_base_params)

    # Precompute unclaimed per-tier HK bytes
    unclaimed_hk_by_tier: list[int] = []
    for iface, reg in zip(ifaces, residency):
        if iface.tier_class == "host_interconnect":
            unclaimed_hk_by_tier.append(0)
        else:
            unclaimed_hk_by_tier.append(
                _tier_hk_bytes(
                    unclaimed_nodes,
                    iface,
                    mode,
                    device,
                    fused.dtype,
                    is_warm=(reg == "warm" and iface.persists_below),
                )
            )

    # Precompute per-group candidate DAG critical-path step count (fixes B16!)
    def _group_cand_depth_steps(g: RewriteGroup, cand_idx: int) -> int:
        cand = g.candidates[cand_idx]
        if g.rule == "fuse_shared_input_linears":
            # Parallel sibling linears: depth is ALWAYS 1 launch (both unfused and fused)!
            return max(1, max((floor_int(nodes_by_id[nid].tau_fwd) for nid in g.node_ids if nid in nodes_by_id), default=1))
        if g.rule == "frozen_lora_merge":
            return 1 if cand.variant == "frozen_lora_merged" else 2
        if g.rule == "matmul_chain_assoc":
            # Sequential chain of k GEMMs: baseline has len(node_ids) steps; reassociation preserves or shortens tree depth.
            return max(1, floor_int(cand.S_steps))
        return max(1, floor_int(cand.S_steps))

    # Build group-level DAG edges for exact causality
    id_to_idx: dict[int, int] = {n.id: i for i, n in enumerate(fused.nodes)}
    parents_idx: list[tuple[int, ...]] = [
        tuple(id_to_idx[p] for p in dict.fromkeys(node.parents) if p in id_to_idx)
        for node in fused.nodes
    ]
    children_idx: list[list[int]] = [[] for _ in fused.nodes]
    for i, ps in enumerate(parents_idx):
        for p in ps:
            children_idx[p].append(i)

    # Post-rewrite fractional recovery LP items on unclaimed nodes in training
    use_recovery_lp = mode is Phase.TRAIN_REMAT
    remat_items: list[tuple[int, int, int, bool, str]] = []
    if use_recovery_lp:
        for idx, (node, u) in enumerate(zip(unclaimed_nodes, unclaimed_units)):
            sb = floor_int(node.act_save_bytes)
            rw = floor_int(node.remat_flops)
            if sb > 0 and rw > 0 and (node.requires_grad_in or node.requires_grad_param):
                remat_items.append(
                    (idx, sb, rw, u["precision"].uses_tensor_core, u["precision"].compute_dtype)
                )

    def _build_equiv_constraints(
        ctx_add: Callable[[BoolRef, str], None],
    ) -> tuple[Any, list[tuple[RewriteGroup, list[Any]]], Any, Any, Any, Any]:
        T_ps = z3.Real("T_equiv_ps")
        ctx_add(T_ps >= 0, "non_negative_makespan")

        choice_vars: list[tuple[RewriteGroup, list[Any]]] = []
        tc_group_terms: dict[str, list[Any]] = {p: [] for p in tc_formats}
        alu_group_terms: dict[str, list[Any]] = {q: [] for q in alu_formats}
        param_delta_terms: list[Any] = []
        stage_tie_terms: list[Any] = []
        all_w_terms: list[Any] = []
        group_depth_exprs: list[Any] = []

        for g_idx, (g, gp) in enumerate(zip(dag_groups, group_precs)):
            bvars = [z3.Bool(f"eq_{g.group_id}_{v}") for v in range(len(g.candidates))]
            choice_vars.append((g, bvars))
            ctx_add(z3.PbEq([(bv, 1) for bv in bvars], 1), f"choose_one_{g.group_id}")
            depth_terms = []
            base_p = floor_int(g.baseline.param_bytes)
            for v_idx, (bv, cand) in enumerate(zip(bvars, g.candidates)):
                if not cand.valid:
                    ctx_add(z3.Not(bv), f"invalid_{g.group_id}_{cand.variant}")
                w_cand = floor_int(cand.W_flops) + (floor_int(cand.W_bwd_flops) if is_train else 0)
                w_if = z3.If(bv, _q(w_cand), _q(0))
                all_w_terms.append(w_if)
                if gp.uses_tensor_core:
                    tc_group_terms.setdefault(gp.compute_dtype, []).append(w_if)
                else:
                    alu_group_terms.setdefault(gp.compute_dtype, []).append(w_if)
                cand_p = floor_int(cand.param_bytes)
                if cand_p != base_p:
                    # Only weight-eliminating folds (e.g. frozen LoRA) reduce compulsory parameter bytes!
                    param_delta_terms.append(z3.If(bv, _q(cand_p - base_p), _q(0)))
                d_steps = _group_cand_depth_steps(g, v_idx)
                depth_terms.append(z3.If(bv, _q(d_steps * tau_launch_ps), _q(0)))
                # Secondary lexicographic tie-breaker (NEVER alters physical T_ps!)
                tie_score = floor_int(cand.Q_bytes) + floor_int(cand.S_steps) * 1024
                stage_tie_terms.append(z3.If(bv, _q(tie_score), _q(0)))
            group_depth_exprs.append(z3.Sum(depth_terms))

        # Fractional recovery LP on unclaimed nodes
        act_store_terms: list[Any] = []
        for idx, sb, rw, uses_tc, dt in remat_items:
            rv = z3.Real(f"eq_remat_frac_{idx}")
            ctx_add(rv >= 0, f"eq_remat_ge0_{idx}")
            ctx_add(rv <= 1, f"eq_remat_le1_{idx}")
            all_w_terms.append(rv * _q(rw))
            if uses_tc:
                if dt not in tc_rates:
                    tc_rates[dt] = ceil_int(device_tc_flops(device, dt, allow_fp16_accum=allow_fp16_accum))
                tc_group_terms.setdefault(dt, []).append(rv * _q(rw))
            else:
                if dt not in alu_rates:
                    alu_rates[dt] = ceil_int(device_alu_flops(device, dt))
                alu_group_terms.setdefault(dt, []).append(rv * _q(rw))
            act_store_terms.append((_q(1) - rv) * _q(2 * sb))

        # [A1] Mixed-precision TC
        tc_time_terms: list[Any] = []
        unclaimed_w_const = 0
        for p in sorted(set(tc_rates.keys()) | set(tc_group_terms.keys())):
            unc_w = sum(u["w_tc"] for u in unclaimed_units if u["precision"].compute_dtype == p)
            unclaimed_w_const += unc_w
            terms = ([_q(unc_w)] if unc_w > 0 else []) + tc_group_terms.get(p, [])
            if terms:
                tc_time_terms.append(z3.Sum(terms) * _q(_PS_PER_S, tc_rates[p]))
        if tc_time_terms:
            ctx_add(z3.Sum(tc_time_terms) <= T_ps, "equiv_tc_mixed_ceiling")

        # [A2] Mixed-precision ALU + SFU Farkas emulation
        alu_time_terms: list[Any] = []
        for q in sorted(set(alu_rates.keys()) | set(alu_group_terms.keys())):
            unc_w = sum(u["w_alu"] for u in unclaimed_units if u["precision"].compute_dtype == q)
            unclaimed_w_const += unc_w
            terms = ([_q(unc_w)] if unc_w > 0 else []) + alu_group_terms.get(q, [])
            if terms:
                alu_time_terms.append(z3.Sum(terms) * _q(_PS_PER_S, alu_rates[q]))
        if sfu_classes and allow_sfu_emulation:
            y_vars = []
            emu_terms = []
            for k_idx, (c_k, n_k) in enumerate(sfu_classes):
                yk = z3.Real(f"eq_sfu_hw_{k_idx}")
                ctx_add(yk >= 0, f"eq_sfu_ge0_{k_idx}")
                ctx_add(yk <= _q(n_k), f"eq_sfu_le_n_{k_idx}")
                y_vars.append(yk)
                emu_terms.append((_q(n_k) - yk) * _q(c_k * _PS_PER_S, fp32_rate))
            ctx_add(z3.Sum(y_vars) * _q(_PS_PER_S, sfu_rate) <= T_ps, "equiv_sfu_hw_ceiling")
            ctx_add(z3.Sum(alu_time_terms + emu_terms) <= T_ps, "equiv_alu_sfu_farkas_ceiling")
        else:
            if alu_time_terms:
                ctx_add(z3.Sum(alu_time_terms) <= T_ps, "equiv_alu_ceiling")
            tot_sfu = sum(n_k for _, n_k in sfu_classes)
            if tot_sfu > 0:
                ctx_add(_q(tot_sfu * _PS_PER_S, sfu_rate) <= T_ps, "equiv_sfu_strict_ceiling")

        W_tot_expr = z3.Real("W_equiv_tot_flops")
        ctx_add(W_tot_expr == _q(unclaimed_w_const) + (z3.Sum(all_w_terms) if all_w_terms else _q(0)), "equiv_work_balance")

        # [A3] Absolute K-tier memory conservation (ZERO `q_base + sum(dq)` bug B14!)
        P_eff = z3.Real("P_equiv_bytes")
        p_raw_expr = _q(bnds["param_bytes"]) + (z3.Sum(param_delta_terms) if param_delta_terms else _q(0))
        ctx_add(P_eff >= 0, "param_eff_ge0")
        ctx_add(P_eff >= p_raw_expr, "param_eff_def")
        Q_main_var: Any = None
        for t_idx, (iface, reg) in enumerate(zip(ifaces, residency)):
            bw_bps = ceil_int(iface.bandwidth_bps)
            if iface.tier_class == "host_interconnect":
                req_v = P_eff + _q(
                    (bnds["trainable_param_bytes"] if is_train else 0) + max(bnds["in_bytes"], bnds["out_bytes"])
                )
                spill_v = z3.Real("eq_vram_spill")
                ctx_add(spill_v >= 0, "eq_spill_ge0")
                ctx_add(spill_v >= req_v - _q(usable_vram_bytes), "eq_vram_overflow")
                ctx_add(spill_v * _q(_PS_PER_S, bw_bps) <= T_ps, "offload_pigeonhole_ceiling")
                continue
            m_agg = ceil_int(iface.capacity_below_aggregate) if math.isfinite(iface.capacity_below_aggregate) else 0
            q_l = z3.Real(f"eq_q_tier_{t_idx}_{iface.level_name}")
            reads_expr = _q(bnds["in_bytes"] + (bnds["diff_out_bytes"] if (is_train and bnds["has_grad"]) else 0)) + P_eff
            writes_expr = _q(bnds["q_writes"])
            if reg == "warm" and iface.persists_below:
                r_exc = z3.Real(f"eq_r_exc_{t_idx}")
                w_exc = z3.Real(f"eq_w_exc_{t_idx}")
                ctx_add(r_exc >= 0, f"eq_rexc_ge0_{t_idx}")
                ctx_add(r_exc >= reads_expr - _q(m_agg), f"eq_rexc_def_{t_idx}")
                ctx_add(w_exc >= 0, f"eq_wexc_ge0_{t_idx}")
                ctx_add(w_exc >= writes_expr - _q(m_agg), f"eq_wexc_def_{t_idx}")
                comp_expr = r_exc + w_exc
            else:
                comp_expr = reads_expr + writes_expr
            if act_store_terms:
                act_s = z3.Real(f"eq_act_spill_{t_idx}")
                ctx_add(act_s >= 0, f"eq_act_ge0_{t_idx}")
                ctx_add(act_s >= z3.Sum(act_store_terms) - _q(2 * m_agg), f"eq_act_def_{t_idx}")
                ctx_add(q_l >= comp_expr + act_s, f"eq_tier_comp_{iface.level_name}")
            else:
                ctx_add(q_l >= comp_expr, f"eq_tier_comp_{iface.level_name}")
            if unclaimed_hk_by_tier[t_idx] > 0:
                ctx_add(q_l >= _q(unclaimed_hk_by_tier[t_idx]), f"eq_tier_hk_{iface.level_name}")
            ctx_add(q_l * _q(_PS_PER_S, bw_bps) <= T_ps, f"tier_{iface.level_name}")
            if iface.tier_class == "main_memory":
                Q_main_var = q_l

        if Q_main_var is None:
            Q_main_var = z3.Real("eq_q_main_fallback")
            ctx_add(Q_main_var >= _q(bnds["q_reads"] + bnds["q_writes"]), "eq_q_main_def")

        # [A4] Explicit DAG causality with group supernodes (fixes B16 parallel S_crit bug!)
        s_g = [z3.Real(f"eq_s_grp_{gi}") for gi in range(len(dag_groups))]
        e_g = [z3.Real(f"eq_e_grp_{gi}") for gi in range(len(dag_groups))]
        for gi in range(len(dag_groups)):
            ctx_add(s_g[gi] >= 0, f"eq_grp_s_ge0_{gi}")
            ctx_add(e_g[gi] <= T_ps, f"eq_grp_e_le_T_{gi}")
            ctx_add(e_g[gi] - s_g[gi] >= group_depth_exprs[gi], f"eq_grp_step_{gi}")

        s_n: dict[int, Any] = {}
        e_n: dict[int, Any] = {}
        for idx, node in enumerate(fused.nodes):
            if node.id in node_to_group:
                gi = node_to_group[node.id]
                s_n[idx] = s_g[gi]
                e_n[idx] = e_g[gi]
            else:
                s_n[idx] = z3.Real(f"eq_s_node_{idx}")
                e_n[idx] = z3.Real(f"eq_e_node_{idx}")
                ctx_add(s_n[idx] >= 0, f"eq_node_s_ge0_{idx}")
                ctx_add(e_n[idx] <= T_ps, f"eq_node_e_le_T_{idx}")
                ctx_add(
                    e_n[idx] - s_n[idx] >= _q(floor_int(node.tau_fwd) * tau_launch_ps),
                    f"eq_node_step_{idx}",
                )

        # Inter-node / inter-group causal edges (skip intra-group edges since group supernode carries exact depth)
        seen_edges: set[tuple[Any, Any]] = set()
        for idx, ps in enumerate(parents_idx):
            g_dst = node_to_group.get(fused.nodes[idx].id)
            for p_idx in ps:
                g_src = node_to_group.get(fused.nodes[p_idx].id)
                if g_dst is not None and g_src == g_dst:
                    continue
                ek = (g_src if g_src is not None else f"n{p_idx}", g_dst if g_dst is not None else f"n{idx}")
                if ek in seen_edges:
                    continue
                seen_edges.add(ek)
                ctx_add(s_n[idx] >= e_n[p_idx], f"eq_dep_{ek[0]}_to_{ek[1]}")

        # Backward AD causal chain in training
        if is_train:
            s_dx_n: dict[int, Any] = {}
            e_dx_n: dict[int, Any] = {}
            for idx, node in enumerate(fused.nodes):
                if node.requires_grad_in:
                    s_dx_n[idx] = z3.Real(f"eq_s_dx_{idx}")
                    e_dx_n[idx] = z3.Real(f"eq_e_dx_{idx}")
                    step_b = floor_int(node.tau_bwd) * tau_launch_ps
                    ctx_add(s_dx_n[idx] >= e_n[idx], f"eq_dx_after_fwd_{idx}")
                    ctx_add(e_dx_n[idx] - s_dx_n[idx] >= _q(step_b), f"eq_dx_step_{idx}")
                    ctx_add(e_dx_n[idx] <= T_ps, f"eq_dx_le_T_{idx}")
            for idx, node in enumerate(fused.nodes):
                if idx in s_dx_n:
                    for c in children_idx[idx]:
                        if c in e_dx_n:
                            ctx_add(s_dx_n[idx] >= e_dx_n[c], f"eq_dx_rev_{c}_to_{idx}")
                if node.requires_grad_param:
                    s_dw_i = z3.Real(f"eq_s_dw_{idx}")
                    e_dw_i = z3.Real(f"eq_e_dw_{idx}")
                    step_dw = floor_int(node.tau_bwd) * tau_launch_ps
                    if step_dw == 0 and tau_launch_ps > 0:
                        step_dw = tau_launch_ps
                    ctx_add(s_dw_i >= e_n[idx], f"eq_dw_after_fwd_{idx}")
                    ctx_add(e_dw_i - s_dw_i >= _q(step_dw), f"eq_dw_step_{idx}")
                    ctx_add(e_dw_i <= T_ps, f"eq_dw_le_T_{idx}")
                    for c in children_idx[idx]:
                        if c in e_dx_n:
                            ctx_add(s_dw_i >= e_dx_n[c], f"eq_dw_rev_{c}_to_{idx}")

        S_crit_ps_var = z3.Real("S_equiv_crit_ps")
        ctx_add(S_crit_ps_var >= 0, "eq_scrit_ge0")
        for idx in range(len(fused.nodes)):
            ctx_add(S_crit_ps_var >= e_n[idx], f"eq_scrit_ge_fwd_{idx}")
        ctx_add(S_crit_ps_var <= T_ps, "eq_scrit_le_T")

        tie_expr = z3.Sum(stage_tie_terms) if stage_tie_terms else _q(0)
        return T_ps, choice_vars, W_tot_expr, Q_main_var, S_crit_ps_var, tie_expr

    # Lexicographic Optimize: primary = physical T_ps, secondary = tie-breaker among equal-T_ps variants!
    opt = z3.Optimize()
    opt.set("opt.priority", "lex")
    T_opt, opt_choices, W_opt, Q_opt, S_opt, tie_opt = _build_equiv_constraints(lambda c, _n: opt.add(c))
    opt.minimize(T_opt)
    if dag_groups:
        opt.minimize(tie_opt)
    if opt.check() != z3.sat:
        raise RuntimeError("Z3 Optimize failed on equivalence-class L1 constraints")
    model = opt.model()
    t_star_frac: Fraction = model[T_opt].as_fraction()
    w_star_flops: float = float(model[W_opt].as_fraction())
    q_star_bytes: float = float(model[Q_opt].as_fraction())
    s_star_ps: float = float(model[S_opt].as_fraction())
    s_star_steps: float = (s_star_ps / tau_launch_ps) if tau_launch_ps > 0 else 0.0

    # Zero-slack refutation check strictly on physical constraints (NO tie-breaker!)
    ref_frac = (
        Fraction(float(target_us)).limit_denominator(10**12) * _PS_PER_US
        if target_us is not None
        else t_star_frac
    )
    ref_solver = z3.Solver()
    ref_solver.set(unsat_core=True)
    T_ref, _, _, _, _, _ = _build_equiv_constraints(ref_solver.assert_and_track)
    if ref_frac > 0:
        ref_solver.assert_and_track(T_ref < _q_frac(ref_frac), "claim_beating_rewrite_floor")
        ref_res = ref_solver.check()
        core = [str(x) for x in ref_solver.unsat_core()] if ref_res == z3.unsat else []
    else:
        ref_res = z3.unsat
        core = ["zero_cost_graph"]

    wit_solver = z3.Solver()
    T_wit, _, _, _, _, _ = _build_equiv_constraints(lambda c, _n: wit_solver.add(c))
    wit_solver.add(T_wit == _q_frac(ref_frac))
    wit_res = wit_solver.check()

    # Extract winning variant per group & grouped prescriptions
    f_ref = float(device_tc_flops(device, fused.dtype, allow_fp16_accum=allow_fp16_accum))
    bw_ref = float(device.BW)
    tau_ref = float(device.tau_graph)
    selected: dict[str, str] = {}
    grouped_prescriptions: dict[tuple[str, str, str], dict[str, Any]] = {}
    for g, bvars in opt_choices:
        chosen_idx = 0
        for idx, bv in enumerate(bvars):
            if z3.is_true(model.evaluate(bv, model_completion=True)):
                chosen_idx = idx
                break
        cand = g.candidates[chosen_idx]
        selected[g.group_id] = cand.variant
        if cand.variant != g.baseline.variant:
            wb = g.baseline.W_flops + (g.baseline.W_bwd_flops if is_train else 0.0)
            wc = cand.W_flops + (cand.W_bwd_flops if is_train else 0.0)
            t_b = max(wb / f_ref, g.baseline.Q_bytes / bw_ref, g.baseline.S_steps * tau_ref) * 1e6
            t_c = max(wc / f_ref, cand.Q_bytes / bw_ref, cand.S_steps * tau_ref) * 1e6
            delta_us = max(0.0, t_b - t_c)
            op_sig = re.sub(r"#\d+", "", g.op_label)
            key = (g.rule, op_sig, cand.variant)
            if key not in grouped_prescriptions:
                grouped_prescriptions[key] = {
                    "op": op_sig,
                    "rule": g.rule,
                    "variant": cand.variant,
                    "count": 1,
                    "delta_us": delta_us,
                    "total_delta_us": delta_us,
                    "reason": cand.reason,
                }
            else:
                entry = grouped_prescriptions[key]
                entry["count"] += 1
                entry["delta_us"] += delta_us
                entry["total_delta_us"] += delta_us

    prescriptions: list[dict[str, Any]] = []
    for entry in grouped_prescriptions.values():
        entry["delta_us"] = round(entry["delta_us"], 4)
        entry["total_delta_us"] = round(entry["total_delta_us"], 4)
        if entry["count"] > 1:
            entry["reason"] = f"{entry['reason']} (x{entry['count']})"
        prescriptions.append(entry)

    t_final_frac = ref_frac if target_us is not None else t_star_frac
    return L1Certificate(
        bound_kind="equivalence_class",
        equivalence=eq,
        schedule=None,
        tier_residency=residency,
        T_floor_us=float(t_final_frac) / _PS_PER_US,
        T_floor_exact_rat=(t_final_frac.numerator, t_final_frac.denominator),
        T_floor_ps_int=rat_floor_int(t_final_frac),
        dominant_wall=_extract_dominant_wall(core, {}),
        per_tier_us={"hbm": q_star_bytes / max(1.0, bw_ref) * 1e6},
        proven=(ref_res == z3.unsat) and (wit_res == z3.sat),
        z3_refutation_unsat=(ref_res == z3.unsat),
        z3_tight_witness_sat=(wit_res == z3.sat),
        unsat_core=core,
        details={
            "n_rewrite_groups": len(dag_groups),
            "selected_rewrites": selected,
            "prescriptions": prescriptions,
            "W_rewrite_flops": floor_int(w_star_flops),
            "Q_rewrite_bytes": floor_int(q_star_bytes),
            "S_rewrite_steps": s_star_steps,
            "S_rewrite_crit_ps": floor_int(s_star_ps),
        },
    )


# ---------------------------------------------------------------------------
# 4. Backwards-Compatible Z3 Entry Points (Non-Circular & Sound)
# ---------------------------------------------------------------------------


def prove_lower_bound_z3(
    dag: ComputeDAG,
    device: GPU,
    phase: str = "train_store",
    eps_rel: float = 0.0,
    *,
    single_scalar_loss: bool = False,
    target_us: float | None = None,
) -> dict[str, Any]:
    """Formally certify via exact-rational Z3 SMT that no valid DAG schedule beats the idealized roofline floor.

    Fixes B3 (exact `z3.Q` integers), B8 (convex fractional recovery LP for `train_remat`),
    B9 (exact reverse-mode AD DAG causality with no global fwd/bwd barrier), and B10
    (gradient-mask boundary I/O).
    """
    _assert_certifiable_dag(dag)
    _require_z3()
    mode: Phase = Phase.parse(phase)
    ev = evaluate_dag_bounds(dag, device, phase=mode)
    dt = ev["dtype"]
    f_eff_s = ceil_int(float(device.peak_flops(dt)))
    bw_s = ceil_int(float(device.BW))
    tau_ps = floor_int(float(device.tau_graph) * 1e12)

    bnds = _dag_boundary_bytes(dag, mode)
    q_comp_bytes = bnds["q_reads"] + bnds["q_writes"]

    # Exact HBM-tier HK/SDPA I/O across main memory cut
    tiers = device_memory_tiers(device, usable_fraction=1.0, include_host_spill=False)
    main_ifaces = [i for i in resolve_interfaces(tiers, allow_peer_bypass=True) if i.tier_class == "main_memory"]
    q_hk_bytes = (
        _tier_hk_bytes(
            dag.nodes,
            main_ifaces[0],
            mode,
            device,
            dag.dtype,
            is_warm=False,
            layout=_dag_storage_layout(dag),
        )
        if main_ifaces
        else 0
    )
    q_base_bytes = max(q_comp_bytes, q_hk_bytes)
    m_shelter = (
        ceil_int(main_ifaces[0].capacity_below_aggregate)
        if main_ifaces and math.isfinite(main_ifaces[0].capacity_below_aggregate)
        else 0
    )

    use_recovery_lp = mode is Phase.TRAIN_REMAT
    remat_items = [
        (i, floor_int(n.act_save_bytes), floor_int(n.remat_flops))
        for i, n in enumerate(dag.nodes)
        if use_recovery_lp
        and floor_int(n.act_save_bytes) > 0
        and floor_int(n.remat_flops) > 0
        and (n.requires_grad_in or n.requires_grad_param)
    ]

    def _build_ideal(ctx_add: Callable[[BoolRef, str], None]) -> Any:
        T_ps = z3.Real("T_total_ps")
        ctx_add(T_ps >= 0, "non_negative_makespan")

        w_vars: list[Any] = []
        for i, node in enumerate(dag.nodes):
            node_w = floor_int(node.W_fwd)
            if mode is not Phase.FORWARD:
                node_w += floor_int(node.W_bwd_dx) + floor_int(node.W_bwd_dw)
            if node_w > 0:
                wi = z3.Real(f"w_node_{i}")
                ctx_add(wi >= _q(node_w), f"node_work_req_{i}")
                w_vars.append(wi)

        remat_w_terms: list[Any] = []
        act_store_terms: list[Any] = []
        for i, sb, rw in remat_items:
            rv = z3.Real(f"remat_frac_{i}")
            ctx_add(rv >= 0, f"remat_ge0_{i}")
            ctx_add(rv <= 1, f"remat_le1_{i}")
            remat_w_terms.append(rv * _q(rw))
            act_store_terms.append((_q(1) - rv) * _q(2 * sb))

        w_total = z3.Real("w_total_flops")
        all_w = w_vars + remat_w_terms
        ctx_add(w_total >= (z3.Sum(all_w) if all_w else _q(0)), "sum_node_work")
        ctx_add(w_total * _q(_PS_PER_S, f_eff_s) <= T_ps, "global_compute_ceiling")

        q_total = z3.Real("q_total_bytes")
        if act_store_terms:
            act_spill = z3.Real("act_spill_bytes")
            ctx_add(act_spill >= 0, "act_spill_ge0")
            ctx_add(act_spill >= z3.Sum(act_store_terms) - _q(2 * m_shelter), "act_spill_def")
            ctx_add(q_total >= _q(q_comp_bytes) + act_spill, "compulsory_and_act_io")
        else:
            ctx_add(q_total >= _q(q_comp_bytes), "compulsory_boundary_io")
        if q_hk_bytes > 0:
            ctx_add(q_total >= _q(q_hk_bytes), "compulsory_hk_sram_io")
        ctx_add(q_total * _q(_PS_PER_S, bw_s) <= T_ps, "global_hbm_and_sram_io_ceiling")

        _add_exact_ad_dag_constraints(
            ctx_add,
            dag.nodes,
            dag.notes,
            mode,
            tau_ps,
            T_ps,
            single_scalar_loss=single_scalar_loss,
        )
        return T_ps

    opt = z3.Optimize()
    T_opt = _build_ideal(lambda c, _n: opt.add(c))
    opt.minimize(T_opt)
    if opt.check() != z3.sat:
        raise RuntimeError("Z3 Optimize failed in prove_lower_bound_z3")
    t_star_frac: Fraction = opt.model()[T_opt].as_fraction()

    if target_us is not None:
        ref_frac = Fraction(float(target_us)).limit_denominator(10**12) * _PS_PER_US
    elif eps_rel > 0.0:
        scale_frac = Fraction(max(0.0, 1.0 - float(eps_rel))).limit_denominator(10**12)
        ref_frac = t_star_frac * scale_frac
    else:
        ref_frac = t_star_frac

    ref_solver = z3.Solver()
    ref_solver.set(unsat_core=True)
    T_ref = _build_ideal(ref_solver.assert_and_track)
    if ref_frac > 0:
        ref_solver.assert_and_track(T_ref < _q_frac(ref_frac), "claim_beating_lower_bound")
        ref_res = ref_solver.check()
        core = [str(x) for x in ref_solver.unsat_core()] if ref_res == z3.unsat else []
    else:
        ref_res = z3.unsat
        core = ["zero_cost_graph"]

    wit_solver = z3.Solver()
    T_wit = _build_ideal(lambda c, _n: wit_solver.add(c))
    wit_solver.add(T_wit == _q_frac(ref_frac))
    wit_res = wit_solver.check()

    ad_crit_ps = exact_ad_critical_path_ps(dag, mode, tau_ps, single_scalar_loss=single_scalar_loss)
    s_crit_exact = (ad_crit_ps / tau_ps) if tau_ps > 0 else 0.0
    t_abs_us = float(t_star_frac) / _PS_PER_US
    t_stage_us = max(t_abs_us, float(ev["T_stage_floor_us"]))

    return {
        "model": dag.name,
        "device": device.name,
        "dtype": dt,
        "trace_dtype": dag.dtype,
        "phase": mode.value,
        "trace_assumptions": dict(dag.notes.get("trace_assumptions", {})),
        "T_abs_floor_us": t_abs_us,
        "T_floor_exact_rat": (t_star_frac.numerator, t_star_frac.denominator),
        "T_floor_ps_int": rat_floor_int(t_star_frac),
        "T_evaluator_us": float(ev["T_abs_floor_us"]),
        "Q_min_io_MB": q_base_bytes / 1e6,
        "T_stage_floor_us": t_stage_us,
        "max_throughput_hz": (1e6 / t_abs_us) if t_abs_us > 0.0 else float("inf"),
        "binding": ev["binding"],
        "z3_refutation_unsat": (ref_res == z3.unsat),
        "z3_tight_witness_sat": (wit_res == z3.sat),
        "proven": (ref_res == z3.unsat) and (wit_res == z3.sat),
        "unsat_core": core,
        "S_crit_tot": s_crit_exact,
    }


def prove_microarch_bound_z3(
    dag: ComputeDAG,
    device: GPU,
    phase: str = "fwd",
    eps_rel: float = 0.0,
    kv_cache_gb: float = 0.0,
    *,
    cache_regime: CacheRegime = "cold",
    schedule: ScheduleSpec | None = None,
    target_us: float | None = None,
) -> dict[str, Any]:
    """Non-circular Z3 microarchitecture L1 certification (replaces tautological T_*_us smuggling).

    Delegates directly to `prove_unconditional_l1_z3` (or `prove_schedule_l1_z3` when `schedule`
    is supplied), honoring `current_policy()` operational VRAM spill budget without ever feeding
    precomputed `T_wave_compute_us`, `T_mem_us`, or `T_sync_and_serial_us` into Z3.
    """
    _assert_certifiable_dag(dag)
    _require_z3()
    fused = fuse_stage_dag(dag)
    mode = Phase.parse(phase)
    policy = current_policy()
    rep = evaluate_microarch_dag(
        fused,
        device,
        phase=phase,
        kv_cache_gb=kv_cache_gb,
        cache_regime=cache_regime,
        schedule=schedule,
    )
    is_train = mode is not Phase.FORWARD
    kv_bytes = int(round(max(0.0, float(kv_cache_gb)) * _GIB))
    p_copies = float(policy.training_param_copies) if is_train else 1.0
    s_transfers = int(policy.training_spill_transfers) if is_train else 1

    if schedule is not None:
        cert = prove_schedule_l1_z3(
            fused,
            device,
            schedule,
            phase=mode.value,
            cache_regime=cache_regime,
            kv_cache_bytes=kv_bytes,
            param_copies=p_copies,
            spill_transfers=s_transfers,
            target_us=target_us,
        )
    else:
        cert = prove_unconditional_l1_z3(
            fused,
            device,
            phase=mode.value,
            cache_regime=cache_regime,
            kv_cache_bytes=kv_bytes,
            usable_vram_fraction=policy.usable_fraction,
            param_copies=p_copies,
            spill_transfers=s_transfers,
            target_us=target_us,
        )

    dom_wall = cert.dominant_wall
    if dom_wall in ("tier:host_pcie", "tier:nvme_swap") or "offload_pigeonhole_ceiling" in cert.unsat_core:
        dom_wall = "pcie_offload"

    spill_b = int(cert.details.get("spill_bytes", cert.details.get("base_details", {}).get("spill_bytes", 0)))
    host_bw_bps = spill_bandwidth_bps(device)
    t_offload_us = (s_transfers * spill_b / host_bw_bps * 1e6) if (spill_b > 0 and host_bw_bps > 0) else 0.0

    return {
        **rep,
        "T_microarch_floor_us": cert.T_floor_us,
        "T_uncond_floor_us": (
            float(cert.details["T_uncond_floor_us"])
            if "T_uncond_floor_us" in cert.details
            else cert.T_floor_us
        ),
        "T_floor_exact_rat": cert.T_floor_exact_rat,
        "T_floor_ps_int": cert.T_floor_ps_int,
        "T_offload_us": t_offload_us if spill_b > 0 else float(rep["T_offload_us"]),
        "dominant_wall": dom_wall,
        "per_tier_us": cert.per_tier_us,
        "z3_refutation_unsat": cert.z3_refutation_unsat,
        "z3_tight_witness_sat": cert.z3_tight_witness_sat,
        "proven": cert.proven,
        "unsat_core": cert.unsat_core,
        "certificate": cert,
    }


def prove_rewrite_family_z3(
    dag: ComputeDAG,
    device: GPU,
    phase: str = "fwd",
    eps_rel: float = 0.0,
    *,
    contract: EquivalenceContract | None = None,
    rewrite_policy: str | None = None,
) -> dict[str, Any]:
    """Optimize over R_exact via Z3 Optimize and certify the equivalence-class lower bound via UNSAT."""
    _assert_certifiable_dag(dag)
    _require_z3()
    fused = fuse_stage_dag(dag)
    mode = Phase.parse(phase)
    eq = contract or EquivalenceContract(semantics="algebraic")

    base_cert = prove_unconditional_l1_z3(fused, device, phase=mode.value)
    eq_cert = prove_equivalence_l1_z3(
        fused,
        device,
        contract=eq,
        phase=mode.value,
        rewrite_policy=rewrite_policy,
    )
    t_base_us = base_cert.T_floor_us
    t_rw_us = eq_cert.T_floor_us

    return {
        "model": dag.name,
        "device": device.name,
        "dtype": _dtype_key(dag.dtype),
        "trace_dtype": dag.dtype,
        "phase": phase,
        "T_baseline_us": t_base_us,
        "T_rewrite_floor_us": t_rw_us,
        "T_floor_exact_rat": eq_cert.T_floor_exact_rat,
        "T_floor_ps_int": eq_cert.T_floor_ps_int,
        "speedup_vs_baseline": (t_base_us / t_rw_us) if t_rw_us > 0.0 else 1.0,
        "W_rewrite_GFLOP": float(eq_cert.details.get("W_rewrite_flops", 0)) / 1e9,
        "Q_rewrite_MB": float(eq_cert.details.get("Q_rewrite_bytes", 0)) / 1e6,
        "S_rewrite_steps": float(eq_cert.details.get("S_rewrite_steps", 0.0)),
        "n_rewrite_groups": int(eq_cert.details.get("n_rewrite_groups", 0)),
        "selected_rewrites": dict(eq_cert.details.get("selected_rewrites", {})),
        "prescriptions": list(eq_cert.details.get("prescriptions", [])),
        "z3_refutation_unsat": eq_cert.z3_refutation_unsat,
        "z3_tight_witness_sat": eq_cert.z3_tight_witness_sat,
        "proven": eq_cert.proven,
        "unsat_core": eq_cert.unsat_core,
        "certificate": eq_cert,
    }


def prove_canonical_bound_z3(
    dag: ComputeDAG,
    device: GPU,
    phase: str = "forward",
    eps_rel: float = 0.0,
    *,
    target_us: float | None = None,
) -> dict[str, Any]:
    """Formally certify the implementation-invariant lower bound on canonical `G*` via exact-rational Z3."""
    _assert_certifiable_dag(dag)
    _require_z3()
    canon = canonicalize_dag(dag, device=device)
    ev = evaluate_canonical_bounds(canon, device, phase=phase)
    mode = Phase.parse(phase)
    is_fwd = mode is Phase.FORWARD
    f_eff_s = ceil_int(float(device.peak_flops(ev["dtype"])))
    bw_s = ceil_int(float(device.BW))
    tau_ps = floor_int(float(device.tau_graph) * 1e12)

    q_min_bytes = floor_int(float(ev["Q_canonical_min_MB"]) * 1e6)
    s_persist = floor_int(float(ev["S_persistent_steps"]))

    def _build_canon(ctx_add: Callable[[BoolRef, str], None]) -> Any:
        T_ps = z3.Real("T_canonical_ps")
        ctx_add(T_ps >= 0, "non_negative_makespan")

        w_vars = []
        for i, node in enumerate(canon.nodes):
            nw = floor_int(node.W_fwd)
            if not is_fwd:
                nw += (floor_int(node.W_bwd_dx) if node.requires_grad_in else 0) + floor_int(node.W_bwd_dw)
            if nw > 0:
                wi = z3.Real(f"w_canon_{i}")
                ctx_add(wi >= _q(nw), f"canon_node_work_{i}")
                w_vars.append(wi)

        w_total = z3.Real("w_canonical_total")
        ctx_add(w_total >= (z3.Sum(w_vars) if w_vars else _q(0)), "sum_canon_node_work")
        ctx_add(w_total * _q(_PS_PER_S, f_eff_s) <= T_ps, "canonical_compute_ceiling")

        q_total = z3.Real("q_canonical_total")
        ctx_add(q_total >= _q(q_min_bytes), "compulsory_boundary_and_sram_io")
        ctx_add(q_total * _q(_PS_PER_S, bw_s) <= T_ps, "canonical_memory_ceiling")

        ctx_add(T_ps >= _q(s_persist * tau_ps), "persistent_launch_ceiling")
        return T_ps

    opt = z3.Optimize()
    T_opt = _build_canon(lambda c, _n: opt.add(c))
    opt.minimize(T_opt)
    if opt.check() != z3.sat:
        raise RuntimeError("Z3 Optimize failed in prove_canonical_bound_z3")
    t_star_frac: Fraction = opt.model()[T_opt].as_fraction()

    if target_us is not None:
        ref_frac = Fraction(float(target_us)).limit_denominator(10**12) * _PS_PER_US
    elif eps_rel > 0.0:
        ref_frac = t_star_frac * Fraction(max(0.0, 1.0 - float(eps_rel))).limit_denominator(10**12)
    else:
        ref_frac = t_star_frac

    ref_solver = z3.Solver()
    ref_solver.set(unsat_core=True)
    T_ref = _build_canon(ref_solver.assert_and_track)
    if ref_frac > 0:
        ref_solver.assert_and_track(T_ref < _q_frac(ref_frac), "claim_beating_canonical_floor")
        ref_res = ref_solver.check()
        core = [str(x) for x in ref_solver.unsat_core()] if ref_res == z3.unsat else []
    else:
        ref_res = z3.unsat
        core = ["zero_cost_graph"]

    wit_solver = z3.Solver()
    T_wit = _build_canon(lambda c, _n: wit_solver.add(c))
    wit_solver.add(T_wit == _q_frac(ref_frac))
    wit_res = wit_solver.check()

    return {
        **ev,
        "T_floor_exact_rat": (t_star_frac.numerator, t_star_frac.denominator),
        "T_floor_ps_int": rat_floor_int(t_star_frac),
        "z3_refutation_unsat": (ref_res == z3.unsat),
        "z3_tight_witness_sat": (wit_res == z3.sat),
        "proven": (ref_res == z3.unsat) and (wit_res == z3.sat),
        "unsat_core": core,
    }


# ---------------------------------------------------------------------------
# 5. SymPy Symbolic Roofline Formulas
# ---------------------------------------------------------------------------


def derive_symbolic_bounds(op_kind: str = "gemm") -> dict[str, Any]:
    """Derive symbolic closed-form forward/backward bounds and crossover thresholds using SymPy."""
    if sp is None:
        raise ImportError("Symbolic bounds require SymPy; install proofline[formal].")
    key = op_kind.lower().strip()
    F, BW, tau, M_sram, b = sp.symbols("F BW tau M_sram b", positive=True, real=True)

    if key == "gemm":
        B, M, N, K = sp.symbols("B M N K", positive=True, real=True)
        w_fwd = 2 * B * M * N * K
        w_train = 3 * w_fwd
        q_comp = (B * M * K + K * N + B * M * N) * b
        q_hk = sp.sqrt(2) * B * M * N * K * b / sp.sqrt(M_sram / b)
        q_fwd = sp.Max(q_comp, q_hk)
        q_train = sp.Max(q_comp + B * M * N * b, 3 * q_hk)
        t_fwd = sp.Max(w_fwd / F, q_fwd / BW, tau)
        t_train = sp.Max(w_train / F, q_train / BW, 3 * tau)
        crit_ai = F / BW
        crit_sram_tile = sp.solve(sp.Eq(q_hk, w_fwd * BW / F), M_sram)
        return {
            "op": "gemm",
            "W_fwd": str(w_fwd),
            "W_train": str(w_train),
            "Q_hk_fwd": str(q_hk),
            "T_fwd_latex": sp.latex(t_fwd),
            "T_train_latex": sp.latex(t_train),
            "critical_arithmetic_intensity": str(crit_ai),
            "critical_sram_for_compute_bound": str(crit_sram_tile),
        }

    if key == "sdpa":
        B, H, N, D = sp.symbols("B H N D", positive=True, real=True)
        w_fwd = 4 * B * H * N**2 * D
        w_bwd = sp.Rational(5, 2) * w_fwd
        w_train = sp.simplify(w_fwd + w_bwd)
        q_comp = 4 * B * H * N * D * b
        q_fa_io = 4 * B * H * N**2 * D**2 * b**2 / M_sram
        q_fwd = sp.Max(q_comp, q_fa_io)
        t_fwd = sp.Max(w_fwd / F, q_fwd / BW, tau)
        t_train = sp.Max(w_train / F, sp.Rational(7, 2) * q_fwd / BW, 2 * tau)
        n_crit_serial = sp.sqrt(F * tau / (4 * B * H * D))
        return {
            "op": "sdpa",
            "W_fwd": str(w_fwd),
            "W_bwd": str(w_bwd),
            "W_train": str(w_train),
            "Q_flash_io": str(q_fa_io),
            "T_fwd_latex": sp.latex(t_fwd),
            "T_train_latex": sp.latex(t_train),
            "critical_seq_len_compute_vs_serial": str(n_crit_serial),
        }

    if key in ("recurrent_wm", "rwm"):
        T_r, H_r, w_step, w_roll, tau_step, tau_roll = sp.symbols(
            "T_r H_r w_step w_roll tau_step tau_roll", positive=True, real=True
        )
        k_grad = sp.symbols("k_grad", positive=True, real=True)
        w_fwd = T_r * w_step + H_r * w_roll
        w_bwd = 2 * (k_grad * w_step + H_r * w_roll)
        s_fwd = T_r * tau_step + H_r * tau_roll
        s_bwd = k_grad * tau_step + H_r * tau_roll
        t_fwd = sp.Max(w_fwd / F, s_fwd * tau)
        t_train = sp.Max((w_fwd + w_bwd) / F, (s_fwd + s_bwd) * tau)
        return {
            "op": "recurrent_wm",
            "W_fwd": str(w_fwd),
            "W_bwd": str(w_bwd),
            "S_fwd": str(s_fwd),
            "S_bwd": str(s_bwd),
            "T_fwd_latex": sp.latex(t_fwd),
            "T_train_latex": sp.latex(t_train),
            "critical_arithmetic_intensity": str(F / BW),
        }

    raise ValueError(f"Unsupported symbolic op_kind={op_kind!r}")


# ---------------------------------------------------------------------------
# 6. Operational Non-Circular Lean 4 (`import Std`) Certificate Emitters
# ---------------------------------------------------------------------------


_LEAN_SUMTICKS_PRELUDE = """def sumTicks : Nat → (Nat → Nat) → Nat
  | 0, _ => 0
  | n + 1, f => sumTicks n f + f n

private theorem sumTicks_zero (n : Nat) : sumTicks n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => exact ih

private theorem sumTicks_add (n : Nat) (f g : Nat → Nat) :
    sumTicks n (fun i => f i + g i) = sumTicks n f + sumTicks n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumTicks, ih]; ac_rfl

private theorem sumTicks_mul_left (n c : Nat) (f : Nat → Nat) :
    c * sumTicks n f = sumTicks n (fun i => c * f i) := by
  induction n with
  | zero => simp [sumTicks]
  | succ n ih => simp only [sumTicks, Nat.mul_add, ih]

private theorem sumTicks_const (n c : Nat) : sumTicks n (fun _ => c) = c * n := by
  induction n with
  | zero => simp [sumTicks]
  | succ n ih => rw [sumTicks, ih, Nat.mul_succ]

theorem sumTicks_swap (m n : Nat) (f : Nat → Nat → Nat) :
    sumTicks m (fun i => sumTicks n (fun j => f i j)) =
      sumTicks n (fun j => sumTicks m (fun i => f i j)) := by
  induction n with
  | zero => exact sumTicks_zero m
  | succ n ih =>
    calc
      sumTicks m (fun i => sumTicks n (fun j => f i j) + f i n)
          = sumTicks m (fun i => sumTicks n (fun j => f i j)) + sumTicks m (fun i => f i n) :=
            sumTicks_add m _ _
      _ = sumTicks n (fun j => sumTicks m (fun i => f i j)) + sumTicks m (fun i => f i n) :=
            congrArg (· + _) ih

theorem sumTicks_le_cap (T cap : Nat) (f : Nat → Nat) (h : ∀ t < T, f t ≤ cap) :
    sumTicks T f ≤ cap * T := by
  induction T with
  | zero => exact Nat.le_refl 0
  | succ T ih =>
    rw [sumTicks, Nat.mul_succ]
    exact Nat.add_le_add (ih (fun t ht => h t (Nat.lt_succ_of_lt ht))) (h T (Nat.lt_succ_self T))

theorem sumTicks_mono (n : Nat) (f g : Nat → Nat) (h : ∀ i < n, f i ≤ g i) :
    sumTicks n f ≤ sumTicks n g := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ n ih =>
    exact Nat.add_le_add (ih (fun i hi => h i (Nat.lt_succ_of_lt hi))) (h n (Nat.lt_succ_self n))

def ceilDiv (num den : Nat) : Nat := (num + den - 1) / den

theorem floorDiv_le_of_mul_le {num den t : Nat} (hpos : 0 < den) (h : num ≤ den * t) :
    num / den ≤ t := by
  have h1 : den * (num / den) ≤ num := Nat.mul_div_le num den
  exact Nat.le_of_mul_le_mul_left (Nat.le_trans h1 h) hpos
"""


def _lean_fn_cases(name: str, values: Sequence[int]) -> str:
    if not values:
        return f"def {name} (_ : Nat) : Nat := 0"
    lines = [f"def {name} : Nat → Nat"]
    for idx, val in enumerate(values):
        lines.append(f"  | {idx} => {int(val)}")
    lines.append("  | _ => 0")
    return "\n".join(lines)


def emit_unconditional_l1_lean4(
    dag: ComputeDAG,
    device: GPU,
    out_path: str,
    phase: str = "fwd",
    *,
    cache_regime: CacheRegime = "cold",
    verify: bool = False,
) -> dict[str, Any]:
    """Emit a standalone operational `import Std` Lean 4 proof for the Unconditional L1 floor.

    Mechanically proves mixed-precision shared TC conservation (`mixed_precision_tc_bound`),
    multi-class ALU+SFU emulation Farkas duality (`alu_sfu_emulation_farkas`), simultaneous
    K-tier memory bounds (`k_tier_memory_bound`), and exact AD critical path in picoseconds.
    """
    _assert_certifiable_dag(dag)
    cert = prove_unconditional_l1_z3(dag, device, phase=phase, cache_regime=cache_regime)
    det = cert.details

    # 1) Mixed-precision shared TC cleared common denominator
    tc_work_by_fmt: dict[str, int] = det["tc_work_by_fmt"]
    tc_rates_map: dict[str, int] = det["tc_rates"]
    active_tc_fmts = [p for p, w in tc_work_by_fmt.items() if w > 0]
    if active_tc_fmts:
        tc_lcm = math.lcm(*(tc_rates_map[p] for p in active_tc_fmts))
        tc_weights = [tc_lcm // tc_rates_map[p] for p in active_tc_fmts]
        tc_demands = [tc_work_by_fmt[p] * _PS_PER_S for p in active_tc_fmts]
        tc_num = sum(w * d for w, d in zip(tc_weights, tc_demands))
        t_tc_floor_ps = tc_num // tc_lcm
    else:
        tc_lcm = 1
        tc_weights = [0]
        tc_demands = [0]
        tc_num = 0
        t_tc_floor_ps = 0

    # 2) ALU + multi-class SFU emulation (Farkas duality, FP32-equivalent ALU Nat floor)
    fp32_rate = int(det["fp32_rate"])
    sfu_rate = int(det["sfu_rate"])
    alu_fp32_equiv = sum(
        (int(w) * fp32_rate) // int(det["alu_rates"][q])
        for q, w in det["alu_work_by_fmt"].items()
        if w > 0
    )
    sfu_classes: list[tuple[int, int]] = det["sfu_classes"]
    sfu_ops_vals = [int(n) * _PS_PER_S for _, n in sfu_classes]
    emu_cost_vals = [int(c) for c, _ in sfu_classes]
    alu_work_ps = alu_fp32_equiv * _PS_PER_S
    best_lam = 0
    t_alu_sfu_floor_ps = alu_work_ps // fp32_rate if fp32_rate > 0 else 0
    for lam in [0] + sorted({c for c, _ in sfu_classes if c > 0}):
        num_l = alu_work_ps + sum(min(c, lam) * n * _PS_PER_S for c, n in sfu_classes)
        den_l = fp32_rate + lam * sfu_rate
        cand_ps = num_l // den_l
        if cand_ps > t_alu_sfu_floor_ps:
            t_alu_sfu_floor_ps = cand_ps
            best_lam = lam

    # 3) Simultaneous K-tier memory bounds
    tier_demands: list[dict[str, Any]] = det["tier_demands"]
    if not tier_demands:
        tier_demands = [{"level_name": "main", "bw_bps": max(1, ceil_int(float(device.BW))), "q_req": 0}]
    tier_d_vals = [int(td["q_req"]) * _PS_PER_S for td in tier_demands]
    tier_bw_vals = [max(1, int(td["bw_bps"])) for td in tier_demands]
    tier_floors = [d // b for d, b in zip(tier_d_vals, tier_bw_vals)]
    best_tier_idx = max(range(len(tier_floors)), key=lambda i: tier_floors[i])
    t_mem_floor_ps = tier_floors[best_tier_idx]

    # 4) Exact AD critical path
    t_ad_floor_ps = int(det["ad_crit_ps"])

    t_cert_ps = max(t_tc_floor_ps, t_alu_sfu_floor_ps, t_mem_floor_ps, t_ad_floor_ps)
    ns = _safe_ident(f"UncondL1_{dag.name}_{device.name}_{phase}_{cache_regime}")

    lean_code = f"""import Std

/-!
Auto-generated Operational Unconditional L1 Certificate by `Proofline`.
Model  : {dag.name}
Device : {device.name} (phase={phase}, cache_regime={cache_regime})
Bounds : TC={t_tc_floor_ps} ps, ALU+SFU={t_alu_sfu_floor_ps} ps (lam={best_lam}), Mem={t_mem_floor_ps} ps (cut #{best_tier_idx}), AD={t_ad_floor_ps} ps
-/

namespace {ns}

{_LEAN_SUMTICKS_PRELUDE}

def nFmts : Nat := {len(tc_weights)}
def tcFmtDenom : Nat := {tc_lcm}
{_lean_fn_cases("tcFmtWeight", tc_weights)}
{_lean_fn_cases("tcFmtDemandPs", tc_demands)}

def nSfuClasses : Nat := {len(sfu_classes)}
def aluRate : Nat := {fp32_rate}
def sfuRate : Nat := {sfu_rate}
def aluWorkPs : Nat := {alu_work_ps}
{_lean_fn_cases("sfuOpsPs", sfu_ops_vals)}
{_lean_fn_cases("emuCostFn", emu_cost_vals)}
def bestFarkasLam : Nat := {best_lam}

def nCuts : Nat := {len(tier_demands)}
{_lean_fn_cases("tierDemandPs", tier_d_vals)}
{_lean_fn_cases("tierBwBps", tier_bw_vals)}
def bestTierIdx : Nat := {best_tier_idx}

def adCritPs : Nat := {t_ad_floor_ps}
def certifiedPs : Nat := {t_cert_ps}

structure ValidUnconditionalTrace where
  T : Nat
  tcIssued : Nat → Nat → Nat
  tc_tick_cap : ∀ t < T, sumTicks nFmts (fun p => tcFmtWeight p * tcIssued t p) ≤ tcFmtDenom
  tc_complete : ∀ p < nFmts, tcFmtDemandPs p ≤ sumTicks T (fun t => tcIssued t p)
  onSfu : Nat → Nat
  onSfu_le : ∀ k < nSfuClasses, onSfu k ≤ sfuOpsPs k
  sfu_cap : sumTicks nSfuClasses onSfu ≤ sfuRate * T
  alu_cap : aluWorkPs + sumTicks nSfuClasses (fun k => emuCostFn k * (sfuOpsPs k - onSfu k)) ≤ aluRate * T
  tierIssued : Nat → Nat → Nat
  tier_tick_cap : ∀ l < nCuts, ∀ t < T, tierIssued l t ≤ tierBwBps l
  tier_complete : ∀ l < nCuts, tierDemandPs l ≤ sumTicks T (fun t => tierIssued l t)
  ad_serial_ok : adCritPs ≤ T

theorem mixed_precision_tc_bound (tr : ValidUnconditionalTrace) :
    sumTicks nFmts (fun p => tcFmtWeight p * tcFmtDemandPs p) ≤ tcFmtDenom * tr.T := by
  have h1 : ∀ p < nFmts,
      tcFmtWeight p * tcFmtDemandPs p ≤ tcFmtWeight p * sumTicks tr.T (fun t => tr.tcIssued t p) :=
    fun p hp => Nat.mul_le_mul_left _ (tr.tc_complete p hp)
  have h2 : sumTicks nFmts (fun p => tcFmtWeight p * sumTicks tr.T (fun t => tr.tcIssued t p)) =
      sumTicks nFmts (fun p => sumTicks tr.T (fun t => tcFmtWeight p * tr.tcIssued t p)) := by
    have hEq : ∀ n, sumTicks n (fun p => tcFmtWeight p * sumTicks tr.T (fun t => tr.tcIssued t p)) =
        sumTicks n (fun p => sumTicks tr.T (fun t => tcFmtWeight p * tr.tcIssued t p)) := by
      intro n
      induction n with
      | zero => rfl
      | succ k ih => rw [sumTicks, sumTicks, ih, sumTicks_mul_left]
    exact hEq nFmts
  calc
    sumTicks nFmts (fun p => tcFmtWeight p * tcFmtDemandPs p)
        ≤ sumTicks nFmts (fun p => tcFmtWeight p * sumTicks tr.T (fun t => tr.tcIssued t p)) :=
          sumTicks_mono nFmts _ _ h1
    _ = sumTicks nFmts (fun p => sumTicks tr.T (fun t => tcFmtWeight p * tr.tcIssued t p)) := h2
    _ = sumTicks tr.T (fun t => sumTicks nFmts (fun p => tcFmtWeight p * tr.tcIssued t p)) :=
          sumTicks_swap nFmts tr.T (fun p t => tcFmtWeight p * tr.tcIssued t p)
    _ ≤ tcFmtDenom * tr.T := sumTicks_le_cap tr.T tcFmtDenom _ tr.tc_tick_cap

theorem alu_sfu_emulation_farkas (tr : ValidUnconditionalTrace) (lam : Nat) :
    aluWorkPs + sumTicks nSfuClasses (fun k => min (emuCostFn k) lam * sfuOpsPs k) ≤
      (aluRate + lam * sfuRate) * tr.T := by
  have hpoint : ∀ k < nSfuClasses,
      min (emuCostFn k) lam * sfuOpsPs k ≤
        emuCostFn k * (sfuOpsPs k - tr.onSfu k) + lam * tr.onSfu k := by
    intro k hk
    have hle := tr.onSfu_le k hk
    have hsplit : sfuOpsPs k = (sfuOpsPs k - tr.onSfu k) + tr.onSfu k := by omega
    calc
      min (emuCostFn k) lam * sfuOpsPs k
          = min (emuCostFn k) lam * ((sfuOpsPs k - tr.onSfu k) + tr.onSfu k) := by rw [← hsplit]
      _ = min (emuCostFn k) lam * (sfuOpsPs k - tr.onSfu k) + min (emuCostFn k) lam * tr.onSfu k :=
            Nat.mul_add _ _ _
      _ ≤ emuCostFn k * (sfuOpsPs k - tr.onSfu k) + lam * tr.onSfu k :=
            Nat.add_le_add
              (Nat.mul_le_mul_right _ (Nat.min_le_left _ _))
              (Nat.mul_le_mul_right _ (Nat.min_le_right _ _))
  have hsum : sumTicks nSfuClasses (fun k => min (emuCostFn k) lam * sfuOpsPs k) ≤
      sumTicks nSfuClasses (fun k => emuCostFn k * (sfuOpsPs k - tr.onSfu k)) +
        lam * sumTicks nSfuClasses tr.onSfu := by
    calc
      sumTicks nSfuClasses (fun k => min (emuCostFn k) lam * sfuOpsPs k)
          ≤ sumTicks nSfuClasses (fun k => emuCostFn k * (sfuOpsPs k - tr.onSfu k) + lam * tr.onSfu k) :=
            sumTicks_mono nSfuClasses _ _ hpoint
      _ = sumTicks nSfuClasses (fun k => emuCostFn k * (sfuOpsPs k - tr.onSfu k)) +
            sumTicks nSfuClasses (fun k => lam * tr.onSfu k) := sumTicks_add nSfuClasses _ _
      _ = sumTicks nSfuClasses (fun k => emuCostFn k * (sfuOpsPs k - tr.onSfu k)) +
            lam * sumTicks nSfuClasses tr.onSfu := by rw [sumTicks_mul_left]
  have hsfu : lam * sumTicks nSfuClasses tr.onSfu ≤ lam * (sfuRate * tr.T) :=
    Nat.mul_le_mul_left lam tr.sfu_cap
  calc
    aluWorkPs + sumTicks nSfuClasses (fun k => min (emuCostFn k) lam * sfuOpsPs k)
        ≤ aluWorkPs + (sumTicks nSfuClasses (fun k => emuCostFn k * (sfuOpsPs k - tr.onSfu k)) +
            lam * sumTicks nSfuClasses tr.onSfu) := Nat.add_le_add_left hsum aluWorkPs
    _ = (aluWorkPs + sumTicks nSfuClasses (fun k => emuCostFn k * (sfuOpsPs k - tr.onSfu k))) +
          lam * sumTicks nSfuClasses tr.onSfu := by omega
    _ ≤ aluRate * tr.T + lam * (sfuRate * tr.T) := Nat.add_le_add tr.alu_cap hsfu
    _ = (aluRate + lam * sfuRate) * tr.T := by rw [Nat.add_mul, Nat.mul_assoc]

theorem k_tier_memory_bound (tr : ValidUnconditionalTrace) (l : Nat) (hl : l < nCuts) :
    tierDemandPs l ≤ tierBwBps l * tr.T :=
  Nat.le_trans (tr.tier_complete l hl) (sumTicks_le_cap tr.T (tierBwBps l) (tr.tierIssued l) (tr.tier_tick_cap l hl))

theorem certified_unconditional_l1_ps (tr : ValidUnconditionalTrace) :
    certifiedPs ≤ tr.T := by
  have htc : {t_tc_floor_ps} ≤ tr.T := by
    have hmul := mixed_precision_tc_bound tr
    have h1 : tcFmtDenom * {t_tc_floor_ps} ≤ sumTicks nFmts (fun p => tcFmtWeight p * tcFmtDemandPs p) := by decide
    exact Nat.le_of_mul_le_mul_left (Nat.le_trans h1 hmul) (by decide : 0 < tcFmtDenom)
  have halu : {t_alu_sfu_floor_ps} ≤ tr.T := by
    have hmul := alu_sfu_emulation_farkas tr bestFarkasLam
    have h1 : (aluRate + bestFarkasLam * sfuRate) * {t_alu_sfu_floor_ps} ≤
        aluWorkPs + sumTicks nSfuClasses (fun k => min (emuCostFn k) bestFarkasLam * sfuOpsPs k) := by decide
    exact Nat.le_of_mul_le_mul_left (Nat.le_trans h1 hmul) (by decide : 0 < aluRate + bestFarkasLam * sfuRate)
  have hmem : {t_mem_floor_ps} ≤ tr.T := by
    have hmul := k_tier_memory_bound tr bestTierIdx (by decide : bestTierIdx < nCuts)
    have h1 : tierBwBps bestTierIdx * {t_mem_floor_ps} ≤ tierDemandPs bestTierIdx := by decide
    exact Nat.le_of_mul_le_mul_left (Nat.le_trans h1 hmul) (by decide : 0 < tierBwBps bestTierIdx)
  have had : {t_ad_floor_ps} ≤ tr.T := tr.ad_serial_ok
  have hmax : certifiedPs ≤ {t_tc_floor_ps} ∨ certifiedPs ≤ {t_alu_sfu_floor_ps} ∨
      certifiedPs ≤ {t_mem_floor_ps} ∨ certifiedPs ≤ {t_ad_floor_ps} := by decide
  rcases hmax with h | h | h | h
  · exact Nat.le_trans h htc
  · exact Nat.le_trans h halu
  · exact Nat.le_trans h hmem
  · exact Nat.le_trans h had

#print axioms certified_unconditional_l1_ps

end {ns}
"""
    lv = write_and_verify_lean(lean_code, out_path, verify=verify)
    return {
        "lean_file": out_path,
        "namespace": ns,
        "certified_ps": t_cert_ps,
        "certified_ns": t_cert_ps // _PS_PER_NS,
        "T_floor_us": t_cert_ps / _PS_PER_US,
        "dominant_wall": cert.dominant_wall,
        "verified": lv["verified"],
        "exit_code": lv["exit_code"],
        "stdout": lv["stdout"],
    }


def emit_schedule_l1_lean4(
    dag: ComputeDAG,
    device: GPU,
    schedule: ScheduleSpec,
    out_path: str,
    phase: str = "fwd",
    *,
    cache_regime: CacheRegime = "cold",
    verify: bool = False,
) -> dict[str, Any]:
    """Emit a standalone `import Std` Lean 4 proof certifying SM Pigeonhole Wave Quantization."""
    _assert_certifiable_dag(dag)
    cert = prove_schedule_l1_z3(dag, device, schedule, phase=phase, cache_regime=cache_regime)
    if not cert.details.get("schedule_feasible", True):
        raise ValueError("Cannot emit schedule Lean 4 certificate for an infeasible SMEM/RF schedule")

    stage_waves: list[dict[str, Any]] = cert.details.get("stage_waves", [])
    if stage_waves:
        dom = max(stage_waves, key=lambda sw: sw["t_wave_us"])
        n_cta = max(0, int(dom["n_cta"]))
        n_sm = max(1, int(dom["n_sm"]))
        f_tc = max(1, int(dom["f_tc"]))
        w_min = max(0, int(dom["w_min"]))
        waves = (n_cta + n_sm - 1) // n_sm if n_cta > 0 else 0
        # Exact cleared-denominator wave bound: waves * w_min * n_sm * 10^12 <= f_tc * T_ps
        # Note: smRate = f_tc / n_sm => n_sm * (waves * w_min * 10^12) <= f_tc * T_ps!
        t_wave_floor_ps = (waves * w_min * n_sm * _PS_PER_S) // f_tc
    else:
        n_cta, n_sm, f_tc, w_min, t_wave_floor_ps = 0, max(1, int(device.sm_count)), 1, 0, 0

    ns = _safe_ident(f"SchedL1_{dag.name}_{device.name}_{phase}")
    lean_code = f"""import Std

/-!
Auto-generated Schedule-Conditioned SM Pigeonhole Wave Certificate by `Proofline`.
Model  : {dag.name}
Device : {device.name} (nCta={n_cta}, nSm={n_sm}, F_tc={f_tc} FLOP/s, wMin={w_min} FLOP)
-/

namespace {ns}

{_LEAN_SUMTICKS_PRELUDE}

structure FixedGridSchedule (nCta nSm : Nat) where
  T : Nat
  smRateScaled : Nat
  ctaWorkScaled : Nat → Nat
  owner : Nat → Nat
  owner_valid : ∀ j < nCta, owner j < nSm
  sm_cap : ∀ p < nSm,
    sumTicks nCta (fun j => if owner j = p then ctaWorkScaled j else 0) ≤ smRateScaled * T

private theorem exists_ge_of_sum_gt (n bound : Nat) (f : Nat → Nat)
    (hgt : bound * n < sumTicks n f) : ∃ p < n, bound + 1 ≤ f p := by
  induction n with
  | zero => simp [sumTicks] at hgt
  | succ k ih =>
    rw [sumTicks, Nat.mul_succ] at hgt
    by_cases hlast : bound + 1 ≤ f k
    · exact ⟨k, Nat.lt_succ_self k, hlast⟩
    · have hsub : bound * k < sumTicks k f := by omega
      obtain ⟨p, hp, hfp⟩ := ih hsub
      exact ⟨p, Nat.lt_succ_of_lt hp, hfp⟩

private theorem sumTicks_eq_zero_of_all_zero (n : Nat) (f : Nat → Nat)
    (hz : ∀ i < n, f i = 0) : sumTicks n f = 0 := by
  induction n with
  | zero => rfl
  | succ k ih =>
    rw [sumTicks, ih (fun i hi => hz i (Nat.lt_succ_of_lt hi)), hz k (Nat.lt_succ_self k)]

private theorem sumTicks_count_partition (nCta nSm : Nat) (owner : Nat → Nat)
    (hvalid : ∀ j < nCta, owner j < nSm) :
    sumTicks nSm (fun p => sumTicks nCta (fun j => if owner j = p then 1 else 0)) = nCta := by
  rw [sumTicks_swap nSm nCta (fun p j => if owner j = p then 1 else 0)]
  have h1 : ∀ j < nCta, sumTicks nSm (fun p => if owner j = p then 1 else 0) = 1 := by
    intro j hj
    have hlt := hvalid j hj
    clear hj hvalid
    induction nSm with
    | zero => omega
    | succ k ih =>
      rw [sumTicks]
      by_cases heq : owner j = k
      · have hzero : sumTicks k (fun p => if owner j = p then 1 else 0) = 0 :=
          sumTicks_eq_zero_of_all_zero k _ (fun p hp => by simp [show owner j ≠ p by omega])
        rw [hzero]
        simp [heq]
      · have hlt' : owner j < k := by omega
        rw [ih hlt']
        simp [heq]
  induction nCta with
  | zero => rfl
  | succ m ih =>
    rw [sumTicks]
    have hm := h1 m (Nat.lt_succ_self m)
    have hprev := ih (fun j hj => hvalid j (Nat.lt_succ_of_lt hj))
      (fun j hj => h1 j (Nat.lt_succ_of_lt hj))
    omega

theorem pigeonhole_sm_wave_bound {{nCta nSm : Nat}} (hsm : 0 < nSm)
    (s : FixedGridSchedule nCta nSm) (wMin : Nat) (hw : ∀ j < nCta, wMin ≤ s.ctaWorkScaled j) :
    ceilDiv nCta nSm * wMin ≤ s.smRateScaled * s.T := by
  by_cases h0 : nCta = 0
  · have hceil0 : ceilDiv nCta nSm = 0 := by
      rw [h0]; unfold ceilDiv; exact Nat.div_eq_of_lt (by omega)
    rw [hceil0, Nat.zero_mul]
    exact Nat.zero_le _
  · let cnt (p : Nat) := sumTicks nCta (fun j => if s.owner j = p then 1 else 0)
    have hsum : sumTicks nSm cnt = nCta :=
      sumTicks_count_partition nCta nSm s.owner s.owner_valid
    have hcpos : 1 ≤ ceilDiv nCta nSm := by
      rw [ceilDiv]
      exact (Nat.le_div_iff_mul_le hsm).mpr (by omega)
    have hgt : (ceilDiv nCta nSm - 1) * nSm < sumTicks nSm cnt := by
      rw [hsum]
      have hdiv : (nCta + nSm - 1) / nSm * nSm ≤ nCta + nSm - 1 := Nat.div_mul_le_self _ _
      have hsub : (ceilDiv nCta nSm - 1) * nSm = ceilDiv nCta nSm * nSm - nSm := by
        rw [Nat.sub_mul, Nat.one_mul]
      rw [hsub]
      unfold ceilDiv at hdiv ⊢
      omega
    obtain ⟨p, hp, hcnt⟩ := exists_ge_of_sum_gt nSm (ceilDiv nCta nSm - 1) cnt hgt
    have hcnt' : ceilDiv nCta nSm ≤ cnt p := by omega
    have hwork : cnt p * wMin ≤
        sumTicks nCta (fun j => if s.owner j = p then s.ctaWorkScaled j else 0) := by
      calc
        cnt p * wMin = wMin * cnt p := Nat.mul_comm _ _
        _ = sumTicks nCta (fun j => wMin * (if s.owner j = p then 1 else 0)) :=
              sumTicks_mul_left nCta wMin _
        _ ≤ sumTicks nCta (fun j => if s.owner j = p then s.ctaWorkScaled j else 0) := by
              apply sumTicks_mono
              intro j hj
              by_cases ho : s.owner j = p
              · simp [ho, hw j hj]
              · simp [ho]
    exact Nat.le_trans (Nat.mul_le_mul_right wMin hcnt') (Nat.le_trans hwork (s.sm_cap p hp))

def nCtaInst : Nat := {n_cta}
def nSmInst : Nat := {n_sm}
def peakTcFlopsPerSec : Nat := {f_tc}
def ctaWorkMinScaled : Nat := {w_min * n_sm * _PS_PER_S}
def certifiedWavePs : Nat := {t_wave_floor_ps}

theorem certified_schedule_wave_ps (s : FixedGridSchedule nCtaInst nSmInst)
    (hrate : s.smRateScaled = peakTcFlopsPerSec)
    (hw : ∀ j < nCtaInst, ctaWorkMinScaled ≤ s.ctaWorkScaled j) :
    certifiedWavePs ≤ s.T := by
  have hpig := pigeonhole_sm_wave_bound (by decide : 0 < nSmInst) s ctaWorkMinScaled hw
  rw [hrate] at hpig
  have h1 : peakTcFlopsPerSec * certifiedWavePs ≤ ceilDiv nCtaInst nSmInst * ctaWorkMinScaled := by decide
  exact Nat.le_of_mul_le_mul_left (Nat.le_trans h1 hpig) (by decide : 0 < peakTcFlopsPerSec)

#print axioms certified_schedule_wave_ps

end {ns}
"""
    lv = write_and_verify_lean(lean_code, out_path, verify=verify)
    return {
        "lean_file": out_path,
        "namespace": ns,
        "certified_ps": t_wave_floor_ps,
        "certified_ns": t_wave_floor_ps // _PS_PER_NS,
        "n_cta": n_cta,
        "n_sm": n_sm,
        "verified": lv["verified"],
        "exit_code": lv["exit_code"],
        "stdout": lv["stdout"],
    }


def _emit_operational_roofline_lean(
    *,
    ns: str,
    header_comment: str,
    struct_name: str,
    theorem_name: str,
    witness_name: str | None,
    work_def: str,
    traffic_def: str,
    serial_def: str,
    cert_def: str,
    f_per_s: int,
    bw_per_s: int,
    tau_ps: int,
    w_flops: int,
    q_bytes: int,
    s_crit: int,
) -> tuple[str, int, int]:
    t_comp_floor = (_NS_PER_S * w_flops) // f_per_s
    t_mem_floor = (_NS_PER_S * q_bytes) // bw_per_s
    t_ser_floor = (s_crit * tau_ps) // _PS_PER_NS
    t_floor_ns = max(t_comp_floor, t_mem_floor, t_ser_floor)
    t_star_ns = max(
        (_NS_PER_S * w_flops + f_per_s - 1) // f_per_s if w_flops > 0 else 0,
        (_NS_PER_S * q_bytes + bw_per_s - 1) // bw_per_s if q_bytes > 0 else 0,
        (s_crit * tau_ps + _PS_PER_NS - 1) // _PS_PER_NS if (s_crit > 0 and tau_ps > 0) else 0,
    )

    witness_block = ""
    if witness_name is not None:
        witness_block = f"""
theorem {witness_name} : Exists (fun s : {struct_name} => s.makespanNs = {t_star_ns}) := by
  refine ⟨{{
    makespanNs := {t_star_ns}
    nanoWorkAtTick := fun _ => peakFlopsPerSec
    nanoBytesAtTick := fun _ => bwBytesPerSec
    tick_work_ok := fun _ _ => Nat.le_refl _
    tick_bw_ok := fun _ _ => Nat.le_refl _
    work_complete := by
      rw [sumTicks_const]
      decide
    io_complete := by
      rw [sumTicks_const]
      decide
    serial_ok := by decide
  }}, rfl⟩

#print axioms {witness_name}"""

    lean_code = f"""import Std

/-!
{header_comment}
-/

namespace {ns}

{_LEAN_SUMTICKS_PRELUDE}

def peakFlopsPerSec : Nat := {f_per_s}
def bwBytesPerSec   : Nat := {bw_per_s}
def tauPs           : Nat := {tau_ps}

def {work_def} : Nat := {w_flops}
def {traffic_def} : Nat := {q_bytes}
def {serial_def} : Nat := {s_crit}
def {cert_def} : Nat := {t_floor_ns}

structure {struct_name} where
  makespanNs : Nat
  nanoWorkAtTick : Nat → Nat
  nanoBytesAtTick : Nat → Nat
  tick_work_ok : ∀ t < makespanNs, nanoWorkAtTick t ≤ peakFlopsPerSec
  tick_bw_ok : ∀ t < makespanNs, nanoBytesAtTick t ≤ bwBytesPerSec
  work_complete : {_NS_PER_S} * {work_def} ≤ sumTicks makespanNs nanoWorkAtTick
  io_complete : {_NS_PER_S} * {traffic_def} ≤ sumTicks makespanNs nanoBytesAtTick
  serial_ok : {serial_def} * tauPs ≤ {_PS_PER_NS} * makespanNs

theorem {theorem_name} (s : {struct_name}) :
    {cert_def} ≤ s.makespanNs := by
  have hw : {_NS_PER_S} * {work_def} ≤ peakFlopsPerSec * s.makespanNs :=
    Nat.le_trans s.work_complete (sumTicks_le_cap s.makespanNs peakFlopsPerSec s.nanoWorkAtTick s.tick_work_ok)
  have hq : {_NS_PER_S} * {traffic_def} ≤ bwBytesPerSec * s.makespanNs :=
    Nat.le_trans s.io_complete (sumTicks_le_cap s.makespanNs bwBytesPerSec s.nanoBytesAtTick s.tick_bw_ok)
  have hc : {t_comp_floor} ≤ s.makespanNs := by
    have h1 : peakFlopsPerSec * {t_comp_floor} ≤ {_NS_PER_S} * {work_def} := by decide
    exact Nat.le_of_mul_le_mul_left (Nat.le_trans h1 hw) (by decide : 0 < peakFlopsPerSec)
  have hm : {t_mem_floor} ≤ s.makespanNs := by
    have h1 : bwBytesPerSec * {t_mem_floor} ≤ {_NS_PER_S} * {traffic_def} := by decide
    exact Nat.le_of_mul_le_mul_left (Nat.le_trans h1 hq) (by decide : 0 < bwBytesPerSec)
  have hs : {t_ser_floor} ≤ s.makespanNs := by
    have h1 : {_PS_PER_NS} * {t_ser_floor} ≤ {serial_def} * tauPs := by decide
    exact Nat.le_of_mul_le_mul_left (Nat.le_trans h1 s.serial_ok) (by decide : 0 < {_PS_PER_NS})
  have hmax : {cert_def} ≤ {t_comp_floor} ∨ {cert_def} ≤ {t_mem_floor} ∨ {cert_def} ≤ {t_ser_floor} := by
    decide
  rcases hmax with h | h | h
  · exact Nat.le_trans h hc
  · exact Nat.le_trans h hm
  · exact Nat.le_trans h hs
{witness_block}

#print axioms {theorem_name}

end {ns}
"""
    return lean_code, t_floor_ns, t_star_ns


def emit_lean4_certificate(
    dag: ComputeDAG,
    device: GPU,
    out_path: str,
    phase: str = "train_store",
    verify: bool = False,
) -> dict[str, Any]:
    """Emit a standalone operational `import Std` Lean 4 certificate with exact integer arithmetic (fixes B3)."""
    _assert_certifiable_dag(dag)
    mode = Phase.parse(phase)
    ev = evaluate_dag_bounds(dag, device, phase=mode)
    f_per_s = ceil_int(float(device.peak_flops(ev["dtype"])))
    bw_per_s = ceil_int(float(device.BW))
    tau_ps = floor_int(float(device.tau_graph) * 1e12)

    # Sum exact integer per-node FLOPs directly (NEVER round-trip through float GFLOP * 1e9!)
    is_train = mode is not Phase.FORWARD
    w_flops = sum(
        floor_int(n.W_fwd) + ((floor_int(n.W_bwd_dx) + floor_int(n.W_bwd_dw)) if is_train else 0)
        for n in dag.nodes
    )
    bnds = _dag_boundary_bytes(dag, mode)
    q_comp = bnds["q_reads"] + bnds["q_writes"]
    tiers = device_memory_tiers(device, usable_fraction=1.0, include_host_spill=False)
    main_ifaces = [i for i in resolve_interfaces(tiers, allow_peer_bypass=True) if i.tier_class == "main_memory"]
    q_hk = (
        _tier_hk_bytes(
            dag.nodes,
            main_ifaces[0],
            mode,
            device,
            dag.dtype,
            is_warm=False,
            layout=_dag_storage_layout(dag),
        )
        if main_ifaces
        else 0
    )
    q_bytes = max(q_comp, q_hk)
    ad_ps = exact_ad_critical_path_ps(dag, mode, tau_ps)
    s_crit = (ad_ps // tau_ps) if tau_ps > 0 else 0

    ns = _safe_ident(f"{dag.name}_{device.name}_{phase}")
    lean_code, t_floor_ns, t_star_ns = _emit_operational_roofline_lean(
        ns=ns,
        header_comment=(
            f"Auto-generated operational formal hardware latency lower-bound certificate by `Proofline`.\n"
            f"Model  : {dag.name}\n"
            f"Device : {device.name} (dtype={ev['dtype']}, F={f_per_s} FLOP/s, BW={bw_per_s} B/s, tau={tau_ps} ps)\n"
            f"Phase  : {phase}"
        ),
        struct_name="ValidSchedule",
        theorem_name="certified_speed_limit",
        witness_name="witness_feasible",
        work_def="workFlops",
        traffic_def="trafficBytes",
        serial_def="critSteps",
        cert_def="certifiedNs",
        f_per_s=f_per_s,
        bw_per_s=bw_per_s,
        tau_ps=tau_ps,
        w_flops=w_flops,
        q_bytes=q_bytes,
        s_crit=s_crit,
    )
    lv = write_and_verify_lean(lean_code, out_path, verify=verify)
    return {
        "lean_file": out_path,
        "namespace": ns,
        "certified_ns": t_floor_ns,
        "witness_ns": t_star_ns,
        "work_flops": w_flops,
        "traffic_bytes": q_bytes,
        "binding": ev["binding"],
        "verified": lv["verified"],
        "exit_code": lv["exit_code"],
        "stdout": lv["stdout"],
    }


def emit_rewrite_lean4_certificate(
    dag: ComputeDAG,
    device: GPU,
    out_path: str,
    phase: str = "fwd",
    verify: bool = False,
) -> dict[str, Any]:
    """Emit a standalone operational Lean 4 (`import Std`) certificate for the R_exact rewrite floor."""
    _assert_certifiable_dag(dag)
    cert = prove_rewrite_family_z3(dag, device, phase=phase)
    eq_cert: L1Certificate = cert["certificate"]
    f_per_s = ceil_int(float(device.peak_flops(cert["dtype"])))
    bw_per_s = ceil_int(float(device.BW))
    tau_ps = floor_int(float(device.tau_graph) * 1e12)

    w_flops = int(eq_cert.details.get("W_rewrite_flops", 0))
    q_bytes = int(eq_cert.details.get("Q_rewrite_bytes", 0))
    s_crit = floor_int(float(cert["S_rewrite_steps"]))

    ns = _safe_ident(f"Rewrite_{dag.name}_{device.name}_{phase}")
    lean_code, t_floor_ns, t_star_ns = _emit_operational_roofline_lean(
        ns=ns,
        header_comment=(
            f"Auto-generated operational R_exact rewrite lower-bound certificate by `Proofline`.\n"
            f"Model  : {dag.name}\n"
            f"Device : {device.name} (dtype={cert['dtype']}, F={f_per_s} FLOP/s, BW={bw_per_s} B/s, tau={tau_ps} ps)\n"
            f"Phase  : {phase}\n"
            f"Groups : {cert['n_rewrite_groups']}"
        ),
        struct_name="ValidRewriteSchedule",
        theorem_name="certified_rewrite_speed_limit",
        witness_name="rewrite_witness_feasible",
        work_def="rewriteWorkFlops",
        traffic_def="rewriteTrafficBytes",
        serial_def="rewriteCritSteps",
        cert_def="certifiedRewriteNs",
        f_per_s=f_per_s,
        bw_per_s=bw_per_s,
        tau_ps=tau_ps,
        w_flops=w_flops,
        q_bytes=q_bytes,
        s_crit=s_crit,
    )
    lv = write_and_verify_lean(lean_code, out_path, verify=verify)
    return {
        "lean_file": out_path,
        "namespace": ns,
        "certified_ns": t_floor_ns,
        "witness_ns": t_star_ns,
        "T_rewrite_floor_us": cert["T_rewrite_floor_us"],
        "prescriptions": cert["prescriptions"],
        "verified": lv["verified"],
        "exit_code": lv["exit_code"],
        "stdout": lv["stdout"],
    }


def emit_canonical_lean4_certificate(
    dag: ComputeDAG,
    device: GPU,
    out_path: str,
    phase: str = "forward",
    verify: bool = False,
) -> dict[str, Any]:
    """Emit a standalone operational Lean 4 (`import Std`) certificate for the implementation-invariant `G*` floor."""
    _assert_certifiable_dag(dag)
    canon = canonicalize_dag(dag, device=device)
    ev = evaluate_canonical_bounds(canon, device, phase=phase)
    mode = Phase.parse(phase)
    is_fwd = mode is Phase.FORWARD

    f_per_s = ceil_int(float(device.peak_flops(ev["dtype"])))
    bw_per_s = ceil_int(float(device.BW))
    tau_ps = floor_int(float(device.tau_graph) * 1e12)

    w_flops = sum(
        floor_int(n.W_fwd)
        + (0 if is_fwd else ((floor_int(n.W_bwd_dx) if n.requires_grad_in else 0) + floor_int(n.W_bwd_dw)))
        for n in canon.nodes
    )
    q_bytes = floor_int(float(ev["Q_canonical_min_MB"]) * 1e6)
    s_persist = floor_int(float(ev["S_persistent_steps"]))

    ns = _safe_ident(f"Canonical_{device.name}_{canon.dtype}_{phase}")
    lean_code, t_certified_ns, _ = _emit_operational_roofline_lean(
        ns=ns,
        header_comment=(
            f"Auto-generated implementation-invariant operational canonical certificate (`Proofline`).\n"
            f"Device          : {device.name} (dtype={ev['dtype']}, F={f_per_s} FLOP/s, BW={bw_per_s} B/s, tau={tau_ps} ps)\n"
            f"Phase           : {ev['phase']}\n"
            f"Canonical Stages: {ev['n_canonical_stages']}"
        ),
        struct_name="ValidPersistentTrace",
        theorem_name="certified_canonical_speed_limit",
        witness_name=None,
        work_def="canonicalWorkFlops",
        traffic_def="compulsoryBytes",
        serial_def="persistentLaunches",
        cert_def="certifiedCanonicalNs",
        f_per_s=f_per_s,
        bw_per_s=bw_per_s,
        tau_ps=tau_ps,
        w_flops=w_flops,
        q_bytes=q_bytes,
        s_crit=s_persist,
    )
    lv = write_and_verify_lean(lean_code, out_path, verify=verify)
    return {
        "lean_file": out_path,
        "namespace": ns,
        "certified_ns": t_certified_ns,
        "work_flops": w_flops,
        "compulsory_bytes": q_bytes,
        "persistent_launches": s_persist,
        "T_canonical_abs_us": ev["T_canonical_abs_us"],
        "T_canonical_stage_us": ev["T_canonical_stage_us"],
        "verified": lv["verified"],
        "exit_code": lv["exit_code"],
        "stdout": lv["stdout"],
    }
