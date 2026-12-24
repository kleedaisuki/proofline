"""First-principles L1 formal contracts, exact rational arithmetic, K-tier & unit models.

Separates:
  - Unconditional L1 Floor (`bound_kind="unconditional"`): schedule-invariant physical
    laws only (mixed-precision shared TC, Farkas ALU+SFU emulation, unified K-tier
    memory hierarchy including pigeonhole capacity spill, exact reverse-mode AD DAG
    causality, and convex fractional activation recovery).
  - Schedule-Conditioned L1 Bound (`bound_kind="schedule_conditioned"`): parameterized
    explicitly by `ScheduleSpec` (SM Pigeonhole CTA wave quantization, SMEM/RF occupancy,
    Split-K / Stream-K, and inter-SM sync barriers).
  - Equivalence-Class L1 Floor (`bound_kind="equivalence_class"`): parameterized by
    `EquivalenceContract` covering `fixed_dag`, `exact_cse`, `algebraic` (matrix-chain
    reassociation), `frozen_weights` (LoRA/affine-sum/BN folding), and `decode_steps`
    (KV-cache prefix reuse + final-row demand DCE).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Literal

from proofline.graph.ir import ComputeDAG, OpNode
from proofline.graph.phase import Phase
from proofline.hardware.devices import GPU, _dtype_key
from proofline.hardware.memory_tier import (
    CacheRegime,
    MemoryTier,
    ResolvedInterface,
    cpu_cache_tiers,
    default_unified_l1_smem_bytes,
    resolve_interfaces,
)

BoundKind = Literal["unconditional", "schedule_conditioned", "equivalence_class"]
SemanticsKind = Literal["fixed_dag", "exact_cse", "algebraic"]

_GIB_INT: int = 1024**3
_PS_PER_S: int = 10**12
_PS_PER_US: int = 10**6
_PS_PER_NS: int = 10**3

_SCALAR_FP32_GEMM_ARCHES: frozenset[str] = frozenset(
    {
        "sm70",
        "sm75",
        "sm80",
        "sm86",
        "sm89",
        "sm90",
        "sm90a",
        "sm100",
        "sm100a",
        "sm103",
        "sm120",
        "sm120a",
        "sm120f",
    }
)


@dataclass(frozen=True, slots=True)
class NodePrecisionSpec:
    """Per-node execution precision contract."""

    compute_dtype: str
    accum_dtype: str = "fp32"
    elem_bytes_in: tuple[int, ...] = ()
    elem_bytes_out: int = 2
    uses_tensor_core: bool = False


@dataclass(frozen=True, slots=True)
class ScheduleSpec:
    """Explicit schedule parameters for Schedule-Conditioned L1 bounds."""

    stage_tiles: Mapping[int, tuple[int, int, int]] = field(default_factory=dict)
    stage_split_k: Mapping[int, int] = field(default_factory=dict)
    stream_k_stages: frozenset[int] = frozenset()
    smem_per_cta_bytes: Mapping[int, int] = field(default_factory=dict)
    regs_per_thread: Mapping[int, int] = field(default_factory=dict)
    default_tile: tuple[int, int, int] | None = None
    default_split_k: int = 1
    stream_k: bool = False
    allow_sfu_emulation: bool = True
    cross_stage_concurrent: bool = False
    usable_vram_fraction: float = 1.0
    apply_mxu_padding: bool = True

    def tile_for(self, stage_id: int, fallback_side: int = 128) -> tuple[int, int, int]:
        if stage_id in self.stage_tiles:
            return self.stage_tiles[stage_id]
        if self.default_tile is not None:
            return self.default_tile
        return (fallback_side, fallback_side, 32)

    def split_k_for(self, stage_id: int) -> int:
        return max(1, int(self.stage_split_k.get(stage_id, self.default_split_k)))

    def is_stream_k(self, stage_id: int) -> bool:
        return self.stream_k or (stage_id in self.stream_k_stages)


@dataclass(frozen=True, slots=True)
class EquivalenceContract:
    """Algebraic equivalence contract E indexing T_L1^E(G) = inf_{G' in [G]_E} T_L1(G')."""

    semantics: SemanticsKind = "algebraic"
    frozen_weights: bool = False
    amortize_calls: int | None = None
    decode_steps: int = 1
    final_row_only: bool = False

    def __post_init__(self) -> None:
        if self.semantics not in ("fixed_dag", "exact_cse", "algebraic"):
            raise ValueError(f"Unsupported semantics={self.semantics!r}")
        if self.amortize_calls is not None and self.amortize_calls < 1:
            raise ValueError(f"amortize_calls must be >= 1 or None, got {self.amortize_calls!r}")
        if self.decode_steps < 1:
            raise ValueError(f"decode_steps must be >= 1, got {self.decode_steps!r}")


@dataclass(frozen=True, slots=True)
class L1Certificate:
    """Formally certified L1 lower bound with exact rational & integer picosecond bounds."""

    bound_kind: BoundKind
    equivalence: EquivalenceContract
    schedule: ScheduleSpec | None
    tier_residency: tuple[CacheRegime, ...]
    T_floor_us: float
    T_floor_exact_rat: tuple[int, int]  # exact (num_ps, den) rational picoseconds
    T_floor_ps_int: int                 # floor integer picoseconds (sound for continuous T_real)
    dominant_wall: str
    per_tier_us: dict[str, float]
    proven: bool
    z3_refutation_unsat: bool
    z3_tight_witness_sat: bool
    unsat_core: list[str]
    details: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Strict Directional Integer Rounding Helpers
# ---------------------------------------------------------------------------


def floor_int(val: float | int) -> int:
    """Conservative floor for numerator demands (FLOPs, bytes, launch latency)."""
    if isinstance(val, int) and not isinstance(val, bool):
        return max(0, val)
    if not math.isfinite(val) or val <= 0.0:
        return 0
    return int(math.floor(val))


def ceil_int(val: float | int, minimum: int = 1) -> int:
    """Conservative ceiling for denominator rates & fast-memory capacities."""
    if isinstance(val, int) and not isinstance(val, bool):
        return max(minimum, val)
    if not math.isfinite(val) or val <= 0.0:
        return minimum
    return max(minimum, int(math.ceil(val)))


def rat_floor_int(frac: Fraction) -> int:
    """Exact floor of a non-negative Fraction (sound lower bound for continuous real time)."""
    if frac <= 0:
        return 0
    return frac.numerator // frac.denominator


def rat_ceil_int(frac: Fraction) -> int:
    """Exact ceiling of a non-negative Fraction (exact lower bound for discrete integer ticks)."""
    if frac <= 0:
        return 0
    return (frac.numerator + frac.denominator - 1) // frac.denominator


# ---------------------------------------------------------------------------
# Unified K-Tier Memory Hierarchy & Hardware Unit Rate Helpers
# ---------------------------------------------------------------------------


def device_memory_tiers(
    device: GPU,
    *,
    usable_fraction: float = 1.0,
    unified_spill_gbs: float = 7.0,
    include_host_spill: bool = True,
) -> tuple[MemoryTier, ...]:
    """Resolve a device's unified K-tier MemoryHierarchy (GPU, CPU 3-level, or Apple Silicon)."""
    explicit = getattr(device, "memory_tiers", None)
    if explicit:
        return tuple(explicit)

    arch = str(getattr(device, "arch", "generic")).lower()
    vendor = str(getattr(device, "vendor", "unknown")).lower()
    sms = max(1, int(getattr(device, "sm_count", 1)))
    vram_b = max(
        0.0,
        float(device.usable_vram_bytes(0.0, usable_fraction))
        if hasattr(device, "usable_vram_bytes")
        else float(getattr(device, "vram_gb", 80.0)) * float(_GIB_INT) * usable_fraction,
    )
    host_bw = float(getattr(device, "host_bw_gbs", 56.0)) * 1e9
    if getattr(device, "unified_memory", False):
        host_bw = min(host_bw, float(unified_spill_gbs) * 1e9)

    if vendor == "cpu" or arch.startswith("cpu"):
        l2_per_core = float(getattr(device, "smem_per_sm_kb", 1024.0)) * 1024.0
        l3_total = float(getattr(device, "sram_bytes", 0.0))
        l2_bw = float(getattr(device, "l2_bw_gbs", 0.0) or 0.0) * 1e9
        return cpu_cache_tiers(
            cores=sms,
            regfile_per_core_bytes=float(getattr(device, "regfile_per_sm_kb", 16.0)) * 1024.0,
            l1d_per_core_bytes=32.0 * 1024.0,
            l1d_agg_bw_bps=0.0,
            l2_per_core_bytes=l2_per_core,
            l2_agg_bw_bps=l2_bw if l3_total <= 0.0 else max(l2_bw * 2.0, l2_bw),
            l3_per_ccx_bytes=l3_total,
            l3_agg_bw_bps=l2_bw,
            num_ccx=1,
            dram_bytes=vram_b if vram_b > 0.0 else math.inf,
            dram_bw_bps=float(device.BW),
            l2_inclusive=False,
            l3_inclusive=False,
            coherent_l3_bypass=True,
        )

    # Conservative per-SM / per-core on-chip fast storage: L1+SMEM + RF + TMEM
    smem_b = float(getattr(device, "smem_per_sm_kb", 64.0)) * 1024.0
    sm_sram_b = float(getattr(device, "sm_sram_bytes", smem_b))
    unified_l1_smem_b = default_unified_l1_smem_bytes(arch, smem_b, sm_sram_b)
    rf_b = float(getattr(device, "regfile_per_sm_kb", 256.0)) * 1024.0
    tmem_b = float(getattr(device, "tmem_per_sm_kb", 0.0)) * 1024.0
    onchip_sm_b = unified_l1_smem_b + rf_b + tmem_b

    tiers: list[MemoryTier] = [
        MemoryTier(
            level_name="sm_onchip" if vendor != "apple" else "onchip_tg",
            capacity_per_domain_bytes=onchip_sm_b,
            bandwidth_bps=0.0,
            num_domains=sms,
            inclusive_with_inner=False,
            peer_group_size=float(max(1, int(getattr(device, "cluster_max_sms", 1)))),
            persists_across_launches=False,
            non_inclusive_storage=True,
            tier_class="on_chip_local",
        )
    ]

    l2_b = float(getattr(device, "l2_bytes", getattr(device, "sram_bytes", 0.0)))
    l2_bw = float(getattr(device, "l2_bw_gbs", 0.0) or 0.0) * 1e9
    if l2_b > 0.0:
        tiers.append(
            MemoryTier(
                level_name="slc" if vendor == "apple" else "l2",
                capacity_per_domain_bytes=l2_b,
                bandwidth_bps=l2_bw,
                num_domains=1,
                inclusive_with_inner=False,
                peer_group_size=1.0,
                persists_across_launches=True,
                non_inclusive_storage=False,
                tier_class="shared_cache",
                sub_ports_per_domain=sms,
            )
        )

    tiers.append(
        MemoryTier(
            level_name="unified_ram" if getattr(device, "unified_memory", False) else "hbm",
            capacity_per_domain_bytes=vram_b if vram_b > 0.0 else math.inf,
            bandwidth_bps=float(device.BW),
            num_domains=1,
            inclusive_with_inner=False,
            peer_group_size=1.0,
            persists_across_launches=True,
            non_inclusive_storage=False,
            tier_class="main_memory",
        )
    )

    if include_host_spill and host_bw > 0.0:
        tiers.append(
            MemoryTier(
                level_name="nvme_swap" if getattr(device, "unified_memory", False) else "host_pcie",
                capacity_per_domain_bytes=math.inf,
                bandwidth_bps=host_bw,
                num_domains=1,
                inclusive_with_inner=False,
                peer_group_size=1.0,
                persists_across_launches=True,
                non_inclusive_storage=False,
                tier_class="host_interconnect",
            )
        )
    return tuple(tiers)


def device_alu_flops(device: GPU, dtype: str) -> float:
    """Physical vector ALU throughput [FLOP/s] for non-TC ops in `dtype` (incl. 2x/4x hfma2/bfma2)."""
    key = _dtype_key(dtype)
    fp32 = float(device.peak_flops("fp32"))
    if key == "fp64":
        return float(device.peak_flops("fp64"))
    arch = str(getattr(device, "arch", "generic")).lower()
    if arch == "sm80" and key in ("fp16", "fp16_accum"):
        return 4.0 * fp32  # A100 FP16 non-TC = 78 TF vs 19.5 TF FP32
    if arch in ("sm70", "sm75") and key in ("fp16", "fp16_accum"):
        return 2.0 * fp32
    if arch in ("sm90", "sm90a", "sm100", "sm100a", "sm103") and key in ("fp16", "fp16_accum", "bf16"):
        return 2.0 * fp32  # H100/B200 FP16/BF16 vector ALU = 2x FP32
    return fp32


def device_tc_flops(device: GPU, dtype: str, *, allow_fp16_accum: bool = True) -> float:
    """Physical Tensor Core peak [FLOP/s] for `dtype` (respects fp16_accum when permitted)."""
    key = _dtype_key(dtype)
    base = float(device.peak_flops(key))
    if key == "fp16" and allow_fp16_accum:
        return max(base, float(device.peak_flops("fp16_accum")))
    return base


def device_sfu_ops_per_sec(device: GPU) -> float:
    """Physical hardware SFU throughput [MUFU ops/s] (fixes 2x-4x too-low fallback ratios)."""
    if getattr(device, "F_sfu", None) is not None:
        return float(device.F_sfu)
    arch = str(getattr(device, "arch", "generic")).lower()
    fp32 = float(device.peak_flops("fp32"))
    if arch in ("sm70", "sm75", "sm80"):
        return max(float(device.sfu_flops()), 0.125 * fp32)
    if arch in ("sm86", "sm89", "sm90", "sm90a", "sm100", "sm100a", "sm103", "sm120", "sm120a", "sm120f"):
        return max(float(device.sfu_flops()), 0.0625 * fp32)
    return float(device.sfu_flops())


# ---------------------------------------------------------------------------
# Per-Node Mixed-Precision & Exact Unit Classification
# ---------------------------------------------------------------------------


def _shape_prod(shape: Any) -> int:
    if not shape or not isinstance(shape, (tuple, list)):
        return 0
    prod = 1
    for s in shape:
        prod *= max(0, int(s))
    return prod


def resolve_node_precision(
    node: OpNode,
    device: GPU,
    dag_dtype: str,
    *,
    allow_tf32: bool = False,
    allow_fp16_accum: bool = True,
) -> NodePrecisionSpec:
    """Resolve per-node compute precision from node.attrs['operand_dtypes'] + device ISA."""
    op_dts = node.attrs.get("operand_dtypes") or ()
    float_dts = [
        _dtype_key(d)
        for d in op_dts
        if isinstance(d, str) and d and any(k in d.lower() for k in ("float", "bf16", "fp", "half", "double"))
    ]
    explicit_dt = getattr(node, "compute_dtype", "") or node.attrs.get("compute_dtype")
    if isinstance(explicit_dt, str) and explicit_dt:
        dt = _dtype_key(explicit_dt)
    elif float_dts:
        # Mixed operands promote to the widest compute format (except W4A16/FP8 where input/compute wins).
        if all(d == float_dts[0] for d in float_dts):
            dt = float_dts[0]
        elif "fp64" in float_dts:
            dt = "fp64"
        elif "fp32" in float_dts:
            dt = "fp32"
        else:
            dt = float_dts[0]
    else:
        dt = _dtype_key(dag_dtype)

    if dt == "fp32" and allow_tf32 and node.kind in ("gemm", "conv", "sdpa"):
        dt = "tf32"
    if dt == "fp16" and allow_fp16_accum and node.kind in ("gemm", "conv", "sdpa"):
        accum = "fp16"
    else:
        accum = "fp32" if dt != "fp64" else "fp64"

    arch = str(getattr(device, "arch", "generic")).lower()
    is_matrix = node.kind in ("gemm", "conv", "sdpa")
    uses_tc = is_matrix and not (dt == "fp32" and arch in _SCALAR_FP32_GEMM_ARCHES) and (dt != "fp64")

    in_el = tuple(int(e) for e in (node.attrs.get("in_elem_sizes") or ()) if e is not None)
    out_el = int(node.attrs.get("out_elem_size") or (4 if dt in ("fp32", "tf32") else (8 if dt == "fp64" else 2)))
    return NodePrecisionSpec(
        compute_dtype=dt,
        accum_dtype=accum,
        elem_bytes_in=in_el,
        elem_bytes_out=out_el,
        uses_tensor_core=uses_tc,
    )


def classify_node_units_exact(
    node: OpNode,
    device: GPU,
    dag_dtype: str,
    phase: Phase,
    *,
    allow_tf32: bool = False,
    allow_fp16_accum: bool = True,
) -> dict[str, Any]:
    """Exact integer per-node (TC, ALU, SFU-classes) demands with zero heuristic inflation."""
    prec = resolve_node_precision(
        node, device, dag_dtype, allow_tf32=allow_tf32, allow_fp16_accum=allow_fp16_accum
    )
    is_fwd = phase in (Phase.FORWARD,)
    w_fwd = floor_int(node.W_fwd)
    w_bwd = 0 if is_fwd else (floor_int(node.W_bwd_dx) + floor_int(node.W_bwd_dw))
    w_tot = w_fwd + w_bwd
    scale_num = w_tot
    scale_den = max(1, w_fwd)

    emu_cost = 10 if prec.compute_dtype in ("fp32", "fp64") else 6
    name = node.name.lower()
    out_numel = _shape_prod(node.attrs.get("out_shape"))
    n_elem = out_numel if out_numel > 0 else (w_fwd // 4)

    w_tc = 0
    w_alu = 0
    sfu_classes: list[tuple[int, int]] = []  # list of (emu_cost_flops, n_sfu_ops)

    def _scale(x: int) -> int:
        if x <= 0 or w_tot <= 0:
            return 0
        if w_fwd <= 0:
            return x
        return (x * scale_num) // scale_den

    if w_tot == 0:
        pass
    elif node.attrs.get("unit_flops"):
        uf = node.attrs["unit_flops"]
        tc_f = floor_int(float(uf.get("tensor", 0.0)))
        alu_f = floor_int(float(uf.get("alu", 0.0)))
        sfu_f = floor_int(float(uf.get("sfu", 0.0)))
        # Sound guard for legacy SDPA unit_flops if built with old 3.6x factor:
        if node.kind == "sdpa":
            valid_pairs = int(node.attrs.get("valid_pairs", 0) or 0)
            b_heads = int(node.attrs.get("b_heads", 1) or 1)
            n_q = int(node.attrs.get("n_q", node.attrs.get("m", 0)) or 0)
            n_kv = int(node.attrs.get("n_kv", node.attrs.get("n", 0)) or 0)
            if valid_pairs <= 0 and n_q > 0 and n_kv > 0:
                valid_pairs = (n_q * n_kv) // 2 if node.attrs.get("is_causal") else (n_q * n_kv)
            pairs_tot = b_heads * valid_pairs
            if pairs_tot > 0:
                max_sound_sfu = pairs_tot + b_heads * max(1, n_q)
                if node.attrs.get("has_softcap"):
                    max_sound_sfu += pairs_tot
                sfu_f = min(sfu_f, max_sound_sfu)
        w_tc = _scale(tc_f)
        w_alu = _scale(alu_f)
        n_sfu = _scale(sfu_f)
        if n_sfu > 0:
            sfu_classes.append((emu_cost, n_sfu))
    elif node.kind in ("gemm", "conv"):
        if prec.uses_tensor_core:
            w_tc = w_tot
        else:
            w_alu = w_tot
    elif node.kind == "sdpa":
        n_q = int(node.attrs.get("n_q", node.attrs.get("m", 0)) or 0)
        n_kv = int(node.attrs.get("n_kv", node.attrs.get("n", 0)) or 0)
        b_heads = int(node.attrs.get("b_heads", 1) or 1)
        pairs = b_heads * ((n_q * n_kv) // 2 if node.attrs.get("is_causal") else (n_q * n_kv))
        if pairs > 0:
            sfu_fwd = pairs + b_heads * max(1, n_q)
            alu_fwd = 3 * pairs
            tc_fwd = max(0, w_fwd - alu_fwd - sfu_fwd)
            if prec.uses_tensor_core:
                w_tc = _scale(tc_fwd)
                w_alu = _scale(alu_fwd)
            else:
                w_alu = _scale(tc_fwd + alu_fwd)
            sfu_classes.append((emu_cost, _scale(sfu_fwd)))
        else:
            if prec.uses_tensor_core:
                w_tc = w_tot
            else:
                w_alu = w_tot
    elif name == "pow":
        exp_val = node.attrs.get("pos_scalar_val", node.attrs.get("scalar_val"))
        if isinstance(exp_val, (int, float)) and math.isfinite(exp_val):
            r_exp = round(float(exp_val))
            if abs(float(exp_val) - r_exp) < 1e-9 and 0 <= r_exp <= 4:
                w_alu = _scale(n_elem)  # x**2 -> 1 multiply, ZERO SFU!
            elif abs(abs(float(exp_val)) - 0.5) < 1e-9:
                sfu_classes.append((emu_cost, _scale(n_elem)))
            else:
                w_alu = _scale(n_elem)
                sfu_classes.append((emu_cost, _scale(2 * n_elem)))
        else:
            w_alu = _scale(n_elem)
            sfu_classes.append((emu_cost, _scale(2 * n_elem)))
    elif name in ("square", "hardswish", "hardsigmoid"):
        w_alu = w_tot
    elif node.kind == "reduce" and "norm" in name:
        norm_inner = _shape_prod(node.attrs.get("normalized_shape"))
        if out_numel > 0 and norm_inner > 0:
            rows = max(1, out_numel // norm_inner)
        elif node.attrs.get("in_shapes"):
            s0 = node.attrs["in_shapes"][0]
            rows = max(1, _shape_prod(s0) // max(1, int(s0[-1]))) if s0 else 1
        else:
            rows = max(1, w_fwd // 600)
        sfu_fwd = min(w_fwd, rows)
        w_alu = _scale(max(0, w_fwd - sfu_fwd))
        sfu_classes.append((emu_cost, _scale(sfu_fwd)))
    elif "softmax" in name:
        n_soft = out_numel if out_numel > 0 else (w_fwd // 5)
        out_sh = node.attrs.get("out_shape")
        rows = max(1, n_soft // max(1, int(out_sh[-1]))) if out_sh else 1
        w_alu = _scale(3 * n_soft)
        sfu_classes.append((emu_cost, _scale(n_soft + rows)))
    elif name in (
        "exp", "exp2", "expm1", "log", "log2", "log10", "log1p",
        "rsqrt", "sqrt", "sin", "cos", "tanh", "sigmoid", "softplus", "reciprocal",
    ):
        alu_f = 0 if name in ("exp2", "log2", "rsqrt", "sqrt", "sin", "cos", "tanh", "reciprocal") else n_elem
        w_alu = _scale(alu_f)
        sfu_classes.append((emu_cost, _scale(n_elem)))
    elif name in ("silu", "gelu", "mish"):
        w_alu = _scale(3 * n_elem)
        sfu_classes.append((emu_cost, _scale(n_elem)))
    else:
        w_alu = w_tot

    return {
        "precision": prec,
        "w_tc": w_tc,
        "w_alu": w_alu,
        "sfu_classes": sfu_classes,
    }


# ---------------------------------------------------------------------------
# Exact Farkas ALU+SFU, Heterogeneous Pigeonhole Wave, & Exact AD CritPath
# ---------------------------------------------------------------------------


def farkas_alu_sfu_exact_ps(
    w_alu_by_fmt: Mapping[str, int],
    sfu_classes: Sequence[tuple[int, int]],
    alu_rates_per_s: Mapping[str, int],
    fp32_rate_per_s: int,
    sfu_rate_per_s: int,
    *,
    allow_emulation: bool = True,
) -> Fraction:
    """Exact rational lower bound [ps] on combined mixed-precision ALU + multi-class SFU."""
    t_alu_s = Fraction(0)
    for fmt, work in w_alu_by_fmt.items():
        if work > 0:
            rate = max(1, int(alu_rates_per_s.get(fmt, fp32_rate_per_s)))
            t_alu_s += Fraction(work, rate)
    t_alu_ps = t_alu_s * _PS_PER_S

    active_sfu = [(int(c), int(n)) for c, n in sfu_classes if n > 0]
    if not active_sfu:
        return t_alu_ps

    if not allow_emulation:
        tot_sfu = sum(n for _, n in active_sfu)
        return max(t_alu_ps, Fraction(tot_sfu * _PS_PER_S, max(1, sfu_rate_per_s)))

    # Farkas dual over lambda in {0} union {c_k}
    best_ps = t_alu_ps
    lambdas = sorted({c for c, _ in active_sfu if c > 0})
    f32 = max(1, int(fp32_rate_per_s))
    rsfu = max(1, int(sfu_rate_per_s))
    base_fp32_equiv = t_alu_s * f32  # exact Fraction of FP32 FLOPs
    for lam in lambdas:
        num = base_fp32_equiv + sum(min(c, lam) * n for c, n in active_sfu)
        den = f32 + lam * rsfu
        cand_ps = (num / den) * _PS_PER_S
        if cand_ps > best_ps:
            best_ps = cand_ps
    return best_ps


def heterogeneous_pigeonhole_wave_work(cta_works: Sequence[int], n_sm: int) -> int:
    """Exact integer SM Pigeonhole lower bound on max work assigned to any SM."""
    if not cta_works or n_sm <= 0:
        return 0
    ws = sorted((int(w) for w in cta_works if w > 0), reverse=True)
    if not ws:
        return 0
    total = sum(ws)
    best = (total + n_sm - 1) // n_sm
    n = len(ws)
    pref = [0] * (n + 1)
    for i, w in enumerate(ws):
        pref[i + 1] = pref[i] + w
    max_k = (n - 1) // n_sm
    for k in range(max_k + 1):
        hi = k * n_sm
        lo = hi - k
        best = max(best, pref[hi + 1] - pref[lo])
    return best


def exact_ad_critical_path_ps(
    dag: ComputeDAG,
    phase: Phase,
    tau_launch_ps: int,
    *,
    single_scalar_loss: bool = False,
) -> int:
    """Exact reverse-mode AD DAG critical path [ps] without bogus global fwd/bwd barrier."""
    if not dag.nodes or tau_launch_ps <= 0:
        return 0
    id_to_idx: dict[int, int] = {n.id: i for i, n in enumerate(dag.nodes)}
    n_nodes = len(dag.nodes)
    parents: list[list[int]] = [
        [id_to_idx[p] for p in dict.fromkeys(node.parents) if p in id_to_idx]
        for node in dag.nodes
    ]
    children: list[list[int]] = [[] for _ in range(n_nodes)]
    for i, ps in enumerate(parents):
        for p in ps:
            children[p].append(i)

    # Topological order (nodes are normally already topological; compute safely via Kahn).
    indeg = [len(ps) for ps in parents]
    queue = [i for i in range(n_nodes) if indeg[i] == 0]
    order: list[int] = []
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        order.append(u)
        for v in children[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    if len(order) != n_nodes:
        order = list(range(n_nodes))

    fwd_end = [0] * n_nodes
    for i in order:
        start = max((fwd_end[p] for p in parents[i]), default=0)
        step = floor_int(dag.nodes[i].tau_fwd) * tau_launch_ps
        fwd_end[i] = start + step

    if phase is Phase.FORWARD:
        return max(fwd_end, default=0)

    raw_diff_outs = dag.notes.get("diff_output_node_ids")
    if isinstance(raw_diff_outs, (list, tuple)) and raw_diff_outs:
        diff_outs = {id_to_idx[nid] for nid in raw_diff_outs if nid in id_to_idx}
    else:
        diff_outs = {
            i
            for i, nd in enumerate(dag.nodes)
            if (nd.requires_grad_in or nd.requires_grad_param) and not children[i]
        }

    loss_join = max((fwd_end[o] for o in diff_outs), default=0) if single_scalar_loss else 0

    dx_end = [0] * n_nodes
    dw_end = [0] * n_nodes
    for i in reversed(order):
        nd = dag.nodes[i]
        rev_ready = fwd_end[i]
        if single_scalar_loss and i in diff_outs:
            rev_ready = max(rev_ready, loss_join)
        for c in children[i]:
            if dag.nodes[c].requires_grad_in:
                rev_ready = max(rev_ready, dx_end[c])
        step_bwd = floor_int(nd.tau_bwd) * tau_launch_ps
        if nd.requires_grad_in:
            dx_end[i] = rev_ready + step_bwd
        else:
            dx_end[i] = rev_ready
        if nd.requires_grad_param:
            dw_end[i] = rev_ready + (step_bwd if step_bwd > 0 else tau_launch_ps)
        else:
            dw_end[i] = rev_ready

    return max(max(fwd_end, default=0), max(dx_end, default=0), max(dw_end, default=0))
