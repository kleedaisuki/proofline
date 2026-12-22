"""
arch_specs -- Per-Architecture Microarchitecture, ISA Capability, Occupancy & Latency-Hiding Model.

Provides explicit, hardware-documented microarchitectural facts per target architecture
(NVIDIA sm70..sm120, AMD CDNA3/4, Apple Silicon, TPU, Huawei DaVinci, x86 CPU):

  - True per-SM vs per-CTA opt-in shared memory caps, per-CTA reserved SMEM (1 KiB on CC 8.0+),
    and SMEM allocation granularity (256 B on sm70/sm75, 128 B on sm80..sm120).
  - Exact Tensor Core / MMA instruction families and native atom shapes per arch & dtype,
    with ZERO silent fallback to BF16 or INT4 -> FP4 conflation:
      * sm80/sm86/sm89: `mma.sync.aligned` + `cp.async`
      * sm90 (Hopper):  `wgmma.mma_async` (`sm_90a`) + TMA + `setmaxnreg` + Cluster DSM
      * sm100 (B200):   `tcgen05.mma` (`sm_100a`) + 256 KiB TMEM + TMA + `setmaxnreg` + Cluster DSM
      * sm120 (RTX 50): `mma.sync.aligned` (incl. block-scaled FP8/NVFP4) + TMA + Cluster DSM,
                        explicitly NO `wgmma`, NO `tcgen05`, NO TMEM, 48 warps/SM, 24 CTAs/SM,
                        100 KiB/SM (99 KiB/CTA opt-in).
  - Step-function warp register allocation granularity (NVIDIA 256 regs/warp, including
    249..255 logical regs -> 8192 allocated regs/warp), 1024 threads/CTA hard cap, 4-subpartition
    occupancy, independent per-resource limit reporting, and exact register-cliff inversion.
  - Little's Law in-flight memory latency-hiding requirement per SM (`BW_SM * L_mem`).

All outputs are upper-bound analytical models under explicit assumptions and distinguish
hardware-derived formulas (`DERIVED`) from estimates (`ESTIMATED`) and unsupported backends (`UNAVAILABLE`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from functools import lru_cache
from string import Template
from types import MappingProxyType
from typing import Any, get_type_hints

from proofline._compat import publish_records
from proofline._native import occupancy
from proofline._utils import require_pos_int as _require_pos_int
from proofline._utils import strict_bool, strict_float, strict_int
from proofline.config import Catalog, catalog, current_config
from proofline.hardware.devices import GPU, _dtype_key


def _require_nonneg_finite(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be a real number, got {val!r}")
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
    return f


def _require_pos_finite(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be a real number, got {val!r}")
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val!r}")
    return f


@dataclass(frozen=True)
class ArchCapability:
    """Explicit microarchitectural and ISA capability profile for one hardware architecture."""

    arch: str
    vendor: str
    warp_size: int
    max_warps_per_sm: int
    max_ctas_per_sm: int
    max_threads_per_cta: int
    physical_smem_per_sm_kb: float
    max_smem_per_cta_kb: float
    smem_alloc_granularity_bytes: int
    smem_reserved_per_cta_bytes: int
    smem_banks: int
    smem_bank_width_bytes: int
    sector_bytes: int
    cacheline_bytes: int
    max_vec_load_bytes: int
    max_extended_vec_load_bytes: int
    reg_alloc_granularity_per_warp: int
    max_regs_per_thread_hw: int
    max_regs_per_cta_hw: int
    sm_subpartitions: int
    has_cp_async: bool
    has_async_copy: bool
    has_tma: bool
    has_wgmma: bool
    has_tcgen05: bool
    has_tmem: bool
    has_setmaxnreg: bool
    has_cluster_dsm: bool
    has_cluster_dsm_isa: bool
    has_l2_persisting_policy: bool
    requires_arch_suffix: str | None
    occupancy_model_supported: bool
    est_dram_latency_ns: float
    est_l2_latency_ns: float
    fp16_accum_peak_mult: float
    mma_atoms: Mapping[str, tuple[str, int, int, int]] = field(hash=False)
    sfu_fp32_ratio: float = field(
        default_factory=lambda: catalog("architectures")["generic"]["sfu_fp32_ratio"]
    )
    max_regfile_kb: float | None = None
    mxu_min_dim: int = 0
    mma_aliases: Mapping[str, str] = field(
        default_factory=lambda: catalog("architectures")["generic"]["mma_aliases"], hash=False
    )
    dequant_order: Mapping[str, tuple[str, ...]] = field(
        default_factory=lambda: catalog("architectures")["generic"]["dequant_order"], hash=False
    )
    pipeline_note: str = field(default="", hash=False)
    approximate_exp: bool = False

    def __getstate__(self) -> dict[str, Any]:
        # MappingProxyType protects in-process catalogs, while serialized
        # capabilities must carry the actual instruction table, not a lookup key.
        return {
            key: dict(value) if isinstance(value, Mapping) else value
            for key, value in vars(self).items()
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        restored: dict[str, Any] = state.copy()
        missing: set[str] = _CAP_FIELDS.keys() - restored.keys()
        if missing:
            # Legacy records had no alias, dequantization or pipeline metadata.
            rows = catalog("architectures")
            template = rows.get(state["arch"], rows["generic"])
            for key in missing:
                if key in template:
                    restored[key] = template[key]
        for key in ("mma_atoms", "mma_aliases", "dequant_order"):
            restored[key] = MappingProxyType(dict(restored[key]))
        vars(self).update(restored)

    @property
    def has_l2_persistent_pinning(self) -> bool:
        """Backward-compatible alias for L2 persisting access policy hint support."""
        return self.has_l2_persisting_policy

    @property
    def est_hbm_latency_ns(self) -> float:
        """Backward-compatible alias for estimated external DRAM/HBM/GDDR latency (ns)."""
        return self.est_dram_latency_ns

    def mma_atom_info(self, dtype: Any) -> dict[str, Any]:
        """Return explicit `(instruction_family, atom, status)` without silent BF16/FP4 fabrication."""
        if dtype is None:
            raise ValueError("MMA dtype must be explicitly specified (got None)")
        key: str = str(dtype).lower().replace("torch.", "").strip()
        dk: str = self.mma_aliases.get(key) or _dtype_key(dtype)
        if dk in self.mma_atoms:
            isa, m, n, k = self.mma_atoms[dk]
            is_scalar = "scalar" in isa or "fma.rn." in isa
            return {
                "dtype": dk,
                "instruction_family": isa,
                "atom": (m, n, k),
                "status": "native_scalar" if is_scalar else "native",
            }
        if dk in self.dequant_order:
            # Weight-only quantization requires explicit dequantization to activation dtype
            for act_dt in self.dequant_order[dk]:
                if act_dt in self.mma_atoms:
                    isa, m, n, k = self.mma_atoms[act_dt]
                    return {
                        "dtype": dk,
                        "instruction_family": f"dequant_to_{act_dt} + {isa}",
                        "atom": (m, n, k),
                        "status": "emulated_dequant",
                    }
        if not self.mma_atoms:
            return {
                "dtype": dk,
                "instruction_family": "unknown_backend_mma",
                "atom": (1, 1, 1),
                "status": "unknown",
            }
        return {
            "dtype": dk,
            "instruction_family": f"unsupported_native_mma({self.arch}:{dk})",
            "atom": (1, 1, 1),
            "status": "unsupported",
        }

    def mma_atom(self, dtype: Any) -> tuple[str, int, int, int]:
        """Return `(instruction_family, atom_m, atom_n, atom_k)` for `dtype` (never silently fabricating BF16/FP4)."""
        info = self.mma_atom_info(dtype)
        m, n, k = info["atom"]
        return (str(info["instruction_family"]), int(m), int(n), int(k))


def _effective_smem_kb_raw(raw: Any, physical_default_kb: float) -> float:
    if raw is None:
        return physical_default_kb
    val = _require_pos_finite(raw, "smem_per_sm_kb")
    return min(val, physical_default_kb)


def _effective_smem_kb(device: GPU, physical_default_kb: float) -> float:
    """Resolve effective per-SM SMEM cap: ONLY missing (`None`) uses arch default; invalid values raise."""
    return _effective_smem_kb_raw(
        getattr(device, "smem_per_sm_kb", None), physical_default_kb
    )


_CAP_FIELDS: dict[str, Any] = get_type_hints(ArchCapability)


def _decode_architecture(name: str, row: Mapping[str, Any]) -> ArchCapability:
    """Parse one fully inherited row. MMA shape names and instruction labels are data."""
    fields: dict[str, Any] = {"arch": name, "approximate_exp": ArchCapability.approximate_exp, **row}
    if name != name.lower().strip():
        raise ValueError(f"architectures.{name}: expected a lowercase architecture key")
    unknown: set[str] = set(fields).difference(_CAP_FIELDS)
    if unknown:
        raise ValueError(f"architectures.{name}: unknown fields {sorted(unknown)}")
    for key, typ in _CAP_FIELDS.items():
        path: str = f"architectures.{name}.{key}"
        if key not in fields:
            raise ValueError(
                f"{path} missing; specify extends='generic' for default capabilities"
            )
        value: Any = fields[key]
        if typ is bool:
            fields[key] = strict_bool(value, path)
        elif typ is int:
            fields[key] = strict_int(
                value,
                path,
                min_val=0
                if key in {"smem_reserved_per_cta_bytes", "mxu_min_dim"}
                else 1,
            )
        elif typ is float or key == "max_regfile_kb" and value is not None:
            fields[key] = strict_float(value, path, exclusive_min=0.0)
        elif (typ is str or key == "requires_arch_suffix" and value is not None) and (
            not isinstance(value, str) or not value.strip()
        ):
            raise ValueError(f"{path} must be a nonempty string")
    atoms: dict[str, tuple[str, int, int, int]] = {}
    if not isinstance(fields["mma_atoms"], Mapping):
        raise TypeError(
            f"architectures.{name}.mma_atoms must map dtypes to instruction shapes"
        )
    for dtype, atom in fields["mma_atoms"].items():
        path = f"architectures.{name}.mma_atoms.{dtype}"
        if (
            not isinstance(atom, (list, tuple))
            or len(atom) != 4
            or not isinstance(atom[0], str)
            or not atom[0]
        ):
            raise ValueError(f"{path} must be [instruction, M, N, K]")
        m, n, k = (strict_int(dim, path, min_val=1) for dim in atom[1:])
        atoms[dtype] = atom[0], m, n, k
    fields["mma_atoms"] = MappingProxyType(atoms)
    aliases: Any = fields["mma_aliases"]
    if not isinstance(aliases, Mapping) or not all(
        isinstance(value, str) and value for value in aliases.values()
    ):
        raise ValueError(
            f"architectures.{name}.mma_aliases must map aliases to dtype names"
        )
    order: Any = fields["dequant_order"]
    if not isinstance(order, Mapping) or not all(
        isinstance(seq, tuple)
        and all(isinstance(value, str) and value for value in seq)
        for seq in order.values()
    ):
        raise ValueError(
            f"architectures.{name}.dequant_order must map dtypes to arrays of dtypes"
        )
    try:
        _format_pipeline(fields["pipeline_note"])
    except (ValueError, KeyError) as exc:
        raise ValueError(
            f"architectures.{name}.pipeline_note: invalid placeholder {exc}"
        ) from exc
    return ArchCapability(**fields)


ARCHITECTURES: Catalog[ArchCapability] = Catalog("architectures", _decode_architecture)


def _vendor_family(arch: str, vendor: str, mxu: int) -> tuple[str, str]:
    # Legacy profiles can name a device family rather than an ISA. An explicit
    # architecture record takes precedence over these spelling conventions.
    if arch.startswith("apple_") or vendor == "apple":
        return "apple", "apple"
    if (
        (mxu > 0 and vendor in ("", "unknown", "generic"))
        or vendor in ("google", "tpu")
        or arch.startswith("tpu")
    ):
        return "tpu", "google"
    if vendor in ("huawei", "ascend") or "ascend" in arch or "davinci" in arch:
        return "huawei", "huawei"
    if vendor in ("amd_cpu", "intel", "cpu", "x86") or arch.startswith(("x86", "cpu")):
        return "cpu", "cpu"
    return "generic", vendor


def _resolve_architecture(
    arch: str,
    vendor: str,
    cluster_ok: bool,
    raw_smem: float | None,
    tmem: bool,
    mxu: int,
) -> ArchCapability:
    # Each scoped configuration has its own generation of architecture data.
    family, inferred_vendor = _vendor_family(arch, vendor, mxu)
    template: ArchCapability
    if arch != "generic" and arch in ARCHITECTURES:
        template = ARCHITECTURES[arch]
        resolved_arch: str = template.arch
        expected: str = template.vendor
    else:
        template = ARCHITECTURES[family]
        resolved_arch = arch
        expected = inferred_vendor
    canonical_vendor: str = {
        "ascend": "huawei",
        "tpu": "google",
        "amd_cpu": "cpu",
        "intel": "cpu",
        "x86": "cpu",
    }.get(vendor, vendor)
    if expected in ("", "unknown", "generic"):
        expected = vendor
    if (
        canonical_vendor not in ("", "unknown", "generic", expected)
        and vendor != expected
    ):
        raise ValueError(
            f"Conflicting device vendor={vendor!r} and {expected} arch={arch!r}, mxu={mxu}"
        )

    atoms: Mapping[str, tuple[str, int, int, int]] = template.mma_atoms
    if template.mxu_min_dim:
        side: int = max(template.mxu_min_dim, mxu)
        atoms = MappingProxyType(
            {
                key: (family_name.replace("{mxu}", str(side)), side, side, side)
                if "{mxu}" in family_name
                else (family_name, m, n, k)
                for key, (family_name, m, n, k) in atoms.items()
            }
        )
    smem: float = min(
        _effective_smem_kb_raw(raw_smem, template.physical_smem_per_sm_kb),
        template.max_smem_per_cta_kb,
    )
    return replace(
        template,
        arch=resolved_arch,
        vendor=expected,
        max_smem_per_cta_kb=smem,
        has_cluster_dsm=template.has_cluster_dsm and cluster_ok,
        has_tmem=template.has_tmem and tmem,
        mma_atoms=atoms,
    )


def _architecture_cache() -> Callable[
    [str, str, bool, float | None, bool, int], ArchCapability
]:
    # Scope the cache to a snapshot; an old request cannot pin unrelated program data.
    return lru_cache(maxsize=256)(_resolve_architecture)


def get_arch_capability(device: GPU) -> ArchCapability:
    """Resolve the current architecture template, constrained by device-specific capacities."""
    arch: str = str(getattr(device, "arch", "generic")).lower().strip()
    vendor: str = str(getattr(device, "vendor", "unknown")).lower().strip()
    cluster_ok: bool = int(getattr(device, "cluster_max_sms", 1) or 1) > 1
    raw_smem: float | None = getattr(device, "smem_per_sm_kb", None)
    if raw_smem is not None:
        raw_smem = _require_pos_finite(raw_smem, "smem_per_sm_kb")
    tmem: float | None = getattr(device, "tmem_per_sm_kb", None)
    mxu: int = int(getattr(device, "mxu_dim", 0) or 0)
    return current_config().memoize(_architecture_cache)(
        arch, vendor, cluster_ok, raw_smem, tmem is None or tmem > 0, mxu
    )


def device_smem_limit_kb(device: GPU) -> float:
    """Unspecified ISAs expose the device's declared SMEM without an inferred CTA cap."""
    key: str = device.arch.lower().strip()
    if key == "generic" or key not in ARCHITECTURES:
        return float(device.smem_per_sm_kb)
    return get_arch_capability(device).max_smem_per_cta_kb


def allocated_regs_per_warp(raw_regs: int, cap: ArchCapability) -> int:
    """Return physical 32-bit registers allocated per warp (exact ceiling to hardware granularity).

    Separates logical per-thread register limit (`<= 255` on NVIDIA) from physical warp allocation
    granularity (`256 regs/warp` on NVIDIA -> `249..255` regs/thread all allocate `8192` regs/warp!).
    """
    r = _require_pos_int(raw_regs, "raw_regs")
    if r > cap.max_regs_per_thread_hw:
        raise ValueError(
            f"raw_regs ({r}) exceeds hardware logical limit ({cap.max_regs_per_thread_hw})"
        )
    g = _require_pos_int(
        cap.reg_alloc_granularity_per_warp, "reg_alloc_granularity_per_warp"
    )
    return occupancy.allocated_registers(r, cap.warp_size, g)


def quantize_regs_per_thread(raw_regs: int, cap: ArchCapability) -> int:
    """Quantize logical per-thread registers upward to hardware warp granularity (display value capped at HW limit)."""
    r = _require_pos_int(raw_regs, "raw_regs")
    if r > cap.max_regs_per_thread_hw:
        return r
    alloc_warp = allocated_regs_per_warp(r, cap)
    equiv_per_thread = alloc_warp // max(1, cap.warp_size)
    return min(cap.max_regs_per_thread_hw, equiv_per_thread)


@dataclass(frozen=True, eq=False, slots=True)
class _OccupancyModel:
    """Immutable batched inputs and their human-facing assumptions, shared by all requests."""

    cap: ArchCapability
    limits: occupancy.Limits
    limit_cta_kb: float
    limit_sm_kb: float
    label: str
    evidence: str
    assumptions: tuple[str, ...]


@lru_cache(maxsize=256)
def _occupancy_model(
    cap: ArchCapability, smem_sm_limit_kb: float, reg_file_words: int
) -> _OccupancyModel:
    supported: bool = cap.occupancy_model_supported
    limits: occupancy.Limits = occupancy.Limits(
        warp_size=cap.warp_size,
        max_warps=cap.max_warps_per_sm,
        max_ctas=cap.max_ctas_per_sm,
        max_threads=cap.max_threads_per_cta,
        max_registers_per_thread=cap.max_regs_per_thread_hw,
        max_registers_per_cta=cap.max_regs_per_cta_hw,
        register_words=reg_file_words,
        partitions=cap.sm_subpartitions,
        register_quantum=cap.reg_alloc_granularity_per_warp,
        smem_quantum=cap.smem_alloc_granularity_bytes,
        smem_reservation=cap.smem_reserved_per_cta_bytes,
        smem_per_cta=cap.max_smem_per_cta_kb * 1024.0,
        smem_per_sm=smem_sm_limit_kb * 1024.0,
        supported=cap.occupancy_model_supported,
    )
    assumptions: list[str]
    if not supported:
        evidence, model = "UNAVAILABLE", "unsupported_non_cuda_backend"
        assumptions = [
            f"CUDA/CDNA SM occupancy model does not apply to vendor={cap.vendor!r}, arch={cap.arch!r}."
        ]
    elif cap.vendor == "nvidia":
        evidence, model = "DERIVED", f"nvidia_{cap.sm_subpartitions}subp_static"
        assumptions = [
            (
                f"NVIDIA static homogeneous warp model ({cap.sm_subpartitions} subpartitions, {cap.reg_alloc_granularity_per_warp} regs/warp gran, "
                f"{cap.smem_reserved_per_cta_bytes} B reserved SMEM/CTA, {cap.smem_alloc_granularity_bytes} B SMEM gran, max carveout {smem_sm_limit_kb:.0f} KiB/SM)."
            ),
            "Does not model dynamic setmaxnreg reallocation, cluster co-scheduling, barriers, or TMEM allocation.",
        ]
    elif cap.vendor == "amd":
        evidence, model = "ESTIMATED", "amd_cdna_approximate"
        assumptions = [
            f"Approximate AMD {cap.arch} SIMD-level VGPR + LDS model (ignores SGPR/AGPR split and LDS bank/granularity details)."
        ]
    else:
        evidence, model = "ESTIMATED", "partitioned_register_file"
        assumptions = [
            f"Static homogeneous warp model with {cap.sm_subpartitions} register file partitions."
        ]
    return _OccupancyModel(
        cap,
        limits,
        round(cap.max_smem_per_cta_kb, 1),
        round(smem_sm_limit_kb, 1),
        model,
        evidence,
        tuple(assumptions),
    )


def _limits_for_device(device: GPU, cap: ArchCapability) -> tuple[float, int]:
    smem: float = _effective_smem_kb(device, cap.physical_smem_per_sm_kb)
    registers: float = _require_pos_finite(
        getattr(device, "regfile_per_sm_kb", 256.0), "regfile_per_sm_kb"
    )
    if cap.max_regfile_kb is not None and registers > cap.max_regfile_kb:
        raise ValueError(
            f"regfile_per_sm_kb ({registers}) exceeds {cap.vendor} {cap.arch} physical limit "
            f"({cap.max_regfile_kb} KiB/SM)"
        )
    return smem, int(registers * 1024.0 / 4.0)


def _occupancy_limits(device: GPU) -> occupancy.Limits:
    """Compile the exact same limits for batched schedule scoring as for single requests."""
    cap: ArchCapability = get_arch_capability(device)
    return _occupancy_model(cap, *_limits_for_device(device, cap)).limits


@lru_cache(maxsize=8192)
def _compute_sm_occupancy_cached(
    r_in: int,
    t_in: int,
    user_smem_b: float,
    model: _OccupancyModel,
) -> dict[str, Any]:
    cap: ArchCapability = model.cap
    (
        warps_per_cta,
        allocated_smem_b,
        alloc_regs_w,
        q_regs,
        max_ctas_by_warps,
        max_ctas_by_regs,
        max_ctas_by_smem,
        resident_ctas,
        active_warps,
        next_reg_cliff,
        occ_pct,
        thread_over,
        reg_hw_over,
        smem_cta_over,
        infeasible,
        limiting_resources,
    ) = occupancy.evaluate(model.limits, r_in, t_in, user_smem_b)
    user_smem_int: int = math.ceil(user_smem_b)
    smem_cta_limit_b: float = cap.max_smem_per_cta_kb * 1024.0
    supported: bool = cap.occupancy_model_supported
    infeasible_reason: str | None = None
    if not supported:
        if thread_over:
            infeasible_reason = (
                f"threads/CTA ({t_in}) > backend limit ({cap.max_threads_per_cta})"
            )
        elif smem_cta_over:
            infeasible_reason = f"CTA SRAM ({user_smem_b / 1024.0:.2f} KiB) > backend limit ({cap.max_smem_per_cta_kb:.1f} KiB)"
    elif thread_over:
        infeasible_reason = f"threads/CTA ({t_in}) > {cap.arch} hardware limit ({cap.max_threads_per_cta})"
    elif reg_hw_over:
        infeasible_reason = f"regs/thread ({r_in}) > {cap.arch} hardware limit ({cap.max_regs_per_thread_hw})"
    elif smem_cta_over:
        infeasible_reason = (
            f"CTA SMEM ({user_smem_int} B = {user_smem_b / 1024.0:.2f} KiB) > "
            f"{cap.arch} per-CTA opt-in limit ({int(smem_cta_limit_b)} B = {cap.max_smem_per_cta_kb:.1f} KiB)"
        )
    elif infeasible:
        infeasible_reason = (
            f"0 resident CTAs/SM (limited by {', '.join(limiting_resources)}; "
            f"user_smem={user_smem_int} B, alloc_smem={allocated_smem_b} B, regs={q_regs})"
        )

    return {
        "occupancy_model_supported": supported,
        "occupancy_model": model.label,
        "quantized_regs_per_thread": q_regs,
        "allocated_regs_per_warp": alloc_regs_w or None,
        "warps_per_cta": warps_per_cta,
        "smem_bytes_per_cta": user_smem_int,
        "allocated_smem_bytes_per_cta": allocated_smem_b,
        "smem_kb_per_cta": round(user_smem_b / 1024.0, 4),
        "smem_limit_per_cta_kb": model.limit_cta_kb,
        "smem_limit_per_sm_kb": model.limit_sm_kb,
        "max_ctas_by_warps": max_ctas_by_warps if supported else None,
        "max_ctas_by_regs": max_ctas_by_regs if supported else None,
        "max_ctas_by_smem": max_ctas_by_smem
        if smem_cta_over or (supported and allocated_smem_b)
        else None,
        "max_ctas_by_hw_limit": cap.max_ctas_per_sm,
        "resident_ctas_per_sm": resident_ctas if supported or infeasible else None,
        "active_warps_per_sm": active_warps if supported else None,
        "max_warps_per_sm": cap.max_warps_per_sm,
        "occupancy_pct": round(occ_pct, 1) if supported else None,
        "limiting_resource": limiting_resources[0],
        "limiting_resources": limiting_resources,
        "next_reg_cliff_down": next_reg_cliff or None,
        "infeasible": infeasible,
        "infeasible_reason": infeasible_reason,
        "evidence": model.evidence,
        "assumptions": model.assumptions,
    }


def _compute_sm_occupancy_ro(
    regs_per_thread: int,
    threads_per_cta: int,
    smem_bytes_per_cta: float,
    device: GPU,
) -> dict[str, Any]:
    """Read-only cached SM occupancy lookup for internal solver hot loops (do not mutate returned dict)."""
    r_in = _require_pos_int(regs_per_thread, "regs_per_thread")
    t_in = _require_pos_int(threads_per_cta, "threads_per_cta")
    user_smem_b = _require_nonneg_finite(smem_bytes_per_cta, "smem_bytes_per_cta")
    cap = get_arch_capability(device)
    return _compute_sm_occupancy_cached(
        r_in, t_in, user_smem_b, _occupancy_model(cap, *_limits_for_device(device, cap))
    )


def compute_sm_occupancy(
    regs_per_thread: int,
    threads_per_cta: int,
    smem_bytes_per_cta: float,
    device: GPU,
) -> dict[str, Any]:
    """Compute hardware-granularity SM occupancy and exact register-cliff headroom."""
    res = _compute_sm_occupancy_ro(
        regs_per_thread, threads_per_cta, smem_bytes_per_cta, device
    )
    out = dict(res)
    out["limiting_resources"] = list(res["limiting_resources"])
    out["assumptions"] = list(res["assumptions"])
    return out


def compute_littles_law_hiding(
    in_flight_bytes_per_sm: float,
    device: GPU,
    *,
    memory_tier: str = "hbm",
    active_sms: int | None = None,
) -> dict[str, Any]:
    """Check Little's Law necessary average in-flight byte condition per active SM.

    `Required_InFlight_Bytes_Per_SM = (BW_tier / N_active_SM) * Latency_tier`

    Note: Satisfying this average in-flight threshold is a *necessary* analytical condition
    for bandwidth saturation (`meets_estimated_inflight_requirement: bool | None`, where `None`
    indicates `available=False` / `UNAVAILABLE` tier bandwidth), NOT a guarantee of full latency
    hiding (`latency_hidden` is always `None` without stall/dependency evidence).
    """
    inflight_b = _require_nonneg_finite(
        in_flight_bytes_per_sm, "in_flight_bytes_per_sm"
    )
    tier = str(memory_tier).strip().lower()
    if tier not in ("hbm", "dram", "l2"):
        raise ValueError(
            f"memory_tier must be one of ('hbm', 'dram', 'l2'), got {memory_tier!r}"
        )

    sm_total = _require_pos_int(getattr(device, "sm_count", 0), "device.sm_count")
    n_sm = (
        _require_pos_int(active_sms, "active_sms")
        if active_sms is not None
        else sm_total
    )
    if n_sm > sm_total:
        raise ValueError(f"active_sms ({n_sm}) exceeds device.sm_count ({sm_total})")
    cap = get_arch_capability(device)

    if tier == "l2":
        raw_l2 = getattr(device, "l2_bw_gbs", None)
        l2_val: float | None = None
        if raw_l2 is not None and not isinstance(raw_l2, bool):
            try:
                cand_l2 = float(raw_l2)
                if math.isfinite(cand_l2) and cand_l2 > 0.0:
                    l2_val = cand_l2
            except (TypeError, ValueError):
                l2_val = None
        if l2_val is None:
            return {
                "memory_tier": "l2",
                "available": False,
                "bw_per_sm_gbs": None,
                "est_latency_ns": round(float(cap.est_l2_latency_ns), 1),
                "required_inflight_bytes_per_sm": None,
                "actual_inflight_bytes_per_sm": round(inflight_b, 1),
                "hiding_ratio": None,
                "raw_hiding_ratio": None,
                "meets_estimated_inflight_requirement": None,
                "latency_hidden": None,
                "evidence": "UNAVAILABLE",
                "note": "Device profile has no positive `l2_bw_gbs`; refusing to substitute DRAM bandwidth.",
            }
        bw_bps = l2_val * 1e9
        lat_s = _require_pos_finite(cap.est_l2_latency_ns, "est_l2_latency_ns") * 1e-9
    else:
        bw_bps = _require_pos_finite(getattr(device, "BW", None), "device.BW")
        lat_s = (
            _require_pos_finite(cap.est_dram_latency_ns, "est_dram_latency_ns") * 1e-9
        )

    bw_per_sm, required_b, ratio, meets_req = occupancy.inflight(
        inflight_b, bw_bps, lat_s, n_sm
    )
    return {
        "memory_tier": tier,
        "available": True,
        "active_sms": n_sm,
        "bw_per_sm_gbs": round(bw_per_sm / 1e9, 2),
        "est_latency_ns": round(lat_s * 1e9, 1),
        "required_inflight_bytes_per_sm": round(required_b, 2),
        "actual_inflight_bytes_per_sm": round(inflight_b, 2),
        "hiding_ratio": round(min(1.0, ratio), 3),
        "raw_hiding_ratio": round(ratio, 3),
        "meets_estimated_inflight_requirement": meets_req,
        "latency_hidden": None,
        "evidence": "ESTIMATED",
        "note": "Necessary Little's Law average in-flight condition using uncalibrated arch latency estimate; `latency_hidden` remains None because actual hiding depends on dependencies, MSHR slots, and skew.",
    }


def _format_pipeline(
    pattern: str,
    cap: ArchCapability | None = None,
    *,
    stages: int = 1,
    attention: bool = True,
    l2: str = "",
    tmem: str = "",
) -> str:
    """Substitute only closed, inert values; also validate the template during configuration."""
    return Template(pattern).substitute(
        arch=cap.arch if cap else "",
        stages=stages,
        smem=f"{cap.max_smem_per_cta_kb:.0f}" if cap else "",
        warps=cap.max_warps_per_sm if cap else "",
        ctas=cap.max_ctas_per_sm if cap else "",
        banks=cap.smem_banks if cap else "",
        suffix=cap.requires_arch_suffix if cap else "",
        fp16=cap.mma_atom("fp16")[0] if cap and "fp16" in pattern else "",
        bf16=cap.mma_atom("bf16")[0] if cap and "bf16" in pattern else "",
        overlap="SFU/softmax" if attention else "epilogue/accumulator",
        warp_overlap="SFU `exp2`/softmax" if attention else "epilogue/TMA loads",
        l2=l2,
        tmem=tmem,
    )


def recommend_async_pipeline_note(
    device: GPU, num_stages: int, *, op_family: str = "attention"
) -> str:
    """Render the ISA note attached to the effective architecture."""
    stages: int = _require_pos_int(num_stages, "num_stages")
    cap: ArchCapability = get_arch_capability(device)
    l2: float = float(getattr(device, "l2_bytes", 0.0) or 0)
    tmem: float = float(getattr(device, "tmem_per_sm_kb", 0.0) or 0)
    return _format_pipeline(
        cap.pipeline_note,
        cap,
        stages=stages,
        attention=op_family.strip().lower() == "attention",
        l2=f"{l2 / 1e6:.0f} MB L2" if math.isfinite(l2) and l2 > 0 else "L2 cache",
        tmem=f"TMEM ({tmem:.0f} KiB/SM)" if cap.has_tmem else "accumulator buffers",
    )


publish_records("proofline.arch_specs", ArchCapability)
