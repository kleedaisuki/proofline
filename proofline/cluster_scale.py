"""Production-scale (1k-10k+ GPU) cluster Roofline, latency hierarchy, training ETTR,
disaggregated serving, adaptive-depth inference, and trace reconciliation.

Pure Python stdlib + Proofline core device/LLM specs (zero NumPy dependency required;
optional Z3 constraint-conflict checking when `z3-solver` is installed).

All analytical metrics carry explicit provenance (`SPEC`, `DERIVED`, `ESTIMATED`, or `MEASURED`)
and are framed under an explicit idealized/calibrated systems model rather than unconditional
hardware claims.
"""

from __future__ import annotations

import csv
import io
import json
import math
import numbers
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from .devices import GPU, GPU_PRESETS, dtype_bytes, parse_device_spec
from .llm_moe import LLMConfig, LLMQuantSpec, _coerce_quant_spec, deepseek_v3_config


_GIB = float(1024**3)
_MIB = float(1024**2)
_HOURS_PER_YEAR = 8760.0

_COLLECTIVE_OPS = ("all_reduce", "reduce_scatter", "all_gather", "all_to_all", "p2p")
_PIPELINE_SCHEDULES = ("1f1b", "interleaved_1f1b", "zero_bubble", "dualpipe")
_ACTIVATION_CHECKPOINTING_MODES = ("none", "selective", "full")
_CHECKPOINT_MODES = ("async_local_nvme", "async_parallel_fs", "sync_parallel_fs", "sync_object_store")
_SERVING_MODES = ("auto", "colocated", "pd_disaggregated")
_KV_TRANSFER_PATHS = ("auto", "scale_up_nvlink", "leaf_rdma_nixl", "spine_rdma_nixl")
_PREFIX_ROUTERS = ("kv_aware_hash", "round_robin")
_DEPTH_BATCHING_MODES = ("compare", "synchronous", "continuous_depth")


# ---------------------------------------------------------------------------
# Strict input validation & JSON hygiene
# ---------------------------------------------------------------------------

def _strict_int(val: Any, name: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, numbers.Integral):
        raise ValueError(f"{name} must be an integer, got {type(val).__name__}")
    out = int(val)
    if min_val is not None and out < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {out}")
    if max_val is not None and out > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {out}")
    return out


def _strict_float(
    val: Any,
    name: str,
    *,
    min_val: float | None = None,
    exclusive_min: float | None = None,
    max_val: float | None = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, numbers.Real):
        raise ValueError(f"{name} must be a finite number, got {type(val).__name__}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if min_val is not None and out < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {out}")
    if exclusive_min is not None and out <= exclusive_min:
        raise ValueError(f"{name} must be > {exclusive_min}, got {out}")
    if max_val is not None and out > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {out}")
    return out


def _strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a boolean, got {type(val).__name__}")
    return val


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return str(obj)


def _fmt_ns(ns: float) -> str:
    if not math.isfinite(ns) or ns < 0:
        return "N/A"
    if ns < 1_000.0:
        return f"{ns:.1f} ns" if ns < 10.0 else f"{ns:.0f} ns"
    if ns < 1_000_000.0:
        return f"{ns / 1e3:.2f} us"
    if ns < 1_000_000_000.0:
        return f"{ns / 1e6:.2f} ms"
    if ns < 60_000_000_000.0:
        return f"{ns / 1e9:.2f} s"
    if ns < 3_600_000_000_000.0:
        return f"{ns / 60e9:.2f} min"
    return f"{ns / 3600e9:.2f} hr"


def _resolve_gpu(gpu: GPU | str | None) -> GPU:
    if gpu is None:
        return GPU_PRESETS["gb200"]
    if isinstance(gpu, GPU):
        return gpu
    g, _ = parse_device_spec(gpu)
    return g


# ---------------------------------------------------------------------------
# 1. 4-Tier Cluster Fabric, Storage, and Reliability Specifications
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ClusterTopologySpec:
    """4-tier production AI-cluster network specification.

    Tier 0: Intra-GPU (Register / SMEM / L2 / HBM — from `GPU`)
    Tier 1: Scale-Up Domain (`scale_up_domain_size`: NVLink/NVSwitch/NVL72, XGMI, TPU ICI)
    Tier 2: Leaf Rail Fabric (`leaf_radix_gpus`: same-leaf IB NDR/XDR or RoCEv2 RDMA)
    Tier 3: Spine / Clos Scale-Out (cross-leaf oversubscription, ECMP hash polarization, PFC/ECN congestion)
    """

    name: str
    ranks_per_node: int
    scale_up_domain_size: int
    scale_up_tech: str
    scale_up_bw_uni_gbs: float
    scale_up_alpha_us: float
    scale_up_barrier_us: float = 1.2
    scale_up_multicast: bool = True
    scale_up_symmem: bool = True
    leaf_radix_gpus: int = 256
    leaf_tech: str = "InfiniBand-NDR-400G"
    leaf_bw_uni_gbs_per_gpu: float = 50.0
    leaf_alpha_us: float = 3.0
    spine_oversubscription: float = 1.0
    spine_alpha_us: float = 6.5
    ecmp_collision_derate: float = 0.90
    pfc_congestion_penalty: float = 0.05
    supports_sharp: bool = True
    comm_sms_scale_up: int = 2
    comm_sms_scale_out: int = 8
    default_gpu: str = "h100"

    def __post_init__(self) -> None:
        _strict_int(self.ranks_per_node, "ranks_per_node", min_val=1)
        _strict_int(self.scale_up_domain_size, "scale_up_domain_size", min_val=1)
        _strict_int(self.leaf_radix_gpus, "leaf_radix_gpus", min_val=1)
        _strict_int(self.comm_sms_scale_up, "comm_sms_scale_up", min_val=0)
        _strict_int(self.comm_sms_scale_out, "comm_sms_scale_out", min_val=0)
        _strict_float(self.scale_up_bw_uni_gbs, "scale_up_bw_uni_gbs", exclusive_min=0.0)
        _strict_float(self.scale_up_alpha_us, "scale_up_alpha_us", min_val=0.0)
        _strict_float(self.scale_up_barrier_us, "scale_up_barrier_us", min_val=0.0)
        _strict_float(self.leaf_bw_uni_gbs_per_gpu, "leaf_bw_uni_gbs_per_gpu", exclusive_min=0.0)
        _strict_float(self.leaf_alpha_us, "leaf_alpha_us", min_val=0.0)
        _strict_float(self.spine_oversubscription, "spine_oversubscription", min_val=1.0)
        _strict_float(self.spine_alpha_us, "spine_alpha_us", min_val=0.0)
        _strict_float(self.ecmp_collision_derate, "ecmp_collision_derate", exclusive_min=0.0, max_val=1.0)
        _strict_float(self.pfc_congestion_penalty, "pfc_congestion_penalty", min_val=0.0, max_val=0.85)
        _strict_bool(self.scale_up_multicast, "scale_up_multicast")
        _strict_bool(self.scale_up_symmem, "scale_up_symmem")
        _strict_bool(self.supports_sharp, "supports_sharp")

    def effective_leaf_bw_gbs(self, congestion_load: float = 0.5) -> float:
        load = min(1.0, max(0.0, float(congestion_load)))
        return self.leaf_bw_uni_gbs_per_gpu * max(0.25, 1.0 - 0.5 * self.pfc_congestion_penalty * load)

    def effective_spine_bw_gbs(self, congestion_load: float = 1.0) -> float:
        load = min(1.0, max(0.0, float(congestion_load)))
        return (
            (self.leaf_bw_uni_gbs_per_gpu / self.spine_oversubscription)
            * self.ecmp_collision_derate
            * max(0.25, 1.0 - self.pfc_congestion_penalty * load)
        )

    def effective_spine_alpha_us(self, congestion_load: float = 1.0) -> float:
        load = min(1.0, max(0.0, float(congestion_load)))
        # Tail queuing inflation on oversubscribed / PFC-enabled Clos fabric
        infl = 1.0 + (self.spine_oversubscription - 1.0) * 0.45 + self.pfc_congestion_penalty * 2.5 * load
        return self.spine_alpha_us * infl

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["effective_leaf_bw_gbs"] = round(self.effective_leaf_bw_gbs(0.5), 3)
        d["effective_spine_bw_gbs"] = round(self.effective_spine_bw_gbs(1.0), 3)
        return d


CLUSTER_TOPOLOGY_PRESETS: dict[str, ClusterTopologySpec] = {
    "gb200_nvl72_ib_xdr": ClusterTopologySpec(
        name="gb200_nvl72_ib_xdr",
        ranks_per_node=4,
        scale_up_domain_size=72,
        scale_up_tech="NVLink5-NVSwitch-NVL72",
        scale_up_bw_uni_gbs=900.0,
        scale_up_alpha_us=1.4,
        scale_up_barrier_us=1.0,
        scale_up_multicast=True,
        scale_up_symmem=True,
        leaf_radix_gpus=576,
        leaf_tech="InfiniBand-XDR-800G",
        leaf_bw_uni_gbs_per_gpu=100.0,
        leaf_alpha_us=2.6,
        spine_oversubscription=1.0,
        spine_alpha_us=5.5,
        ecmp_collision_derate=0.92,
        pfc_congestion_penalty=0.04,
        supports_sharp=True,
        comm_sms_scale_up=2,
        comm_sms_scale_out=8,
        default_gpu="gb200",
    ),
    "h100_8gpu_ib_ndr_rail": ClusterTopologySpec(
        name="h100_8gpu_ib_ndr_rail",
        ranks_per_node=8,
        scale_up_domain_size=8,
        scale_up_tech="NVLink4-NVSwitch",
        scale_up_bw_uni_gbs=450.0,
        scale_up_alpha_us=1.8,
        scale_up_barrier_us=1.2,
        scale_up_multicast=True,
        scale_up_symmem=True,
        leaf_radix_gpus=256,
        leaf_tech="InfiniBand-NDR-400G",
        leaf_bw_uni_gbs_per_gpu=50.0,
        leaf_alpha_us=3.0,
        spine_oversubscription=1.0,
        spine_alpha_us=6.5,
        ecmp_collision_derate=0.90,
        pfc_congestion_penalty=0.05,
        supports_sharp=True,
        comm_sms_scale_up=2,
        comm_sms_scale_out=8,
        default_gpu="h100",
    ),
    "h100_8gpu_ib_ndr_oversub2x": ClusterTopologySpec(
        name="h100_8gpu_ib_ndr_oversub2x",
        ranks_per_node=8,
        scale_up_domain_size=8,
        scale_up_tech="NVLink4-NVSwitch",
        scale_up_bw_uni_gbs=450.0,
        scale_up_alpha_us=1.8,
        scale_up_barrier_us=1.2,
        scale_up_multicast=True,
        scale_up_symmem=True,
        leaf_radix_gpus=256,
        leaf_tech="InfiniBand-NDR-400G-2to1-Clos",
        leaf_bw_uni_gbs_per_gpu=50.0,
        leaf_alpha_us=3.2,
        spine_oversubscription=2.0,
        spine_alpha_us=8.0,
        ecmp_collision_derate=0.82,
        pfc_congestion_penalty=0.14,
        supports_sharp=False,
        comm_sms_scale_up=2,
        comm_sms_scale_out=8,
        default_gpu="h100",
    ),
    "b200_8gpu_roce400": ClusterTopologySpec(
        name="b200_8gpu_roce400",
        ranks_per_node=8,
        scale_up_domain_size=8,
        scale_up_tech="NVLink5-NVSwitch",
        scale_up_bw_uni_gbs=900.0,
        scale_up_alpha_us=1.4,
        scale_up_barrier_us=1.1,
        scale_up_multicast=True,
        scale_up_symmem=True,
        leaf_radix_gpus=256,
        leaf_tech="RoCEv2-400GbE",
        leaf_bw_uni_gbs_per_gpu=50.0,
        leaf_alpha_us=4.2,
        spine_oversubscription=2.0,
        spine_alpha_us=9.5,
        ecmp_collision_derate=0.78,
        pfc_congestion_penalty=0.18,
        supports_sharp=False,
        comm_sms_scale_up=2,
        comm_sms_scale_out=8,
        default_gpu="b200",
    ),
    "mi355x_8gpu_roce400": ClusterTopologySpec(
        name="mi355x_8gpu_roce400",
        ranks_per_node=8,
        scale_up_domain_size=8,
        scale_up_tech="AMD-XGMI-4",
        scale_up_bw_uni_gbs=538.0,
        scale_up_alpha_us=2.0,
        scale_up_barrier_us=1.4,
        scale_up_multicast=False,
        scale_up_symmem=True,
        leaf_radix_gpus=256,
        leaf_tech="RoCEv2-400GbE",
        leaf_bw_uni_gbs_per_gpu=50.0,
        leaf_alpha_us=4.2,
        spine_oversubscription=1.5,
        spine_alpha_us=9.0,
        ecmp_collision_derate=0.82,
        pfc_congestion_penalty=0.14,
        supports_sharp=False,
        comm_sms_scale_up=4,
        comm_sms_scale_out=10,
        default_gpu="mi355x",
    ),
    "tpu_v6e_pod": ClusterTopologySpec(
        name="tpu_v6e_pod",
        ranks_per_node=4,
        scale_up_domain_size=256,
        scale_up_tech="TPU-ICI-2D-Torus",
        scale_up_bw_uni_gbs=400.0,
        scale_up_alpha_us=0.6,
        scale_up_barrier_us=0.3,
        scale_up_multicast=True,
        scale_up_symmem=True,
        leaf_radix_gpus=1024,
        leaf_tech="DCN-400G",
        leaf_bw_uni_gbs_per_gpu=50.0,
        leaf_alpha_us=8.0,
        spine_oversubscription=2.0,
        spine_alpha_us=15.0,
        ecmp_collision_derate=0.90,
        pfc_congestion_penalty=0.05,
        supports_sharp=False,
        comm_sms_scale_up=0,
        comm_sms_scale_out=0,
        default_gpu="tpu_v6e",
    ),
}


@dataclass(frozen=True)
class ClusterStorageSpec:
    """Cluster storage hierarchy for checkpointing and KV offload."""

    name: str
    local_nvme_bw_gbs_per_node: float = 40.0
    local_nvme_4k_read_us: float = 45.0
    parallel_fs_bw_gbs_per_gpu: float = 1.5
    parallel_fs_cluster_cap_gbs: float = 1000.0
    parallel_fs_open_us: float = 500.0
    object_store_bw_gbs_per_gpu: float = 0.4
    object_store_cluster_cap_gbs: float = 400.0
    object_store_ttfb_ms: float = 25.0

    def __post_init__(self) -> None:
        _strict_float(self.local_nvme_bw_gbs_per_node, "local_nvme_bw_gbs_per_node", exclusive_min=0.0)
        _strict_float(self.local_nvme_4k_read_us, "local_nvme_4k_read_us", min_val=0.0)
        _strict_float(self.parallel_fs_bw_gbs_per_gpu, "parallel_fs_bw_gbs_per_gpu", exclusive_min=0.0)
        _strict_float(self.parallel_fs_cluster_cap_gbs, "parallel_fs_cluster_cap_gbs", exclusive_min=0.0)
        _strict_float(self.parallel_fs_open_us, "parallel_fs_open_us", min_val=0.0)
        _strict_float(self.object_store_bw_gbs_per_gpu, "object_store_bw_gbs_per_gpu", exclusive_min=0.0)
        _strict_float(self.object_store_cluster_cap_gbs, "object_store_cluster_cap_gbs", exclusive_min=0.0)
        _strict_float(self.object_store_ttfb_ms, "object_store_ttfb_ms", min_val=0.0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


CLUSTER_STORAGE_PRESETS: dict[str, ClusterStorageSpec] = {
    "tier1_lustre_nvme": ClusterStorageSpec(
        name="tier1_lustre_nvme",
        local_nvme_bw_gbs_per_node=48.0,
        local_nvme_4k_read_us=40.0,
        parallel_fs_bw_gbs_per_gpu=2.0,
        parallel_fs_cluster_cap_gbs=1200.0,
        parallel_fs_open_us=450.0,
        object_store_bw_gbs_per_gpu=0.5,
        object_store_cluster_cap_gbs=500.0,
        object_store_ttfb_ms=25.0,
    ),
    "cloud_weka_nvme": ClusterStorageSpec(
        name="cloud_weka_nvme",
        local_nvme_bw_gbs_per_node=36.0,
        local_nvme_4k_read_us=50.0,
        parallel_fs_bw_gbs_per_gpu=1.5,
        parallel_fs_cluster_cap_gbs=800.0,
        parallel_fs_open_us=600.0,
        object_store_bw_gbs_per_gpu=0.4,
        object_store_cluster_cap_gbs=400.0,
        object_store_ttfb_ms=30.0,
    ),
    "object_store_only": ClusterStorageSpec(
        name="object_store_only",
        local_nvme_bw_gbs_per_node=24.0,
        local_nvme_4k_read_us=65.0,
        parallel_fs_bw_gbs_per_gpu=0.3,
        parallel_fs_cluster_cap_gbs=250.0,
        parallel_fs_open_us=2000.0,
        object_store_bw_gbs_per_gpu=0.3,
        object_store_cluster_cap_gbs=250.0,
        object_store_ttfb_ms=40.0,
    ),
}


@dataclass(frozen=True)
class ClusterReliabilitySpec:
    """Cluster fault rate, straggler tail, and checkpoint recovery parameters."""

    gpu_afr: float = 0.12
    node_non_gpu_afr: float = 0.06
    restart_recovery_min: float = 12.0
    checkpoint_mode: str = "async_local_nvme"
    checkpoint_interval_min: float | None = None
    async_snapshot_pause_s: float = 2.0
    rank_jitter_cv: float = 0.015
    heavy_tail_prob_per_gpu_step: float = 2e-5
    heavy_tail_slowdown_frac: float = 0.25

    def __post_init__(self) -> None:
        _strict_float(self.gpu_afr, "gpu_afr", min_val=0.0, max_val=20.0)
        _strict_float(self.node_non_gpu_afr, "node_non_gpu_afr", min_val=0.0, max_val=20.0)
        _strict_float(self.restart_recovery_min, "restart_recovery_min", min_val=0.0)
        if self.checkpoint_mode not in _CHECKPOINT_MODES:
            raise ValueError(f"checkpoint_mode must be one of {_CHECKPOINT_MODES}, got {self.checkpoint_mode!r}")
        if self.checkpoint_interval_min is not None:
            _strict_float(self.checkpoint_interval_min, "checkpoint_interval_min", exclusive_min=0.0)
        _strict_float(self.async_snapshot_pause_s, "async_snapshot_pause_s", min_val=0.0)
        _strict_float(self.rank_jitter_cv, "rank_jitter_cv", min_val=0.0, max_val=1.0)
        _strict_float(self.heavy_tail_prob_per_gpu_step, "heavy_tail_prob_per_gpu_step", min_val=0.0, max_val=1.0)
        _strict_float(self.heavy_tail_slowdown_frac, "heavy_tail_slowdown_frac", min_val=0.0, max_val=10.0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def infer_cluster_topology(
    gpu: GPU | str | None = None,
    topology: ClusterTopologySpec | str | None = None,
) -> ClusterTopologySpec:
    """Resolve an explicit 4-tier topology preset or infer a matching cluster topology from the GPU."""
    if isinstance(topology, ClusterTopologySpec):
        return topology
    if isinstance(topology, str):
        key = topology.strip().lower().replace("-", "_")
        if key not in CLUSTER_TOPOLOGY_PRESETS:
            raise ValueError(
                f"unknown cluster topology {topology!r}; choose from {sorted(CLUSTER_TOPOLOGY_PRESETS)}"
            )
        return CLUSTER_TOPOLOGY_PRESETS[key]
    g = _resolve_gpu(gpu)
    low = g.name.lower()
    if "gb200" in low or "b300" in low:
        return CLUSTER_TOPOLOGY_PRESETS["gb200_nvl72_ib_xdr"]
    if "b200" in low or g.arch == "sm100":
        return CLUSTER_TOPOLOGY_PRESETS["b200_8gpu_roce400"]
    if g.arch in ("cdna3", "cdna4") or "mi3" in low:
        return CLUSTER_TOPOLOGY_PRESETS["mi355x_8gpu_roce400"]
    if g.arch.startswith("tpu_"):
        return CLUSTER_TOPOLOGY_PRESETS["tpu_v6e_pod"]
    return CLUSTER_TOPOLOGY_PRESETS["h100_8gpu_ib_ndr_rail"]


def infer_cluster_storage(storage: ClusterStorageSpec | str | None = None) -> ClusterStorageSpec:
    if isinstance(storage, ClusterStorageSpec):
        return storage
    if storage is None:
        return CLUSTER_STORAGE_PRESETS["tier1_lustre_nvme"]
    key = storage.strip().lower().replace("-", "_")
    if key not in CLUSTER_STORAGE_PRESETS:
        raise ValueError(f"unknown cluster storage {storage!r}; choose from {sorted(CLUSTER_STORAGE_PRESETS)}")
    return CLUSTER_STORAGE_PRESETS[key]


# ---------------------------------------------------------------------------
# 2. Extreme-Value Straggler & Queuing Math Helpers (Pure Stdlib, Zero Overflow)
# ---------------------------------------------------------------------------

def _expected_normal_max_z(n: int) -> float:
    """Expected maximum E[max_{i=1..n} Z_i] of n i.i.d. standard normal variables."""
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0 / math.sqrt(math.pi)  # 0.56419
    if n == 3:
        return 0.8462843753
    ln_n = math.log(float(n))
    s = math.sqrt(2.0 * ln_n)
    # Tight Gumbel/Cramer extreme-value expansion (smooth & strictly increasing for n >= 4)
    return max(0.85, s - (math.log(ln_n) + math.log(4.0 * math.pi)) / (2.0 * s))


def _normal_quantile(p: float) -> float:
    """Acklam rational approximation to standard normal quantile Phi^{-1}(p)."""
    if p <= 0.0:
        return -8.0
    if p >= 1.0:
        return 8.0
    if abs(p - 0.5) < 1e-12:
        return 0.0
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def _straggler_multiplier(
    n_ranks: int,
    jitter_cv: float,
    heavy_tail_prob: float,
    heavy_tail_slowdown: float,
    quantile_p: float | None = None,
) -> tuple[float, float, float]:
    """Return `(total_mult, jitter_mult, heavy_tail_mult)` across `n_ranks` synchronous barriers."""
    if n_ranks <= 1:
        return 1.0, 1.0, 1.0
    if quantile_p is None:
        z = _expected_normal_max_z(n_ranks)
    else:
        # Quantile of max of N i.i.d. N(0,1): Phi^{-1}(p^{1/N})
        p_rank = math.exp(math.log(max(1e-12, min(1.0 - 1e-12, quantile_p))) / float(n_ranks))
        z = max(0.0, _normal_quantile(p_rank))
    jitter_mult = 1.0 + max(0.0, jitter_cv) * z
    # Probability that at least one of n_ranks experiences a transient tail event in a step
    p_any = 1.0 - math.exp(-float(n_ranks) * max(0.0, heavy_tail_prob))
    if quantile_p is not None and quantile_p >= 0.95:
        # At P95/P99, if p_any exceeds (1 - quantile_p), tail event enters the quantile directly
        heavy_mult = 1.0 + heavy_tail_slowdown if p_any >= (1.0 - quantile_p) else (1.0 + p_any * heavy_tail_slowdown)
    else:
        heavy_mult = 1.0 + p_any * max(0.0, heavy_tail_slowdown)
    return jitter_mult * heavy_mult, jitter_mult, heavy_mult


def _erlang_c(servers: int, rho: float) -> float:
    """Overflow-safe Erlang-C waiting probability P(wait > 0) for M/M/c via Erlang-B recursion."""
    c = max(1, int(servers))
    if rho <= 0.0:
        return 0.0
    if rho >= 1.0:
        return 1.0
    offered_load = float(c) * rho
    # Numerically stable recurrence for B(k, a), valid up to c = 100,000+ without overflow
    b = 1.0
    if c <= 4096:
        for k in range(1, c + 1):
            b = (offered_load * b) / (float(k) + offered_load * b)
    else:
        # Halfin-Whitt heavy-traffic normal approximation for huge server counts c > 4096
        beta = (1.0 - rho) * math.sqrt(float(c))
        if beta > 8.0:
            return 0.0
        # Standard normal CDF/PDF ratio approximation
        phi_pdf = math.exp(-0.5 * beta * beta) / math.sqrt(2.0 * math.pi)
        phi_cdf = 0.5 * (1.0 + math.erf(beta / math.sqrt(2.0)))
        return 1.0 / (1.0 + beta * phi_cdf / max(phi_pdf, 1e-12))
    denom = 1.0 - rho * (1.0 - b)
    return min(1.0, max(0.0, b / max(denom, 1e-12)))


def _ggc_wait_quantiles_ms(
    mean_service_ms: float,
    service_cv: float,
    arrival_cv: float,
    servers: int,
    rho: float,
) -> dict[str, float]:
    """Allen-Cunneen G/G/c mean and P50/P95/P99 waiting time estimates in milliseconds."""
    if rho <= 0.0 or mean_service_ms <= 0.0:
        return {"p_wait": 0.0, "wait_mean_ms": 0.0, "wait_p50_ms": 0.0, "wait_p95_ms": 0.0, "wait_p99_ms": 0.0}
    if rho >= 0.9999:
        cap = mean_service_ms * 1000.0
        return {"p_wait": 1.0, "wait_mean_ms": cap, "wait_p50_ms": cap, "wait_p95_ms": cap, "wait_p99_ms": cap}
    pq = _erlang_c(servers, rho)
    variability = 0.5 * (arrival_cv * arrival_cv + service_cv * service_cv)
    w_mean = pq * variability * (mean_service_ms / (float(servers) * (1.0 - rho)))
    w_cond = (w_mean / pq) if pq > 1e-12 else 0.0

    def _q(p: float) -> float:
        tail = 1.0 - p
        if pq <= tail or w_cond <= 0.0:
            return 0.0
        return w_cond * math.log(pq / tail)

    return {
        "p_wait": pq,
        "wait_mean_ms": w_mean,
        "wait_p50_ms": _q(0.50),
        "wait_p95_ms": _q(0.95),
        "wait_p99_ms": _q(0.99),
    }


def _lognormal_quantile(mean: float, cv: float, p: float) -> float:
    if mean <= 0.0:
        return 0.0
    if cv <= 1e-6:
        return mean
    sigma2 = math.log(1.0 + cv * cv)
    sigma = math.sqrt(sigma2)
    mu = math.log(mean) - 0.5 * sigma2
    return math.exp(mu + sigma * _normal_quantile(p))


def _percentile(sorted_vals: Sequence[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, p)) * float(len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - float(lo)
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


# ---------------------------------------------------------------------------
# 3. Modern AI-Cluster "Numbers Everyone Should Know" Latency Hierarchy
# ---------------------------------------------------------------------------

def cluster_latency_numbers(
    gpu: GPU | str | None = None,
    *,
    topology: ClusterTopologySpec | str | None = None,
    storage: ClusterStorageSpec | str | None = None,
    world_size: int = 1024,
    llm_config: LLMConfig | None = None,
    prompt_len: int = 4096,
    kv_dtype: str = "fp8",
    reliability: ClusterReliabilitySpec | None = None,
    cross_dc_rtt_ms: float = 65.0,
) -> dict[str, Any]:
    """Generate an AI-cluster 'Numbers Every Systems Engineer Should Know' latency & bandwidth hierarchy.

    Inspired by Jeff Dean's classic Stanford EE380 latency table, parametrized dynamically
    by the target GPU, 4-tier cluster fabric, storage tier, world size, and reference LLM KV payload.
    """
    ws = _strict_int(world_size, "world_size", min_val=1)
    plen = _strict_int(prompt_len, "prompt_len", min_val=1)
    wan_ms = _strict_float(cross_dc_rtt_ms, "cross_dc_rtt_ms", exclusive_min=0.0)
    g = _resolve_gpu(gpu)
    topo = infer_cluster_topology(g, topology)
    stor = infer_cluster_storage(storage)
    rel = reliability or ClusterReliabilitySpec()
    cfg = llm_config or deepseek_v3_config()
    kv_bpe = dtype_bytes(kv_dtype)

    # On-chip latency baselines by arch (SPEC / architectural microbenchmark norms)
    is_tpu = g.arch.startswith("tpu_")
    is_cpu = g.vendor == "cpu"
    reg_ns = 0.5 if is_cpu else 0.6
    smem_ns = 1.5 if is_cpu else (8.0 if is_tpu else 18.0)
    l2_ns = 12.0 if is_cpu else (65.0 if is_tpu else 140.0)
    hbm_ns = 100.0 if is_cpu else (380.0 if g.BW >= 4000e9 else 450.0)
    hbm_bw_gbs = g.BW / 1e9
    l2_bw_gbs = float(g.l2_bw_gbs)
    host_bw_gbs = max(12.5, float(g.host_bw_gbs))
    host_1mb_ns = (_MIB / (host_bw_gbs * 1e9)) * 1e9

    eff_leaf_bw = topo.effective_leaf_bw_gbs(0.5)
    eff_spine_bw = topo.effective_spine_bw_gbs(1.0)
    eff_spine_alpha_us = topo.effective_spine_alpha_us(1.0)

    # Reference 1-sequence KV transfer payload (exact MLA vs GQA via LLMConfig)
    full_layers = max(1, cfg.n_layers // max(1, cfg.full_attention_interval))
    kv_per_tok_bytes = float(full_layers * cfg.kv_elements_per_token_per_layer()) * float(kv_bpe)
    kv_1seq_bytes = float(plen) * float(kv_per_tok_bytes)
    kv_1seq_mib = kv_1seq_bytes / _MIB
    kv_su_ns = (topo.scale_up_alpha_us * 1e3) + (kv_1seq_bytes / (topo.scale_up_bw_uni_gbs * 1e9)) * 1e9
    kv_rdma_ns = (eff_spine_alpha_us * 1e3) + (kv_1seq_bytes / (eff_spine_bw * 1e9)) * 1e9

    # Parallel FS checkpoint flush for the actual reference model's full unique state (weights + AdamW FP32 states)
    n_nodes = max(1, math.ceil(ws / topo.ranks_per_node))
    pinfo_ref = _model_param_summary(cfg)
    ckpt_ref_bytes = pinfo_ref["total_params"] * (kv_bpe + 12.0)
    ckpt_ref_gib = ckpt_ref_bytes / _GIB
    fs_eff_gbs = min(float(ws) * stor.parallel_fs_bw_gbs_per_gpu, stor.parallel_fs_cluster_cap_gbs)
    fs_ckpt_ns = (stor.parallel_fs_open_us * 1e3) + (ckpt_ref_bytes / (fs_eff_gbs * 1e9)) * 1e9
    nvme_1gb_ns = (stor.local_nvme_4k_read_us * 1e3) + ((_GIB) / (stor.local_nvme_bw_gbs_per_node * 1e9)) * 1e9

    # Straggler barrier lag on a reference 100 ms synchronous training step across world_size GPUs
    strag_mult, _, _ = _straggler_multiplier(
        ws, rel.rank_jitter_cv, rel.heavy_tail_prob_per_gpu_step, rel.heavy_tail_slowdown_frac
    )
    strag_lag_ns = 100_000_000.0 * max(0.0, strag_mult - 1.0)

    # Cluster MTBF & restart downtime at world_size GPUs
    lambda_hr = (float(ws) * rel.gpu_afr + float(n_nodes) * rel.node_non_gpu_afr) / _HOURS_PER_YEAR
    mtbf_hr = (1.0 / lambda_hr) if lambda_hr > 0.0 else 1e6
    restart_ns = rel.restart_recovery_min * 60.0 * 1e9
    mtbf_ns = mtbf_hr * 3600.0 * 1e9

    raw_rows = [
        (
            "T0_register",
            "Register file operand read",
            reg_ns,
            None,
            "L1 cache reference (0.5 ns)",
            "SPEC",
            "Keep reduction accumulators and tile fragments in registers.",
        ),
        (
            "T0_smem_l1",
            "SMEM / L1 cache hit (bank-conflict-free)",
            smem_ns,
            round(float(g.sm_count) * 128.0 * 1.6, 1),
            "L2 cache reference (7 ns)",
            "SPEC",
            "Tile Q/K/V and GEMM blocks in SMEM with CuTe XOR swizzle.",
        ),
        (
            "T0_l2_hit",
            f"GPU L2 cache slice hit ({g.l2_bytes / 1e6:.0f} MB)",
            l2_ns,
            round(l2_bw_gbs, 1),
            "Mutex lock/unlock (25 ns)",
            "SPEC",
            "Reuse recurrent weights / L2-resident KV chunks before spilling to HBM.",
        ),
        (
            "T0_hbm",
            f"HBM / main VRAM access ({hbm_bw_gbs:.0f} GB/s)",
            hbm_ns,
            round(hbm_bw_gbs, 1),
            "Main memory reference (100 ns)",
            "SPEC",
            "~20x slower than SMEM: fuse elementwise ops to avoid extra HBM round-trips.",
        ),
        (
            "T0_cuda_graph",
            "CUDA Graph kernel launch (tau_graph)",
            g.tau_graph * 1e9,
            None,
            "Compress 1K bytes (3,000 ns)",
            "SPEC",
            "Small decode kernels become launch-bound without CUDA Graphs.",
        ),
        (
            "T1_scale_up",
            f"Scale-Up hop: {topo.scale_up_tech} (domain={topo.scale_up_domain_size} GPUs)",
            topo.scale_up_alpha_us * 1e3,
            round(topo.scale_up_bw_uni_gbs, 1),
            "Send 2K over 1 Gbps net (20 us)",
            "SPEC",
            "Keep TP (and Wide-EP where possible, e.g. NVL72) strictly inside this domain.",
        ),
        (
            "T0_eager_launch",
            "Eager Python/CUDA kernel launch (tau_eager)",
            g.tau_eager * 1e9,
            None,
            "Send 2K over 1 Gbps net (20 us)",
            "SPEC",
            "Avoid eager launch loops for small-batch decode or recurrent steps.",
        ),
        (
            "T1_host_1mib",
            f"Host DRAM <-> GPU 1 MiB transfer ({host_bw_gbs:.0f} GB/s)",
            host_1mb_ns,
            round(host_bw_gbs, 1),
            "Read 1 MB seq from memory (250 us)",
            "DERIVED",
            "Grace C2C (450 GB/s) is ~8x faster than PCIe5 (56 GB/s) for offload/async ckpt.",
        ),
        (
            "T2_leaf_rdma",
            f"Leaf-rail RDMA 1-hop: {topo.leaf_tech} (radix={topo.leaf_radix_gpus} GPUs)",
            topo.leaf_alpha_us * 1e3,
            round(eff_leaf_bw, 1),
            "Send 2K over 1 Gbps net (20 us)",
            "SPEC",
            "Rail-aligned DP/EP traffic stays within leaf switch; ~5-18x slower BW than NVLink.",
        ),
        (
            "T3_spine_rdma",
            f"Spine/Clos cross-leaf RDMA ({topo.spine_oversubscription:.1f}:1 oversub, ECMP={topo.ecmp_collision_derate:.2f})",
            eff_spine_alpha_us * 1e3,
            round(eff_spine_bw, 1),
            "Round trip within same DC (500 us)",
            "DERIVED",
            "Spine oversubscription + ECMP/PFC derate governs Wide-EP + FSDP congestion.",
        ),
        (
            "T4_local_nvme_4k",
            "Local NVMe 4 KiB random read",
            stor.local_nvme_4k_read_us * 1e3,
            round(stor.local_nvme_bw_gbs_per_node, 1),
            "Disk seek (10,000,000 ns / 10 ms)",
            "SPEC",
            "~220x faster than spinning disk seek; viable for async local checkpoint staging.",
        ),
        (
            "T3_kv_transfer_1seq",
            f"PD KV-cache transfer: 1 seq ({kv_1seq_mib:.1f} MiB, {cfg.name} L0={plen}, {kv_dtype}) via Spine RDMA",
            kv_rdma_ns,
            round(eff_spine_bw, 1),
            "Read 1 MB seq from disk (20 ms)",
            "DERIVED",
            f"Scale-up NVLink takes {_fmt_ns(kv_su_ns)} vs Spine RDMA {_fmt_ns(kv_rdma_ns)} ({kv_rdma_ns / max(kv_su_ns, 1.0):.1f}x).",
        ),
        (
            "T4_straggler_100ms",
            f"Synchronous step straggler tail across N={ws:,} GPUs (on 100 ms step)",
            strag_lag_ns,
            None,
            "Read 1 MB seq from disk (20 ms)",
            "ESTIMATED",
            f"Expected max-rank lag adds +{(strag_mult - 1.0) * 100.0:.2f}% per barrier (~sqrt(2 ln N)).",
        ),
        (
            "T4_nvme_1gb",
            f"Local NVMe 1 GiB sequential read/write ({stor.local_nvme_bw_gbs_per_node:.0f} GB/s/node)",
            nvme_1gb_ns,
            round(stor.local_nvme_bw_gbs_per_node, 1),
            "Read 1 MB seq from disk (20 ms)",
            "DERIVED",
            "Stage optimizer checkpoints to local NVMe first to keep GPU pause < 3 s.",
        ),
        (
            "T5_cross_dc_wan",
            "Cross-DC / cross-region WAN packet RTT",
            wan_ms * 1e6,
            None,
            "CA -> Netherlands -> CA (150 ms)",
            "SPEC",
            "~50,000x slower than NVLink: synchronous TP/EP cannot cross WAN; use async outer-sync.",
        ),
        (
            "T4_pfs_ckpt_model",
            f"Parallel FS full checkpoint write ({ckpt_ref_gib:,.0f} GiB {cfg.name} state, {fs_eff_gbs:.0f} GB/s cap)",
            fs_ckpt_ns,
            round(fs_eff_gbs, 1),
            "Cluster persistent checkpoint I/O",
            "DERIVED",
            "Blocking all GPUs on shared FS stalls scale linearly with model state; use async NVMe staging.",
        ),
        (
            "T5_fault_recovery",
            f"Fault detect + spare swap + checkpoint restart (N={ws:,} GPUs, MTBF={mtbf_hr:.2f} hr)",
            restart_ns,
            None,
            "Cluster-scale reliability recovery",
            "ESTIMATED",
            f"At {ws:,} GPUs (~{24.0 / max(mtbf_hr, 1e-6):.2f} interrupts/day), restart time dominates ETTR.",
        ),
    ]

    entries: list[dict[str, Any]] = []
    for tier, label, lat_ns, bw_gbs, jd_ref, prov, note in sorted(raw_rows, key=lambda r: r[2]):
        entries.append(
            {
                "tier": tier,
                "label": label,
                "latency_ns": round(lat_ns, 3),
                "latency_human": _fmt_ns(lat_ns),
                "log10_ns": round(math.log10(max(lat_ns, 1e-3)), 3),
                "bandwidth_gbs": bw_gbs,
                "ratio_vs_smem": round(lat_ns / max(smem_ns, 1e-6), 2),
                "ratio_vs_hbm": round(lat_ns / max(hbm_ns, 1e-6), 2),
                "jeff_dean_2012_analog": jd_ref,
                "provenance": prov,
                "implication": note,
            }
        )

    return _sanitize_json(
        {
            "kind": "cluster_latency_numbers",
            "device": g.name,
            "topology": topo.to_dict(),
            "storage": stor.to_dict(),
            "world_size": ws,
            "reference_model": cfg.name,
            "reference_prompt_len": plen,
            "reference_kv_dtype": kv_dtype,
            "reference_kv_1seq_MiB": round(kv_1seq_mib, 3),
            "cluster_mtbf_hours": round(mtbf_hr, 3),
            "cluster_mtbf_ns": round(mtbf_ns, 1),
            "entries": entries,
        }
    )


def format_cluster_latency_numbers(report: Mapping[str, Any]) -> str:
    """Format the AI-cluster latency hierarchy as a clean Jeff-Dean-style ASCII table."""
    lines = [
        f"Numbers Every AI Systems Engineer Should Know ({report['device']} | {report['topology']['name']} | N={report['world_size']:,} GPUs)",
        "=" * 116,
        f"{'Operation':<62} {'Latency':>12} {'x HBM':>11} {'BW(GB/s)':>10} {'Prov':>10}",
        "-" * 116,
    ]
    for e in report["entries"]:
        bw = f"{e['bandwidth_gbs']:.1f}" if e["bandwidth_gbs"] is not None else "-"
        ratio = f"{e['ratio_vs_hbm']:.2f}x" if e["ratio_vs_hbm"] < 1e5 else f"{e['ratio_vs_hbm']:.1e}x"
        lbl = e["label"][:60]
        lines.append(f"{lbl:<62} {e['latency_human']:>12} {ratio:>11} {bw:>10} {e['provenance']:>10}")
    lines.append("-" * 116)
    lines.append(
        f"Reference KV (1 seq, {report['reference_model']}, L0={report['reference_prompt_len']}, {report['reference_kv_dtype']}): "
        f"{report['reference_kv_1seq_MiB']:.2f} MiB | Estimated Cluster MTBF: {report['cluster_mtbf_hours']:.2f} hr"
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 4. 4-Tier Congestion-Aware Collective Engine
# ---------------------------------------------------------------------------

def analyze_cluster_collective(
    op: str,
    msg_bytes: float,
    n_ranks: int,
    topology: ClusterTopologySpec | str | GPU,
    *,
    rank_stride: int = 1,
    skew_factor: float = 1.0,
    concurrent_fabric_share: float = 1.0,
    congestion_load: float = 0.7,
    use_symmetric_mem: bool = False,
    hierarchical_overlap: bool = True,
) -> dict[str, Any]:
    """Model a collective across 3 network tiers (Scale-Up, Leaf Rail, Spine Clos).

    Captures NVL72 / XGMI / ICI scale-up domains, leaf rail locality, spine oversubscription,
    ECMP hash polarization, PFC congestion penalties, and concurrent multi-collective fabric sharing.
    """
    if op not in _COLLECTIVE_OPS:
        raise ValueError(f"unknown collective op {op!r}; choose from {_COLLECTIVE_OPS}")
    mbytes = _strict_float(msg_bytes, "msg_bytes", min_val=0.0)
    ranks = _strict_int(n_ranks, "n_ranks", min_val=1)
    stride = _strict_int(rank_stride, "rank_stride", min_val=1)
    skew = max(1.0, _strict_float(skew_factor, "skew_factor", min_val=1.0))
    fab_share = _strict_float(concurrent_fabric_share, "concurrent_fabric_share", exclusive_min=0.0, max_val=1.0)
    cong = _strict_float(congestion_load, "congestion_load", min_val=0.0, max_val=1.0)
    topo = infer_cluster_topology(topology) if isinstance(topology, GPU) else infer_cluster_topology(None, topology)

    if ranks <= 1 or mbytes <= 0.0:
        return {
            "op": op,
            "n_ranks": ranks,
            "rank_stride": stride,
            "msg_bytes": mbytes,
            "tiers_crossed": ["none"],
            "local_scale_up_ranks": 1,
            "local_leaf_ranks": 1,
            "num_leaves_spanned": 1,
            "T_scale_up_us": 0.0,
            "T_leaf_us": 0.0,
            "T_spine_us": 0.0,
            "T_latency_us": 0.0,
            "T_bandwidth_us": 0.0,
            "T_collective_us": 0.0,
            "hbm_comm_bytes_per_rank": 0.0,
            "link_bytes_scale_up": 0.0,
            "link_bytes_leaf": 0.0,
            "link_bytes_spine": 0.0,
            "comm_sms_used": 0,
            "effective_bw_gbs": 0.0,
            "provenance": "DERIVED",
        }

    su_size = topo.scale_up_domain_size
    leaf_size = max(su_size, topo.leaf_radix_gpus)
    local_su = min(ranks, max(1, su_size // stride))
    local_leaf = min(ranks, max(local_su, leaf_size // stride))
    su_domains_in_leaf = max(1, math.ceil(local_leaf / local_su))
    num_leaves = max(1, math.ceil(ranks / local_leaf))

    bw_su_bp_us = topo.scale_up_bw_uni_gbs * 1000.0
    bw_leaf_bp_us = topo.effective_leaf_bw_gbs(cong) * fab_share * 1000.0
    bw_spine_bp_us = topo.effective_spine_bw_gbs(cong) * fab_share * 1000.0
    spine_alpha_us = topo.effective_spine_alpha_us(cong)

    t_su_lat = t_su_bw = vol_su = 0.0
    t_leaf_lat = t_leaf_bw = vol_leaf = 0.0
    t_spine_lat = t_spine_bw = vol_spine = 0.0

    def _ring_or_tree(c_op: str, payload: float, k: int, alpha: float, barrier: float, bw_bp_us: float, mcast: bool) -> tuple[float, float, float]:
        if k <= 1 or payload <= 0.0:
            return 0.0, 0.0, 0.0
        hops = (k - 1).bit_length()
        part = float(k - 1) / float(k) * payload
        if c_op == "all_reduce":
            if mcast:
                return alpha + barrier, payload / bw_bp_us, payload
            step = 0.5 * alpha + barrier
            ring = (2.0 * float(k - 1) * step, 2.0 * part / bw_bp_us, 2.0 * part)
            tree = (2.0 * float(hops) * step, 2.0 * payload / bw_bp_us, 2.0 * payload)
            return min((ring, tree), key=lambda x: x[0] + x[1])
        vol = part
        step = 0.5 * alpha + barrier
        return float(hops) * step, vol / bw_bp_us, vol

    if op == "p2p":
        if stride < su_size:
            t_su_lat, t_su_bw, vol_su = topo.scale_up_alpha_us, mbytes / bw_su_bp_us, mbytes
        elif stride < leaf_size:
            t_leaf_lat, t_leaf_bw, vol_leaf = topo.leaf_alpha_us, mbytes / bw_leaf_bp_us, mbytes
        else:
            t_spine_lat, t_spine_bw, vol_spine = spine_alpha_us, mbytes / bw_spine_bp_us, mbytes
    elif op == "all_to_all":
        f_su = float(local_su - 1) / float(ranks)
        f_leaf = float(local_leaf - local_su) / float(ranks)
        f_spine = float(ranks - local_leaf) / float(ranks)
        cap = float(ranks - 1) * mbytes
        vol_su = min(cap, skew * f_su * mbytes)
        vol_leaf = min(max(0.0, cap - vol_su), skew * f_leaf * mbytes)
        vol_spine = min(max(0.0, cap - vol_su - vol_leaf), skew * f_spine * mbytes)
        if f_su > 0.0:
            t_su_lat = topo.scale_up_alpha_us + (0.0 if (use_symmetric_mem and topo.scale_up_symmem) else topo.scale_up_barrier_us)
            t_su_bw = vol_su / bw_su_bp_us
        if f_leaf > 0.0:
            hops_l = max(1, (su_domains_in_leaf - 1).bit_length())
            t_leaf_lat = topo.leaf_alpha_us * (1.0 + 0.25 * float(hops_l - 1))
            t_leaf_bw = vol_leaf / bw_leaf_bp_us
        if f_spine > 0.0:
            hops_s = max(1, (num_leaves - 1).bit_length())
            t_spine_lat = spine_alpha_us * (1.0 + 0.25 * float(hops_s - 1))
            t_spine_bw = vol_spine / bw_spine_bp_us
    else:
        # Hierarchical 3-tier collective: Scale-Up -> Leaf Rail (striped across local_su rails) -> Spine Clos
        mcast_su = topo.scale_up_multicast and (use_symmetric_mem or topo.scale_up_symmem)
        t_su_lat, t_su_bw, vol_su = _ring_or_tree(
            op, mbytes, local_su, topo.scale_up_alpha_us, topo.scale_up_barrier_us, bw_su_bp_us, mcast_su
        )
        # Rail-optimized striping: each rank in the local scale-up domain carries 1/local_su of the cross-domain payload
        rail_stripe = float(local_su)
        sharp_leaf = topo.supports_sharp and op == "all_reduce"
        if su_domains_in_leaf > 1:
            t_leaf_lat, t_leaf_bw, vol_leaf = _ring_or_tree(
                op, mbytes / rail_stripe, su_domains_in_leaf, topo.leaf_alpha_us, 1.0, bw_leaf_bp_us, sharp_leaf
            )
        if num_leaves > 1:
            sharp_spine = topo.supports_sharp and op == "all_reduce" and topo.spine_oversubscription <= 1.05
            t_spine_lat, t_spine_bw, vol_spine = _ring_or_tree(
                op, mbytes / rail_stripe, num_leaves, spine_alpha_us, 1.5, bw_spine_bp_us, sharp_spine
            )

    t_su = t_su_lat + t_su_bw
    t_leaf = t_leaf_lat + t_leaf_bw
    t_spine = t_spine_lat + t_spine_bw
    t_nic = t_leaf + t_spine
    if op == "all_to_all" and hierarchical_overlap and t_su > 0.0 and t_nic > 0.0:
        # DeepEP-style dual-path overlap between intra-domain NVLink and inter-domain RDMA NICs
        t_total = max(t_su, t_nic) + 0.15 * min(t_su, t_nic)
    else:
        t_total = t_su + t_nic

    crosses_scale_out = (t_leaf > 0.0) or (t_spine > 0.0)
    tiers_crossed: list[str] = []
    if t_su > 0.0:
        tiers_crossed.append("scale_up")
    if t_leaf > 0.0:
        tiers_crossed.append("leaf_rail")
    if t_spine > 0.0:
        tiers_crossed.append("spine_clos")
    if not tiers_crossed:
        tiers_crossed.append("none")

    total_vol = vol_su + vol_leaf + vol_spine
    sms = topo.comm_sms_scale_out if crosses_scale_out else topo.comm_sms_scale_up
    eff_bw = (total_vol / (t_total * 1000.0)) if t_total > 0.0 else 0.0

    return {
        "op": op,
        "n_ranks": ranks,
        "rank_stride": stride,
        "msg_bytes": mbytes,
        "tiers_crossed": tiers_crossed,
        "local_scale_up_ranks": local_su,
        "local_leaf_ranks": local_leaf,
        "num_leaves_spanned": num_leaves,
        "T_scale_up_us": round(t_su, 3),
        "T_leaf_us": round(t_leaf, 3),
        "T_spine_us": round(t_spine, 3),
        "T_latency_us": round(t_su_lat + t_leaf_lat + t_spine_lat, 3),
        "T_bandwidth_us": round(t_su_bw + t_leaf_bw + t_spine_bw, 3),
        "T_collective_us": round(t_total, 3),
        "hbm_comm_bytes_per_rank": 2.0 * total_vol,
        "link_bytes_scale_up": vol_su,
        "link_bytes_leaf": vol_leaf,
        "link_bytes_spine": vol_spine,
        "comm_sms_used": sms,
        "effective_bw_gbs": round(eff_bw, 3),
        "provenance": "DERIVED",
    }


# ---------------------------------------------------------------------------
# 5. 1,000-10,000+ GPU Production Training Loops (DualPipe, DeepEP, Straggler, ETTR)
# ---------------------------------------------------------------------------

def _model_param_summary(cfg: LLMConfig) -> dict[str, float]:
    n_moe = cfg.effective_moe_layers() if cfg.is_moe else 0
    n_dense = max(0, int(cfg.n_layers) - n_moe)
    expert_unit = float(cfg.d_model * (cfg.d_expert or cfg.d_ff) * cfg.mlp_matrix_count) if cfg.is_moe else 0.0
    all_experts_layer = float(cfg.n_routed_experts) * expert_unit
    active_experts_layer = float(min(cfg.top_k, cfg.n_routed_experts)) * expert_unit
    attn_params = float(cfg.full_attn_param_count())
    dense_ffn_params = float(cfg.d_model * cfg.d_ff * cfg.mlp_matrix_count)
    shared_ffn_params = float(cfg.n_shared_experts * cfg.d_model * (cfg.d_expert or cfg.d_ff) * cfg.mlp_matrix_count) if cfg.is_moe else 0.0
    router_params = float(cfg.d_model * cfg.n_routed_experts) if cfg.is_moe else 0.0
    backbone_total_layers = (
        float(n_dense) * (attn_params + dense_ffn_params)
        + float(n_moe) * (attn_params + shared_ffn_params + router_params)
    )
    backbone_layer_avg = backbone_total_layers / float(max(1, cfg.n_layers))
    routed_experts_total = float(n_moe) * all_experts_layer
    active_experts_total = float(n_moe) * active_experts_layer
    embed_params = float(cfg.vocab_size * cfg.d_model * (1 if cfg.tie_word_embeddings else 2))
    total_params = backbone_total_layers + routed_experts_total + embed_params
    active_params = backbone_total_layers + active_experts_total + float(cfg.vocab_size * cfg.d_model)
    return {
        "n_moe_layers": float(n_moe),
        "n_dense_layers": float(n_dense),
        "expert_unit": expert_unit,
        "all_experts_layer": all_experts_layer,
        "active_experts_layer": active_experts_layer,
        "backbone_layer": backbone_layer_avg,
        "backbone_total_layers": backbone_total_layers,
        "routed_experts_total": routed_experts_total,
        "embed_params": embed_params,
        "total_params": total_params,
        "active_params": active_params,
        "ff_width": float(cfg.d_ff),
    }


def _eval_cluster_training_core(
    cfg: LLMConfig,
    gpu: GPU,
    topo: ClusterTopologySpec,
    stor: ClusterStorageSpec,
    rel: ClusterReliabilitySpec,
    *,
    world_size: int,
    dp: int,
    tp: int,
    pp: int,
    cp: int,
    ep: int,
    zero_stage: int,
    seq_len: int,
    global_batch_seqs: int,
    micro_batch_seqs: int,
    quant: LLMQuantSpec,
    pipeline_schedule: str,
    vpp_chunks: int,
    deepep_overlap: bool,
    sequence_parallel: bool,
    activation_checkpointing: str,
    moe_skew_factor: float,
    vram_reserve_gib: float,
    compute_eff_scale: float = 1.0,
) -> dict[str, Any]:
    """Core deterministic cluster training evaluator (used by main API and ROI sensitivity sweeps)."""
    pinfo = _model_param_summary(cfg)
    layers_per_stage = math.ceil(cfg.n_layers / pp)
    moe_layers_stage = math.ceil(pinfo["n_moe_layers"] / pp) if cfg.is_moe else 0
    full_attn_layers_stage = math.ceil((cfg.n_layers // max(1, cfg.full_attention_interval)) / pp)
    b_w = quant.weight_bytes_per_elem()
    b_a = quant.act_bytes_per_elem()
    # Global microbatch math
    seqs_per_dp = max(1, math.ceil(global_batch_seqs / dp))
    mbs = min(micro_batch_seqs, seqs_per_dp)
    num_microbatches = max(1, math.ceil(seqs_per_dp / mbs))
    global_tokens_step = int(global_batch_seqs) * int(seq_len)
    local_seq = max(1, math.ceil(seq_len / cp))
    local_tokens_mb = mbs * local_seq

    # FLOPs per microbatch on this stage (Forward + Backward + optional rematerialization)
    remat_mult = {"none": 3.0, "selective": 3.33, "full": 4.0}[activation_checkpointing]
    # Standard 2*P_active per token for GEMM forward + attention 4*L*S^2*d_attn
    expert_skew = min(float(ep), max(1.0, moe_skew_factor)) if (cfg.is_moe and ep > 1) else 1.0
    gemm_fwd_flops_stage = (
        2.0
        * float(local_tokens_mb)
        * (
            float(layers_per_stage) * pinfo["backbone_layer"]
            + float(moe_layers_stage) * pinfo["active_experts_layer"] * expert_skew
        )
        / float(tp)
        + 2.0 * float(local_tokens_mb) * float(cfg.vocab_size * cfg.d_model) / float(tp * pp)
    )
    head_width = cfg.head_dim + cfg.value_head_dim
    # Causal self-attention forward FLOPs ~ 2 * T * S * n_q_heads * head_width * 0.5 (causal triangle)
    attn_fwd_flops_stage = (
        float(full_attn_layers_stage)
        * float(mbs)
        * float(seq_len)
        * float(local_seq)
        * float(cfg.n_q_heads)
        * float(head_width)
        / float(tp)
    )
    fwd_flops_mb = gemm_fwd_flops_stage + attn_fwd_flops_stage
    # Model-standard 6*P_active + attn backward for MFU numerator (excludes remat & skew inflation!)
    model_flops_step_total = (
        6.0 * float(global_tokens_step) * pinfo["active_params"]
        + 6.0
        * float(cfg.n_layers // max(1, cfg.full_attention_interval))
        * float(global_batch_seqs)
        * float(seq_len)
        * float(seq_len)
        * float(cfg.n_q_heads)
        * float(head_width)
        * 0.5
    )

    total_stage_flops_mb = fwd_flops_mb * remat_mult
    peak_flops_s = quant.tensor_core_flops(gpu) * compute_eff_scale
    peak_flops_us = peak_flops_s / 1e6

    # HBM traffic per microbatch (weights + grads + activations + optimizer amortized)
    expert_dp = max(1, (dp * tp * cp) // ep)
    ep_local_experts = (cfg.n_routed_experts / float(ep)) if cfg.is_moe else 0.0
    stage_backbone_params = float(layers_per_stage) * pinfo["backbone_layer"] + (pinfo["embed_params"] / float(pp))
    stage_expert_params = float(moe_layers_stage) * ep_local_experts * pinfo["expert_unit"]
    dp_weight_shard = float(dp) if zero_stage == 3 else 1.0
    dp_grad_shard = float(dp) if zero_stage >= 2 else 1.0
    dp_opt_shard = float(dp) if zero_stage >= 1 else 1.0
    exp_weight_shard = float(expert_dp) if zero_stage == 3 else 1.0
    exp_grad_shard = float(expert_dp) if zero_stage >= 2 else 1.0
    exp_opt_shard = float(expert_dp) if zero_stage >= 1 else 1.0

    # Active weights read in fwd + bwd + dW, plus activation read/write
    active_w_bytes_mb = (
        float(layers_per_stage) * (pinfo["backbone_layer"] / float(tp))
        + float(moe_layers_stage) * (pinfo["active_experts_layer"] * expert_skew / float(tp))
        + (pinfo["embed_params"] / float(tp * pp))
    ) * b_w
    act_factor = {"none": 16.0, "selective": 8.0, "full": 4.0}[activation_checkpointing]
    act_hbm_bytes_mb = float(layers_per_stage) * float(local_tokens_mb) * float(cfg.d_model) * b_a * act_factor / float(tp if sequence_parallel else 1)
    hbm_bytes_mb = active_w_bytes_mb * (3.0 if activation_checkpointing == "none" else 4.0) + act_hbm_bytes_mb

    # VRAM breakdown per GPU
    # AdamW mixed precision: weights (b_w) + grads (2 or 4B) + FP32 master(4B)+m(4B)+v(4B) = 12B opt
    dualpipe_w_mult = 1.15 if (pipeline_schedule == "dualpipe" and pp >= 2) else 1.0
    vram_weights_b = (stage_backbone_params / (float(tp) * dp_weight_shard) + stage_expert_params / exp_weight_shard) * b_w * dualpipe_w_mult
    vram_grads_b = (stage_backbone_params / (float(tp) * dp_grad_shard) + stage_expert_params / exp_grad_shard) * max(2.0, b_w) * dualpipe_w_mult
    vram_opt_b = (stage_backbone_params / (float(tp) * dp_opt_shard) + stage_expert_params / exp_opt_shard) * 12.0
    # In-flight microbatches stored on stage 0 in 1F1B / ZB / DualPipe
    inflight_mbs = min(num_microbatches, pp if pipeline_schedule != "zero_bubble" else math.ceil(1.25 * pp))
    if pipeline_schedule == "dualpipe" and pp >= 2:
        inflight_mbs = min(num_microbatches, pp + 1)
    act_store_coeff = {"none": 18.0, "selective": 7.5, "full": 2.0}[activation_checkpointing]
    vram_act_b = (
        float(inflight_mbs)
        * float(layers_per_stage)
        * float(local_tokens_mb)
        * float(cfg.d_model)
        * b_a
        * act_store_coeff
        / float(tp if sequence_parallel else 1)
    )
    vram_total_b = vram_weights_b + vram_grads_b + vram_opt_b + vram_act_b
    usable_vram_b = gpu.usable_vram_bytes(reserve_gib=vram_reserve_gib)
    fits_vram = vram_total_b <= usable_vram_b

    # 4-tier Collectives with explicit concurrent spine sharing between EP & DP/FSDP
    hidden_mb_bytes = float(local_tokens_mb) * float(cfg.d_model) * b_a
    # Check whether both EP and DP cross scale-up domain onto NIC/spine simultaneously
    ep_stride = max(1, tp) if (tp * ep <= dp * tp * cp) else 1
    dp_stride = tp * cp * pp
    ep_crosses_su = cfg.is_moe and ep > 1 and (ep > max(1, topo.scale_up_domain_size // ep_stride))
    dp_crosses_su = dp > 1 and (dp > max(1, topo.scale_up_domain_size // dp_stride))

    # Estimate relative wire demand for fair concurrent NIC/spine bandwidth split
    ep_wire_est = (
        float(num_microbatches) * 4.0 * float(moe_layers_stage) * hidden_mb_bytes * float(cfg.top_k) * expert_skew
        if ep_crosses_su
        else 0.0
    )
    dp_param_bytes_stage = (stage_backbone_params / float(tp) + stage_expert_params) * max(2.0, b_w)
    dp_wire_est = (dp_param_bytes_stage * (3.0 if zero_stage == 3 else 2.0)) if dp_crosses_su else 0.0
    if ep_crosses_su and dp_crosses_su and (ep_wire_est + dp_wire_est) > 0.0:
        # Concurrent FSDP/DP + Wide-EP share per-GPU NIC & Spine links cleanly
        ep_share = max(0.25, min(0.80, ep_wire_est / (ep_wire_est + dp_wire_est)))
        dp_share = 1.0 - ep_share
        spine_cong_load = 1.0
    else:
        ep_share = 1.0
        dp_share = 1.0
        spine_cong_load = 0.7 if (ep_crosses_su or dp_crosses_su) else 0.3

    # TP collective (innermost, stride=1): 2x AR per layer fwd + 2x bwd, or 4x AG + 4x RS (half-vol each) under SP
    tp_op = "all_gather" if sequence_parallel else "all_reduce"
    tp_c = analyze_cluster_collective(
        tp_op, hidden_mb_bytes, tp, topo, rank_stride=1, congestion_load=0.5, use_symmetric_mem=True
    )
    tp_calls_mb = 4 * layers_per_stage * (2 if sequence_parallel else 1)  # 8 half-vol AG/RS for SP == 4 AR volume
    tp_comm_mb_us = tp_c["T_collective_us"] * float(tp_calls_mb)

    # CP Ring-Attention KV exchange (stride=tp): overlapped with attention compute
    cp_kv_bytes = float(mbs * local_seq) * float(cfg.kv_heads) * float(head_width) * b_a / float(min(tp, cfg.kv_heads))
    cp_c = analyze_cluster_collective(
        "p2p", cp_kv_bytes, max(1, cp), topo, rank_stride=tp, congestion_load=0.6
    ) if cp > 1 else {"T_collective_us": 0.0, "comm_sms_used": 0, "hbm_comm_bytes_per_rank": 0.0, "T_spine_us": 0.0}
    cp_comm_mb_us = cp_c["T_collective_us"] * float(max(0, cp - 1)) * float(full_attn_layers_stage) * 3.0 if cp > 1 else 0.0

    # EP All-to-All dispatch+combine (2x fwd + 2x bwd = 4x per MoE layer per microbatch)
    ep_payload = hidden_mb_bytes * float(cfg.top_k)
    ep_c = analyze_cluster_collective(
        "all_to_all",
        ep_payload,
        ep,
        topo,
        rank_stride=ep_stride,
        skew_factor=moe_skew_factor,
        concurrent_fabric_share=ep_share,
        congestion_load=spine_cong_load,
        use_symmetric_mem=deepep_overlap,
        hierarchical_overlap=deepep_overlap,
    ) if (cfg.is_moe and ep > 1) else {
        "T_collective_us": 0.0,
        "T_scale_up_us": 0.0,
        "T_leaf_us": 0.0,
        "T_spine_us": 0.0,
        "comm_sms_used": 0,
        "hbm_comm_bytes_per_rank": 0.0,
        "tiers_crossed": ["none"],
    }
    ep_comm_mb_us = ep_c["T_collective_us"] * 4.0 * float(moe_layers_stage)

    # PP P2P activation send/recv (stride = tp * cp)
    pp_hops_per_mb = 2 * (vpp_chunks if pipeline_schedule == "interleaved_1f1b" else 1)
    pp_c = analyze_cluster_collective(
        "p2p", hidden_mb_bytes, 2, topo, rank_stride=tp * cp, congestion_load=0.5
    ) if pp > 1 else {"T_collective_us": 0.0, "comm_sms_used": 0, "hbm_comm_bytes_per_rank": 0.0, "T_spine_us": 0.0}
    pp_comm_mb_us = pp_c["T_collective_us"] * float(pp_hops_per_mb)

    # DP / FSDP collective per step (backbone over dp, experts over expert_dp)
    # ZeRO-0/1: 1x AllReduce (2x half-vol); ZeRO-2: 1x ReduceScatter + 1x AllGather (2x half-vol);
    # ZeRO-3: 1x ReduceScatter + per-microbatch AllGather in fwd & bwd.
    if dp > 1:
        dp_op = "reduce_scatter" if zero_stage >= 2 else "all_reduce"
        dp_backbone_bytes = stage_backbone_params / float(tp) * max(2.0, b_w)
        dp_c = analyze_cluster_collective(
            dp_op,
            dp_backbone_bytes,
            dp,
            topo,
            rank_stride=dp_stride,
            concurrent_fabric_share=dp_share,
            congestion_load=spine_cong_load,
        )
        dp_step_us = dp_c["T_collective_us"] * (2.0 if zero_stage == 2 else 1.0)
        if zero_stage == 3:
            # ZeRO-3 All-Gather per microbatch (fwd + bwd across layers)
            dp_ag_layer = analyze_cluster_collective(
                "all_gather",
                (pinfo["backbone_layer"] / float(tp)) * b_w,
                dp,
                topo,
                rank_stride=dp_stride,
                concurrent_fabric_share=dp_share,
                congestion_load=spine_cong_load,
            )
            dp_step_us += dp_ag_layer["T_collective_us"] * 2.0 * float(layers_per_stage) * float(num_microbatches)
        if cfg.is_moe and expert_dp > 1:
            edp_c = analyze_cluster_collective(
                dp_op,
                stage_expert_params * max(2.0, b_w),
                expert_dp,
                topo,
                rank_stride=tp * cp * pp * max(1, ep // max(1, tp)),
                concurrent_fabric_share=dp_share,
                congestion_load=spine_cong_load,
            )
            dp_step_us += edp_c["T_collective_us"] * (2.0 if zero_stage == 2 else 1.0)
            if zero_stage == 3 and moe_layers_stage > 0:
                edp_ag_layer = analyze_cluster_collective(
                    "all_gather",
                    (stage_expert_params / float(moe_layers_stage)) * b_w,
                    expert_dp,
                    topo,
                    rank_stride=tp * cp * pp * max(1, ep // max(1, tp)),
                    concurrent_fabric_share=dp_share,
                    congestion_load=spine_cong_load,
                )
                dp_step_us += edp_ag_layer["T_collective_us"] * 2.0 * float(moe_layers_stage) * float(num_microbatches)
    else:
        dp_c = {"T_collective_us": 0.0, "comm_sms_used": 0, "hbm_comm_bytes_per_rank": 0.0, "T_spine_us": 0.0, "tiers_crossed": ["none"]}
        dp_step_us = 0.0

    # SM availability after reserving communication SMs (e.g. DeepEP / NCCL persistent SMs)
    comm_sms = max(tp_c["comm_sms_used"], ep_c["comm_sms_used"], dp_c["comm_sms_used"], pp_c["comm_sms_used"])
    if deepep_overlap and cfg.is_moe and ep > 1:
        comm_sms = max(comm_sms, min(20, max(8, gpu.sm_count // 8)))
    sm_avail = max(0.5, float(gpu.sm_count - comm_sms) / float(max(1, gpu.sm_count)))

    compute_mb_us = (total_stage_flops_mb / peak_flops_us) / sm_avail
    hbm_comm_mb_bytes = (
        tp_c["hbm_comm_bytes_per_rank"] * float(tp_calls_mb)
        + ep_c["hbm_comm_bytes_per_rank"] * 4.0 * float(moe_layers_stage)
    )
    hbm_mb_us = (hbm_bytes_mb + hbm_comm_mb_bytes) / (gpu.BW / 1e6)
    serial_mb_us = float(layers_per_stage) * 14.0 * gpu.tau_graph * 1e6

    # Overlap fractions by schedule (DualPipe bidirectional overlap requires pp >= 2)
    dualpipe_active = (pipeline_schedule == "dualpipe") and (pp >= 2)
    if dualpipe_active and deepep_overlap:
        ep_overlap_cap = 0.85
    elif deepep_overlap:
        ep_overlap_cap = 0.65
    elif dualpipe_active:
        ep_overlap_cap = 0.55
    else:
        ep_overlap_cap = 0.15

    ep_overlapped_mb = min(ep_comm_mb_us * ep_overlap_cap, compute_mb_us * 0.85)
    ep_exposed_mb = max(0.0, ep_comm_mb_us - ep_overlapped_mb)

    # TP overlaps modestly with async-TP / sequence-parallel (30%) while rest is exposed
    tp_exposed_mb = tp_comm_mb_us * (0.70 if sequence_parallel else 0.85)
    cp_exposed_mb = max(0.0, cp_comm_mb_us - 0.75 * (attn_fwd_flops_stage * remat_mult / peak_flops_us))
    pp_exposed_mb = pp_comm_mb_us * 0.35  # Mostly pipelined behind microbatch execution

    mb_active_us = max(compute_mb_us, hbm_mb_us, serial_mb_us, ep_overlapped_mb) + tp_exposed_mb + ep_exposed_mb + cp_exposed_mb + pp_exposed_mb
    active_step_us = mb_active_us * float(num_microbatches)

    # Pipeline bubble fraction by schedule
    if pp <= 1:
        bubble_frac = 0.0
    elif pipeline_schedule == "1f1b":
        bubble_frac = float(pp - 1) / float(num_microbatches + pp - 1)
    elif pipeline_schedule == "interleaved_1f1b":
        v = max(1, min(vpp_chunks, max(1, cfg.n_layers // pp)))
        bubble_frac = float(pp - 1) / float(v * num_microbatches + pp - 1)
    elif pipeline_schedule == "zero_bubble":
        zb_scale = 0.20 if num_microbatches >= 2 * pp else 0.45
        bubble_frac = zb_scale * float(pp - 1) / float(num_microbatches + pp - 1)
    else:  # dualpipe
        if num_microbatches >= 2 * pp:
            eff_p = max(0.0, 0.5 * float(pp) - 1.0)
            bubble_frac = eff_p / float(num_microbatches + max(1.0, eff_p))
        else:
            bubble_frac = float(pp - 1) / float(1.5 * float(num_microbatches) + pp - 1)

    bubble_us = active_step_us * (bubble_frac / max(1e-6, 1.0 - bubble_frac)) if bubble_frac > 0.0 else 0.0

    # DP gradient sync overlap with backward pass (~70% hidden in backward except ZeRO-3 / tail bucket)
    dp_overlap_budget = active_step_us * (0.55 if zero_stage == 3 else 0.65)
    dp_exposed_us = max(0.0, dp_step_us - dp_overlap_budget)

    # Optimizer step HBM sweep (weights + grads + AdamW FP32 states)
    opt_hbm_bytes = (vram_weights_b + vram_grads_b + vram_opt_b) * 2.0
    opt_step_us = opt_hbm_bytes / (gpu.BW / 1e6)

    step_ideal_us = active_step_us + bubble_us + dp_exposed_us + opt_step_us
    step_ideal_ms = step_ideal_us / 1e3

    # Straggler extreme-value tail across world_size GPUs
    strag_mult, jitter_mult, heavy_mult = _straggler_multiplier(
        world_size, rel.rank_jitter_cv, rel.heavy_tail_prob_per_gpu_step, rel.heavy_tail_slowdown_frac
    )
    step_with_straggler_ms = step_ideal_ms * strag_mult
    straggler_tax_ms = step_with_straggler_ms - step_ideal_ms

    # Reliability, Checkpoint & ETTR model
    n_nodes = max(1, math.ceil(world_size / topo.ranks_per_node))
    lambda_hr = (float(world_size) * rel.gpu_afr + float(n_nodes) * rel.node_non_gpu_afr) / _HOURS_PER_YEAR
    mtbf_hr = (1.0 / lambda_hr) if lambda_hr > 0.0 else 1e6
    mtbf_min = mtbf_hr * 60.0

    # Unique checkpoint payload (weights + AdamW optimizer state = (b_w + 12) B/param for unique model copy)
    unique_ckpt_bytes = pinfo["total_params"] * (b_w + 12.0)
    unique_ckpt_gib = unique_ckpt_bytes / _GIB
    fs_eff_gbs = min(float(world_size) * stor.parallel_fs_bw_gbs_per_gpu, stor.parallel_fs_cluster_cap_gbs)
    obj_eff_gbs = min(float(world_size) * stor.object_store_bw_gbs_per_gpu, stor.object_store_cluster_cap_gbs)
    nvme_cluster_gbs = float(n_nodes) * stor.local_nvme_bw_gbs_per_node

    bg_drain_s = 0.0
    if rel.checkpoint_mode == "async_local_nvme":
        delta_stall_s = rel.async_snapshot_pause_s + (vram_weights_b + vram_opt_b) / (max(12.5, gpu.host_bw_gbs) * 1e9)
        bg_drain_s = unique_ckpt_bytes / (min(nvme_cluster_gbs, fs_eff_gbs) * 1e9)
    elif rel.checkpoint_mode == "async_parallel_fs":
        delta_stall_s = rel.async_snapshot_pause_s + (vram_weights_b + vram_opt_b) / (max(12.5, gpu.host_bw_gbs) * 1e9)
        bg_drain_s = unique_ckpt_bytes / (fs_eff_gbs * 1e9)
    elif rel.checkpoint_mode == "sync_parallel_fs":
        delta_stall_s = (stor.parallel_fs_open_us / 1e6) + unique_ckpt_bytes / (fs_eff_gbs * 1e9)
    else:  # sync_object_store
        delta_stall_s = (stor.object_store_ttfb_ms / 1e3) + unique_ckpt_bytes / (obj_eff_gbs * 1e9)

    delta_stall_min = delta_stall_s / 60.0
    t_ckpt_opt_min = max(1.0, min(1440.0, math.sqrt(2.0 * max(delta_stall_min, 1e-4) * mtbf_min)))
    t_ckpt_min = rel.checkpoint_interval_min if rel.checkpoint_interval_min is not None else t_ckpt_opt_min
    async_drain_warning = bg_drain_s > (t_ckpt_min * 60.0)
    if async_drain_warning:
        # If async drain cannot finish before the next checkpoint, the excess blocks training
        delta_stall_min += (bg_drain_s - t_ckpt_min * 60.0) / 60.0

    ckpt_stall_ratio = delta_stall_min / max(t_ckpt_min, 1e-6)
    fault_recovery_ratio = (rel.restart_recovery_min + 0.5 * t_ckpt_min) / max(mtbf_min, 1e-6)
    ettr = 1.0 / (1.0 + ckpt_stall_ratio + fault_recovery_ratio)

    # Throughput, MFU & Economics
    cluster_peak_flops_s = float(world_size) * quant.tensor_core_flops(gpu)
    step_mfu_ideal_pct = (model_flops_step_total / (step_ideal_ms * 1e-3 * cluster_peak_flops_s)) * 100.0
    step_mfu_straggler_pct = (model_flops_step_total / (step_with_straggler_ms * 1e-3 * cluster_peak_flops_s)) * 100.0
    effective_goodput_mfu_pct = step_mfu_straggler_pct * ettr

    tok_s_step = float(global_tokens_step) / (step_with_straggler_ms * 1e-3)
    tok_s_goodput = tok_s_step * ettr
    days_per_1t = (1e12 / max(tok_s_goodput, 1e-9)) / 86400.0
    fleet_hourly_usd = float(world_size) * float(gpu.hourly_usd)
    usd_per_1t = days_per_1t * 24.0 * fleet_hourly_usd

    # Dominant cluster bottleneck breakdown (all in ms/step equivalent, including amortized ETTR tax)
    ettr_equiv_tax_ms = step_with_straggler_ms * (1.0 / max(ettr, 1e-6) - 1.0)
    breakdown_ms = {
        "compute": round((compute_mb_us * num_microbatches) / 1e3, 3),
        "hbm_and_opt": round((hbm_mb_us * num_microbatches + opt_step_us) / 1e3, 3),
        "tp_comm_exposed": round((tp_exposed_mb * num_microbatches) / 1e3, 3),
        "ep_comm_exposed": round((ep_exposed_mb * num_microbatches) / 1e3, 3),
        "cp_comm_exposed": round((cp_exposed_mb * num_microbatches) / 1e3, 3),
        "pp_bubble_and_p2p": round((bubble_us + pp_exposed_mb * num_microbatches) / 1e3, 3),
        "dp_fsdp_exposed": round(dp_exposed_us / 1e3, 3),
        "straggler_tail": round(straggler_tax_ms, 3),
        "fault_and_checkpoint_ettr_equiv": round(ettr_equiv_tax_ms, 3),
    }
    dominant = max(breakdown_ms, key=breakdown_ms.__getitem__)

    return {
        "fits_vram": fits_vram,
        "vram_per_gpu_GiB": round(vram_total_b / _GIB, 3),
        "usable_vram_per_gpu_GiB": round(usable_vram_b / _GIB, 3),
        "vram_breakdown_GiB": {
            "weights": round(vram_weights_b / _GIB, 3),
            "grads": round(vram_grads_b / _GIB, 3),
            "optimizer": round(vram_opt_b / _GIB, 3),
            "activations": round(vram_act_b / _GIB, 3),
        },
        "num_microbatches": num_microbatches,
        "micro_batch_seqs": mbs,
        "global_tokens_per_step": global_tokens_step,
        "sm_avail_ratio": round(sm_avail, 4),
        "pipeline_bubble_pct": round(bubble_frac * 100.0, 2),
        "ep_tiers_crossed": ep_c["tiers_crossed"],
        "dp_tiers_crossed": dp_c["tiers_crossed"],
        "concurrent_spine_contention": bool(ep_crosses_su and dp_crosses_su),
        "ep_fabric_share": round(ep_share, 3),
        "dp_fabric_share": round(dp_share, 3),
        "T_step_ideal_ms": round(step_ideal_ms, 3),
        "T_step_with_straggler_ms": round(step_with_straggler_ms, 3),
        "straggler_tax_pct": round((strag_mult - 1.0) * 100.0, 2),
        "straggler_jitter_mult": round(jitter_mult, 4),
        "straggler_heavy_tail_mult": round(heavy_mult, 4),
        "step_mfu_ideal_pct": round(step_mfu_ideal_pct, 2),
        "step_mfu_with_straggler_pct": round(step_mfu_straggler_pct, 2),
        "ettr": round(ettr, 4),
        "ettr_pct": round(ettr * 100.0, 2),
        "effective_goodput_mfu_pct": round(effective_goodput_mfu_pct, 2),
        "tokens_per_sec_step": round(tok_s_step, 1),
        "tokens_per_sec_cluster_goodput": round(tok_s_goodput, 1),
        "days_per_1t_tokens": round(days_per_1t, 3),
        "fleet_hourly_usd": round(fleet_hourly_usd, 2),
        "usd_per_1t_tokens": round(usd_per_1t, 2),
        "reliability": {
            "num_nodes": n_nodes,
            "mtbf_hours": round(mtbf_hr, 3),
            "expected_interrupts_per_day": round(24.0 / max(mtbf_hr, 1e-6), 3),
            "unique_checkpoint_GiB": round(unique_ckpt_gib, 2),
            "checkpoint_mode": rel.checkpoint_mode,
            "checkpoint_stall_s": round(delta_stall_min * 60.0, 2),
            "checkpoint_bg_drain_s": round(bg_drain_s, 2),
            "async_drain_overrun": async_drain_warning,
            "young_daly_optimal_interval_min": round(t_ckpt_opt_min, 2),
            "active_checkpoint_interval_min": round(t_ckpt_min, 2),
            "ckpt_overhead_pct": round(ckpt_stall_ratio * 100.0, 3),
            "fault_recovery_overhead_pct": round(fault_recovery_ratio * 100.0, 3),
        },
        "step_breakdown_ms": breakdown_ms,
        "dominant_bottleneck": dominant,
    }


def analyze_cluster_training(
    cfg: LLMConfig,
    gpu: GPU | str | None = None,
    *,
    world_size: int = 1024,
    dp: int | None = None,
    tp: int = 8,
    pp: int = 8,
    cp: int = 1,
    ep: int = 1,
    zero_stage: int = 1,
    seq_len: int = 4096,
    global_batch_seqs: int = 1024,
    micro_batch_seqs: int = 1,
    quant: LLMQuantSpec | str = "bf16",
    topology: ClusterTopologySpec | str | None = None,
    storage: ClusterStorageSpec | str | None = None,
    reliability: ClusterReliabilitySpec | None = None,
    pipeline_schedule: str = "1f1b",
    vpp_chunks: int = 2,
    deepep_overlap: bool = False,
    sequence_parallel: bool = True,
    activation_checkpointing: str = "selective",
    moe_skew_factor: float = 1.25,
    vram_reserve_gib: float = 4.0,
    include_roi_levers: bool = True,
) -> dict[str, Any]:
    """Analyze 1k-10k+ GPU production training goodput, 4-tier congestion, stragglers, and ETTR."""
    ws = _strict_int(world_size, "world_size", min_val=1)
    tp_v = _strict_int(tp, "tp", min_val=1)
    pp_v = _strict_int(pp, "pp", min_val=1)
    cp_v = _strict_int(cp, "cp", min_val=1)
    ep_v = _strict_int(ep, "ep", min_val=1)
    zero_v = _strict_int(zero_stage, "zero_stage", min_val=0, max_val=3)
    slen = _strict_int(seq_len, "seq_len", min_val=1)
    gbs = _strict_int(global_batch_seqs, "global_batch_seqs", min_val=1)
    mbs = _strict_int(micro_batch_seqs, "micro_batch_seqs", min_val=1)
    vpp_v = _strict_int(vpp_chunks, "vpp_chunks", min_val=1)
    skew_v = _strict_float(moe_skew_factor, "moe_skew_factor", min_val=1.0)
    vres_v = _strict_float(vram_reserve_gib, "vram_reserve_gib", min_val=0.0)
    _strict_bool(deepep_overlap, "deepep_overlap")
    _strict_bool(sequence_parallel, "sequence_parallel")
    if pipeline_schedule not in _PIPELINE_SCHEDULES:
        raise ValueError(f"pipeline_schedule must be one of {_PIPELINE_SCHEDULES}, got {pipeline_schedule!r}")
    if activation_checkpointing not in _ACTIVATION_CHECKPOINTING_MODES:
        raise ValueError(
            f"activation_checkpointing must be one of {_ACTIVATION_CHECKPOINTING_MODES}, got {activation_checkpointing!r}"
        )

    model_parallel = tp_v * pp_v * cp_v
    if dp is None:
        if ws % model_parallel != 0:
            raise ValueError(f"world_size={ws} must be divisible by tp*pp*cp={model_parallel}")
        dp_v = ws // model_parallel
    else:
        dp_v = _strict_int(dp, "dp", min_val=1)
        if dp_v * model_parallel != ws:
            raise ValueError(f"dp*tp*pp*cp ({dp_v * model_parallel}) must equal world_size ({ws})")

    if ep_v > 1:
        if not cfg.is_moe:
            raise ValueError("ep > 1 requires an MoE LLMConfig")
        if (dp_v * tp_v * cp_v) % ep_v != 0:
            raise ValueError(f"ep={ep_v} must divide dp*tp*cp={dp_v * tp_v * cp_v}")
        if cfg.n_routed_experts % ep_v != 0:
            raise ValueError(f"ep={ep_v} must divide n_routed_experts={cfg.n_routed_experts}")

    g = _resolve_gpu(gpu)
    topo = infer_cluster_topology(g, topology)
    stor = infer_cluster_storage(storage)
    rel = reliability or ClusterReliabilitySpec()
    qspec = _coerce_quant_spec(quant)
    eff_sp = sequence_parallel and (tp_v > 1)

    base = _eval_cluster_training_core(
        cfg, g, topo, stor, rel,
        world_size=ws, dp=dp_v, tp=tp_v, pp=pp_v, cp=cp_v, ep=ep_v, zero_stage=zero_v,
        seq_len=slen, global_batch_seqs=gbs, micro_batch_seqs=mbs, quant=qspec,
        pipeline_schedule=pipeline_schedule, vpp_chunks=vpp_v, deepep_overlap=deepep_overlap,
        sequence_parallel=eff_sp, activation_checkpointing=activation_checkpointing,
        moe_skew_factor=skew_v, vram_reserve_gib=vres_v,
    )

    roi_levers: list[dict[str, Any]] = []
    if include_roi_levers:
        base_tps = float(base["tokens_per_sec_cluster_goodput"])
        base_usd = float(base["usd_per_1t_tokens"])
        candidates: list[tuple[str, str, dict[str, Any]]] = [
            ("kernel_compute_plus_10pct", "Optimize GEMM/Attention kernels (+10% sustained compute)", {"compute_eff_scale": 1.10}),
        ]
        if pipeline_schedule != "dualpipe" and pp_v >= 2:
            candidates.append(("enable_dualpipe", "Adopt DualPipe bidirectional pipeline overlap", {"pipeline_schedule": "dualpipe"}))
        if cfg.is_moe and ep_v > 1 and not deepep_overlap:
            candidates.append(("enable_deepep_overlap", "Adopt DeepEP async dispatch/combine overlap", {"deepep_overlap": True}))
        if cfg.is_moe and ep_v > 1 and skew_v > 1.10:
            candidates.append(("reduce_moe_skew", f"Improve MoE router load balance (skew {skew_v:.2f} -> 1.10)", {"moe_skew_factor": 1.10}))
        if topo.spine_oversubscription > 1.05 or topo.ecmp_collision_derate < 0.90:
            topo_1to1 = ClusterTopologySpec(
                **{**asdict(topo), "name": f"{topo.name}_nonblocking", "spine_oversubscription": 1.0, "ecmp_collision_derate": 0.94, "pfc_congestion_penalty": 0.03}
            )
            candidates.append(("upgrade_spine_nonblocking", "Upgrade Clos spine to 1:1 non-blocking adaptive routing", {"topo": topo_1to1}))
        if rel.rank_jitter_cv > 0.005:
            rel_low_jitter = ClusterReliabilitySpec(**{**asdict(rel), "rank_jitter_cv": rel.rank_jitter_cv * 0.5, "heavy_tail_prob_per_gpu_step": rel.heavy_tail_prob_per_gpu_step * 0.5})
            candidates.append(("cut_straggler_jitter_50pct", "Mitigate stragglers (lock clocks/GC/telemetry, -50% jitter)", {"rel": rel_low_jitter}))
        if rel.checkpoint_mode.startswith("sync_"):
            rel_async = ClusterReliabilitySpec(**{**asdict(rel), "checkpoint_mode": "async_local_nvme"})
            candidates.append(("switch_async_nvme_ckpt", "Switch blocking sync checkpoints to async local-NVMe staging", {"rel": rel_async}))
        if rel.restart_recovery_min > 4.0:
            rel_fast_rec = ClusterReliabilitySpec(**{**asdict(rel), "restart_recovery_min": 3.0})
            candidates.append(("fast_spare_recovery_3min", f"Hot-spare elastic recovery ({rel.restart_recovery_min:.0f}m -> 3m restart)", {"rel": rel_fast_rec}))

        for lid, desc, overrides in candidates:
            alt_topo = overrides.get("topo", topo)
            alt_rel = overrides.get("rel", rel)
            alt = _eval_cluster_training_core(
                cfg, g, alt_topo, stor, alt_rel,
                world_size=ws, dp=dp_v, tp=tp_v, pp=pp_v, cp=cp_v, ep=ep_v, zero_stage=zero_v,
                seq_len=slen, global_batch_seqs=gbs, micro_batch_seqs=mbs, quant=qspec,
                pipeline_schedule=overrides.get("pipeline_schedule", pipeline_schedule),
                vpp_chunks=vpp_v,
                deepep_overlap=overrides.get("deepep_overlap", deepep_overlap),
                sequence_parallel=eff_sp,
                activation_checkpointing=activation_checkpointing,
                moe_skew_factor=overrides.get("moe_skew_factor", skew_v),
                vram_reserve_gib=vres_v,
                compute_eff_scale=overrides.get("compute_eff_scale", 1.0),
            )
            gain_pct = ((float(alt["tokens_per_sec_cluster_goodput"]) / max(base_tps, 1e-9)) - 1.0) * 100.0
            saved_usd = base_usd - float(alt["usd_per_1t_tokens"])
            roi_levers.append(
                {
                    "lever_id": lid,
                    "action": desc,
                    "goodput_gain_pct": round(gain_pct, 2),
                    "new_goodput_mfu_pct": alt["effective_goodput_mfu_pct"],
                    "saved_usd_per_1t_tokens": round(saved_usd, 2),
                    "fits_vram": alt["fits_vram"],
                }
            )
        roi_levers.sort(key=lambda x: x["goodput_gain_pct"], reverse=True)

    return _sanitize_json(
        {
            "kind": "cluster_training",
            "model": cfg.name,
            "device": g.name,
            "quant_label": qspec.label,
            "world_size": ws,
            "strategy": {
                "dp": dp_v,
                "tp": tp_v,
                "pp": pp_v,
                "cp": cp_v,
                "ep": ep_v,
                "zero_stage": zero_v,
                "sequence_parallel": eff_sp,
                "pipeline_schedule": pipeline_schedule,
                "vpp_chunks": vpp_v,
                "deepep_overlap": deepep_overlap,
                "activation_checkpointing": activation_checkpointing,
                "moe_skew_factor": skew_v,
            },
            "topology": topo.to_dict(),
            "storage": stor.to_dict(),
            **base,
            "roi_levers": roi_levers,
            "provenance": "DERIVED_AND_ESTIMATED",
        }
    )


def recommend_cluster_training(
    cfg: LLMConfig,
    gpu: GPU | str | None = None,
    *,
    world_size: int = 1024,
    seq_len: int = 4096,
    global_batch_seqs: int = 1024,
    quant: LLMQuantSpec | str = "bf16",
    topology: ClusterTopologySpec | str | None = None,
    storage: ClusterStorageSpec | str | None = None,
    reliability: ClusterReliabilitySpec | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Search 6D cluster training layouts (`DP/TP/PP/EP/ZeRO/Schedule/DeepEP`) for highest goodput MFU."""
    ws = _strict_int(world_size, "world_size", min_val=1)
    k_top = _strict_int(top_k, "top_k", min_val=1, max_val=20)
    g = _resolve_gpu(gpu)
    topo = infer_cluster_topology(g, topology)
    stor = infer_cluster_storage(storage)
    rel = reliability or ClusterReliabilitySpec()

    tp_cands = [t for t in (1, 2, 4, 8) if t <= ws and ws % t == 0 and cfg.n_q_heads % t == 0]
    if not tp_cands:
        tp_cands = [1]
    pp_cands = [p for p in (1, 2, 4, 8, 16) if p <= cfg.n_layers and p <= ws]
    ep_pool = [1, 4, 8, 16, 32, 64, 72, 128] if cfg.is_moe else [1]
    ep_cands = [e for e in ep_pool if (e == 1 or (cfg.n_routed_experts % e == 0 and e <= ws))]

    evaluated: list[dict[str, Any]] = []
    for tp_v in tp_cands:
        for pp_v in pp_cands:
            if (tp_v * pp_v) > ws or ws % (tp_v * pp_v) != 0:
                continue
            dp_v = ws // (tp_v * pp_v)
            if dp_v > global_batch_seqs:
                continue
            for ep_v in ep_cands:
                if (dp_v * tp_v) % ep_v != 0:
                    continue
                schedules = ("dualpipe", "interleaved_1f1b", "1f1b") if pp_v >= 2 else ("1f1b",)
                for sched in schedules:
                    for zero_v in (1, 2) if dp_v > 1 else (0,):
                        for deepep in ((True, False) if (cfg.is_moe and ep_v > 1) else (False,)):
                            rep = analyze_cluster_training(
                                cfg, g,
                                world_size=ws, dp=dp_v, tp=tp_v, pp=pp_v, cp=1, ep=ep_v,
                                zero_stage=zero_v, seq_len=seq_len, global_batch_seqs=global_batch_seqs,
                                micro_batch_seqs=1, quant=quant, topology=topo, storage=stor,
                                reliability=rel, pipeline_schedule=sched, deepep_overlap=deepep,
                                sequence_parallel=(tp_v > 1), include_roi_levers=False,
                            )
                            evaluated.append(rep)

    fitting = [r for r in evaluated if r["fits_vram"]]
    fitting.sort(key=lambda r: (-float(r["tokens_per_sec_cluster_goodput"]), float(r["vram_per_gpu_GiB"])))
    best = fitting[0] if fitting else None
    if best is not None:
        # Enrich winner with ROI sensitivity levers
        s = best["strategy"]
        best = analyze_cluster_training(
            cfg, g,
            world_size=ws, dp=s["dp"], tp=s["tp"], pp=s["pp"], cp=s["cp"], ep=s["ep"],
            zero_stage=s["zero_stage"], seq_len=seq_len, global_batch_seqs=global_batch_seqs,
            micro_batch_seqs=best["micro_batch_seqs"], quant=quant, topology=topo, storage=stor,
            reliability=rel, pipeline_schedule=s["pipeline_schedule"], deepep_overlap=s["deepep_overlap"],
            sequence_parallel=s["sequence_parallel"], include_roi_levers=True,
        )

    return _sanitize_json(
        {
            "kind": "cluster_training_recommend",
            "model": cfg.name,
            "device": g.name,
            "topology": topo.name,
            "world_size": ws,
            "num_candidates_evaluated": len(evaluated),
            "num_fitting": len(fitting),
            "best": best,
            "top_candidates": [
                {
                    "strategy": r["strategy"],
                    "effective_goodput_mfu_pct": r["effective_goodput_mfu_pct"],
                    "step_mfu_ideal_pct": r["step_mfu_ideal_pct"],
                    "ettr_pct": r["ettr_pct"],
                    "tokens_per_sec_cluster_goodput": r["tokens_per_sec_cluster_goodput"],
                    "usd_per_1t_tokens": r["usd_per_1t_tokens"],
                    "vram_per_gpu_GiB": r["vram_per_gpu_GiB"],
                    "dominant_bottleneck": r["dominant_bottleneck"],
                }
                for r in fitting[:k_top]
            ],
        }
    )


def prove_cluster_training_z3(
    report: Mapping[str, Any],
    *,
    min_goodput_mfu_pct: float = 35.0,
    min_ettr: float = 0.85,
    max_usd_per_1t_tokens: float | None = None,
    require_tp_in_scale_up: bool = True,
) -> dict[str, Any]:
    """Z3 SMT feasibility & UNSAT conflict-core check over cluster training targets."""
    _strict_float(min_goodput_mfu_pct, "min_goodput_mfu_pct", min_val=0.0, max_val=100.0)
    _strict_float(min_ettr, "min_ettr", min_val=0.0, max_val=1.0)
    if max_usd_per_1t_tokens is not None:
        _strict_float(max_usd_per_1t_tokens, "max_usd_per_1t_tokens", exclusive_min=0.0)
    try:
        import z3
    except ImportError:
        return {"z3_available": False, "status": "UNAVAILABLE", "feasible": None, "unsat_core": []}

    s = z3.Solver()
    s.set(unsat_core=True)

    vram_used = z3.RealVal(str(report["vram_per_gpu_GiB"]))
    vram_usable = z3.RealVal(str(report["usable_vram_per_gpu_GiB"]))
    tp_deg = z3.IntVal(int(report["strategy"]["tp"]))
    su_size = z3.IntVal(int(report["topology"]["scale_up_domain_size"]))
    goodput_mfu = z3.RealVal(str(report["effective_goodput_mfu_pct"]))
    ettr_val = z3.RealVal(str(report["ettr"]))
    usd_1t = z3.RealVal(str(report["usd_per_1t_tokens"]))

    s.assert_and_track(vram_used <= vram_usable, z3.Bool("vram_fit"))
    if require_tp_in_scale_up:
        s.assert_and_track(tp_deg <= su_size, z3.Bool("tp_within_scale_up_domain"))
    s.assert_and_track(goodput_mfu >= z3.RealVal(str(min_goodput_mfu_pct)), z3.Bool("target_goodput_mfu_pct"))
    s.assert_and_track(ettr_val >= z3.RealVal(str(min_ettr)), z3.Bool("target_min_ettr"))
    if max_usd_per_1t_tokens is not None:
        s.assert_and_track(usd_1t <= z3.RealVal(str(max_usd_per_1t_tokens)), z3.Bool("target_max_usd_per_1t"))

    chk = s.check()
    core = sorted(str(c) for c in s.unsat_core()) if chk == z3.unsat else []
    return {
        "z3_available": True,
        "status": "SAT" if chk == z3.sat else ("UNSAT" if chk == z3.unsat else "UNKNOWN"),
        "feasible": chk == z3.sat,
        "unsat_core": core,
        "checked_targets": {
            "min_goodput_mfu_pct": min_goodput_mfu_pct,
            "min_ettr": min_ettr,
            "max_usd_per_1t_tokens": max_usd_per_1t_tokens,
            "require_tp_in_scale_up": require_tp_in_scale_up,
        },
    }


# ---------------------------------------------------------------------------
# 6. 1,000-10,000+ GPU Production Inference (PD KV Transfer, P99 Queuing, Adaptive Depth)
# ---------------------------------------------------------------------------

def _normalize_loop_depth_dist(dist: Mapping[int | str, float] | None) -> dict[int, float] | None:
    if dist is None:
        return None
    if not isinstance(dist, Mapping) or not dist:
        raise ValueError("loop_depth_dist must be a non-empty mapping of {depth_steps: probability}")
    cleaned: dict[int, float] = {}
    total = 0.0
    for k, v in dist.items():
        if isinstance(k, bool):
            raise ValueError("loop_depth_dist keys must be positive integers")
        try:
            d = int(k)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid loop depth key {k!r}") from exc
        if d < 1:
            raise ValueError(f"loop depth must be >= 1, got {d}")
        p = _strict_float(v, f"loop_depth_dist[{d}]", min_val=0.0)
        cleaned[d] = cleaned.get(d, 0.0) + p
        total += p
    if total <= 0.0:
        raise ValueError("loop_depth_dist probabilities must sum to > 0")
    return {d: p / total for d, p in sorted(cleaned.items()) if p > 0.0}


def analyze_adaptive_depth_batching(
    loop_depth_dist: Mapping[int | str, float],
    active_batch_size: int,
    *,
    compaction_overhead_frac: float = 0.04,
) -> dict[str, Any]:
    """Exact order-statistic analysis of variable-depth / looped transformer inference batching.

    Compares synchronous static-depth batching (all sequences wait for max(D_i) across the batch)
    against continuous-depth batching (early-exiting tokens immediately yield compute/HBM slots).
    """
    norm = _normalize_loop_depth_dist(loop_depth_dist)
    assert norm is not None
    b = _strict_int(active_batch_size, "active_batch_size", min_val=1)
    comp_ovh = _strict_float(compaction_overhead_frac, "compaction_overhead_frac", min_val=0.0, max_val=0.5)

    depths = sorted(norm.keys())
    d_max = depths[-1]
    mean_d = sum(float(d) * p for d, p in norm.items())
    var_d = sum(((float(d) - mean_d) ** 2) * p for d, p in norm.items())
    cv_d = math.sqrt(max(0.0, var_d)) / max(mean_d, 1e-9)

    # Exact discrete CDF F(k) = P(D <= k) and exact E[max_{i=1..B} D_i] = sum_{k=0}^{d_max-1} (1 - F(k)^B)
    cdf: dict[int, float] = {}
    acc = 0.0
    for k in range(0, d_max + 1):
        acc += norm.get(k, 0.0)
        cdf[k] = min(1.0, acc)

    e_max_d = sum(1.0 - (cdf[k] ** b) for k in range(0, d_max))

    def _batch_max_quantile(q: float) -> int:
        for d in depths:
            if (cdf[d] ** b) >= q:
                return d
        return d_max

    sync_p50 = _batch_max_quantile(0.50)
    sync_p95 = _batch_max_quantile(0.95)
    sync_p99 = _batch_max_quantile(0.99)
    sync_waste_pct = max(0.0, (1.0 - mean_d / max(e_max_d, 1e-9)) * 100.0)
    cont_eff_d = mean_d * (1.0 + comp_ovh)
    speedup_x = e_max_d / max(cont_eff_d, 1e-9)

    return {
        "active_batch_size": b,
        "depth_distribution": {str(k): round(v, 4) for k, v in norm.items()},
        "mean_depth_steps": round(mean_d, 3),
        "depth_cv": round(cv_d, 3),
        "max_depth_steps": d_max,
        "synchronous_expected_max_steps": round(e_max_d, 3),
        "synchronous_batch_p50_steps": sync_p50,
        "synchronous_batch_p95_steps": sync_p95,
        "synchronous_batch_p99_steps": sync_p99,
        "synchronous_depth_straggler_waste_pct": round(sync_waste_pct, 2),
        "continuous_depth_effective_steps": round(cont_eff_d, 3),
        "continuous_depth_speedup_x": round(speedup_x, 3),
        "provenance": "DERIVED",
    }


def analyze_cluster_inference(
    cfg: LLMConfig,
    gpu: GPU | str | None = None,
    *,
    world_size: int = 128,
    topology: ClusterTopologySpec | str | None = None,
    quant: LLMQuantSpec | str = "fp8",
    mode: str = "auto",
    prefill_tp: int | None = None,
    prefill_ep: int = 1,
    decode_tp: int | None = None,
    decode_ep: int | None = None,
    prompt_len_mean: int = 4096,
    prompt_len_cv: float = 0.8,
    gen_len_mean: int = 512,
    gen_len_cv: float = 0.6,
    request_mix: Sequence[Mapping[str, Any]] | None = None,
    arrival_qps: float | None = None,
    arrival_cv: float = 1.0,
    ttft_p99_slo_ms: float = 2000.0,
    tpot_p99_slo_ms: float = 50.0,
    base_prefix_hit_rate: float = 0.35,
    prefix_router: str = "kv_aware_hash",
    kv_transfer_path: str = "auto",
    layerwise_kv_transfer: bool = True,
    chunked_prefill: bool = True,
    kv_pool_util: float = 0.85,
    vram_reserve_gib: float = 4.0,
    moe_skew_factor: float = 1.25,
    rank_jitter_cv: float = 0.015,
    loop_depth_dist: Mapping[int | str, float] | None = None,
    depth_batching_mode: str = "compare",
) -> dict[str, Any]:
    """Analyze 64-10,000+ GPU production LLM/MoE/Adaptive-Depth inference fleets.

    Models Colocated vs. Prefill-Decode (PD) Disaggregated pools with:
      - Wide-EP decode & 4-tier NVLink/Leaf/Spine communication + straggler tail,
      - Prefill -> Decode KV-cache RDMA/NIXL/NVLink transfer latency & fabric saturation,
      - Request-length distribution & Allen-Cunneen G/G/c P50/P95/P99 TTFT & TPOT queuing bounds,
      - Distributed prefix-cache hit decay (KV-aware consistent-hash vs round-robin routing),
      - Optional adaptive-depth / looped recurrent model step-length straggler analysis.
    """
    ws = _strict_int(world_size, "world_size", min_val=1)
    if mode not in _SERVING_MODES:
        raise ValueError(f"mode must be one of {_SERVING_MODES}, got {mode!r}")
    if prefix_router not in _PREFIX_ROUTERS:
        raise ValueError(f"prefix_router must be one of {_PREFIX_ROUTERS}, got {prefix_router!r}")
    if kv_transfer_path not in _KV_TRANSFER_PATHS:
        raise ValueError(f"kv_transfer_path must be one of {_KV_TRANSFER_PATHS}, got {kv_transfer_path!r}")
    if depth_batching_mode not in _DEPTH_BATCHING_MODES:
        raise ValueError(f"depth_batching_mode must be one of {_DEPTH_BATCHING_MODES}, got {depth_batching_mode!r}")

    _strict_float(prompt_len_cv, "prompt_len_cv", min_val=0.0, max_val=5.0)
    _strict_float(gen_len_cv, "gen_len_cv", min_val=0.0, max_val=5.0)
    _strict_float(arrival_cv, "arrival_cv", min_val=0.0, max_val=5.0)
    ttft_slo = _strict_float(ttft_p99_slo_ms, "ttft_p99_slo_ms", exclusive_min=0.0)
    tpot_slo = _strict_float(tpot_p99_slo_ms, "tpot_p99_slo_ms", exclusive_min=0.0)
    base_hit = _strict_float(base_prefix_hit_rate, "base_prefix_hit_rate", min_val=0.0, max_val=0.99)
    kv_util = _strict_float(kv_pool_util, "kv_pool_util", exclusive_min=0.0, max_val=0.98)
    vres = _strict_float(vram_reserve_gib, "vram_reserve_gib", min_val=0.0)
    skew_v = _strict_float(moe_skew_factor, "moe_skew_factor", min_val=1.0)
    jitter_v = _strict_float(rank_jitter_cv, "rank_jitter_cv", min_val=0.0, max_val=1.0)
    _strict_bool(layerwise_kv_transfer, "layerwise_kv_transfer")
    _strict_bool(chunked_prefill, "chunked_prefill")

    if arrival_qps is not None:
        _strict_float(arrival_qps, "arrival_qps", exclusive_min=0.0)

    # Parse request length distribution (either explicit multi-bucket mix or parametric mean+CV)
    if request_mix is not None:
        if not request_mix:
            raise ValueError("request_mix must be non-empty when provided")
        w_sum = 0.0
        buckets: list[tuple[float, float, float]] = []
        for idx, bkt in enumerate(request_mix):
            bw = _strict_float(bkt.get("weight", 1.0), f"request_mix[{idx}].weight", exclusive_min=0.0)
            bp = float(_strict_int(bkt["prompt_len"], f"request_mix[{idx}].prompt_len", min_val=1))
            bg = float(_strict_int(bkt["gen_len"], f"request_mix[{idx}].gen_len", min_val=1))
            buckets.append((bw, bp, bg))
            w_sum += bw
        buckets = [(w / w_sum, p, g_l) for w, p, g_l in buckets]
        p_mean = sum(w * p for w, p, _ in buckets)
        g_mean = sum(w * g_l for w, _, g_l in buckets)
        p_var = sum(w * ((p - p_mean) ** 2) for w, p, _ in buckets)
        g_var = sum(w * ((g_l - g_mean) ** 2) for w, _, g_l in buckets)
        p_cv = math.sqrt(max(0.0, p_var)) / max(p_mean, 1.0)
        g_cv = math.sqrt(max(0.0, g_var)) / max(g_mean, 1.0)
        p_sorted = sorted((p, w) for w, p, _ in buckets)

        def _mix_prompt_q(q: float) -> float:
            acc = 0.0
            for val, w in p_sorted:
                acc += w
                if acc >= q:
                    return val
            return p_sorted[-1][0]

        p_p50, p_p95, p_p99 = _mix_prompt_q(0.50), _mix_prompt_q(0.95), _mix_prompt_q(0.99)
    else:
        p_mean = float(_strict_int(prompt_len_mean, "prompt_len_mean", min_val=1))
        g_mean = float(_strict_int(gen_len_mean, "gen_len_mean", min_val=1))
        p_cv = float(prompt_len_cv)
        g_cv = float(gen_len_cv)
        p_p50 = max(1.0, _lognormal_quantile(p_mean, p_cv, 0.50))
        p_p95 = max(p_p50, _lognormal_quantile(p_mean, p_cv, 0.95))
        p_p99 = max(p_p95, _lognormal_quantile(p_mean, p_cv, 0.99))

    g = _resolve_gpu(gpu)
    topo = infer_cluster_topology(g, topology)
    qspec = _coerce_quant_spec(quant)
    pinfo = _model_param_summary(cfg)
    b_w, b_a, b_kv = qspec.weight_bytes_per_elem(), qspec.act_bytes_per_elem(), qspec.kv_bytes_per_elem()
    usable_one_b = g.usable_vram_bytes(reserve_gib=vres) * kv_util

    # Exact KV bytes per token (MLA vs GQA/MHA via LLMConfig)
    full_layers = max(1, cfg.n_layers // max(1, cfg.full_attention_interval))
    kv_per_tok_bytes = float(full_layers * cfg.kv_elements_per_token_per_layer()) * b_kv
    kv_per_req_mean_bytes = (p_mean + g_mean) * kv_per_tok_bytes
    kv_prefill_bytes = p_mean * kv_per_tok_bytes

    # Default prefill & decode parallelism sized to fit weights + KV cleanly with exact backbone/expert split
    backbone_plus_embed_bytes = (pinfo["backbone_total_layers"] + pinfo["embed_params"]) * b_w
    routed_experts_bytes = pinfo["routed_experts_total"] * b_w
    total_w_bytes = backbone_plus_embed_bytes + routed_experts_bytes
    min_group = 1
    while min_group < ws and (total_w_bytes + kv_per_req_mean_bytes * float(min_group)) > usable_one_b * float(min_group):
        min_group *= 2

    p_tp = _strict_int(prefill_tp, "prefill_tp", min_val=1) if prefill_tp is not None else min(min_group, topo.scale_up_domain_size, ws)
    p_ep = _strict_int(prefill_ep, "prefill_ep", min_val=1)
    if p_ep == 1 and cfg.is_moe and p_tp >= 4 and cfg.n_routed_experts % p_tp == 0:
        p_ep = p_tp

    if decode_tp is not None:
        d_tp = _strict_int(decode_tp, "decode_tp", min_val=1)
    else:
        d_tp = min(min_group, topo.ranks_per_node, ws)
    if decode_ep is not None:
        d_ep = _strict_int(decode_ep, "decode_ep", min_val=1)
    else:
        if cfg.is_moe:
            # Prefer Wide-EP inside scale-up domain (e.g. 32/64/72 on NVL72, 16/32 on multi-node) when fleet permits
            target_ep = min(cfg.n_routed_experts, max(min_group, min(ws // 2 if ws >= 16 else ws, max(topo.scale_up_domain_size, 32))))
            d_ep = 1
            for cand in (1, 2, 4, 8, 16, 32, 64, 72, 128, 256):
                if cand <= target_ep and cand <= ws and cfg.n_routed_experts % cand == 0 and cand >= d_tp:
                    d_ep = cand
        else:
            d_ep = 1

    # Ensure prefill and decode instance sizes are valid
    p_group_gpus = max(p_tp, p_ep)
    d_group_gpus = max(d_tp, d_ep)
    if p_group_gpus > ws:
        p_group_gpus = ws
        p_tp = min(p_tp, ws)
        p_ep = min(p_ep, ws) if (cfg.is_moe and cfg.n_routed_experts % min(p_ep, ws) == 0) else 1
    if d_group_gpus > ws:
        d_group_gpus = ws
        d_tp = min(d_tp, ws)
        d_ep = min(d_ep, ws) if (cfg.is_moe and cfg.n_routed_experts % min(d_ep, ws) == 0) else 1

    peak_flops_s = qspec.tensor_core_flops(g)
    hbm_bw_bps = float(g.BW)
    norm_depth = _normalize_loop_depth_dist(loop_depth_dist)
    mean_loop_depth = sum(float(d) * p for d, p in norm_depth.items()) if norm_depth else 1.0

    def _effective_prefix_hit(num_replicas: int) -> tuple[float, float]:
        """Return `(effective_hit_rate, router_load_imbalance_factor)`."""
        if base_hit <= 0.0 or num_replicas <= 1:
            return base_hit, 1.0
        if prefix_router == "round_robin":
            # Naive round-robin scatters hot prefixes across R independent caches
            eff = base_hit / (float(num_replicas) ** 0.55)
            return eff, 1.0
        # KV-aware consistent-hash / radix router preserves most prefix locality with slight skew
        eff = base_hit * max(0.70, 1.0 - 0.04 * math.log2(float(num_replicas)))
        imbalance = 1.0 + min(0.20, 0.025 * math.log2(float(num_replicas)))
        return eff, imbalance

    def _prefill_req_ms(prompt_tokens: float, hit_rate: float, tp_deg: int, ep_deg: int) -> dict[str, float]:
        comp_tokens = max(1.0, prompt_tokens * (1.0 - hit_rate))
        # Prefill GEMM + causal attention (scaled by mean loop depth if adaptive-depth model)
        gemm_flops = 2.0 * comp_tokens * pinfo["active_params"] * mean_loop_depth / float(tp_deg)
        attn_flops = (
            float(full_attn_layers := full_layers)
            * comp_tokens
            * prompt_tokens
            * float(cfg.n_q_heads)
            * float(cfg.head_dim + cfg.value_head_dim)
            * mean_loop_depth
            / float(tp_deg)
        )
        t_comp_ms = ((gemm_flops + attn_flops) / peak_flops_s) * 1e3
        # Weights + KV write HBM time
        w_per_gpu = (backbone_plus_embed_bytes / float(tp_deg)) + (routed_experts_bytes / float(max(tp_deg, ep_deg)))
        t_hbm_ms = ((w_per_gpu * mean_loop_depth + comp_tokens * kv_per_tok_bytes / float(tp_deg)) / hbm_bw_bps) * 1e3
        # TP + EP communication during prefill
        hidden_b = comp_tokens * float(cfg.d_model) * b_a
        tp_c = analyze_cluster_collective("all_reduce", hidden_b, tp_deg, topo, rank_stride=1, use_symmetric_mem=True)
        ep_c = (
            analyze_cluster_collective(
                "all_to_all", hidden_b * float(cfg.top_k), ep_deg, topo, rank_stride=1, skew_factor=skew_v, hierarchical_overlap=True
            )
            if (cfg.is_moe and ep_deg > 1)
            else {"T_collective_us": 0.0}
        )
        t_comm_ms = (2.0 * float(cfg.n_layers) * (tp_c["T_collective_us"] + ep_c["T_collective_us"]) * mean_loop_depth) / 1e3
        t_base_ms = max(t_comp_ms, t_hbm_ms) + t_comm_ms
        return {"total_ms": t_base_ms, "compute_ms": t_comp_ms, "hbm_ms": t_hbm_ms, "comm_ms": t_comm_ms}

    def _decode_step_ms(
        batch_per_group: int, tp_deg: int, ep_deg: int, depth_mult: float
    ) -> dict[str, float]:
        b = max(1, int(batch_per_group))
        group_sz = max(tp_deg, ep_deg)
        # Active weights read per decode step (expert pooling across EP group + skew!)
        active_w_gpu = backbone_plus_embed_bytes / float(tp_deg)
        if cfg.is_moe:
            hot_exp = min(float(cfg.n_routed_experts), float(b) * float(cfg.top_k) * skew_v)
            exp_per_gpu = min(float(cfg.n_routed_experts) / float(group_sz), hot_exp / float(group_sz))
            active_w_gpu += pinfo["n_moe_layers"] * exp_per_gpu * pinfo["expert_unit"] * b_w
        avg_ctx = p_mean + 0.5 * g_mean
        kv_read_gpu = float(b) * avg_ctx * kv_per_tok_bytes / float(group_sz)
        t_hbm_ms = ((active_w_gpu + kv_read_gpu) * depth_mult / hbm_bw_bps) * 1e3

        gemm_flops = 2.0 * float(b) * pinfo["active_params"] * (skew_v if cfg.is_moe else 1.0) * depth_mult / float(group_sz)
        attn_flops = 2.0 * float(b) * avg_ctx * float(full_layers) * float(cfg.n_q_heads) * float(cfg.head_dim + cfg.value_head_dim) * depth_mult / float(group_sz)
        t_comp_ms = ((gemm_flops + attn_flops) / peak_flops_s) * 1e3
        t_serial_ms = (float(cfg.n_layers) * 4.0 * g.tau_graph * depth_mult) * 1e3

        # Decode TP + Wide-EP communication
        tok_per_gpu = max(1.0, float(b) / float(max(1, group_sz // tp_deg)))
        hidden_b = tok_per_gpu * float(cfg.d_model) * b_a
        tp_c = analyze_cluster_collective("all_reduce", hidden_b, tp_deg, topo, rank_stride=1, use_symmetric_mem=True)
        ep_c = (
            analyze_cluster_collective(
                "all_to_all", hidden_b * float(cfg.top_k), ep_deg, topo, rank_stride=1, skew_factor=skew_v, hierarchical_overlap=True
            )
            if (cfg.is_moe and ep_deg > 1)
            else {"T_collective_us": 0.0, "tiers_crossed": ["none"]}
        )
        t_comm_ms = (2.0 * float(cfg.n_layers) * (tp_c["T_collective_us"] + ep_c["T_collective_us"]) * depth_mult) / 1e3
        t_raw_ms = max(t_comp_ms, t_hbm_ms, t_serial_ms) + t_comm_ms
        # Wide-EP / TP straggler tail per decode token barrier
        s_mean, _, _ = _straggler_multiplier(group_sz, jitter_v, 1e-6, 0.15, quantile_p=None)
        s_p95, _, _ = _straggler_multiplier(group_sz, jitter_v, 1e-6, 0.15, quantile_p=0.95)
        s_p99, _, _ = _straggler_multiplier(group_sz, jitter_v, 1e-6, 0.15, quantile_p=0.99)
        return {
            "tpot_mean_ms": t_raw_ms * s_mean,
            "tpot_p95_ms": t_raw_ms * s_p95,
            "tpot_p99_ms": t_raw_ms * s_p99,
            "compute_ms": t_comp_ms,
            "hbm_ms": t_hbm_ms,
            "comm_ms": t_comm_ms,
            "straggler_p99_mult": s_p99,
            "ep_tiers": ep_c["tiers_crossed"],
        }

    def _kv_transfer_metrics(n_pre_gpus: int, n_dec_gpus: int, hit_rate: float) -> dict[str, Any]:
        # Only non-cached prefix KV blocks must be sent from Prefill -> Decode
        payload_b = kv_prefill_bytes * (1.0 - 0.85 * hit_rate)
        if kv_transfer_path == "auto":
            if ws <= topo.scale_up_domain_size:
                path_used = "scale_up_nvlink"
            elif ws <= topo.leaf_radix_gpus:
                path_used = "leaf_rdma_nixl"
            else:
                path_used = "spine_rdma_nixl"
        else:
            path_used = kv_transfer_path

        if path_used == "scale_up_nvlink":
            bw_per_gpu = topo.scale_up_bw_uni_gbs
            alpha_us = topo.scale_up_alpha_us
        elif path_used == "leaf_rdma_nixl":
            bw_per_gpu = topo.effective_leaf_bw_gbs(0.6)
            alpha_us = topo.leaf_alpha_us
        else:
            bw_per_gpu = topo.effective_spine_bw_gbs(0.85)
            alpha_us = topo.effective_spine_alpha_us(0.85)

        # Transfer stripes across min(p_group_gpus, d_group_gpus) NICs for one request
        stripe_links = max(1, min(p_group_gpus, d_group_gpus))
        raw_xfer_ms = (alpha_us / 1e3) + (payload_b / (float(stripe_links) * bw_per_gpu * 1e9)) * 1e3
        # Layerwise NIXL pipelining overlaps L-1 layers with prefill, exposing only ~1/L + sync tail (15%)
        exposed_ms = raw_xfer_ms * (0.18 if layerwise_kv_transfer else 1.0)
        # Fleet-wide aggregate KV transfer fabric capacity between P and D pools
        pool_cap_gbs = float(min(n_pre_gpus, n_dec_gpus)) * bw_per_gpu
        max_req_s_kv_cap = (pool_cap_gbs * 1e9) / max(payload_b, 1.0)
        return {
            "path": path_used,
            "payload_per_req_MiB": round(payload_b / _MIB, 3),
            "raw_transfer_ms": round(raw_xfer_ms, 3),
            "exposed_ttft_ms": round(exposed_ms, 3),
            "pool_fabric_capacity_gbs": round(pool_cap_gbs, 1),
            "max_qps_kv_fabric_cap": round(max_req_s_kv_cap, 2),
        }

    def _eval_pool_capacity(tp_deg: int, ep_deg: int) -> tuple[bool, int]:
        group_gpus = max(tp_deg, ep_deg)
        w_per_gpu = (backbone_plus_embed_bytes / float(tp_deg)) + (routed_experts_bytes / float(group_gpus))
        kv_bud_group = max(0.0, (usable_one_b - w_per_gpu) * float(group_gpus))
        if kv_bud_group < kv_per_req_mean_bytes:
            return False, 0
        return True, max(1, int(kv_bud_group // max(kv_per_req_mean_bytes, 1.0)))

    def _evaluate_colocated() -> dict[str, Any]:
        c_tp = max(p_tp, d_tp) if not cfg.is_moe else d_tp
        c_ep = max(p_ep, d_ep) if cfg.is_moe else 1
        grp = max(c_tp, c_ep)
        dp_attn_lanes = max(1, grp // c_tp)
        n_rep = max(1, ws // grp)
        fits, b_kv_max = _eval_pool_capacity(c_tp, c_ep)
        if not fits:
            return {"mode": "colocated", "feasible": False, "reason": "weights_plus_kv_exceed_vram", "group_gpus": grp, "replicas": n_rep}
        eff_hit, router_imb = _effective_prefix_hit(n_rep * dp_attn_lanes)
        pre_mean = _prefill_req_ms(p_mean, eff_hit, c_tp, c_ep)["total_ms"]
        pre_p50 = _prefill_req_ms(p_p50, eff_hit, c_tp, c_ep)["total_ms"]
        pre_p95 = _prefill_req_ms(p_p95, eff_hit, c_tp, c_ep)["total_ms"]
        pre_p99 = _prefill_req_ms(p_p99, eff_hit, c_tp, c_ep)["total_ms"]

        # Sweep batch B per replica to find max sustainable QPS under P99 SLOs (or evaluate given arrival_qps)
        best_res: dict[str, Any] | None = None
        grid = sorted({1, min(4, b_kv_max), min(16, b_kv_max), min(64, b_kv_max), min(128, b_kv_max), min(256, b_kv_max), b_kv_max})
        # Also include geometric intermediate points
        cur = 1
        while cur < b_kv_max:
            grid.append(cur)
            cur = max(cur + 1, int(round(cur * 1.6)))
        grid = sorted(set(b for b in grid if 1 <= b <= b_kv_max))

        for b in grid:
            depth_info = analyze_adaptive_depth_batching(norm_depth, b) if norm_depth else None
            if depth_info:
                d_mult = (
                    depth_info["synchronous_expected_max_steps"] / max(mean_loop_depth, 1e-9)
                    if depth_batching_mode == "synchronous"
                    else depth_info["continuous_depth_effective_steps"] / max(mean_loop_depth, 1e-9)
                )
            else:
                d_mult = 1.0
            dec = _decode_step_ms(b, c_tp, c_ep, d_mult * mean_loop_depth)
            # Colocated prefill-decode interference (HoL blocking without chunked prefill, or chunked overhead)
            hol_mean = (pre_mean / max(g_mean, 1.0)) if chunked_prefill else (pre_mean * 0.25)
            hol_p99 = (pre_p99 / max(g_mean, 1.0) * 1.5) if chunked_prefill else (pre_p99 * 0.85)
            tpot_mean = dec["tpot_mean_ms"] + hol_mean
            tpot_p95 = dec["tpot_p95_ms"] + (hol_mean * 1.3 if chunked_prefill else pre_p95 * 0.65)
            tpot_p99 = dec["tpot_p99_ms"] + hol_p99
            # Per-replica request throughput (req/s), accounting for parallel DP-attention prefill lanes inside Wide-EP group
            rep_dec_qps = (float(b) * 1e3 / max(tpot_mean, 1e-6)) / max(g_mean, 1.0)
            rep_pre_qps = float(dp_attn_lanes) * (1e3 / max(pre_mean, 1e-6))
            # In colocated mode, prefill and decode share the same replica's compute time
            rep_cap_qps = 1.0 / (1.0 / max(rep_pre_qps, 1e-9) + 1.0 / max(rep_dec_qps, 1e-9))
            fleet_cap_qps = (rep_cap_qps * float(n_rep)) / router_imb

            target_qps = arrival_qps if arrival_qps is not None else (fleet_cap_qps * 0.80)
            rho = target_qps / max(fleet_cap_qps, 1e-9)
            wq = _ggc_wait_quantiles_ms(1e3 / max(rep_cap_qps / float(dp_attn_lanes), 1e-6), max(p_cv, g_cv), arrival_cv, n_rep * dp_attn_lanes, rho)
            ttft_p50 = pre_p50 + wq["wait_p50_ms"]
            ttft_p95 = pre_p95 + wq["wait_p95_ms"]
            ttft_p99 = pre_p99 + wq["wait_p99_ms"]
            meets = (rho < 0.99) and (ttft_p99 <= ttft_slo) and (tpot_p99 <= tpot_slo)
            out_tps = min(target_qps, fleet_cap_qps) * g_mean
            usd_1m = (float(ws) * g.hourly_usd / 3600.0) * (1e6 / max(out_tps, 1e-9))
            cand = {
                "mode": "colocated",
                "feasible": True,
                "meets_p99_slo": meets,
                "group_gpus": grp,
                "replicas": n_rep,
                "batch_per_replica": b,
                "effective_prefix_hit_rate": round(eff_hit, 4),
                "router_load_imbalance": round(router_imb, 4),
                "fleet_capacity_qps": round(fleet_cap_qps, 2),
                "evaluated_qps": round(target_qps, 2),
                "utilization_rho": round(rho, 4),
                "TTFT_p50_ms": round(ttft_p50, 2),
                "TTFT_p95_ms": round(ttft_p95, 2),
                "TTFT_p99_ms": round(ttft_p99, 2),
                "TPOT_p50_ms": round(tpot_mean, 3),
                "TPOT_p95_ms": round(tpot_p95, 3),
                "TPOT_p99_ms": round(tpot_p99, 3),
                "queue_wait_p99_ms": round(wq["wait_p99_ms"], 2),
                "hol_tpot_p99_penalty_ms": round(hol_p99, 3),
                "output_tok_per_s": round(out_tps, 1),
                "usd_per_1m_output_tokens": round(usd_1m, 4),
                "adaptive_depth": depth_info,
            }
            if best_res is None:
                best_res = cand
            else:
                # Prefer SLO-meeting with highest output_tok_per_s; otherwise closest to SLO
                key_c = (1 if cand["meets_p99_slo"] else 0, cand["output_tok_per_s"] if cand["meets_p99_slo"] else -cand["TTFT_p99_ms"] - cand["TPOT_p99_ms"] * 20.0)
                key_b = (1 if best_res["meets_p99_slo"] else 0, best_res["output_tok_per_s"] if best_res["meets_p99_slo"] else -best_res["TTFT_p99_ms"] - best_res["TPOT_p99_ms"] * 20.0)
                if key_c > key_b:
                    best_res = cand
        assert best_res is not None
        return best_res

    def _evaluate_pd_disaggregated() -> dict[str, Any]:
        if ws < (p_group_gpus + d_group_gpus):
            return {"mode": "pd_disaggregated", "feasible": False, "reason": "world_size_too_small_for_p_plus_d"}
        fits_p, _ = _eval_pool_capacity(p_tp, p_ep)
        fits_d, b_kv_max = _eval_pool_capacity(d_tp, d_ep)
        if not (fits_p and fits_d):
            return {"mode": "pd_disaggregated", "feasible": False, "reason": "weights_plus_kv_exceed_vram"}

        # Pick best decode batch B under TPOT P99 SLO
        grid = sorted({1, min(8, b_kv_max), min(32, b_kv_max), min(64, b_kv_max), min(128, b_kv_max), min(256, b_kv_max), min(512, b_kv_max), b_kv_max})
        cur = 1
        while cur < b_kv_max:
            grid.append(cur)
            cur = max(cur + 1, int(round(cur * 1.5)))
        grid = sorted(set(b for b in grid if 1 <= b <= b_kv_max))

        best_dec: dict[str, Any] | None = None
        for b in grid:
            depth_info = analyze_adaptive_depth_batching(norm_depth, b) if norm_depth else None
            if depth_info:
                d_mult = (
                    depth_info["synchronous_expected_max_steps"] / max(mean_loop_depth, 1e-9)
                    if depth_batching_mode == "synchronous"
                    else depth_info["continuous_depth_effective_steps"] / max(mean_loop_depth, 1e-9)
                )
            else:
                d_mult = 1.0
            dec = _decode_step_ms(b, d_tp, d_ep, d_mult * mean_loop_depth)
            qps_rep = (float(b) * 1e3 / max(dec["tpot_mean_ms"], 1e-6)) / max(g_mean, 1.0)
            ok = dec["tpot_p99_ms"] <= tpot_slo
            cand_d = {"b": b, "dec": dec, "qps_rep": qps_rep, "ok": ok, "depth_info": depth_info}
            if best_dec is None or (ok, qps_rep if ok else -dec["tpot_p99_ms"]) > (
                best_dec["ok"], best_dec["qps_rep"] if best_dec["ok"] else -best_dec["dec"]["tpot_p99_ms"]
            ):
                best_dec = cand_d
        assert best_dec is not None

        # Search P:D GPU split ratios aligned to d_group_gpus & p_group_gpus so idle GPUs are minimized
        max_d_reps = (ws - p_group_gpus) // d_group_gpus
        split_pairs: set[tuple[int, int]] = set()
        for n_dec_rep in range(1, min(max_d_reps, 32) + 1):
            n_pre_rep = (ws - n_dec_rep * d_group_gpus) // p_group_gpus
            if n_pre_rep >= 1:
                split_pairs.add((n_pre_rep, n_dec_rep))
        if max_d_reps > 32:
            for frac in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
                n_dec_rep = max(1, min(max_d_reps, int(round(max_d_reps * frac))))
                n_pre_rep = (ws - n_dec_rep * d_group_gpus) // p_group_gpus
                if n_pre_rep >= 1:
                    split_pairs.add((n_pre_rep, n_dec_rep))
            split_pairs.add(((ws - max_d_reps * d_group_gpus) // p_group_gpus, max_d_reps))

        best_pd: dict[str, Any] | None = None
        for n_pre_rep, n_dec_rep in sorted(split_pairs):
            pre_gpus = n_pre_rep * p_group_gpus
            dec_gpus = n_dec_rep * d_group_gpus
            idle_gpus = ws - pre_gpus - dec_gpus
            p_dp_lanes = max(1, p_group_gpus // p_tp)
            eff_hit, router_imb = _effective_prefix_hit(n_pre_rep * p_dp_lanes)
            pre_mean = _prefill_req_ms(p_mean, eff_hit, p_tp, p_ep)["total_ms"]
            pre_p50 = _prefill_req_ms(p_p50, eff_hit, p_tp, p_ep)["total_ms"]
            pre_p95 = _prefill_req_ms(p_p95, eff_hit, p_tp, p_ep)["total_ms"]
            pre_p99 = _prefill_req_ms(p_p99, eff_hit, p_tp, p_ep)["total_ms"]

            kv_info = _kv_transfer_metrics(pre_gpus, dec_gpus, eff_hit)
            pre_pool_qps = (float(n_pre_rep * p_dp_lanes) * 1e3 / max(pre_mean, 1e-6)) / router_imb
            dec_pool_qps = float(n_dec_rep) * best_dec["qps_rep"]
            kv_cap_qps = float(kv_info["max_qps_kv_fabric_cap"])
            fleet_cap_qps = min(pre_pool_qps, dec_pool_qps, kv_cap_qps)

            target_qps = arrival_qps if arrival_qps is not None else (fleet_cap_qps * 0.80)
            rho_pre = target_qps / max(pre_pool_qps, 1e-9)
            rho_dec = target_qps / max(dec_pool_qps, 1e-9)
            rho_kv = target_qps / max(kv_cap_qps, 1e-9)
            rho_max = max(rho_pre, rho_dec, rho_kv)

            wq_pre = _ggc_wait_quantiles_ms(pre_mean, p_cv, arrival_cv, n_pre_rep * p_dp_lanes, rho_pre)
            kv_cong_mult = 1.0 / max(0.15, 1.0 - min(0.85, rho_kv))
            kv_exp_p50 = kv_info["exposed_ttft_ms"] * (1.0 + 0.2 * (kv_cong_mult - 1.0))
            kv_exp_p99 = kv_info["exposed_ttft_ms"] * kv_cong_mult

            ttft_p50 = pre_p50 + wq_pre["wait_p50_ms"] + kv_exp_p50
            ttft_p95 = pre_p95 + wq_pre["wait_p95_ms"] + kv_info["exposed_ttft_ms"] * (0.5 + 0.5 * kv_cong_mult)
            ttft_p99 = pre_p99 + wq_pre["wait_p99_ms"] + kv_exp_p99

            dec_m = best_dec["dec"]
            meets = (rho_max < 0.99) and (ttft_p99 <= ttft_slo) and (dec_m["tpot_p99_ms"] <= tpot_slo)
            out_tps = min(target_qps, fleet_cap_qps) * g_mean
            usd_1m = (float(ws) * g.hourly_usd / 3600.0) * (1e6 / max(out_tps, 1e-9))
            pool_bn = min(
                (("prefill_compute", pre_pool_qps), ("decode_pool", dec_pool_qps), ("kv_transfer_fabric", kv_cap_qps)),
                key=lambda kv: kv[1],
            )[0]

            cand = {
                "mode": "pd_disaggregated",
                "feasible": True,
                "meets_p99_slo": meets,
                "prefill_replicas": n_pre_rep,
                "decode_replicas": n_dec_rep,
                "prefill_gpus": pre_gpus,
                "decode_gpus": dec_gpus,
                "idle_gpus": idle_gpus,
                "prefill_layout": {"tp": p_tp, "ep": p_ep},
                "decode_layout": {"tp": d_tp, "ep": d_ep, "ep_tiers": dec_m["ep_tiers"]},
                "decode_batch_per_replica": best_dec["b"],
                "effective_prefix_hit_rate": round(eff_hit, 4),
                "router_load_imbalance": round(router_imb, 4),
                "kv_transfer": {**kv_info, "kv_fabric_utilization_rho": round(rho_kv, 4), "kv_saturated": rho_kv >= 0.95},
                "pool_capacities_qps": {
                    "prefill_pool": round(pre_pool_qps, 2),
                    "decode_pool": round(dec_pool_qps, 2),
                    "kv_transfer_fabric": round(kv_cap_qps, 2),
                },
                "pool_bottleneck": pool_bn,
                "fleet_capacity_qps": round(fleet_cap_qps, 2),
                "evaluated_qps": round(target_qps, 2),
                "utilization_rho": round(rho_max, 4),
                "TTFT_p50_ms": round(ttft_p50, 2),
                "TTFT_p95_ms": round(ttft_p95, 2),
                "TTFT_p99_ms": round(ttft_p99, 2),
                "TPOT_p50_ms": round(dec_m["tpot_mean_ms"], 3),
                "TPOT_p95_ms": round(dec_m["tpot_p95_ms"], 3),
                "TPOT_p99_ms": round(dec_m["tpot_p99_ms"], 3),
                "queue_wait_p99_ms": round(wq_pre["wait_p99_ms"], 2),
                "decode_straggler_p99_mult": round(dec_m["straggler_p99_mult"], 4),
                "output_tok_per_s": round(out_tps, 1),
                "usd_per_1m_output_tokens": round(usd_1m, 4),
                "adaptive_depth": best_dec["depth_info"],
            }
            if best_pd is None:
                best_pd = cand
            else:
                kc = (1 if cand["meets_p99_slo"] else 0, cand["output_tok_per_s"] if cand["meets_p99_slo"] else -cand["TTFT_p99_ms"])
                kb = (1 if best_pd["meets_p99_slo"] else 0, best_pd["output_tok_per_s"] if best_pd["meets_p99_slo"] else -best_pd["TTFT_p99_ms"])
                if kc > kb:
                    best_pd = cand
        return best_pd or {"mode": "pd_disaggregated", "feasible": False, "reason": "no_valid_pd_split"}

    coloc = _evaluate_colocated() if mode in ("auto", "colocated") else None
    pd_res = _evaluate_pd_disaggregated() if mode in ("auto", "pd_disaggregated") else None

    if mode == "colocated":
        selected = coloc
    elif mode == "pd_disaggregated":
        selected = pd_res
    else:
        assert coloc is not None and pd_res is not None
        if pd_res.get("feasible") and (
            not coloc.get("feasible")
            or (pd_res.get("meets_p99_slo") and not coloc.get("meets_p99_slo"))
            or (
                pd_res.get("meets_p99_slo") == coloc.get("meets_p99_slo")
                and float(pd_res.get("output_tok_per_s", 0.0)) > float(coloc.get("output_tok_per_s", 0.0)) * 1.02
            )
        ):
            selected = pd_res
        else:
            selected = coloc

    # Optional adaptive-depth comparison summary at selected decode batch
    depth_comparison: dict[str, Any] | None = None
    if norm_depth is not None:
        sel_b = int((selected or {}).get("decode_batch_per_replica") or (selected or {}).get("batch_per_replica") or 32)
        depth_comparison = analyze_adaptive_depth_batching(norm_depth, sel_b)

    return _sanitize_json(
        {
            "kind": "cluster_inference",
            "model": cfg.name,
            "device": g.name,
            "quant_label": qspec.label,
            "world_size": ws,
            "topology": topo.to_dict(),
            "workload": {
                "prompt_len_mean": round(p_mean, 1),
                "prompt_len_cv": round(p_cv, 3),
                "prompt_len_p99": round(p_p99, 1),
                "gen_len_mean": round(g_mean, 1),
                "gen_len_cv": round(g_cv, 3),
                "kv_per_req_mean_MiB": round(kv_per_req_mean_bytes / _MIB, 3),
                "prefix_router": prefix_router,
                "base_prefix_hit_rate": base_hit,
                "ttft_p99_slo_ms": ttft_slo,
                "tpot_p99_slo_ms": tpot_slo,
            },
            "recommended_mode": (selected or {}).get("mode", "infeasible"),
            "selected": selected,
            "colocated": coloc,
            "pd_disaggregated": pd_res,
            "adaptive_depth_comparison": depth_comparison,
            "provenance": "DERIVED_AND_ESTIMATED",
        }
    )


# ---------------------------------------------------------------------------
# 7. Cluster Production Evidence Parsers & Reconciliation
# ---------------------------------------------------------------------------

def _load_text_or_obj(source: Any) -> tuple[str | None, Any]:
    if isinstance(source, (dict, list)):
        return None, source
    if not isinstance(source, str) or not source.strip():
        raise ValueError("evidence source must be a non-empty file path, JSON/CSV string, or parsed object")
    raw = source.strip()
    if "\n" not in raw and "\r" not in raw and os.path.isfile(raw):
        with open(raw, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read(), None
    return raw, None


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    iv = sorted((min(a, b), max(a, b)) for a, b in intervals if math.isfinite(a) and math.isfinite(b) and b > a)
    if not iv:
        return []
    merged = [iv[0]]
    for s, e in iv[1:]:
        ls, le = merged[-1]
        if s <= le:
            merged[-1] = (ls, max(le, e))
        else:
            merged.append((s, e))
    return merged


def _interval_union_len(intervals: list[tuple[float, float]]) -> float:
    return sum(e - s for s, e in _merge_intervals(intervals))


def _interval_overlap_len(a_iv: list[tuple[float, float]], b_iv: list[tuple[float, float]]) -> float:
    a = _merge_intervals(a_iv)
    b = _merge_intervals(b_iv)
    i = j = 0
    ov = 0.0
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0])
        e = min(a[i][1], b[j][1])
        if e > s:
            ov += e - s
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return ov


_NCCL_RE = re.compile(r"(nccl|all_?reduce|all_?gather|reduce_?scatter|all_?to_?all|sendrecv|deepep|nvshmem|rccl)", re.IGNORECASE)
_KV_XFER_RE = re.compile(r"(kv_?transfer|nixl|kv_?send|kv_?recv|mooncake|rdma_?kv)", re.IGNORECASE)


def parse_nccl_trace(source: Any) -> dict[str, Any]:
    """Parse Kineto / PyTorch Profiler Chrome Trace JSON into MEASURED compute vs. exposed-NCCL breakdown."""
    txt, obj = _load_text_or_obj(source)
    if obj is None:
        assert txt is not None
        try:
            obj = json.loads(txt)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid NCCL/Kineto trace JSON: {exc}") from exc

    events = obj.get("traceEvents", []) if isinstance(obj, dict) else (obj if isinstance(obj, list) else [])
    if not isinstance(events, list):
        raise ValueError("NCCL/Kineto trace must contain a list of traceEvents")

    compute_iv: list[tuple[float, float]] = []
    comm_iv: list[tuple[float, float]] = []
    kv_iv: list[tuple[float, float]] = []
    op_totals_us: dict[str, float] = {}
    op_bytes: dict[str, float] = {}
    min_ts: float | None = None
    max_end: float | None = None
    valid_events = 0

    for ev in events:
        if not isinstance(ev, Mapping):
            continue
        if ev.get("ph", "X") not in ("X", "x"):
            continue
        ts = ev.get("ts")
        dur = ev.get("dur")
        if isinstance(ts, bool) or isinstance(dur, bool) or not isinstance(ts, numbers.Real) or not isinstance(dur, numbers.Real):
            continue
        ts_f, dur_f = float(ts), float(dur)
        if not (math.isfinite(ts_f) and math.isfinite(dur_f)) or dur_f <= 0.0:
            continue
        name = str(ev.get("name", ""))
        cat = str(ev.get("cat", "")).lower()
        # Filter to GPU kernel / collective / memcpy events (or explicit nccl/kv names)
        is_kv = bool(_KV_XFER_RE.search(name))
        is_nccl = bool(_NCCL_RE.search(name)) or ("nccl" in cat) or ("collective" in cat)
        is_gpu_kernel = ("kernel" in cat) or ("gpu" in cat) or ("cuda" in cat) or is_nccl or is_kv
        if not is_gpu_kernel:
            continue
        end_f = ts_f + dur_f
        min_ts = ts_f if min_ts is None else min(min_ts, ts_f)
        max_end = end_f if max_end is None else max(max_end, end_f)
        valid_events += 1

        if is_kv:
            kv_iv.append((ts_f, end_f))
        elif is_nccl:
            comm_iv.append((ts_f, end_f))
            low_n = name.lower()
            bucket = (
                "all_to_all" if ("alltoall" in low_n or "all_to_all" in low_n or "deepep" in low_n)
                else "all_reduce" if ("allreduce" in low_n or "all_reduce" in low_n)
                else "all_gather" if ("allgather" in low_n or "all_gather" in low_n)
                else "reduce_scatter" if ("reducescatter" in low_n or "reduce_scatter" in low_n)
                else "p2p" if ("send" in low_n or "recv" in low_n or "p2p" in low_n)
                else "other_nccl"
            )
            op_totals_us[bucket] = op_totals_us.get(bucket, 0.0) + dur_f
            args = ev.get("args")
            if isinstance(args, Mapping):
                b_val = args.get("bytes") or args.get("msg_bytes") or args.get("In msg bytes") or args.get("payload_bytes")
                if b_val is None and args.get("In msg nelems") is not None:
                    nelems = args.get("In msg nelems")
                    dt_raw = args.get("dtype") or args.get("Data type") or args.get("data_type")
                    if (
                        not isinstance(nelems, bool)
                        and isinstance(nelems, numbers.Real)
                        and math.isfinite(float(nelems))
                        and float(nelems) > 0
                        and isinstance(dt_raw, str)
                        and dt_raw.strip()
                    ):
                        try:
                            b_val = float(nelems) * float(dtype_bytes(dt_raw.strip()))
                        except Exception:
                            b_val = None
                if not isinstance(b_val, bool) and isinstance(b_val, numbers.Real) and math.isfinite(float(b_val)) and float(b_val) > 0:
                    op_bytes[bucket] = op_bytes.get(bucket, 0.0) + float(b_val)
        else:
            compute_iv.append((ts_f, end_f))

    span_us = (max_end - min_ts) if (min_ts is not None and max_end is not None and max_end > min_ts) else 0.0
    comp_us = _interval_union_len(compute_iv)
    comm_us = _interval_union_len(comm_iv)
    kv_us = _interval_union_len(kv_iv)
    overlap_us = _interval_overlap_len(compute_iv, comm_iv)
    exposed_comm_us = max(0.0, comm_us - overlap_us)
    busy_us = _interval_union_len(compute_iv + comm_iv + kv_iv)
    idle_us = max(0.0, span_us - busy_us)
    eff_bw_by_op = {
        op_k: round((op_bytes[op_k] / (op_totals_us[op_k] * 1000.0)), 3)
        for op_k in op_bytes
        if op_totals_us.get(op_k, 0.0) > 0.0
    }

    return _sanitize_json(
        {
            "artifact": "nccl_kineto_trace",
            "provenance": "MEASURED",
            "valid_gpu_events": valid_events,
            "trace_span_ms": round(span_us / 1e3, 3),
            "compute_union_ms": round(comp_us / 1e3, 3),
            "comm_union_ms": round(comm_us / 1e3, 3),
            "comm_overlapped_ms": round(overlap_us / 1e3, 3),
            "comm_exposed_ms": round(exposed_comm_us / 1e3, 3),
            "kv_transfer_union_ms": round(kv_us / 1e3, 3),
            "idle_or_straggler_gap_ms": round(idle_us / 1e3, 3),
            "comm_overlap_pct": round((overlap_us / max(comm_us, 1e-9)) * 100.0, 2) if comm_us > 0 else 0.0,
            "collective_totals_ms": {k: round(v / 1e3, 3) for k, v in sorted(op_totals_us.items())},
            "effective_bw_gbs_by_op": eff_bw_by_op,
        }
    )


def parse_flight_recorder(source: Any) -> dict[str, Any]:
    """Parse PyTorch Distributed Flight Recorder JSON dump for stalled collectives and straggler ranks."""
    txt, obj = _load_text_or_obj(source)
    if obj is None:
        assert txt is not None
        try:
            obj = json.loads(txt)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid Flight Recorder JSON: {exc}") from exc

    entries = obj.get("entries", []) if isinstance(obj, dict) else (obj if isinstance(obj, list) else [])
    if not isinstance(entries, list):
        raise ValueError("Flight Recorder dump must contain a list of entries")

    stalled: list[dict[str, Any]] = []
    rank_durs: dict[int, list[float]] = {}
    pg_counts: dict[str, int] = {}

    for ent in entries:
        if not isinstance(ent, Mapping):
            continue
        state = str(ent.get("state", "")).lower()
        pg = str(ent.get("process_group", ent.get("pg_name", "default")))
        pg_counts[pg] = pg_counts.get(pg, 0) + 1
        rank_raw = ent.get("rank", ent.get("global_rank"))
        rank_id = int(rank_raw) if (not isinstance(rank_raw, bool) and isinstance(rank_raw, numbers.Integral)) else None
        dur_ms = ent.get("duration_ms")
        if dur_ms is None and isinstance(ent.get("duration_us"), numbers.Real) and not isinstance(ent.get("duration_us"), bool):
            dur_ms = float(ent["duration_us"]) / 1e3
        if state in ("scheduled", "started", "pending", "in_flight"):
            stalled.append(
                {
                    "rank": rank_id,
                    "pg": pg,
                    "collective": str(ent.get("profiling_name", ent.get("collective", "unknown"))),
                    "state": state,
                }
            )
        if rank_id is not None and not isinstance(dur_ms, bool) and isinstance(dur_ms, numbers.Real):
            df = float(dur_ms)
            if math.isfinite(df) and df > 0.0:
                rank_durs.setdefault(rank_id, []).append(df)

    rank_means = {r: (sum(vs) / float(len(vs))) for r, vs in rank_durs.items() if vs}
    sorted_means = sorted(rank_means.values())
    med_ms = _percentile(sorted_means, 0.50)
    max_ms = sorted_means[-1] if sorted_means else 0.0
    straggler_ratio = (max_ms / med_ms) if med_ms > 0.0 else 1.0
    slowest_ranks = sorted(rank_means.items(), key=lambda kv: kv[1], reverse=True)[:5]

    return _sanitize_json(
        {
            "artifact": "pytorch_flight_recorder",
            "provenance": "MEASURED",
            "total_entries": len(entries),
            "stalled_collectives_count": len(stalled),
            "stalled_collectives_sample": stalled[:10],
            "ranks_observed": len(rank_means),
            "median_rank_collective_ms": round(med_ms, 3),
            "max_rank_collective_ms": round(max_ms, 3),
            "measured_straggler_ratio": round(straggler_ratio, 4),
            "slowest_ranks": [{"rank": r, "mean_ms": round(v, 3)} for r, v in slowest_ranks],
            "process_groups": pg_counts,
        }
    )


def _parse_records_json_or_csv(source: Any) -> list[dict[str, Any]]:
    txt, obj = _load_text_or_obj(source)
    if obj is not None:
        if isinstance(obj, dict):
            for key in ("records", "steps", "requests", "rows"):
                if isinstance(obj.get(key), list):
                    return [dict(r) for r in obj[key] if isinstance(r, Mapping)]
            return [dict(obj)]
        if isinstance(obj, list):
            return [dict(r) for r in obj if isinstance(r, Mapping)]
        raise ValueError("structured log must be a JSON object, array, JSONL, or CSV")
    assert txt is not None
    stripped = txt.lstrip()
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
            return _parse_records_json_or_csv(parsed)
        except json.JSONDecodeError:
            # Try JSONL
            rows: list[dict[str, Any]] = []
            for ln in stripped.splitlines():
                ln_s = ln.strip()
                if not ln_s:
                    continue
                item = json.loads(ln_s)
                if isinstance(item, Mapping):
                    rows.append(dict(item))
            if rows:
                return rows
            raise ValueError("failed to parse JSON/JSONL telemetry log")
    # CSV fallback
    reader = csv.DictReader(io.StringIO(stripped))
    out: list[dict[str, Any]] = []
    for row in reader:
        if row:
            out.append(dict(row))
    if not out:
        raise ValueError("telemetry log contains no valid rows")
    return out


def _opt_num(row: Mapping[str, Any], *keys: str) -> float | None:
    for k in keys:
        if k in row and row[k] is not None and row[k] != "":
            val = row[k]
            if isinstance(val, bool):
                continue
            try:
                f = float(val)
            except (TypeError, ValueError):
                continue
            if math.isfinite(f):
                return f
    return None


def parse_cluster_training_log(source: Any) -> dict[str, Any]:
    """Parse production training step/ETTR telemetry (JSON, JSONL, or CSV)."""
    rows = _parse_records_json_or_csv(source)
    step_ms: list[float] = []
    mfus: list[float] = []
    tps: list[float] = []
    ckpt_stall_s = 0.0
    restart_s = 0.0
    wall_s = 0.0
    goodput_s = 0.0
    saw_goodput_s = False
    saw_downtime_s = False
    failures = 0
    explicit_ettrs: list[float] = []

    for r in rows:
        st = _opt_num(r, "step_time_ms", "step_ms", "T_step_ms")
        if st is not None and st > 0:
            step_ms.append(st)
        m = _opt_num(r, "mfu_pct", "goodput_mfu_pct")
        if m is not None and m >= 0:
            mfus.append(m)
        t = _opt_num(r, "tokens_per_sec", "tok_per_s")
        if t is not None and t > 0:
            tps.append(t)
        cs = _opt_num(r, "checkpoint_stall_s", "ckpt_stall_s")
        if cs is not None and cs >= 0:
            ckpt_stall_s += cs
            saw_downtime_s = True
        rs = _opt_num(r, "restart_downtime_s", "fault_downtime_s")
        if rs is not None and rs >= 0:
            restart_s += rs
            saw_downtime_s = True
        ws_v = _opt_num(r, "wall_clock_s", "window_s")
        if ws_v is not None and ws_v > 0:
            wall_s += ws_v
        gs_v = _opt_num(r, "goodput_s", "productive_s")
        if gs_v is not None and gs_v >= 0:
            goodput_s += gs_v
            saw_goodput_s = True
        nf = _opt_num(r, "num_failures", "failures")
        if nf is not None and nf >= 0:
            failures += int(round(nf))
        et = _opt_num(r, "ettr")
        if et is not None and 0.0 <= et <= 1.0:
            explicit_ettrs.append(et)

    step_ms.sort()
    has_steps = len(step_ms) > 0
    p50_step = _percentile(step_ms, 0.50) if has_steps else None
    p95_step = _percentile(step_ms, 0.95) if has_steps else None
    p99_step = _percentile(step_ms, 0.99) if has_steps else None
    mean_step = (sum(step_ms) / float(len(step_ms))) if has_steps else None

    if explicit_ettrs:
        meas_ettr = sum(explicit_ettrs) / float(len(explicit_ettrs))
    elif wall_s > 0.0 and saw_goodput_s:
        meas_ettr = min(1.0, max(0.0, goodput_s / wall_s))
    elif wall_s > 0.0 and saw_downtime_s:
        meas_ettr = max(0.0, min(1.0, (wall_s - ckpt_stall_s - restart_s) / wall_s))
    else:
        meas_ettr = None

    meas_mtbf_hr = (wall_s / 3600.0 / float(failures)) if (wall_s > 0.0 and failures > 0) else None
    return _sanitize_json(
        {
            "artifact": "cluster_training_log",
            "provenance": "MEASURED",
            "num_records": len(rows),
            "step_ms_mean": round(mean_step, 3) if mean_step is not None else None,
            "step_ms_p50": round(p50_step, 3) if p50_step is not None else None,
            "step_ms_p95": round(p95_step, 3) if p95_step is not None else None,
            "step_ms_p99": round(p99_step, 3) if p99_step is not None else None,
            "measured_tail_ratio_p99_p50": round(p99_step / p50_step, 4) if (p50_step is not None and p99_step is not None and p50_step > 0) else None,
            "measured_mfu_pct": round(sum(mfus) / float(len(mfus)), 2) if mfus else None,
            "measured_tokens_per_sec": round(sum(tps) / float(len(tps)), 1) if tps else None,
            "measured_ettr": round(meas_ettr, 4) if meas_ettr is not None else None,
            "measured_mtbf_hours": round(meas_mtbf_hr, 3) if meas_mtbf_hr is not None else None,
            "total_checkpoint_stall_s": round(ckpt_stall_s, 2),
            "total_restart_downtime_s": round(restart_s, 2),
            "total_failures": failures,
        }
    )


def parse_serving_latency_log(source: Any) -> dict[str, Any]:
    """Parse production inference latency telemetry (JSON, JSONL, or CSV)."""
    rows = _parse_records_json_or_csv(source)
    ttfts: list[float] = []
    tpots: list[float] = []
    kv_ms: list[float] = []
    q_ms: list[float] = []
    hits = 0
    hit_obs = 0
    depth_hist: dict[int, int] = {}

    for r in rows:
        v = _opt_num(r, "ttft_ms", "TTFT_ms")
        if v is not None and v >= 0:
            ttfts.append(v)
        v = _opt_num(r, "tpot_ms", "TPOT_ms")
        if v is not None and v >= 0:
            tpots.append(v)
        v = _opt_num(r, "kv_transfer_ms", "kv_xfer_ms")
        if v is not None and v >= 0:
            kv_ms.append(v)
        v = _opt_num(r, "queue_wait_ms", "wait_ms")
        if v is not None and v >= 0:
            q_ms.append(v)
        if "prefix_hit" in r and r["prefix_hit"] is not None and r["prefix_hit"] != "":
            raw_h = r["prefix_hit"]
            hit_obs += 1
            if raw_h is True or str(raw_h).strip().lower() in ("1", "true", "yes"):
                hits += 1
        ld = _opt_num(r, "loop_depth", "depth_steps")
        if ld is not None and ld >= 1:
            di = int(round(ld))
            depth_hist[di] = depth_hist.get(di, 0) + 1

    ttfts.sort()
    tpots.sort()
    kv_ms.sort()
    q_ms.sort()
    tot_depth = sum(depth_hist.values())
    emp_depth = {str(k): round(v / float(tot_depth), 4) for k, v in sorted(depth_hist.items())} if tot_depth > 0 else None

    return _sanitize_json(
        {
            "artifact": "serving_latency_log",
            "provenance": "MEASURED",
            "num_requests": len(rows),
            "TTFT_p50_ms": round(_percentile(ttfts, 0.50), 2) if ttfts else None,
            "TTFT_p95_ms": round(_percentile(ttfts, 0.95), 2) if ttfts else None,
            "TTFT_p99_ms": round(_percentile(ttfts, 0.99), 2) if ttfts else None,
            "TPOT_p50_ms": round(_percentile(tpots, 0.50), 3) if tpots else None,
            "TPOT_p95_ms": round(_percentile(tpots, 0.95), 3) if tpots else None,
            "TPOT_p99_ms": round(_percentile(tpots, 0.99), 3) if tpots else None,
            "kv_transfer_p95_ms": round(_percentile(kv_ms, 0.95), 2) if kv_ms else None,
            "queue_wait_p99_ms": round(_percentile(q_ms, 0.99), 2) if q_ms else None,
            "measured_prefix_hit_rate": round(hits / float(hit_obs), 4) if hit_obs > 0 else None,
            "empirical_loop_depth_dist": emp_depth,
        }
    )


def reconcile_cluster_evidence(
    prediction: Mapping[str, Any] | None = None,
    *,
    nccl_trace: Any = None,
    flight_recorder: Any = None,
    training_log: Any = None,
    serving_log: Any = None,
    tolerance_pct: float = 20.0,
) -> dict[str, Any]:
    """Reconcile Proofline's cluster predictions against real production telemetry & traces.

    Emits per-metric `CONFIRMED`/`WARN`/`REFUTED`/`UNVERIFIED` checks and attributes
    observed-vs-predicted gaps into 9 actionable cluster buckets.
    """
    tol = _strict_float(tolerance_pct, "tolerance_pct", exclusive_min=0.0, max_val=200.0)
    if all(x is None for x in (nccl_trace, flight_recorder, training_log, serving_log)):
        raise ValueError("at least one production evidence artifact must be supplied")

    parsed: dict[str, Any] = {}
    if nccl_trace is not None:
        parsed["nccl_trace"] = parse_nccl_trace(nccl_trace)
    if flight_recorder is not None:
        parsed["flight_recorder"] = parse_flight_recorder(flight_recorder)
    if training_log is not None:
        parsed["training_log"] = parse_cluster_training_log(training_log)
    if serving_log is not None:
        parsed["serving_log"] = parse_serving_latency_log(serving_log)

    checks: list[dict[str, Any]] = []
    buckets_ms: dict[str, float] = {
        "compute": 0.0,
        "hbm_memory": 0.0,
        "scale_up_nvlink": 0.0,
        "spine_congestion": 0.0,
        "ep_skew": 0.0,
        "kv_transfer": 0.0,
        "straggler_tail": 0.0,
        "fault_checkpoint_ettr": 0.0,
        "queuing_hol": 0.0,
    }
    actions: list[str] = []

    def _add_check(metric: str, pred_v: float | None, meas_v: float | None, unit: str, higher_is_worse: bool = True) -> None:
        if pred_v is None or meas_v is None:
            checks.append({"metric": metric, "predicted": pred_v, "measured": meas_v, "unit": unit, "status": "UNVERIFIED"})
            return
        err_pct = ((meas_v - pred_v) / max(abs(pred_v), 1e-9)) * 100.0
        abs_err = abs(err_pct)
        if abs_err <= tol:
            status = "CONFIRMED"
        elif abs_err <= tol * 2.0:
            status = "WARN"
        else:
            status = "REFUTED"
        checks.append(
            {
                "metric": metric,
                "predicted": round(pred_v, 4),
                "measured": round(meas_v, 4),
                "unit": unit,
                "delta_pct": round(err_pct, 2),
                "status": status,
                "direction": "worse" if ((meas_v > pred_v) == higher_is_worse) else "better",
            }
        )

    pred_kind = str((prediction or {}).get("kind", ""))

    # 1. NCCL / Kineto trace reconciliation
    if "nccl_trace" in parsed:
        nt = parsed["nccl_trace"]
        pred_step = float(prediction["T_step_with_straggler_ms"]) if (prediction and "T_step_with_straggler_ms" in prediction) else None
        if pred_step is not None and nt["trace_span_ms"] > 0:
            _add_check("trace_step_span_ms", pred_step, nt["trace_span_ms"], "ms")
        pred_bd = (prediction or {}).get("step_breakdown_ms", {})
        pred_comm = (
            float(pred_bd.get("tp_comm_exposed", 0.0))
            + float(pred_bd.get("ep_comm_exposed", 0.0))
            + float(pred_bd.get("dp_fsdp_exposed", 0.0))
        ) if pred_bd else None
        if pred_comm is not None:
            meas_comm = nt["comm_exposed_ms"] if (nt["valid_gpu_events"] > 0 and nt["comm_union_ms"] > 0.0) else None
            _add_check("exposed_collective_ms", pred_comm, meas_comm, "ms")
            comm_gap = max(0.0, (meas_comm - pred_comm)) if meas_comm is not None else 0.0
            if nt["collective_totals_ms"].get("all_to_all", 0.0) > 0.4 * max(nt["comm_union_ms"], 1e-6):
                buckets_ms["ep_skew"] += comm_gap * 0.6
                buckets_ms["spine_congestion"] += comm_gap * 0.4
                if comm_gap > 0.0:
                    actions.append("Exposed All-to-All exceeds floor: enable DeepEP overlap or inspect MoE router skew / Clos spine congestion.")
            else:
                buckets_ms["spine_congestion"] += comm_gap * 0.65
                buckets_ms["scale_up_nvlink"] += comm_gap * 0.35
        if nt["idle_or_straggler_gap_ms"] > 0.0:
            buckets_ms["straggler_tail"] += nt["idle_or_straggler_gap_ms"]
        if nt["kv_transfer_union_ms"] > 0.0:
            buckets_ms["kv_transfer"] += nt["kv_transfer_union_ms"]

    # 2. Flight Recorder reconciliation
    if "flight_recorder" in parsed:
        fr = parsed["flight_recorder"]
        if fr["stalled_collectives_count"] > 0:
            checks.append(
                {
                    "metric": "flight_recorder_stalled_collectives",
                    "predicted": 0,
                    "measured": fr["stalled_collectives_count"],
                    "unit": "count",
                    "status": "REFUTED",
                }
            )
            actions.append(
                f"Detected {fr['stalled_collectives_count']} stalled/incomplete collective(s) in Flight Recorder; inspect hung rank(s) before tuning kernels."
            )
        pred_strag_r = (1.0 + float(prediction["straggler_tax_pct"]) / 100.0) if (prediction and "straggler_tax_pct" in prediction) else None
        meas_strag_r = fr["measured_straggler_ratio"] if fr["ranks_observed"] >= 2 else None
        _add_check("rank_straggler_ratio", pred_strag_r, meas_strag_r, "x")
        if meas_strag_r is not None and meas_strag_r > 1.15:
            buckets_ms["straggler_tail"] += max(0.0, fr["max_rank_collective_ms"] - fr["median_rank_collective_ms"])
            top_r = [str(x["rank"]) for x in fr["slowest_ranks"][:3]]
            actions.append(f"Rank straggler skew {fr['measured_straggler_ratio']:.2f}x concentrated on ranks {', '.join(top_r)}; check thermal throttle / NIC link flaps.")

    # 3. Training log & ETTR reconciliation
    if "training_log" in parsed:
        tl = parsed["training_log"]
        if prediction and pred_kind == "cluster_training":
            _add_check("training_step_p50_ms", float(prediction["T_step_ideal_ms"]), tl["step_ms_p50"], "ms")
            _add_check("training_ettr", float(prediction["ettr"]), tl["measured_ettr"], "ratio", higher_is_worse=False)
            if tl["measured_mfu_pct"] is not None:
                _add_check("goodput_mfu_pct", float(prediction["effective_goodput_mfu_pct"]), tl["measured_mfu_pct"], "%", higher_is_worse=False)
            if tl["measured_ettr"] is not None and tl["measured_ettr"] < float(prediction["ettr"]) - 0.03:
                ref_step = tl["step_ms_p50"] if (tl["step_ms_p50"] is not None and tl["step_ms_p50"] > 0) else float(prediction["T_step_ideal_ms"])
                ettr_gap_ms = ref_step * (1.0 / max(tl["measured_ettr"], 1e-6) - 1.0 / max(float(prediction["ettr"]), 1e-6))
                buckets_ms["fault_checkpoint_ettr"] += max(0.0, ettr_gap_ms)
                actions.append(
                    f"Measured ETTR ({tl['measured_ettr'] * 100:.1f}%) trails model ({float(prediction['ettr']) * 100:.1f}%): audit checkpoint stalls & node restart times."
                )
            step_gap = max(0.0, tl["step_ms_p50"] - float(prediction["T_step_ideal_ms"])) if tl["step_ms_p50"] is not None else 0.0
            if step_gap > 0.0 and "nccl_trace" not in parsed:
                buckets_ms["compute"] += step_gap * 0.5
                buckets_ms["hbm_memory"] += step_gap * 0.5
        if tl["step_ms_p99"] is not None and tl["step_ms_p50"] is not None and tl["step_ms_p99"] > tl["step_ms_p50"] > 0:
            buckets_ms["straggler_tail"] += (tl["step_ms_p99"] - tl["step_ms_p50"])

    # 4. Serving latency log reconciliation
    if "serving_log" in parsed:
        sl = parsed["serving_log"]
        sel = (prediction or {}).get("selected") if pred_kind == "cluster_inference" else prediction
        if isinstance(sel, Mapping):
            _add_check("serving_TTFT_p99_ms", sel.get("TTFT_p99_ms"), sl["TTFT_p99_ms"], "ms")
            _add_check("serving_TPOT_p99_ms", sel.get("TPOT_p99_ms"), sl["TPOT_p99_ms"], "ms")
            if sl["kv_transfer_p95_ms"] is not None:
                pred_kv = (sel.get("kv_transfer") or {}).get("exposed_ttft_ms") if isinstance(sel.get("kv_transfer"), Mapping) else None
                _add_check("serving_kv_transfer_ms", pred_kv, sl["kv_transfer_p95_ms"], "ms")
                buckets_ms["kv_transfer"] += max(0.0, sl["kv_transfer_p95_ms"] - float(pred_kv or 0.0))
            if sl["queue_wait_p99_ms"] is not None:
                pred_q = sel.get("queue_wait_p99_ms")
                _add_check("serving_queue_wait_p99_ms", pred_q, sl["queue_wait_p99_ms"], "ms")
                buckets_ms["queuing_hol"] += max(0.0, sl["queue_wait_p99_ms"] - float(pred_q or 0.0))
                if pred_q is not None and sl["queue_wait_p99_ms"] > float(pred_q) * 1.5:
                    actions.append("Measured P99 queue wait exceeds model: enable KV-aware routing, chunked prefill, or expand prefill pool.")
            if sl["measured_prefix_hit_rate"] is not None:
                pred_h = sel.get("effective_prefix_hit_rate")
                _add_check("prefix_cache_hit_rate", pred_h, sl["measured_prefix_hit_rate"], "ratio", higher_is_worse=False)

    # Summarize status & dominant gap bucket
    statuses = [c["status"] for c in checks]
    overall = (
        "REFUTED" if "REFUTED" in statuses
        else "WARN" if "WARN" in statuses
        else "CONFIRMED" if "CONFIRMED" in statuses
        else "UNVERIFIED"
    )
    rounded_buckets = {k: round(v, 3) for k, v in buckets_ms.items()}
    total_gap = sum(rounded_buckets.values())
    dom_bucket = max(rounded_buckets, key=rounded_buckets.__getitem__) if total_gap > 0.0 else "none"

    # Compute calibration multiplier if step or TTFT/TPOT paired prediction exists
    cal_ratio: float | None = None
    for c in checks:
        if c["metric"] in ("training_step_p50_ms", "trace_step_span_ms", "serving_TTFT_p99_ms") and c.get("predicted") and c.get("measured"):
            cal_ratio = round(float(c["measured"]) / float(c["predicted"]), 4)
            break

    return _sanitize_json(
        {
            "kind": "cluster_reconcile",
            "overall_status": overall,
            "tolerance_pct": tol,
            "checks": checks,
            "gap_attribution_ms": rounded_buckets,
            "dominant_gap_bucket": dom_bucket,
            "suggested_calibration_scale": cal_ratio,
            "prescriptions": actions or ["Observed production telemetry aligns with Proofline cluster model within tolerance."],
            "parsed_evidence": parsed,
            "provenance": "MEASURED_RECONCILED",
        }
    )


# ---------------------------------------------------------------------------
# 8. Human-Readable Report Formatter
# ---------------------------------------------------------------------------

def format_cluster_report(report: Mapping[str, Any]) -> str:
    """Format any `cluster_scale` report (`numbers`, `train`, `recommend`, `serve`, `reconcile`) cleanly."""
    kind = str(report.get("kind", ""))
    if kind == "cluster_latency_numbers":
        return format_cluster_latency_numbers(report)
    if kind == "cluster_training":
        s = report["strategy"]
        rel = report["reliability"]
        lines = [
            f"[Cluster Training] {report['model']} on {report['world_size']:,}x {report['device']} ({report['quant_label']} | {report['topology']['name']})",
            f"  Layout    : DP={s['dp']} TP={s['tp']} PP={s['pp']} CP={s['cp']} EP={s['ep']} ZeRO-{s['zero_stage']} | "
            f"sched={s['pipeline_schedule']} DeepEP={'on' if s['deepep_overlap'] else 'off'} | microbatches={report['num_microbatches']}",
            f"  VRAM/GPU  : {report['vram_per_gpu_GiB']:.2f} / {report['usable_vram_per_gpu_GiB']:.2f} GiB ({'FIT' if report['fits_vram'] else 'OOM'})",
            f"  Step/MFU  : ideal={report['T_step_ideal_ms']:.1f} ms ({report['step_mfu_ideal_pct']:.1f}% MFU) -> "
            f"straggler={report['T_step_with_straggler_ms']:.1f} ms (+{report['straggler_tax_pct']:.2f}%) | "
            f"ETTR={report['ettr_pct']:.2f}% -> Goodput MFU={report['effective_goodput_mfu_pct']:.2f}%",
            f"  Goodput   : {report['tokens_per_sec_cluster_goodput']:,.1f} tok/s | {report['days_per_1t_tokens']:.2f} days/1T tok | "
            f"${report['usd_per_1t_tokens']:,.0f}/1T tok (fleet ${report['fleet_hourly_usd']:,.0f}/hr)",
            f"  Fault/Ckpt: MTBF={rel['mtbf_hours']:.2f} hr ({rel['expected_interrupts_per_day']:.2f}/day) | "
            f"mode={rel['checkpoint_mode']} stall={rel['checkpoint_stall_s']:.1f}s | Young-Daly T*={rel['young_daly_optimal_interval_min']:.1f} min",
            f"  Bottleneck: {report['dominant_bottleneck']} | spine_contention={report['concurrent_spine_contention']}",
        ]
        levers = report.get("roi_levers", [])
        if levers:
            lines.append("  Top ROI Levers (ranked by wall-clock goodput gain):")
            for i, lv in enumerate(levers[:5], 1):
                saved_s = f"save ${lv['saved_usd_per_1t_tokens']:,.0f}/1T" if lv["saved_usd_per_1t_tokens"] >= 0 else f"cost +${abs(lv['saved_usd_per_1t_tokens']):,.0f}/1T"
                lines.append(
                    f"    #{i} {lv['goodput_gain_pct']:+.2f}% goodput ({saved_s}): {lv['action']}"
                )
        z3_r = report.get("z3")
        if isinstance(z3_r, Mapping):
            lines.append(
                f"  Z3 Check  : status={z3_r.get('status')} feasible={z3_r.get('feasible')} core={z3_r.get('unsat_core', [])}"
            )
        return "\n".join(lines)

    if kind == "cluster_training_recommend":
        lines = [
            f"[Cluster Training Recommender] {report['model']} | N={report['world_size']:,}x {report['device']} ({report['topology']}) | "
            f"fitting={report['num_fitting']}/{report['num_candidates_evaluated']}",
        ]
        if report.get("best"):
            lines.append(format_cluster_report(report["best"]))
        else:
            lines.append("  No fitting layout found within per-GPU VRAM budget.")
        return "\n".join(lines)

    if kind == "cluster_inference":
        sel = report.get("selected") or {}
        wl = report["workload"]
        lines = [
            f"[Cluster Inference] {report['model']} on {report['world_size']:,}x {report['device']} ({report['quant_label']} | {report['topology']['name']})",
            f"  Workload  : L0_mean={wl['prompt_len_mean']:.0f} (P99={wl['prompt_len_p99']:.0f}) gen={wl['gen_len_mean']:.0f} | "
            f"KV/req={wl['kv_per_req_mean_MiB']:.1f} MiB | SLO: TTFT_P99<={wl['ttft_p99_slo_ms']:.0f}ms, TPOT_P99<={wl['tpot_p99_slo_ms']:.0f}ms",
            f"  Selected  : mode={report['recommended_mode']} | meets_P99_SLO={sel.get('meets_p99_slo')} | "
            f"QPS={sel.get('evaluated_qps')}/{sel.get('fleet_capacity_qps')} (rho={sel.get('utilization_rho')})",
            f"  Latency   : TTFT P50/P95/P99 = {sel.get('TTFT_p50_ms')}/{sel.get('TTFT_p95_ms')}/{sel.get('TTFT_p99_ms')} ms | "
            f"TPOT P50/P95/P99 = {sel.get('TPOT_p50_ms')}/{sel.get('TPOT_p95_ms')}/{sel.get('TPOT_p99_ms')} ms",
            f"  Economics : {sel.get('output_tok_per_s', 0.0):,.1f} out tok/s | ${sel.get('usd_per_1m_output_tokens', 0.0):.4f}/1M out tok",
        ]
        if sel.get("mode") == "pd_disaggregated":
            kv = sel["kv_transfer"]
            lines.append(
                f"  PD Split  : Prefill={sel['prefill_gpus']} GPUs ({sel['prefill_replicas']} reps) | "
                f"Decode={sel['decode_gpus']} GPUs ({sel['decode_replicas']} reps, EP={sel['decode_layout']['ep']}) | "
                f"KV({kv['path']}): {kv['payload_per_req_MiB']:.1f} MiB, exp={kv['exposed_ttft_ms']:.2f}ms, rho={kv['kv_fabric_utilization_rho']:.2f}"
            )
        ad = report.get("adaptive_depth_comparison")
        if ad:
            lines.append(
                f"  Loop Depth: E[D]={ad['mean_depth_steps']:.2f} | Sync E[max D]={ad['synchronous_expected_max_steps']:.2f} "
                f"(waste={ad['synchronous_depth_straggler_waste_pct']:.1f}%) -> Continuous-Depth {ad['continuous_depth_speedup_x']:.2f}x"
            )
        return "\n".join(lines)

    if kind == "cluster_reconcile":
        lines = [
            f"[Cluster Evidence Reconciliation] status={report['overall_status']} | dominant_gap={report['dominant_gap_bucket']} | cal_scale={report['suggested_calibration_scale']}",
        ]
        for chk in report.get("checks", []):
            lines.append(
                f"  [{chk['status']:10s}] {chk['metric']}: pred={chk.get('predicted')} vs meas={chk.get('measured')} {chk.get('unit', '')}"
            )
        for p in report.get("prescriptions", []):
            lines.append(f"  -> {p}")
        return "\n".join(lines)

    return json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
