"""Immutable cluster resources and late-bound deployment policies."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields, replace
from functools import cache, lru_cache
from types import MappingProxyType
from typing import Any, cast, get_type_hints

from proofline._compat import publish_records
from proofline._native import fleet as kernel
from proofline._utils import resolve_gpu as _resolve_gpu_shared
from proofline._utils import strict_bool as _strict_bool
from proofline._utils import strict_float as _strict_float
from proofline._utils import strict_int as _strict_int
from proofline.config import Catalog, catalog, settings
from proofline.fleet.training_policy import Optimizer, optimizers
from proofline.hardware.devices import GPU

_PIPELINE_SCHEDULES = ("1f1b", "interleaved_1f1b", "zero_bubble", "dualpipe")
_CHECKPOINT_MODES = (
    "async_local_nvme",
    "async_parallel_fs",
    "sync_parallel_fs",
    "sync_object_store",
)


def _name(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty name")
    return value


@dataclass(frozen=True, slots=True)
class Rule:
    """Any matching selector applies; rules are evaluated in declaration order."""

    topology: str
    names: tuple[str, ...] = ()
    arch: tuple[str, ...] = ()
    arch_prefix: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _name(self.topology, "topology")
        if not (self.names or self.arch or self.arch_prefix):
            raise ValueError("routing rules require at least one selector")
        for group in (self.names, self.arch, self.arch_prefix):
            if not isinstance(group, tuple):
                raise TypeError("routing selectors must be arrays of strings")
            for item in group:
                _name(item, "routing selector")

    def matches(self, gpu: GPU) -> bool:
        return (
            gpu.arch in self.arch
            or gpu.arch.startswith(self.arch_prefix)
            or any(tag.casefold() in gpu.name.casefold() for tag in self.names)
        )


@dataclass(frozen=True, slots=True)
class Activation:
    remat: float
    traffic: float
    stored: float
    weight_reads: float

    def __post_init__(self) -> None:
        _strict_float(self.remat, "remat", exclusive_min=0.0)
        _strict_float(self.traffic, "traffic", min_val=0.0)
        _strict_float(self.stored, "stored", min_val=0.0)
        _strict_float(self.weight_reads, "weight_reads", min_val=0.0)


_FRACTION: Mapping[str, bool] = {"fraction": True}
_POSITIVE: Mapping[str, bool] = {"positive": True}
_POSITIVE_FRACTION: Mapping[str, bool] = {"positive": True, "fraction": True}


@dataclass(frozen=True, slots=True)
class Routing:
    storage: str
    fallback: str
    rules: tuple[Rule, ...]


@dataclass(frozen=True, slots=True)
class Wire:
    bandwidth_floor: float = field(metadata=_POSITIVE_FRACTION)
    leaf_penalty: float
    spine_latency_weight: float
    congestion_latency_weight: float
    hop_penalty: float
    sharp_limit: float
    overlap_residual: float = field(metadata=_FRACTION)
    leaf_barrier_us: float
    spine_barrier_us: float


@dataclass(frozen=True, slots=True)
class Training:
    optimizer: str
    master_bytes: float
    optimizer_bytes: float = field(init=False)
    gradient_bytes: float
    duplicate_weights: float = field(metadata=_POSITIVE)
    inflight_multiplier: float = field(metadata=_POSITIVE)
    min_ep_share: float = field(metadata=_POSITIVE_FRACTION)
    max_ep_share: float = field(metadata=_FRACTION)
    min_compute_fraction: float = field(metadata=_POSITIVE_FRACTION)
    min_overlap_sms: int
    max_overlap_sms: int
    overlap_divisor: int
    launches_per_layer: float
    ep_overlap: float = field(metadata=_FRACTION)
    ep_overlap_async: float = field(metadata=_FRACTION)
    dual_ep_overlap: float = field(metadata=_FRACTION)
    dual_ep_overlap_async: float = field(metadata=_FRACTION)
    compute_overlap: float = field(metadata=_FRACTION)
    tp_exposure: float = field(metadata=_FRACTION)
    sp_exposure: float = field(metadata=_FRACTION)
    cp_overlap: float = field(metadata=_FRACTION)
    pp_exposure: float = field(metadata=_FRACTION)
    sparse_bubble: float = field(metadata=_FRACTION)
    full_bubble: float = field(metadata=_FRACTION)
    dual_short_factor: float = field(metadata=_POSITIVE)
    dp_overlap: float = field(metadata=_FRACTION)
    zero_overlap: float = field(metadata=_FRACTION)
    min_interval: float = field(metadata=_POSITIVE)
    max_interval: float
    min_host_gbs: float = field(metadata=_POSITIVE)
    local_load: float = field(metadata=_FRACTION)
    remote_load: float = field(metadata=_FRACTION)
    contended_load: float = field(metadata=_FRACTION)
    tensor_load: float = field(metadata=_FRACTION)
    context_load: float = field(metadata=_FRACTION)
    pipeline_load: float = field(metadata=_FRACTION)
    activation: Mapping[str, Activation]

    def __post_init__(self) -> None:
        opt: Optimizer = optimizers[_name(self.optimizer, "optimizer")]
        object.__setattr__(
            self, "optimizer_bytes", opt.state_bytes + self.master_bytes if opt.update else 0.0
        )


@dataclass(frozen=True, slots=True)
class Search:
    tp: tuple[int, ...]
    pp: tuple[int, ...]
    cp: tuple[int, ...]
    sequence_parallel: tuple[bool, ...]
    ep: tuple[int, ...]
    schedules: tuple[str, ...]
    zero: tuple[int, ...]
    overlap: tuple[bool, ...]
    reserve_gib: float
    skew: float
    chunks: int
    activation: str
    micro_batch: int


@dataclass(frozen=True, slots=True)
class Serving:
    ep: tuple[int, ...]
    min_wide_ep: int
    split_pool_minimum: int
    auto_prefill_ep: int
    colocated_batches: tuple[int, ...]
    decode_batches: tuple[int, ...]
    colocated_growth: float
    decode_growth: float
    split_limit: int
    split_fractions: tuple[float, ...]
    launches: float
    congestion_load: float = field(metadata=_FRACTION)
    tail_probability: float = field(metadata=_FRACTION)
    slowdown: float
    round_robin_decay: float
    prefix_floor: float = field(metadata=_FRACTION)
    prefix_decay: float
    imbalance_max: float
    imbalance_growth: float
    kv_leaf_load: float = field(metadata=_FRACTION)
    kv_spine_load: float = field(metadata=_FRACTION)
    kv_congestion_cap: float = field(metadata=_FRACTION)
    kv_saturation: float = field(metadata=_FRACTION)
    kv_median_delay: float = field(metadata=_FRACTION)
    kv_p95_delay: float = field(metadata=_FRACTION)
    kv_reuse: float = field(metadata=_FRACTION)
    layerwise_exposure: float = field(metadata=_FRACTION)
    target_utilization: float = field(metadata=_POSITIVE_FRACTION)
    max_utilization: float = field(metadata=_POSITIVE_FRACTION)
    pd_threshold: float = field(metadata=_POSITIVE)
    overload_weight: float
    hol_mean: float
    hol_p95: float
    hol_p99: float
    chunked_p95: float
    chunked_p99: float
    compaction_overhead: float = field(metadata=_FRACTION)


@dataclass(frozen=True, slots=True)
class Latency:
    host_floor_gbs: float = field(metadata=_POSITIVE)
    hbm_threshold_gbs: float
    fast_hbm_ns: float
    smem_gbs_per_sm: float
    cpu: tuple[float, ...]
    tpu: tuple[float, ...]
    gpu: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class Roi:
    compute_scale: float = field(metadata=_POSITIVE)
    target_skew: float
    upgrade_above: float
    upgrade_below: float
    target_derate: float = field(metadata=_POSITIVE_FRACTION)
    target_penalty: float = field(metadata=_FRACTION)
    jitter_threshold: float
    jitter_scale: float = field(metadata=_FRACTION)
    recovery_threshold_min: float
    target_recovery_min: float


Policy = Routing | Wire | Training | Search | Serving | Latency | Roi
_KINDS: dict[str, type[Policy]] = {
    "routing": Routing,
    "wire": Wire,
    "training": Training,
    "search": Search,
    "serving": Serving,
    "latency": Latency,
    "roi": Roi,
}


def _choices(name: str, value: Any, latency_vector: bool) -> None:
    if not isinstance(value, tuple) or not value:
        raise ValueError(f"{name} must be a nonempty array")
    if latency_vector and len(value) != 4:
        raise ValueError(f"{name} must contain register, shared, L2, DRAM latencies")
    if not latency_vector and len(set(value)) != len(value):
        raise ValueError(f"{name} must contain unique candidates")
    for item in value:
        if latency_vector:
            _strict_float(item, name, min_val=0)
        elif name == "split_fractions":
            _strict_float(item, name, exclusive_min=0.0, max_val=1.0)
        elif name == "zero":
            _strict_int(item, name, min_val=0, max_val=3)
        elif name in ("overlap", "sequence_parallel"):
            _strict_bool(item, name)
        elif name == "schedules":
            if item not in _PIPELINE_SCHEDULES:
                raise ValueError(f"invalid schedule {item!r}")
        else:
            _strict_int(item, name, min_val=1)


@cache
def _field_types(schema: type[Policy]) -> Mapping[str, Any]:
    return get_type_hints(schema)


def _decode_policy(key: str, row: Mapping[str, Any]) -> Policy:
    if key not in _KINDS:
        raise ValueError(f"unknown fleet policy {key!r}")
    values: dict[str, Any] = dict(row)
    if key == "routing":
        values["rules"] = tuple(Rule(**rule) for rule in row["rules"])
    elif key == "training":
        if not isinstance(row["activation"], Mapping):
            raise ValueError("activation must be a mapping of checkpoint policies")
        values["activation"] = MappingProxyType(
            {_name(k, "checkpoint"): Activation(**v) for k, v in row["activation"].items()}
        )
    policy: Policy = _KINDS[key](**values)
    types: Mapping[str, Any] = _field_types(type(policy))
    for descriptor in fields(policy):
        name: str = descriptor.name
        if not descriptor.init or name == "rules" or (name == "activation" and key == "training"):
            continue
        value: Any = values[name]
        if types[name] is str:
            _name(value, name)
        elif types[name] is int:
            _strict_int(
                value, name, min_val=0 if name in ("min_overlap_sms", "max_overlap_sms") else 1
            )
        elif types[name] is float:
            _strict_float(
                value,
                name,
                min_val=0.0,
                exclusive_min=bool(descriptor.metadata.get("positive")),
                max_val=1.0 if descriptor.metadata.get("fraction") else None,
            )
        else:
            _choices(name, value, key == "latency")
    if isinstance(policy, Training):
        if not (policy.min_ep_share <= policy.max_ep_share < 1):
            raise ValueError("EP shares must satisfy 0 < min_ep_share <= max_ep_share < 1")
        if (
            policy.min_overlap_sms > policy.max_overlap_sms
            or policy.min_interval > policy.max_interval
        ):
            raise ValueError("inverted overlap SMS or checkpoint interval bounds")
    if isinstance(policy, Serving):
        if policy.kv_congestion_cap >= 1:
            raise ValueError("kv_congestion_cap must be < 1")
        if min(policy.decode_growth, policy.colocated_growth) <= 1:
            raise ValueError("batch growth must be > 1")
        if policy.compaction_overhead > 0.5:
            raise ValueError("compaction_overhead must be <= 0.5")
    if isinstance(policy, Roi) and (policy.target_skew < 1 or policy.target_penalty > 0.85):
        raise ValueError("ROI target_skew must be >= 1 and target_penalty <= 0.85")
    if isinstance(policy, Search) and policy.skew < 1:
        raise ValueError("skew must be >= 1")
    return policy


_POLICY: Catalog[Policy] = Catalog("fleet", _decode_policy)


def routing() -> Routing:
    return cast(Routing, _POLICY["routing"])


def training() -> Training:
    return cast(Training, _POLICY["training"])


def serving() -> Serving:
    return cast(Serving, _POLICY["serving"])


def search() -> Search:
    return cast(Search, _POLICY["search"])


def latency() -> Latency:
    return cast(Latency, _POLICY["latency"])


def roi() -> Roi:
    return cast(Roi, _POLICY["roi"])


def _resolve_gpu(gpu: GPU | str | None) -> GPU:
    if gpu is None:
        gpu = settings("cluster")["gpu"] or settings("analysis")["gpu"]
    return _resolve_gpu_shared(gpu, caller="cluster_scale")


def _topology_default(name: str) -> Any:
    return field(default_factory=lambda: settings("cluster_topology")[name])


def _storage_default(name: str) -> Any:
    return field(default_factory=lambda: settings("cluster_storage")[name])


def _reliability_default(name: str) -> Any:
    return field(default_factory=lambda: catalog("reliability")["default"][name])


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
    scale_up_barrier_us: float = _topology_default("scale_up_barrier_us")
    scale_up_multicast: bool = _topology_default("scale_up_multicast")
    scale_up_symmem: bool = _topology_default("scale_up_symmem")
    leaf_radix_gpus: int = _topology_default("leaf_radix_gpus")
    leaf_tech: str = _topology_default("leaf_tech")
    leaf_bw_uni_gbs_per_gpu: float = _topology_default("leaf_bw_uni_gbs_per_gpu")
    leaf_alpha_us: float = _topology_default("leaf_alpha_us")
    spine_oversubscription: float = _topology_default("spine_oversubscription")
    spine_alpha_us: float = _topology_default("spine_alpha_us")
    ecmp_collision_derate: float = _topology_default("ecmp_collision_derate")
    pfc_congestion_penalty: float = _topology_default("pfc_congestion_penalty")
    supports_sharp: bool = _topology_default("supports_sharp")
    comm_sms_scale_up: int = _topology_default("comm_sms_scale_up")
    comm_sms_scale_out: int = _topology_default("comm_sms_scale_out")
    default_gpu: str = _topology_default("default_gpu")

    def __post_init__(self) -> None:
        for key in ("name", "scale_up_tech", "leaf_tech", "default_gpu"):
            _name(getattr(self, key), key)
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
        _strict_float(
            self.ecmp_collision_derate, "ecmp_collision_derate", exclusive_min=0.0, max_val=1.0
        )
        _strict_float(
            self.pfc_congestion_penalty, "pfc_congestion_penalty", min_val=0.0, max_val=0.85
        )
        _strict_bool(self.scale_up_multicast, "scale_up_multicast")
        _strict_bool(self.scale_up_symmem, "scale_up_symmem")
        _strict_bool(self.supports_sharp, "supports_sharp")

    def effective_leaf_bw_gbs(self, congestion_load: float = 0.5) -> float:
        return network(self).rates(min(1.0, max(0.0, float(congestion_load))))[0]

    def effective_spine_bw_gbs(self, congestion_load: float = 1.0) -> float:
        return network(self).rates(min(1.0, max(0.0, float(congestion_load))))[1]

    def effective_spine_alpha_us(self, congestion_load: float = 1.0) -> float:
        return network(self).rates(min(1.0, max(0.0, float(congestion_load))))[2]

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = asdict(self)
        d["effective_leaf_bw_gbs"] = round(self.effective_leaf_bw_gbs(0.5), 3)
        d["effective_spine_bw_gbs"] = round(self.effective_spine_bw_gbs(1.0), 3)
        return d


@dataclass(frozen=True)
class ClusterStorageSpec:
    """Cluster storage hierarchy for checkpointing and KV offload."""

    name: str
    local_nvme_bw_gbs_per_node: float = _storage_default("local_nvme_bw_gbs_per_node")
    local_nvme_4k_read_us: float = _storage_default("local_nvme_4k_read_us")
    parallel_fs_bw_gbs_per_gpu: float = _storage_default("parallel_fs_bw_gbs_per_gpu")
    parallel_fs_cluster_cap_gbs: float = _storage_default("parallel_fs_cluster_cap_gbs")
    parallel_fs_open_us: float = _storage_default("parallel_fs_open_us")
    object_store_bw_gbs_per_gpu: float = _storage_default("object_store_bw_gbs_per_gpu")
    object_store_cluster_cap_gbs: float = _storage_default("object_store_cluster_cap_gbs")
    object_store_ttfb_ms: float = _storage_default("object_store_ttfb_ms")

    def __post_init__(self) -> None:
        _name(self.name, "name")
        _strict_float(
            self.local_nvme_bw_gbs_per_node, "local_nvme_bw_gbs_per_node", exclusive_min=0.0
        )
        _strict_float(self.local_nvme_4k_read_us, "local_nvme_4k_read_us", min_val=0.0)
        _strict_float(
            self.parallel_fs_bw_gbs_per_gpu, "parallel_fs_bw_gbs_per_gpu", exclusive_min=0.0
        )
        _strict_float(
            self.parallel_fs_cluster_cap_gbs, "parallel_fs_cluster_cap_gbs", exclusive_min=0.0
        )
        _strict_float(self.parallel_fs_open_us, "parallel_fs_open_us", min_val=0.0)
        _strict_float(
            self.object_store_bw_gbs_per_gpu, "object_store_bw_gbs_per_gpu", exclusive_min=0.0
        )
        _strict_float(
            self.object_store_cluster_cap_gbs, "object_store_cluster_cap_gbs", exclusive_min=0.0
        )
        _strict_float(self.object_store_ttfb_ms, "object_store_ttfb_ms", min_val=0.0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ClusterReliabilitySpec:
    """Cluster fault rate, straggler tail, and checkpoint recovery parameters."""

    gpu_afr: float = _reliability_default("gpu_afr")
    node_non_gpu_afr: float = _reliability_default("node_non_gpu_afr")
    restart_recovery_min: float = _reliability_default("restart_recovery_min")
    checkpoint_mode: str = _reliability_default("checkpoint_mode")
    checkpoint_interval_min: float | None = _reliability_default("checkpoint_interval_min")
    async_snapshot_pause_s: float = _reliability_default("async_snapshot_pause_s")
    rank_jitter_cv: float = _reliability_default("rank_jitter_cv")
    heavy_tail_prob_per_gpu_step: float = _reliability_default("heavy_tail_prob_per_gpu_step")
    heavy_tail_slowdown_frac: float = _reliability_default("heavy_tail_slowdown_frac")

    def __post_init__(self) -> None:
        _strict_float(self.gpu_afr, "gpu_afr", min_val=0.0, max_val=20.0)
        _strict_float(self.node_non_gpu_afr, "node_non_gpu_afr", min_val=0.0, max_val=20.0)
        _strict_float(self.restart_recovery_min, "restart_recovery_min", min_val=0.0)
        if self.checkpoint_mode not in _CHECKPOINT_MODES:
            raise ValueError(
                f"checkpoint_mode must be one of {_CHECKPOINT_MODES}, got {self.checkpoint_mode!r}"
            )
        if self.checkpoint_interval_min is not None:
            _strict_float(
                self.checkpoint_interval_min, "checkpoint_interval_min", exclusive_min=0.0
            )
        _strict_float(self.async_snapshot_pause_s, "async_snapshot_pause_s", min_val=0.0)
        _strict_float(self.rank_jitter_cv, "rank_jitter_cv", min_val=0.0, max_val=1.0)
        _strict_float(
            self.heavy_tail_prob_per_gpu_step,
            "heavy_tail_prob_per_gpu_step",
            min_val=0.0,
            max_val=1.0,
        )
        _strict_float(
            self.heavy_tail_slowdown_frac, "heavy_tail_slowdown_frac", min_val=0.0, max_val=10.0
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _topology(key: str, row: Mapping[str, Any]) -> ClusterTopologySpec:
    if "name" in row:
        return ClusterTopologySpec(**row)
    return ClusterTopologySpec(name=key, **row)


def _storage(key: str, row: Mapping[str, Any]) -> ClusterStorageSpec:
    if "name" in row:
        return ClusterStorageSpec(**row)
    return ClusterStorageSpec(name=key, **row)


def _reliability(key: str, row: Mapping[str, Any]) -> ClusterReliabilitySpec:
    return ClusterReliabilitySpec(**row)


CLUSTER_TOPOLOGY_PRESETS: Catalog[ClusterTopologySpec] = Catalog("topologies", _topology)
CLUSTER_STORAGE_PRESETS: Catalog[ClusterStorageSpec] = Catalog("storage", _storage)
CLUSTER_RELIABILITY_PRESETS: Catalog[ClusterReliabilitySpec] = Catalog("reliability", _reliability)


def default_reliability(**overrides: Any) -> ClusterReliabilitySpec:
    base: ClusterReliabilitySpec = CLUSTER_RELIABILITY_PRESETS["default"]
    return replace(base, **overrides) if overrides else base


@lru_cache(maxsize=256)
def _network(topology: ClusterTopologySpec, wire: Wire) -> kernel.Network:
    return kernel.Network(topology, wire)


def network(topology: ClusterTopologySpec) -> kernel.Network:
    return _network(topology, cast(Wire, _POLICY["wire"]))


def infer_cluster_topology(
    gpu: GPU | str | None = None,
    topology: ClusterTopologySpec | str | None = None,
) -> ClusterTopologySpec:
    """Explicit names or specs win over ordered routing rules."""
    if isinstance(topology, ClusterTopologySpec):
        return topology
    if isinstance(topology, str):
        name: str = topology.strip()
        try:
            return CLUSTER_TOPOLOGY_PRESETS[name]
        except KeyError:
            key: str = name.lower().replace("-", "_")
            if key not in CLUSTER_TOPOLOGY_PRESETS:
                raise ValueError(
                    f"unknown cluster topology {topology!r}; choose from {sorted(CLUSTER_TOPOLOGY_PRESETS)}"
                ) from None
            return CLUSTER_TOPOLOGY_PRESETS[key]
    g: GPU = _resolve_gpu(gpu)
    policy: Routing = routing()
    target: str = next((r.topology for r in policy.rules if r.matches(g)), policy.fallback)
    return CLUSTER_TOPOLOGY_PRESETS[target]


def infer_cluster_storage(storage: ClusterStorageSpec | str | None = None) -> ClusterStorageSpec:
    if isinstance(storage, ClusterStorageSpec):
        return storage
    name: str = storage.strip() if storage is not None else routing().storage
    key: str = name if name in CLUSTER_STORAGE_PRESETS else name.lower().replace("-", "_")
    if key not in CLUSTER_STORAGE_PRESETS:
        raise ValueError(
            f"unknown cluster storage {storage!r}; choose from {sorted(CLUSTER_STORAGE_PRESETS)}"
        )
    return CLUSTER_STORAGE_PRESETS[key]


def validate_catalogs() -> None:
    from proofline.config.validation import validate_device_reference

    def check_device(path: str, selector: str) -> None:
        try:
            validate_device_reference(selector)
        except (ValueError, OSError) as exc:
            raise ValueError(f"{path}: {exc}") from exc

    policy: Routing = routing()
    check_device("defaults.cluster.gpu", settings("cluster")["gpu"])
    check_device("defaults.cluster_topology.default_gpu", settings("cluster_topology")["default_gpu"])
    for key, spec in CLUSTER_TOPOLOGY_PRESETS.items():
        check_device(f"catalogs.topologies.{key}.default_gpu", spec.default_gpu)
    infer_cluster_storage()
    # Sparse custom records use these optional parameters even when every built-in preset is complete.
    ClusterStorageSpec(name="defaults")
    ClusterTopologySpec(
        name="defaults",
        ranks_per_node=1,
        scale_up_domain_size=1,
        scale_up_tech="local",
        scale_up_bw_uni_gbs=1.0,
        scale_up_alpha_us=0.0,
    )
    _strict_float(settings("fleet")["collective_load"], "collective_load", min_val=0, max_val=1)
    _strict_float(settings("fleet")["vram_reserve_gib"], "vram_reserve_gib", min_val=0)
    _strict_float(settings("fleet")["arrival_cv"], "arrival_cv", min_val=0, max_val=5)
    _strict_float(settings("fleet")["kv_pool_util"], "kv_pool_util", exclusive_min=0, max_val=0.98)
    _strict_int(settings("fleet")["serve_world_size"], "serve_world_size", min_val=1)
    for key in (policy.fallback, *(r.topology for r in policy.rules)):
        if key not in CLUSTER_TOPOLOGY_PRESETS:
            raise ValueError(f"fleet.routing: unknown topology {key!r}")
    if search().activation not in training().activation:
        raise ValueError(f"fleet.search.activation: unknown activation {search().activation!r}")


publish_records(
    "proofline.cluster_scale",
    ClusterTopologySpec,
    ClusterStorageSpec,
    ClusterReliabilitySpec,
)
