"""Interconnect profiles and precedence-ordered selection for distributed jobs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from proofline._compat import publish_records
from proofline._utils import strict_bool, strict_float, strict_int
from proofline.config import Catalog
from proofline.hardware.devices import GPU


@dataclass(frozen=True)
class InterconnectSpec:
    """Per-rank full-duplex fabric rates and a shared inter-node uplink."""

    name: str
    topology: str
    bw_uni_gbs: float
    alpha_fabric_us: float
    alpha_barrier_us: float
    supports_multicast: bool = False
    supports_symmetric_mem: bool = False
    comm_sms_standard: int = 8
    comm_sms_symmetric: int = 2
    inter_node_bw_uni_gbs: float = 50.0
    inter_node_alpha_us: float = 3.5
    ranks_per_node: int = 8

    def __post_init__(self) -> None:
        for name in ("name", "topology"):
            _nonempty(getattr(self, name), name)
        for name in ("bw_uni_gbs", "inter_node_bw_uni_gbs"):
            strict_float(getattr(self, name), name, exclusive_min=0.0)
        for name in ("alpha_fabric_us", "alpha_barrier_us", "inter_node_alpha_us"):
            strict_float(getattr(self, name), name, min_val=0.0)
        for name in ("comm_sms_standard", "comm_sms_symmetric", "ranks_per_node"):
            strict_int(getattr(self, name), name, min_val=int(name == "ranks_per_node"))
        for name in ("supports_multicast", "supports_symmetric_mem"):
            strict_bool(getattr(self, name), name)


@dataclass(frozen=True)
class FabricRule:
    """A rule matches all supplied predicates; highest priority wins."""

    priority: int
    fabric: str
    arch: str = ""
    arch_prefix: str = ""
    min_host_bw_gbs: float = 0.0
    above_link_rate: str = ""
    use_device_bw: bool = False
    use_host_fallback: bool = False

    def matches(self, gpu: GPU) -> bool:
        return (
            (not self.arch or self.arch == gpu.arch)
            and gpu.arch.startswith(self.arch_prefix)
            and gpu.host_bw_gbs >= self.min_host_bw_gbs
        )


@dataclass(frozen=True)
class ParallelPolicy:
    async_tp_fraction: float
    gradient_overlap: float
    sharded_activation_fraction: float
    shared_compute_vendors: tuple[str, ...]
    min_shared_sms: int
    min_compute_fraction: float
    switched_topologies: tuple[str, ...]
    zero_stages: tuple[int, ...]
    sequence_parallel: tuple[bool, ...]
    reserve_gib: float
    optimizer: str
    moe_skew_factor: float


def _nonempty(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _decode_policy(key: str, row: Mapping[str, Any]) -> ParallelPolicy:
    if key != "default":
        raise ValueError(
            f"unsupported parallel policy {key!r}; configure parallel_policy.default"
        )
    policy: ParallelPolicy = ParallelPolicy(**row)
    for name in (
        "async_tp_fraction",
        "gradient_overlap",
        "sharded_activation_fraction",
        "min_compute_fraction",
    ):
        fraction: float = getattr(policy, name)
        strict_float(
            fraction,
            name,
            min_val=0.0,
            max_val=1.0,
            exclusive_min=name == "min_compute_fraction",
        )
    strict_int(policy.min_shared_sms, "min_shared_sms", min_val=1)
    strict_float(policy.reserve_gib, "reserve_gib", min_val=0.0)
    from proofline.fleet.training_policy import optimizers

    _nonempty(policy.optimizer, "optimizer")
    if policy.optimizer not in optimizers:
        raise ValueError(f"unknown optimizer {policy.optimizer!r}")
    strict_float(policy.moe_skew_factor, "moe_skew_factor", min_val=1.0)
    for name in (
        "shared_compute_vendors",
        "switched_topologies",
        "zero_stages",
        "sequence_parallel",
    ):
        values: tuple[Any, ...] = getattr(policy, name)
        if not isinstance(values, (tuple, list)) or len(set(values)) != len(values):
            raise ValueError(f"{name} requires a list of unique values")
        if name in ("zero_stages", "sequence_parallel") and not values:
            raise ValueError(f"{name} requires at least one choice")
        for value in values:
            if name == "sequence_parallel":
                strict_bool(value, name)
            elif name == "zero_stages":
                strict_int(value, name, min_val=0, max_val=3)
            else:
                _nonempty(value, name)
    return policy


def _decode_fabric(key: str, row: Mapping[str, Any]) -> InterconnectSpec:
    if "name" in row:
        return InterconnectSpec(**row)
    return InterconnectSpec(name=key, **row)


def _decode_rule(key: str, row: Mapping[str, Any]) -> FabricRule:
    rule: FabricRule = FabricRule(**row)
    strict_int(rule.priority, "priority")
    strict_float(rule.min_host_bw_gbs, "min_host_bw_gbs", min_val=0.0)
    for name in ("arch", "arch_prefix", "above_link_rate"):
        if name in row:
            _nonempty(row[name], name)
    _nonempty(rule.fabric, "fabric")
    strict_bool(rule.use_device_bw, "use_device_bw")
    strict_bool(rule.use_host_fallback, "use_host_fallback")
    for fabric in (rule.fabric, rule.above_link_rate):
        if fabric and fabric not in INTERCONNECT_PRESETS:
            raise ValueError(f"unknown fabric {fabric!r}")
    return rule


INTERCONNECT_PRESETS: Catalog[InterconnectSpec] = Catalog(
    "interconnects", _decode_fabric
)
_RULES: Catalog[FabricRule] = Catalog("interconnect_rules", _decode_rule)
PARALLEL_POLICY: Catalog[ParallelPolicy] = Catalog("parallel_policy", _decode_policy)


def _preset(name: str) -> InterconnectSpec:
    try:
        return INTERCONNECT_PRESETS[name]
    except KeyError:
        raise ValueError(f"unknown interconnect preset {name!r}") from None


def infer_interconnect(
    gpu: GPU, interconnect: InterconnectSpec | str | None = None
) -> InterconnectSpec:
    """Explicit requests take precedence over architecture and bandwidth rules."""
    if isinstance(interconnect, InterconnectSpec):
        return interconnect
    if interconnect is not None:
        return _preset(interconnect)
    rule: FabricRule | None = max(
        (r for r in _RULES.values() if r.matches(gpu)),
        key=lambda r: r.priority,
        default=None,
    )
    if rule is None:
        raise ValueError(f"no interconnect rule matched {gpu.arch!r}")
    fabric: InterconnectSpec = _preset(rule.fabric)
    bw: float = gpu.interconnect_bw_gbs or (
        gpu.host_bw_gbs if rule.use_host_fallback else 0.0
    )
    if rule.above_link_rate and bw > fabric.bw_uni_gbs:
        fabric = _preset(rule.above_link_rate)
    return replace(fabric, bw_uni_gbs=bw) if rule.use_device_bw and bw > 0 else fabric


publish_records("proofline.distributed", InterconnectSpec)
