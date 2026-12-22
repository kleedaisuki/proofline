"""Construct parallel layouts and per-axis communication plans for native pricing."""

from __future__ import annotations

import math
import numbers
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from typing import Any

from proofline._compat import publish_records
from proofline._native import distributed as _kernel
from proofline.fleet.interconnect import (
    PARALLEL_POLICY,
    InterconnectSpec,
    ParallelPolicy,
    _preset,
    infer_interconnect,
)
from proofline.hardware.devices import GPU

_STANDARD = "standard_ring_tree"
_SYMMETRIC = "symmetric_sol"
_PROTOCOLS = (_STANDARD, _SYMMETRIC)
_COLLECTIVES: dict[str, _kernel.Operation] = {
    "all_reduce": _kernel.Operation.REDUCE,
    "reduce_scatter": _kernel.Operation.PARTITION,
    "all_gather": _kernel.Operation.PARTITION,
    "all_to_all": _kernel.Operation.EXCHANGE,
    "p2p": _kernel.Operation.SEND,
}


@lru_cache(maxsize=256)
def _fabric(ic: InterconnectSpec, switched: bool) -> _kernel.Fabric:
    return _kernel.Fabric(
        per_node=ic.ranks_per_node,
        local_gbs=ic.bw_uni_gbs,
        uplink_gbs=ic.inter_node_bw_uni_gbs,
        local_us=ic.alpha_fabric_us,
        uplink_us=ic.inter_node_alpha_us,
        barrier_us=ic.alpha_barrier_us,
        switched=switched,
        symmetric_memory=ic.supports_symmetric_mem,
        multicast=ic.supports_multicast,
    )


@lru_cache(maxsize=256)
def _uplink(ic: InterconnectSpec) -> InterconnectSpec:
    return replace(ic, ranks_per_node=1)


def analyze_collective(
    op: str,
    msg_bytes: float,
    n_ranks: int,
    interconnect: InterconnectSpec | str | GPU,
    *,
    protocol: str = _STANDARD,
    skew_factor: float = 1.0,
) -> dict[str, Any]:
    """Model a collective on the busiest rank using directional link bytes."""
    if op not in _COLLECTIVES or protocol not in _PROTOCOLS:
        raise ValueError(f"unknown collective or protocol: {op!r}, {protocol!r}")
    if isinstance(n_ranks, bool) or not isinstance(n_ranks, numbers.Integral):
        raise TypeError("n_ranks must be integral")
    if not math.isfinite(msg_bytes) or not math.isfinite(skew_factor):
        raise ValueError("message size and routing skew must be finite")
    if isinstance(interconnect, GPU):
        ic: InterconnectSpec = infer_interconnect(interconnect)
    else:
        ic = _preset(interconnect) if isinstance(interconnect, str) else interconnect

    fabric: _kernel.Fabric = _fabric(
        ic, ic.topology in PARALLEL_POLICY["default"].switched_topologies
    )
    symmetric: bool = protocol == _SYMMETRIC
    latency: float
    bandwidth: float
    volume: float
    latency, bandwidth, volume = _kernel.collective(
        _COLLECTIVES[op],
        msg_bytes,
        max(0, int(n_ranks)),
        fabric,
        symmetric,
        skew_factor,
    )
    sms: int = 0
    if n_ranks > 1 and msg_bytes > 0:
        local_symmetric: bool = (
            symmetric and ic.supports_symmetric_mem and n_ranks <= ic.ranks_per_node
        )
        sms = ic.comm_sms_symmetric if local_symmetric else ic.comm_sms_standard

    # One outgoing read and one incoming write per transferred byte.
    return {
        "op": op,
        "protocol": protocol,
        "n_ranks": n_ranks,
        "msg_bytes": msg_bytes,
        "link_bytes_per_rank": volume,
        "hbm_comm_bytes_per_rank": 2 * volume,
        "T_latency_us": latency,
        "T_bandwidth_us": bandwidth,
        "T_collective_us": latency + bandwidth,
        "comm_sms_used": sms,
    }


@dataclass(frozen=True)
class ParallelStrategy:
    dp: int = 1
    tp: int = 1
    pp: int = 1
    cp: int = 1
    ep: int = 1
    zero_stage: int = 0
    sequence_parallel: bool = False
    num_microbatches: int = 1
    comm_protocol: str = _STANDARD
    async_tp_overlap: bool = False
    moe_skew_factor: float = field(
        default_factory=lambda: PARALLEL_POLICY["default"].moe_skew_factor
    )

    def __post_init__(self) -> None:
        degree_names = ("dp", "tp", "pp", "cp", "ep", "num_microbatches")
        for attr in degree_names:
            val = getattr(self, attr)
            if (
                isinstance(val, bool)
                or not isinstance(val, numbers.Integral)
                or int(val) < 1
            ):
                raise ValueError(
                    "parallel degrees and num_microbatches must be positive integers"
                )
            object.__setattr__(self, attr, int(val))
        if (
            isinstance(self.zero_stage, bool)
            or not isinstance(self.zero_stage, numbers.Integral)
            or int(self.zero_stage) not in (0, 1, 2, 3)
        ):
            raise ValueError("zero_stage must be between 0 and 3")
        object.__setattr__(self, "zero_stage", int(self.zero_stage))
        if (self.dp * self.tp * self.cp) % self.ep:
            raise ValueError("ep must divide dp * tp * cp")
        if self.sequence_parallel and self.tp == 1:
            raise ValueError("sequence_parallel requires tp > 1")
        if self.comm_protocol not in _PROTOCOLS:
            raise ValueError(f"unknown communication protocol {self.comm_protocol!r}")
        if not math.isfinite(self.moe_skew_factor):
            raise ValueError("moe_skew_factor must be finite")

    @property
    def world_size(self) -> int:
        return self.dp * self.tp * self.pp * self.cp

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _Communication:
    ic: InterconnectSpec
    protocol: str
    exposed: dict[str, float] = field(default_factory=dict)
    overlapped: dict[str, float] = field(default_factory=dict)
    link_bytes: float = 0.0
    hbm_bytes: float = 0.0
    sms: int = 0
    tp_windows: list[tuple[float, float]] = field(default_factory=list)
    policy: ParallelPolicy = field(default_factory=lambda: PARALLEL_POLICY["default"])

    def add(
        self,
        name: str,
        op: str,
        msg: float,
        ranks: int,
        calls: float,
        *,
        overlap: float = 0.0,
        bandwidth_overlap_us: float = 0.0,
        cross_node: bool = False,
        skew: float = 1.0,
        tp_work_share: float = 0.0,
    ) -> None:
        if calls <= 0 or msg <= 0 or ranks <= 1:
            return
        ic: InterconnectSpec = _uplink(self.ic) if cross_node else self.ic
        report: dict[str, Any] = analyze_collective(
            op, msg, ranks, ic, protocol=self.protocol, skew_factor=skew
        )
        if bandwidth_overlap_us:
            bandwidth_overlap_us = min(
                bandwidth_overlap_us,
                self.policy.async_tp_fraction * calls * report["T_bandwidth_us"],
            )
        if tp_work_share:
            cap: float = (
                self.policy.async_tp_fraction * calls * report["T_bandwidth_us"]
            )
            if cap > 0:
                self.tp_windows.append((cap, tp_work_share))
                self.sms = max(self.sms, report["comm_sms_used"])
        duration: float = calls * report["T_collective_us"]
        hidden: float = overlap * duration + min(
            (1 - overlap) * calls * report["T_bandwidth_us"], bandwidth_overlap_us
        )
        self.exposed[name] = self.exposed.get(name, 0.0) + duration - hidden
        if hidden > 0:
            self.overlapped[name] = self.overlapped.get(name, 0.0) + hidden
            self.sms = max(self.sms, report["comm_sms_used"])
        self.link_bytes += calls * report["link_bytes_per_rank"]
        self.hbm_bytes += calls * report["hbm_comm_bytes_per_rank"]

    def add_tp(
        self,
        msg: float,
        calls: float,
        strategy: ParallelStrategy,
        compute_us: float | None = None,
    ) -> None:
        operations: tuple[str, ...] = (
            ("reduce_scatter", "all_gather")
            if strategy.sequence_parallel
            else ("all_reduce",)
        )
        for op in operations:
            limit: float = 0.0
            if compute_us is not None and strategy.async_tp_overlap and strategy.tp > 1:
                limit = compute_us / len(operations)
            self.add(
                "tp",
                op,
                msg,
                strategy.tp,
                calls,
                bandwidth_overlap_us=limit,
                tp_work_share=(
                    0.5 / len(operations)
                    if compute_us is None and strategy.async_tp_overlap
                    else 0.0
                ),
            )

    def add_context(
        self, msg: float, rings: float, degrees: ParallelStrategy, compute_us: float
    ) -> None:
        hops = degrees.cp - 1
        if hops <= 0 or rings <= 0 or msg <= 0:
            return
        remote = degrees.cp * degrees.tp > self.ic.ranks_per_node
        fabric: InterconnectSpec = _uplink(self.ic) if remote else self.ic
        hop_us = analyze_collective("p2p", msg, 2, fabric, protocol=self.protocol)[
            "T_collective_us"
        ]
        calls = hops * rings
        # Expose at least the final hop when the available attention work cannot cover the ring.
        overlap = min(compute_us, max(0.0, calls * hop_us - min(rings, calls) * hop_us))
        if compute_us >= calls * hop_us:
            overlap = calls * hop_us
        self.add(
            "cp",
            "p2p",
            msg,
            2,
            calls,
            overlap=overlap / (calls * hop_us) if hop_us else 0.0,
            cross_node=remote,
        )


publish_records("proofline.distributed", ParallelStrategy)
