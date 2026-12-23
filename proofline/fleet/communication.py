"""Construct parallel layouts and per-axis communication plans for native pricing."""

from __future__ import annotations

import math
import numbers
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Any

from proofline._compat import publish_records
from proofline._native import distributed as _kernel
from proofline.fleet.interconnect import (
    PARALLEL_POLICY,
    InterconnectSpec,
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

    fabric: _kernel.Fabric = _fabric(ic, ic.topology in PARALLEL_POLICY["default"].switched_topologies)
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
        local_symmetric: bool = symmetric and ic.supports_symmetric_mem and n_ranks <= ic.ranks_per_node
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
    moe_skew_factor: float = field(default_factory=lambda: PARALLEL_POLICY["default"].moe_skew_factor)

    def __post_init__(self) -> None:
        degree_names = ("dp", "tp", "pp", "cp", "ep", "num_microbatches")
        for attr in degree_names:
            val = getattr(self, attr)
            if isinstance(val, bool) or not isinstance(val, numbers.Integral) or int(val) < 1:
                raise ValueError("parallel degrees and num_microbatches must be positive integers")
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


publish_records("proofline.distributed", ParallelStrategy)
