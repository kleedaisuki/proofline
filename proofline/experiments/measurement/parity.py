"""Recursive output parity. One traversal owns all counts, pairings and policy."""

from __future__ import annotations

import collections
import sys
from dataclasses import dataclass, field
from typing import Any

import torch

from proofline.experiments.measurement.frozen import (
    _FrozenBytearray,
    _FrozenContainer,
    _FrozenCustomObj,
    _FrozenCycle,
    _FrozenNdarray,
    _FrozenNdarraySubclass,
    _FrozenScalarSubclass,
    _FrozenTensor,
)
from proofline.experiments.policy import parity_chunk_elements

from . import parity_containers as containers
from .parity_arrays import compare_array, compare_array_subclass
from .parity_scalars import _scalar_to_exact_fraction as _scalar_to_exact_fraction
from .parity_scalars import (
    compare_numpy_scalar,
    compare_scalar,
)
from .parity_state import AliasTracker, ParityStats, _build_unfrozen_phys_map
from .parity_tensor import compare_tensor

_FROZEN_NODE_TYPES = (
    _FrozenContainer,
    _FrozenCycle,
    _FrozenTensor,
    _FrozenCustomObj,
    _FrozenScalarSubclass,
    _FrozenNdarraySubclass,
    _FrozenNdarray,
    _FrozenBytearray,
)

_Pair = tuple[int, int, bool, bool, bool]
_Counts = tuple[int, int, int, int]


@dataclass(slots=True)
class TreeComparison:
    rtol: float
    atol: float
    require_dtype_match: bool
    require_device_match: bool
    expected_device: torch.device | None
    aliases: AliasTracker
    numpy: Any
    chunk_elements: int
    # A cached pair replays its logical leaf counts at each use, but contributes
    # only one physical comparison. None marks a back edge to an active pair.
    compared: dict[_Pair, _Counts | None] = field(default_factory=dict)
    ephemeral_depth: int = 0

    @property
    def stats(self) -> ParityStats:
        return self.aliases.stats

    def walk(
        self,
        r: Any,
        c: Any,
        path: str,
        *,
        skip_device_check: bool = False,
        exact_scalar_keys: bool = False,
        track_aliases: bool = True,
    ) -> None:
        # Temporary arrays and scalar projections have no persistent output
        # identity. Propagate that scope through all recursive comparisons.
        if not track_aliases:
            self.ephemeral_depth += 1
        try:
            track_now: bool = self.ephemeral_depth == 0
            if isinstance(r, _FROZEN_NODE_TYPES) and isinstance(c, _FROZEN_NODE_TYPES):
                if track_now:
                    self.aliases.record_object(r, c)
                    if isinstance(r, _FrozenTensor) and isinstance(c, _FrozenTensor):
                        self.aliases.record_storage(r, c)
                    elif isinstance(r, _FrozenNdarray) and isinstance(c, _FrozenNdarray):
                        self.aliases.record_storage(r, c)
                    elif isinstance(r, _FrozenNdarraySubclass) and isinstance(c, _FrozenNdarraySubclass):
                        if isinstance(r.frozen_nd, _FrozenNdarray) and isinstance(c.frozen_nd, _FrozenNdarray):
                            self.aliases.record_storage(r.frozen_nd, c.frozen_nd)
                key: _Pair = (id(r), id(c), skip_device_check, exact_scalar_keys, track_now)
                if key in self.compared:
                    counts: _Counts | None = self.compared[key]
                    if counts is not None:
                        self.stats.repeat(counts)
                    return
                self.compared[key] = None
                before: _Counts = self.stats.counts()
                try:
                    self._dispatch(r, c, path, skip_device_check, exact_scalar_keys)
                finally:
                    after: _Counts = self.stats.counts()
                    self.compared[key] = (
                        after[0] - before[0],
                        after[1] - before[1],
                        after[2] - before[2],
                        after[3] - before[3],
                    )
                return
            if track_now:
                if (torch.is_tensor(r) and torch.is_tensor(c)) or (
                    self.numpy is not None and type(r) is self.numpy.ndarray and type(c) is self.numpy.ndarray
                ):
                    self.aliases.record_object(r, c)
                    self.aliases.record_storage(r, c)
                elif isinstance(r, _LIVE_CONTAINERS) and isinstance(c, _LIVE_CONTAINERS):
                    self.aliases.record_object(r, c)
            self._dispatch(r, c, path, skip_device_check, exact_scalar_keys)
        finally:
            if not track_aliases:
                self.ephemeral_depth -= 1

    def _dispatch(self, r: Any, c: Any, path: str, skip_device_check: bool, exact_scalar_keys: bool) -> None:
        # Match either side so heterogeneous pairs receive the same diagnostic
        # irrespective of which tree contains the unexpected leaf.
        if isinstance(r, _FrozenCycle) or isinstance(c, _FrozenCycle):
            return containers.compare_cycle(self, r, c, path)
        if isinstance(r, _FrozenContainer) or isinstance(c, _FrozenContainer):
            return containers.compare_frozen_container(self, r, c, path, exact_scalar_keys)
        if isinstance(r, _FrozenScalarSubclass) or isinstance(c, _FrozenScalarSubclass):
            return containers.compare_frozen_scalar(self, r, c, path, exact_scalar_keys)
        if isinstance(r, _FrozenNdarraySubclass) or isinstance(c, _FrozenNdarraySubclass):
            return compare_array_subclass(self, r, c, path, exact_scalar_keys)
        if isinstance(r, _FrozenCustomObj) or isinstance(c, _FrozenCustomObj):
            return containers.compare_frozen_object(self, r, c, path, exact_scalar_keys)
        if isinstance(r, _FrozenBytearray) or isinstance(c, _FrozenBytearray):
            return containers.compare_frozen_bytes(self, r, c, path, exact_scalar_keys)
        if isinstance(r, _FrozenTensor) or torch.is_tensor(r) or isinstance(c, _FrozenTensor) or torch.is_tensor(c):
            return compare_tensor(self, r, c, path, skip_device_check, exact_scalar_keys)
        for kind in (tuple, list, collections.deque):
            if isinstance(r, kind) or isinstance(c, kind):
                return containers.compare_sequence(self, r, c, path, exact_scalar_keys, kind)
        if isinstance(r, (set, frozenset)) or isinstance(c, (set, frozenset)):
            return containers.compare_set(self, r, c, path, exact_scalar_keys)
        if isinstance(r, dict) or isinstance(c, dict):
            return containers.compare_dict(self, r, c, path, exact_scalar_keys)
        np_mod: Any = self.numpy
        if (
            isinstance(r, _FrozenNdarray)
            or isinstance(c, _FrozenNdarray)
            or (np_mod is not None and (isinstance(r, np_mod.ndarray) or isinstance(c, np_mod.ndarray)))
        ):
            return compare_array(self, r, c, path, skip_device_check, exact_scalar_keys)
        if np_mod is not None and (isinstance(r, np_mod.generic) or isinstance(c, np_mod.generic)):
            return compare_numpy_scalar(self, r, c, path, skip_device_check, exact_scalar_keys, np_mod)
        compare_scalar(self, r, c, path, skip_device_check, exact_scalar_keys)


_LIVE_CONTAINERS = (list, dict, tuple, collections.deque, bytearray)


def _compare_output_trees(
    ref_out: Any,
    cand_out: Any,
    *,
    rtol: float,
    atol: float,
    require_dtype_match: bool,
    require_device_match: bool = True,
    expected_device: torch.device | None = None,
) -> dict[str, Any]:
    """Strict TreeSpec, leaf-device, & dtype-aware recursive output comparison (lossless FP64/complex, exact int/bool)."""
    stats: ParityStats = ParityStats()
    aliases: AliasTracker = AliasTracker(
        stats, require_dtype_match, _build_unfrozen_phys_map(ref_out), _build_unfrozen_phys_map(cand_out)
    )
    comparison: TreeComparison = TreeComparison(
        rtol,
        atol,
        require_dtype_match,
        require_device_match,
        expected_device,
        aliases,
        sys.modules.get("numpy"),
        parity_chunk_elements(),
    )
    comparison.walk(ref_out, cand_out, "out")
    return stats.report()
