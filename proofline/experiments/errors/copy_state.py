"""Per-traversal object and storage identity for snapshots and activation replay."""

from __future__ import annotations

import sys
from typing import Any, Callable

import torch

from proofline.experiments.measurement.inputs import _clone_tensor_preserve_storage
from proofline.experiments.measurement.storage import _storage_identity_key

StorageState = tuple[dict[tuple[Any, ...], Any], dict[int, torch.Tensor], list[Any]]


class TreeCopy:
    """The object memo and the storage memo have different keys and lifetimes.

    An identity is reusable inside one output graph. A storage can back many
    such identities, including both Tensor views and NumPy views. Keep original
    objects alive until all deferred immutable-cycle links have been installed.
    """

    def __init__(
        self,
        memo: dict[Any, Any] | None,
        storage: StorageState | None,
        active: set[Any] | None,
        deferred: list[Callable[[], None]] | None,
    ) -> None:
        self.memo: dict[Any, Any] = {} if memo is None else memo
        self.active_imm: set[Any] = set() if active is None else active
        self.deferred: list[Callable[[], None]] = [] if deferred is None else deferred
        self.st_state: StorageState = ({}, {}, []) if storage is None else storage
        self.storage_memo, self.base_clone_memo, self.keepalive = self.st_state
        self.np_mod: Any = sys.modules.get("numpy")

    def complete(self) -> None:
        pending: list[Callable[[], None]] = self.deferred.copy()
        self.deferred.clear()
        for patch in pending:
            patch()

    def clone_tensor(self, source: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        t: torch.Tensor = source.detach()
        self.keepalive.append(t)
        if t.layout == torch.strided and not t.is_quantized:
            try:
                # The ndarray path knows addresses, not Tensor storage IDs.
                share_cpu: bool = t.device.type == device.type == "cpu" and dtype == t.dtype
                key: tuple[Any, ...] | None = _storage_identity_key(t) if share_cpu else None
                raw_key: tuple[Any, ...] = ("raw", key, "cpu")
                span: tuple[Any, ...] | None = None
                if key is not None:
                    storage: torch.UntypedStorage = t.untyped_storage()
                    if storage.nbytes() and storage.data_ptr():
                        span = ("cpu_span", storage.data_ptr(), storage.nbytes())
                        if span in self.storage_memo:
                            self.storage_memo.setdefault(raw_key, self.storage_memo[span])
                result: torch.Tensor = _clone_tensor_preserve_storage(
                    t, device, dtype, self.storage_memo, base_clone_memo=self.base_clone_memo
                ).detach()
                if span is not None and raw_key in self.storage_memo:
                    self.storage_memo.setdefault(span, self.storage_memo[raw_key])
                return result
            except Exception:
                # Some tensor subclasses expose no usable storage, but can still
                # produce a detached copy via the public device transfer API.
                pass
        return t.to(device=device, dtype=dtype, copy=True)
