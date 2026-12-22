"""Map a captured arithmetic dtype to requested device storage exactly once."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from proofline.hardware.formats import (
    NumericFormat,
    _dtype_key,
    dtype_bytes,
    format_spec,
)

from .ir import ComputeDAG


@dataclass(frozen=True, slots=True)
class StorageLayout:
    dtype: str
    key: str
    weight_bytes: float
    activation_bytes: float
    weight_scale: float
    activation_scale: float

    def parameter_reads(self, dag: ComputeDAG) -> list[float]:
        if self.weight_scale == self.activation_scale:
            return []
        return [
            sum(node.attrs["param_root_bytes"].values())
            if "param_root_bytes" in node.attrs
            else node.attrs.get("param_bytes", 0.0)
            for node in dag.nodes
        ]


def storage_layout(requested: Any, trace_dtype: str, width: int) -> StorageLayout:
    spec: NumericFormat | None = format_spec(requested)
    if spec is None:
        storage: float = dtype_bytes(requested)
        return StorageLayout(trace_dtype, _dtype_key(requested), storage, storage, 1.0, 1.0)
    native_name: bool = not spec.packed and spec.name == spec.trace_dtype
    return StorageLayout(
        trace_dtype if native_name else spec.name,
        spec.name,
        spec.storage_bytes,
        spec.activation_bytes,
        spec.storage_bytes / width,
        spec.activation_bytes / width,
    )
