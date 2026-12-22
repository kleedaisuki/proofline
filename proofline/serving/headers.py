"""Safetensors metadata, independent of the model architecture parser."""

from __future__ import annotations

import json
import math
import os
import re
import struct
from pathlib import Path
from typing import Any


def _width(dtype: str) -> float:
    # Header offsets take precedence. Some metadata-only exports omit them;
    # recover the format width from Safetensors' F8_E4M3, BF16, U32, ... tokens.
    if dtype == "BOOL":
        return 1.0
    width: re.Match[str] | None = re.match(r"^(?:B?F|[UI])(\d+)(?:_|$)", dtype)
    return int(width.group(1)) / 8 if width else 2.0


def inspect_safetensors_header(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read `*.safetensors` or `model.safetensors.index.json` metadata with zero tensor loading."""
    p: Path = Path(path)
    if p.name.endswith(".index.json"):
        idx: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = idx.get("weight_map", {})
        meta: dict[str, Any] = idx.get("metadata", {})
        shard_files: list[str] = sorted(set(weight_map.values()))
        total_bytes: int = int(meta.get("total_size", 0) or 0)
        return {
            "path": str(p),
            "format": "safetensors_index",
            "n_tensors": len(weight_map),
            "n_shards": len(shard_files),
            "shards": shard_files,
            "total_weight_bytes": total_bytes,
            "total_weight_GiB": round(total_bytes / float(1024**3), 4)
            if total_bytes > 0
            else 0.0,
            "metadata": meta,
        }

    with p.open("rb") as f:
        hdr_len_raw: bytes = f.read(8)
        if len(hdr_len_raw) < 8:
            raise ValueError(f"truncated safetensors header in {p}")
        hdr_len: int = struct.unpack("<Q", hdr_len_raw)[0]
        if hdr_len > 256 * 1024 * 1024:
            raise ValueError(f"unreasonable safetensors header length {hdr_len} in {p}")
        hdr: dict[str, Any] = json.loads(f.read(hdr_len).decode("utf-8"))

    meta = hdr.pop("__metadata__", {}) if isinstance(hdr, dict) else {}
    total_params: int = 0
    total_bytes = 0
    dtype_counts: dict[str, int] = {}
    for info in hdr.values():
        if not isinstance(info, dict):
            continue
        dt: str = str(info.get("dtype", "BF16")).upper()
        numel: int = math.prod(int(dim) for dim in info.get("shape", []))
        offsets: list[int] | None = info.get("data_offsets")
        nbytes: int = (
            int(offsets[1] - offsets[0])
            if (isinstance(offsets, list) and len(offsets) == 2)
            else math.ceil(numel * _width(dt))
        )
        total_params += numel
        total_bytes += nbytes
        dtype_counts[dt] = dtype_counts.get(dt, 0) + 1
    return {
        "path": str(p),
        "format": "safetensors",
        "n_tensors": len(hdr),
        "total_params": total_params,
        "total_params_B": round(total_params / 1e9, 4),
        "total_weight_bytes": total_bytes,
        "total_weight_GiB": round(total_bytes / float(1024**3), 4),
        "dtype_counts": dtype_counts,
        "metadata": meta,
    }
