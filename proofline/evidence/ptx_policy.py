"""One architecture vocabulary for verification, launch inspection and diagnostics."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from proofline.config import Catalog


@dataclass(frozen=True)
class AuditPolicy:
    aliases: Mapping[str, str]
    devices: Mapping[str, str]
    wgmma_requires_suffix: frozenset[str]
    architecture: str
    near_distance: int
    near_loads: int
    fp_chain: int
    scalar_memory_ops: int
    sync_global_loads: int
    sync_shared_stores: int
    reduction_block: int


def _decode(key: str, row: Mapping[str, Any]) -> AuditPolicy:
    targets: Any = row.get("targets")
    if not isinstance(targets, Mapping):
        raise ValueError("targets must map architecture names to target properties")
    aliases: dict[str, str] = {}
    devices: dict[str, str] = {}
    suffix_required: set[str] = set()
    for arch, target in targets.items():
        if not isinstance(target, Mapping) or not re.fullmatch(r"[a-z][a-z0-9.-]*", arch):
            raise ValueError(f"invalid architecture or target properties for {arch!r}")
        for prop, value in target.items():
            if prop == "device":
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"targets.{arch}.device must name a GPU")
                devices[arch] = value
            elif prop not in {"accelerated", "wgmma_requires_suffix"} or type(value) is not bool:
                raise ValueError(f"invalid target option targets.{arch}.{prop}={value!r}")
        if target.get("wgmma_requires_suffix"):
            if not target.get("accelerated"):
                raise ValueError(f"targets.{arch} needs accelerated=true for a required suffix")
            suffix_required.add(arch)
        if re.fullmatch(r"sm[0-9]+", arch):
            for suffix in ("", "a") if target.get("accelerated") else ("",):
                name: str = "sm_" + arch[2:] + suffix
                aliases[name] = aliases[arch + suffix] = name
    architecture: Any = row.get("architecture")
    if not isinstance(architecture, str) or architecture not in aliases:
        raise ValueError(f"unknown default architecture: {architecture!r}")
    limits: dict[str, int] = {}
    for field in (
        "near_distance",
        "near_loads",
        "fp_chain",
        "scalar_memory_ops",
        "sync_global_loads",
        "sync_shared_stores",
        "reduction_block",
    ):
        limit: Any = row.get(field)
        if type(limit) is not int or limit <= 0:
            raise ValueError(f"{field} must be a positive integer")
        limits[field] = limit
    unknown: set[str] = set(row).difference(limits, ("architecture", "targets"))
    if unknown:
        raise ValueError(f"unknown audit settings: {sorted(unknown)}")
    return AuditPolicy(
        MappingProxyType(aliases),
        MappingProxyType(devices),
        frozenset(suffix_required),
        aliases[architecture],
        **limits,
    )


PTX_AUDIT: Catalog[AuditPolicy] = Catalog("ptx_audit", _decode)


def allowed_architectures() -> Mapping[str, str]:
    return PTX_AUDIT["default"].aliases


def default_architecture() -> str:
    return PTX_AUDIT["default"].architecture


def preferred_device(arch: str | None) -> str | None:
    if not arch:
        return None
    policy: AuditPolicy = PTX_AUDIT["default"]
    name: str = arch.strip().lower().replace("_", "")
    if name.endswith("a") and name in policy.aliases:
        name = name[:-1]
    return policy.devices.get(name)


def validate_catalogs() -> None:
    """Check symbolic device references when validating a complete snapshot."""
    from proofline.hardware.devices import GPU_PRESETS

    for key, policy in PTX_AUDIT.items():
        for arch, device in policy.devices.items():
            if device not in GPU_PRESETS:
                raise ValueError(f"ptx_audit.{key}.targets.{arch}.device: unknown GPU {device!r}")
