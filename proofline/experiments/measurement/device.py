"""Model identity on replay: ignore annotations, preserve hardware variants."""

from __future__ import annotations

import re
from typing import Any

from proofline.experiments.policy import DEVICE_NAMES, DeviceNames

_VRAM: re.Pattern[str] = re.compile(r"\d+g")
_MEMORY_LABEL: re.Pattern[str] = re.compile(r"(\d+)g[bi]?b?")


def _normalize_gpu_model_tokens(raw_name: Any) -> tuple[str, ...] | None:
    if not isinstance(raw_name, str) or not raw_name.strip():
        return None
    name: str = raw_name.strip().lower()
    if name in ("cpu:0", "cpu", "mps:0", "mps"):
        return (name.split(":")[0],)
    rules: DeviceNames = DEVICE_NAMES["matching"]
    name = rules.annotations.sub(" ", name)
    tokens: list[str] = []
    for token in re.split(r"[/_\-,():\s]+", name):
        if not token or token in rules.ignored:
            continue
        memory: re.Match[str] | None = _MEMORY_LABEL.fullmatch(token)
        if memory:
            tokens.append(f"{memory[1]}g")
            continue
        parts: re.Match[str] | None = rules.prefix.fullmatch(token) or rules.suffix.fullmatch(token)
        if parts:
            tokens.extend(part for part in parts.groups() if part)
        else:
            tokens.append(token)
    if not tokens or _VRAM.fullmatch(tokens[0]):
        return None
    model_parts: list[str] = [part for part in tokens if not _VRAM.fullmatch(part)]
    if len(tokens) - len(model_parts) > 1:
        return None
    if any(part in rules.models or rules.model_pattern.fullmatch(part) for part in model_parts):
        return tuple(tokens)
    for family, pattern in rules.families:
        if family in model_parts and any(pattern.fullmatch(part) for part in model_parts):
            return tuple(tokens)
    return None


def _strip_single_trailing_vram(tokens: tuple[str, ...]) -> tuple[str, ...]:
    return tokens[:-1] if len(tokens) >= 2 and _VRAM.fullmatch(tokens[-1]) else tokens


def _gpu_devices_match(expected_device: str, actual_device: str) -> bool:
    expected: tuple[str, ...] | None = _normalize_gpu_model_tokens(expected_device)
    actual: tuple[str, ...] | None = _normalize_gpu_model_tokens(actual_device)
    if expected is None or actual is None:
        return False
    if expected == actual:
        return True
    # Omit capacity on one side only. Two explicit, different capacities remain distinct.
    left: tuple[str, ...] = _strip_single_trailing_vram(expected)
    right: tuple[str, ...] = _strip_single_trailing_vram(actual)
    return left == right and (len(expected) != len(actual))
