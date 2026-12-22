"""Render score operations from the native matcher's ordered source IDs."""

from __future__ import annotations

from typing import Any

from proofline._native import attention_pattern
from proofline.graph.ir import OpNode
from proofline.semantics import Region


def _label(node: OpNode, *, before_product: bool = False) -> str | None:
    name: str = node.name
    attrs: dict[str, Any] = node.attrs
    scalar: Any = attrs.get("scalar_val")
    prefix: str = "pre_" if before_product else ""
    if name == "mul":
        return f"{prefix}mul({float(scalar):g})"
    if name in ("div", "true_divide"):
        if float(scalar):
            return f"{prefix}div({float(scalar):g})"
        return None if before_product else name
    if name in ("masked_fill", "where"):
        if attrs.get("is_verified_causal_mask_op"):
            return "causal_mask"
        value: Any = attrs.get("mask_fill_val")
        if value is None and attrs.get("scalar_args"):
            value = attrs["scalar_args"][0]
        if value is not None:
            branch: Any = attrs.get("mask_fill_branch")
            if name == "where" and branch:
                return f"where({branch}_fill={value!r})"
            return f"{name}(fill={value!r})"
    if name in ("add", "sub"):
        if attrs.get("is_verified_causal_mask_op"):
            return "causal_add_mask"
        return f"{name}({float(scalar):g})" if scalar is not None else f"{name}(bias)"
    return name


def _detect_manual_attention_groups(
    region: Region, active: list[int], by_id: dict[int, OpNode], b_elem: float
) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = attention_pattern.recognize(
        region, active, by_id, b_elem
    )
    for match in groups:
        prescale, score = match["score_ops"]
        labels: list[str | None] = [
            _label(by_id[i], before_product=True) for i in prescale
        ]
        labels.extend(_label(by_id[i]) for i in score)
        match["score_ops"] = [s for s in labels if s is not None]
    return groups
