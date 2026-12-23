"""Project observable output identities across a graph revision."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def remap_outputs(
    notes: Mapping[str, Any], id_mapping: Mapping[int, int]
) -> dict[str, Any]:
    """Keep distinct producer lists in return order and every individual tensor output."""
    result: dict[str, Any] = dict(notes)
    for key in ("output_node_ids", "diff_output_node_ids", "mutated_external_node_ids"):
        if notes.get(key) is not None:
            result[key] = list(dict.fromkeys(id_mapping[i] for i in notes[key]))
    if notes.get("model_outputs") is not None:
        result["model_outputs"] = [
            dict(output, node_id=id_mapping[output["node_id"]])
            if output.get("node_id") is not None
            else dict(output)
            for output in notes["model_outputs"]
        ]
    return result
