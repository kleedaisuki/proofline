from typing import Any

from proofline.graph.ir import OpNode

from .region import Region

def recognize(
    region: Region, active: list[int], by_id: dict[int, OpNode], element_bytes: float
) -> list[dict[str, Any]]: ...
