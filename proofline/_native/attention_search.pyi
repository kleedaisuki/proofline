from collections.abc import Sequence
from typing import Any, TypeAlias

from .nongemm import Machine
from .occupancy import Limits

def shapes(
    rows: Sequence[tuple[int, int]],
    columns: Sequence[int],
    splits: Sequence[int],
    queries: int,
    keys: int,
    group_heads: int,
    batch_kv_heads: int,
    maximum_base_ctas: int,
    oversize_floor: int,
    oversize_multiple: int,
    decode: bool,
    /,
) -> list[tuple[int, int, int, int]]: ...

class Tasks:
    def __init__(
        self,
        efficiency: float,
        fill: float,
        imbalance: float,
        largest_tiles: int,
        minimum_tiles: float,
        minimum_scalar: float,
        /,
    ) -> None: ...

class Tile:
    def __init__(
        self,
        rows: int,
        columns: int,
        split: int,
        packed: int,
        key_pad: int,
        value_pad: int,
        aligned: bool,
        /,
    ) -> None: ...

class Population:
    def __init__(
        self,
        tile: Tile,
        standard: Tasks,
        paired: Tasks | None,
        issued_pairs: float,
        rescale_ops: float,
        valid_keys: float,
        sharing_groups: int,
        active_query_elements: float,
        merge_rows: float,
        merge_parallelism: float,
        minimum_merge_per_sm: float,
        /,
    ) -> None: ...

Plan: TypeAlias = tuple[
    int, int, list[int], list[tuple[int, dict[str, Any]]], list[dict[str, Any]]
]

class Search:
    def __init__(
        self,
        machine: Machine,
        limits: Limits,
        policy: object,
        launch: object,
        work: object,
        /,
    ) -> None: ...
    def schedule(
        self,
        batch: object,
        rows: Sequence[int],
        splits: Sequence[int],
        layouts: Sequence[tuple[int, int, int, bool]],
        policy: object,
        top_k: int,
        /,
    ) -> tuple[list[tuple[int, int, int, int]], Plan] | None: ...
    def search(self, populations: Sequence[Population], top_k: int, /) -> Plan: ...
