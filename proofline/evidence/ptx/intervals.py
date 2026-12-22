"""Preserve half-open byte ranges while lowering unbounded literal offsets."""

from collections.abc import Iterable


def endpoint_rank(ranges: Iterable[tuple[int | None, int]]) -> dict[int, int]:
    """Assign the same rank to coincident endpoints across one analysis."""
    endpoints: set[int] = set()
    for offset, width in ranges:
        if offset is not None:
            endpoints.update((offset, offset + width))
    return {value: index for index, value in enumerate(sorted(endpoints))}
