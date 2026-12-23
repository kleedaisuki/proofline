from typing import Sequence

def peak_live(
    nodes: Sequence[tuple[int, Sequence[int], float, bool, bool]],
    inputs: float,
    parameters: float,
    outputs: float,
) -> tuple[float, int | None]: ...
