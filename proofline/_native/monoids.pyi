from collections.abc import Sequence

class Traffic:
    input_bytes: float
    output_bytes: float
    extra_bytes: float
    intermediate_bytes: list[float]

def traffic(
    inputs: Sequence[Sequence[Sequence[int]]],
    output: Sequence[int],
    intermediates: Sequence[Sequence[int]],
    consumers: Sequence[int],
    shapes: Sequence[Sequence[float]],
    width: float,
    /,
) -> list[Traffic]: ...

class Reduction:
    def __init__(
        self,
        length: float,
        input_bytes: float,
        output_bytes: float,
        materialized_bytes: float,
        element_bytes: float,
        summary_bytes_per_row: float,
        accumulator_bytes: float,
        work_per_cell: float,
        work_per_accumulation: float,
    ) -> None: ...

class Branch:
    def __init__(self, rows: float, accumulators: float, score_work: float) -> None: ...

class Boundary:
    def __init__(
        self,
        input_moves: float,
        output_moves: float,
        intermediate_moves: float,
        summary_moves: float,
        work_passes: float,
        replay_passes: float,
    ) -> None: ...

class Cut:
    traffic: float
    replay_work: float
    memory_seconds: float
    compute_seconds: float
    seconds: float

def checkpoint_costs(
    reduction: Reduction,
    branches: Sequence[Branch],
    boundaries: Sequence[Boundary],
    throughput: float,
    bandwidth: float,
    /,
) -> list[Cut]: ...
