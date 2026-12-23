from typing import Any, Callable

class Result:
    nan_count: int
    inf_count: int
    ref_nan_count: int
    ref_inf_count: int
    ref_finite_cand_nonfinite_count: int
    nonfinite_mismatch_count: int
    n_fail_finite: int
    underflow_flush_count: int
    worst_index: int
    max_abs_index: int
    max_abs_diff: float
    max_rel_diff: float
    max_norm_violation: float
    median_abs_diff: float
    tail_abs_diff: float
    worst_abs_diff: float

def compare(
    reference: Any,
    candidate: Any,
    complex_values: bool,
    rtol: float,
    atol: float,
    min_normal: float,
    tail_rank: int,
    refine: Callable[[float, float, float, float], tuple[bool, float, float, float]],
) -> Result: ...


def match(
    preferred: list[list[int]], relaxed: list[list[int]] = ..., left_first: bool = ...
) -> tuple[list[int], list[int]]: ...
