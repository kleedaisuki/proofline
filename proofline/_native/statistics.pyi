from collections.abc import Callable, Sequence

def paired_bootstrap(
    baseline: Sequence[float],
    candidate: Sequence[float],
    resamples: int,
    randbytes: Callable[[int], bytes],
) -> tuple[
    list[float],
    list[float],
    list[float],
    list[tuple[float, float, float, float, int]],
    list[tuple[list[int], int]],
]: ...
