from collections.abc import Sequence

from .codegen import Guard, KernelSpec

class Scenario:
    def __init__(
        self,
        shape: Sequence[int],
        weight: float = 1.0,
        reference_us: float | None = None,
        kernel_us: float | None = None,
    ) -> None: ...

class Variant:
    @property
    def shape(self) -> list[int]: ...
    @property
    def guard(self) -> Guard: ...
    @property
    def block(self) -> int: ...
    @property
    def warps(self) -> int: ...

class Portfolio:
    @property
    def variants(self) -> list[Variant]: ...
    @property
    def excluded_shapes(self) -> list[list[int]]: ...
    @property
    def baseline_us(self) -> float | None: ...
    @property
    def expected_us(self) -> float | None: ...
    @property
    def reason(self) -> str: ...
    @property
    def adaptive(self) -> bool: ...
    @property
    def hot_threshold(self) -> int: ...
    @property
    def max_variants(self) -> int: ...

def plan(
    kernels: Sequence[KernelSpec],
    scenarios: Sequence[Scenario],
    *,
    mode: str,
    dynamic: bool,
    bandwidth: float,
    launch_us: float,
    dispatch_us: float = 0,
    setup_us: float = 0,
    reuse: int = 1,
    max_variants: int = 8,
    hot_threshold: int = 4,
) -> list[Portfolio]: ...
