from collections.abc import Sequence
from typing import TypeAlias

from proofline.compiler.forge.policy import Backend, Host

StackRow: TypeAlias = tuple[int, str, float, float, float, float, float, float | None]
Regime: TypeAlias = tuple[str, float, float, float, float]

class LaunchTarget:
    def __init__(
        self,
        eager_us: float,
        graph_us: float,
        sync_us: float,
        shared_kib: float,
        register_limit: float,
        graph_capture: bool,
        pdl: bool,
        /,
    ) -> None: ...

class LaunchPolicy:
    def __init__(
        self,
        python_us: float,
        cpp_us: float,
        step: float,
        eager: float,
        copy: float,
        drain: float,
        group: float,
        sync: float,
        tax: float,
        joint: float,
        roi: float,
        /,
    ) -> None: ...

class StackCatalog:
    def __init__(
        self, reference: Backend, pairs: Sequence[tuple[str, str, Host, Backend]], /
    ) -> None: ...
    def compare(
        self,
        target: LaunchTarget,
        kernel_us: float,
        count: int,
        fixed: bool,
        compute: bool,
        size: float,
        work: float,
        gpu_bandwidth: float,
        gpu_flops: float,
        cpu_bandwidth: float,
        cpu_flops: float,
        /,
    ) -> tuple[int | None, list[StackRow]]: ...

def plan_launch(
    target: LaunchTarget,
    policy: LaunchPolicy,
    kernel_us: float,
    count: int,
    fixed: bool,
    sync: bool,
    homogeneous: bool,
    persistent: bool,
    shared_kib: float | None,
    registers: int | None,
    /,
) -> tuple[int, float, bool, float, float, str, list[Regime]]: ...
