class Limits:
    def __init__(
        self,
        warp_size: int,
        max_warps: int,
        max_ctas: int,
        max_threads: int,
        max_registers_per_thread: int,
        max_registers_per_cta: int,
        register_words: int,
        partitions: int,
        register_quantum: int,
        smem_quantum: int,
        smem_reservation: int,
        smem_per_cta: float,
        smem_per_sm: float,
        supported: bool,
    ) -> None: ...

def allocated_registers(per_thread: int, warp_size: int, quantum: int, /) -> int: ...
def evaluate(
    limits: Limits, registers: int, threads: int, smem_bytes: float, /
) -> tuple[
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    float,
    bool,
    bool,
    bool,
    bool,
    list[str],
]: ...
def inflight(
    bytes: float, bandwidth: float, latency_seconds: float, active_sms: int, /
) -> tuple[float, float, float, bool]: ...
