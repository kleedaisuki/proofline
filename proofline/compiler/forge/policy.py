"""Editable launch and tuning policies, decoded once per configuration snapshot."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from proofline._utils import strict_bool, strict_float, strict_int
from proofline.config import Catalog, effective_settings


@dataclass(frozen=True, slots=True)
class Host:
    timing: str
    cpu_us: float
    cpu_static_us: float | None = None
    static_factor: float = 1.0
    extra_us: float = 0.0
    replay: bool = False
    pdl: bool = False
    overlap: float = 0.0

    def __post_init__(self) -> None:
        if self.timing not in ("eager", "graph"):
            raise ValueError("timing must be eager or graph")
        for field in ("cpu_us", "static_factor", "extra_us"):
            strict_float(getattr(self, field), field, min_val=0)
        if self.cpu_static_us is not None:
            strict_float(self.cpu_static_us, "cpu_static_us", min_val=0)
        strict_bool(self.replay, "replay")
        strict_bool(self.pdl, "pdl")
        strict_float(self.overlap, "overlap", min_val=0, max_val=1)

    def cost(self, cpu: bool, eager: float, graph: float, static: bool) -> float:
        if cpu and static and self.cpu_static_us is not None:
            return self.cpu_static_us
        base: float = self.cpu_us if cpu else (eager if self.timing == "eager" else graph) + self.extra_us
        return base * self.static_factor if static else base


@dataclass(frozen=True, slots=True)
class Backend:
    compute: float
    memory: float
    pdl_compute: float | None = None
    cpu: bool = False

    def __post_init__(self) -> None:
        strict_bool(self.cpu, "cpu")
        for field in ("compute", "memory", "pdl_compute"):
            if field == "pdl_compute" and self.pdl_compute is None:
                continue
            strict_float(getattr(self, field), field, min_val=0, exclusive_min=True)

    def efficiency(self, compute_bound: bool, pdl: bool) -> float:
        if not compute_bound:
            return self.memory
        return self.pdl_compute if pdl and self.pdl_compute is not None else self.compute


@dataclass(frozen=True, slots=True)
class LaunchPolicy:
    pdl_archs: tuple[str, ...]
    graph_vendors: tuple[str, ...]
    graph_prefixes: tuple[str, ...]
    cpu_preset: str
    baseline_backend: str
    triton_python_wrapper_us: float
    cpp_aot_wrapper_us: float
    node_step_factor: float
    cpp_eager_factor: float
    bucket_copy_us: float
    pdl_drain_factor: float
    group_descriptor_us: float
    persistent_sync_us: float
    launch_tax_pct: float
    joint_tax_pct: float
    roi_ratio: float
    upgrade_ratio: float
    anchors: Mapping[str, Any]

    def __post_init__(self) -> None:
        for field in ("pdl_archs", "graph_vendors", "graph_prefixes"):
            values: tuple[str, ...] = getattr(self, field)
            if not isinstance(values, tuple) or any(not isinstance(v, str) or not v for v in values):
                raise ValueError(f"{field} must be a sequence of names")
        for field in ("cpu_preset", "baseline_backend"):
            if not isinstance(getattr(self, field), str) or not getattr(self, field):
                raise ValueError(f"{field} must be a name")
        for field in (
            "triton_python_wrapper_us",
            "cpp_aot_wrapper_us",
            "node_step_factor",
            "cpp_eager_factor",
            "bucket_copy_us",
            "pdl_drain_factor",
            "group_descriptor_us",
            "persistent_sync_us",
            "roi_ratio",
            "upgrade_ratio",
        ):
            strict_float(getattr(self, field), field, min_val=0)
        for field in ("launch_tax_pct", "joint_tax_pct"):
            strict_float(getattr(self, field), field, min_val=0, max_val=100)
        if not isinstance(self.anchors, Mapping):
            raise ValueError("anchors must be an object")


@dataclass(frozen=True, slots=True)
class Tuning:
    register_cliffs: tuple[int, ...]
    tiles: tuple[int, ...]
    attention_tiles: tuple[int, ...]
    stages: tuple[int, ...]
    autotune_limit: int
    split_k: tuple[int, ...]
    warps: tuple[int, ...]
    regularization: float
    factor_bounds: tuple[float, float]
    max_iterations: int
    tolerance: float
    persistent_launch_factor: float
    persistent_wave_recovery: float
    fast_math_factor: float
    cache_bandwidth_factor: float
    cache_hit_limit: float
    cache_resident_fraction: float
    cache_miss_fraction: float
    expert_resident_fraction: float
    pareto_cache_fraction: float
    cuda_wall_ceiling: float
    generic_launch_cap: float
    generic_compute_ratio: float
    generic_l2_ratio: float
    persistent_hit_factor: float
    spill_penalty: float
    spill_allowance: int
    register_overhead: int
    wave_efficiency_floor: float
    pipeline_penalties: tuple[float, ...]
    fx_group_m: int
    fx_tile: tuple[int, int, int]
    fx_warps: int
    fx_stages: int

    def __post_init__(self) -> None:
        for field in ("register_cliffs", "tiles", "attention_tiles", "stages", "split_k", "warps", "fx_tile"):
            values: tuple[int, ...] = getattr(self, field)
            if not isinstance(values, tuple) or not values:
                raise ValueError(f"{field} must be a nonempty array")
            for value in values:
                strict_int(value, field, min_val=1)
            if field != "fx_tile" and values != tuple(
                sorted(set(values), reverse=field == "register_cliffs")
            ):
                raise ValueError(f"{field} must be strictly ordered")
        if len(self.fx_tile) != 3:
            raise ValueError("fx_tile must contain M, N, K")
        for field in ("fx_group_m", "fx_warps", "fx_stages", "autotune_limit"):
            strict_int(getattr(self, field), field, min_val=1)
        strict_int(self.spill_allowance, "spill_allowance", min_val=0)
        strict_int(self.register_overhead, "register_overhead", min_val=0)
        strict_float(self.cuda_wall_ceiling, "cuda_wall_ceiling", min_val=1)
        strict_int(self.max_iterations, "max_iterations", min_val=1, max_val=2000)
        if len(self.factor_bounds) != 2:
            raise ValueError("factor_bounds must contain lower and upper")
        strict_float(self.factor_bounds[0], "lower", min_val=0)
        strict_float(self.factor_bounds[1], "upper", min_val=self.factor_bounds[0])
        for field in (
            "regularization",
            "tolerance",
            "persistent_launch_factor",
            "fast_math_factor",
            "cache_bandwidth_factor",
            "persistent_hit_factor",
            "spill_penalty",
        ):
            strict_float(getattr(self, field), field, min_val=0)
        for field in (
            "persistent_wave_recovery",
            "cache_hit_limit",
            "cache_resident_fraction",
            "cache_miss_fraction",
            "expert_resident_fraction",
            "pareto_cache_fraction",
            "generic_launch_cap",
            "generic_compute_ratio",
        ):
            strict_float(getattr(self, field), field, min_val=0, max_val=1)
        strict_float(self.generic_l2_ratio, "generic_l2_ratio", min_val=0)
        strict_float(
            self.wave_efficiency_floor, "wave_efficiency_floor", min_val=0, exclusive_min=True, max_val=1
        )
        for penalty in self.pipeline_penalties:
            strict_float(penalty, "pipeline_penalties", min_val=0)


HOSTS: Catalog[Host] = Catalog("launch_hosts", lambda key, row: Host(**row))
BACKENDS: Catalog[Backend] = Catalog("launch_backends", lambda key, row: Backend(**row))
LAUNCH: Catalog[LaunchPolicy] = Catalog("launch_policy", lambda key, row: LaunchPolicy(**row))
TUNING: Catalog[Tuning] = Catalog("tuning", lambda key, row: Tuning(**row))


def harness_parameters(
    warmup: int | None = None,
    iters: int | None = None,
    l2_flush_mb: int | None = None,
    rtol: float | None = None,
    atol: float | None = None,
) -> tuple[int, int, int, float, float]:
    options: dict[str, Any] = effective_settings("autoopt")
    return (
        strict_int(
            options["harness_warmup"] if warmup is None else warmup, "harness_warmup", min_val=1, max_val=500
        ),
        strict_int(
            options["harness_iters"] if iters is None else iters, "harness_iters", min_val=3, max_val=5000
        ),
        strict_int(
            options["l2_flush_mb"] if l2_flush_mb is None else l2_flush_mb,
            "l2_flush_mb",
            min_val=0,
            max_val=512,
        ),
        strict_float(options["rtol"] if rtol is None else rtol, "rtol", min_val=0.0),
        strict_float(options["atol"] if atol is None else atol, "atol", min_val=0.0),
    )


def ptxas_timeout(seconds: float | None = None) -> float:
    if seconds is None:
        seconds = effective_settings("autoopt")["ptxas_timeout_s"]
    return strict_float(seconds, "ptxas_timeout_s", min_val=0.5, max_val=600.0)


def validate_catalogs() -> None:
    """Verify references in the resolved catalog, including user-defined extensions."""
    from proofline.hardware.devices import GPU_PRESETS

    harness_parameters()
    ptxas_timeout()
    for key, policy in LAUNCH.items():
        if policy.cpu_preset not in GPU_PRESETS:
            raise ValueError(f"launch_policy.{key}.cpu_preset: unknown device {policy.cpu_preset!r}")
        if policy.baseline_backend not in BACKENDS or BACKENDS[policy.baseline_backend].cpu:
            raise ValueError(f"launch_policy.{key}.baseline_backend: expected a GPU backend")
