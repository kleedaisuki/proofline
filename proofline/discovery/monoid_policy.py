"""Scoped estimates, sampling and lowering policy for indexed reductions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from enum import Enum, auto
from types import MappingProxyType
from typing import Any

from proofline._utils import strict_bool, strict_float, strict_int
from proofline.config import Catalog, effective_settings
from proofline.hardware.devices import GPU

NONLINEAR_OPS: frozenset[str] = frozenset(
    ["sin", "cos", "tanh", "sigmoid", "relu", "silu", "gelu", "abs", "sqrt"]
)


@dataclass(frozen=True)
class Checkpoint:
    save: str
    moves: int
    input_moves: int
    output_moves: int
    work_passes: int
    replay_passes: int

    def __post_init__(self) -> None:
        if self.save not in ("intermediates", "summary", "none"):
            raise ValueError(f"Unknown checkpoint type: {self.save!r}")
        strict_int(self.moves, "moves", min_val=0 if self.save == "none" else 1)
        if self.save == "none" and self.moves != 0:
            raise ValueError("A recompute-only cut has zero saved-state moves")
        strict_int(self.input_moves, "input_moves", min_val=1)
        strict_int(self.output_moves, "output_moves", min_val=1)
        strict_int(self.work_passes, "work_passes", min_val=1)
        strict_int(self.replay_passes, "replay_passes", min_val=0)


def _cuts(candidates: Mapping[str, Any]) -> Mapping[str, Checkpoint]:
    if not isinstance(candidates, Mapping):
        raise TypeError("cuts must map names to checkpoint boundaries")
    cuts: dict[str, Checkpoint] = {}
    key: str
    row: Any
    for key, row in candidates.items():
        try:
            cuts[key] = Checkpoint(**row)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"cuts.{key}: {exc}") from exc
    if (
        "intermediates_full" not in cuts
        or cuts["intermediates_full"].save != "intermediates"
    ):
        raise ValueError(
            "cuts.intermediates_full must save intermediates as the reference"
        )
    return MappingProxyType(cuts)


@dataclass(frozen=True)
class MonoidPolicy:
    seed: int
    verify_cpu: bool
    verify_z3: bool
    split_axis: bool
    emit_backward_remat: bool
    num_splits: int
    tile_input_scale: float
    factorization_work: float
    projection_work: float
    fold_tile: int
    fold_shards: int
    tile_probe_extent: int
    reduction_probe_extent: int
    exp_proof_timeout_ms: int
    center_proof_timeout_ms: int
    sample_extent: int
    sample_tile: int
    parity_tolerance: float
    max_rel_error: float
    state_bytes: int
    work_per_cell: int
    work_per_accumulation: int
    cuts: Mapping[str, Checkpoint]
    precision_probes: tuple[str, ...]
    rank_fractions: tuple[float, ...]
    window_fractions: tuple[float, ...]
    polynomials: Mapping[str, tuple[float, ...]]
    block_r: int
    block_out: int
    num_warps: int
    num_stages: int


class Default(Enum):
    """Distinguish omitted parameters from explicitly supplied values such as None."""

    CONFIGURED = auto()


def seed_value(seed: int | Default) -> int:
    if seed is Default.CONFIGURED:
        return POLICIES["policy"].seed
    return strict_int(seed, "seed", min_val=0, max_val=2**63 - 1)


def flag_value(value: bool | Default, key: str) -> bool:
    if value is Default.CONFIGURED:
        return getattr(POLICIES["policy"], key)
    return strict_bool(value, key)


def tile_extent(value: Any, key: str) -> int:
    size: int = strict_int(
        value, key, min_val=1, max_val=32 if key == "num_warps" else 1048576
    )
    if size & (size - 1):
        raise ValueError(f"{key} must be a power of two")
    return size


def _decode(name: str, data: Mapping[str, Any]) -> MonoidPolicy:
    keys: set[str] = {field.name for field in fields(MonoidPolicy)}
    if keys != data.keys():
        raise ValueError(
            f"Unknown or missing monoid fields: {sorted(keys ^ data.keys())}"
        )

    def fractions(key: str) -> tuple[float, ...]:
        items: Any = data[key]
        if not isinstance(items, (tuple, list)):
            raise TypeError(f"{key} must be a sequence")
        return tuple(
            strict_float(f, key, exclusive_min=0.0, max_val=1.0) for f in items
        )

    probes: Any = data["precision_probes"]
    if not isinstance(probes, (tuple, list)) or not all(
        item in ("bf16", "fp16") for item in probes
    ):
        raise ValueError("precision_probes must be an array of bf16 or fp16 names")
    coefficients: Any = data["polynomials"]
    if not isinstance(coefficients, Mapping):
        raise TypeError("polynomials must map unary operations to coefficients")
    terms: dict[str, tuple[float, ...]] = {}
    operation: str
    values: Any
    for operation, values in coefficients.items():
        if operation not in NONLINEAR_OPS | {"exp"}:
            raise ValueError(f"Unknown polynomial operator {operation!r}")
        # Features grow as the contraction extent raised to the degree.
        # The CPU probe materializes at most cubic features.
        if not isinstance(values, (tuple, list)) or not 2 <= len(values) <= 4:
            raise ValueError(f"polynomials.{operation} requires 2 to 4 coefficients")
        terms[operation] = tuple(
            strict_float(v, f"polynomials.{operation}") for v in values
        )
    block_r: int = tile_extent(data["block_r"], "block_r")
    block_out: int = tile_extent(data["block_out"], "block_out")
    if block_r * block_out > 1048576:
        raise ValueError("Tile exceeds Triton tensor limit")
    return MonoidPolicy(
        seed=seed_value(data["seed"]),
        verify_cpu=strict_bool(data["verify_cpu"], "verify_cpu"),
        verify_z3=strict_bool(data["verify_z3"], "verify_z3"),
        split_axis=strict_bool(data["split_axis"], "split_axis"),
        emit_backward_remat=strict_bool(
            data["emit_backward_remat"], "emit_backward_remat"
        ),
        num_splits=strict_int(
            data["num_splits"], "num_splits", min_val=1, max_val=65535
        ),
        tile_input_scale=strict_float(
            data["tile_input_scale"], "tile_input_scale", exclusive_min=0.0
        ),
        factorization_work=strict_float(
            data["factorization_work"], "factorization_work", min_val=0
        ),
        projection_work=strict_float(
            data["projection_work"], "projection_work", min_val=0
        ),
        fold_tile=strict_int(data["fold_tile"], "fold_tile", min_val=1),
        fold_shards=strict_int(data["fold_shards"], "fold_shards", min_val=1),
        tile_probe_extent=strict_int(
            data["tile_probe_extent"], "tile_probe_extent", min_val=1
        ),
        reduction_probe_extent=strict_int(
            data["reduction_probe_extent"], "reduction_probe_extent", min_val=1
        ),
        exp_proof_timeout_ms=strict_int(
            data["exp_proof_timeout_ms"], "exp_proof_timeout_ms", min_val=0
        ),
        center_proof_timeout_ms=strict_int(
            data["center_proof_timeout_ms"], "center_proof_timeout_ms", min_val=0
        ),
        sample_extent=strict_int(data["sample_extent"], "sample_extent", min_val=1),
        sample_tile=strict_int(data["sample_tile"], "sample_tile", min_val=1),
        parity_tolerance=strict_float(
            data["parity_tolerance"], "parity_tolerance", min_val=0
        ),
        max_rel_error=strict_float(
            data["max_rel_error"], "max_rel_error", exclusive_min=0.0
        ),
        state_bytes=strict_int(data["state_bytes"], "state_bytes", min_val=1),
        work_per_cell=strict_int(data["work_per_cell"], "work_per_cell", min_val=0),
        work_per_accumulation=strict_int(
            data["work_per_accumulation"], "work_per_accumulation", min_val=0
        ),
        cuts=_cuts(data["cuts"]),
        precision_probes=tuple(probes),
        rank_fractions=fractions("rank_fractions"),
        window_fractions=fractions("window_fractions"),
        polynomials=MappingProxyType(terms),
        block_r=block_r,
        block_out=block_out,
        num_warps=tile_extent(data["num_warps"], "num_warps"),
        num_stages=strict_int(
            data["num_stages"], "num_stages", min_val=1, max_val=2**31 - 1
        ),
    )


POLICIES: Catalog[MonoidPolicy] = Catalog("monoids", _decode)


def target_options(gpu: str | GPU | None, dtype: str | None) -> tuple[str | GPU, str]:
    if gpu is None or dtype is None:
        policy: Mapping[str, Any] = effective_settings("discover")
        if gpu is None:
            gpu = policy["gpu"]
        if dtype is None:
            dtype = policy["dtype"]
    return gpu, dtype
