"""Scoped algebraic traits and decisions shared across analysis, FX and search."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Any

from proofline._utils import strict_float, strict_int
from proofline.config import Catalog, settings
from proofline.engine.expression import Expression, compile_expression
from proofline.graph.operator_policy import WORK_MODELS


def _contraction() -> Expression:
    # Normalize arbitrary declared input order to the compiler ABI once per snapshot.
    return compile_expression(WORK_MODELS["contraction"].expression.source, ("macs", "factor", "adds"))


@dataclass(frozen=True)
class RewritePolicy:
    name: str
    enabled: frozenset[str]
    write_cost: float
    candidate_min_gain: float
    projection_min_count: int
    winograd_channel_tile: int
    fft_min_kernel: int
    fft_butterfly_cost: float
    complex_multiply_cost: float
    pure_reshapes: frozenset[str]
    zero_preserving: frozenset[str]
    commutative: frozenset[str]
    impure: frozenset[str]

    contraction: Expression = field(init=False, default_factory=_contraction, repr=False)


def _names(values: Any, key: str) -> frozenset[str]:
    if not isinstance(values, (tuple, list)) or not all(isinstance(v, str) and v for v in values):
        raise ValueError(f"{key} must contain a list of nonempty operation names")
    return frozenset(values)


def _decode(name: str, row: Mapping[str, Any]) -> RewritePolicy:
    expected: set[str] = {item.name for item in fields(RewritePolicy) if item.init and item.name != "name"}
    if row.keys() != expected:
        raise ValueError(
            f"{name}: unknown fields {sorted(row.keys() - expected)}; "
            f"missing fields {sorted(expected - row.keys())}"
        )
    enabled: frozenset[str] = _names(row["enabled"], "enabled")
    unknown: frozenset[str] = enabled.difference(
        {
            "identities",
            "cse",
            "manual_sdpa",
            "eval_batch_norm",
            "matrix_chain",
            "shared_input",
            "winograd",
            "fft",
            "rematerialization",
        }
    )
    if unknown:
        raise ValueError(f"{name}: unknown rewrite passes {sorted(unknown)}")
    return RewritePolicy(
        name=name,
        enabled=enabled,
        write_cost=strict_float(row["write_cost"], "write_cost", min_val=0),
        candidate_min_gain=strict_float(
            row["candidate_min_gain"], "candidate_min_gain", min_val=0, max_val=1
        ),
        projection_min_count=strict_int(row["projection_min_count"], "projection_min_count", min_val=2),
        winograd_channel_tile=strict_int(row["winograd_channel_tile"], "winograd_channel_tile", min_val=1),
        fft_min_kernel=strict_int(row["fft_min_kernel"], "fft_min_kernel", min_val=1),
        fft_butterfly_cost=strict_float(row["fft_butterfly_cost"], "fft_butterfly_cost", min_val=0),
        complex_multiply_cost=strict_float(row["complex_multiply_cost"], "complex_multiply_cost", min_val=0),
        pure_reshapes=_names(row["pure_reshapes"], "pure_reshapes"),
        zero_preserving=_names(row["zero_preserving"], "zero_preserving"),
        commutative=_names(row["commutative"], "commutative"),
        impure=_names(row["impure"], "impure"),
    )


REWRITES: Catalog[RewritePolicy] = Catalog("rewrites", _decode)


def resolve_rewrite_policy(name: str | None = None) -> RewritePolicy:
    key: str = settings("pipeline")["rewrites"] if name is None else name
    try:
        return REWRITES[key]
    except KeyError as exc:
        raise ValueError(f"Unknown rewrite policy {key!r} in catalogs.rewrites") from exc


def validate_catalogs() -> None:
    from proofline.hardware.formats import format_spec

    resolve_rewrite_policy()
    dtype: str = settings("pipeline")["canonical_dtype"]
    if format_spec(dtype) is None:
        raise ValueError(f"defaults.pipeline.canonical_dtype: unknown format {dtype!r}")
