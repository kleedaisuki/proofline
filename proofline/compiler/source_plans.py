"""Project native rewrite choices onto source-site records.

AST adapters establish lexical and effect preconditions. Applicability, cost
comparison and compatible edit selection use the same domain as FX plans.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from proofline._native import edit_policy as native
from proofline._native import graph
from proofline.compiler.rewrite_policy import RewritePolicy, resolve_rewrite_policy
from proofline.hardware.devices import GPU, parse_device_spec


@dataclass(frozen=True)
class Decision:
    apply: bool
    reason: str
    costs: dict[str, float] = field(default_factory=dict)
    steps: tuple[tuple[int, int], ...] = ()


def native_policy(policy: RewritePolicy, semantics: str) -> native.Policy:
    options: dict[str, native.Numerics] = {
        "exact": native.Numerics.EXACT,
        "algebraic": native.Numerics.ALGEBRAIC,
        "numerical": native.Numerics.NUMERICAL,
    }
    if semantics not in options:
        raise ValueError(
            f"Unknown rewrite semantics {semantics!r}; expected {', '.join(options)}"
        )
    return native.Policy(
        policy.contraction,
        policy.write_cost,
        policy.projection_min_count,
        options[semantics],
        identities="identities" in policy.enabled,
        cse="cse" in policy.enabled,
        matrix_chain="matrix_chain" in policy.enabled,
        shared_input="shared_input" in policy.enabled,
        eval_batch_norm="eval_batch_norm" in policy.enabled,
        manual_sdpa="manual_sdpa" in policy.enabled,
    )


def matrix_chain(
    shapes: Sequence[tuple[int, int]],
    original_steps: Sequence[tuple[int, int]],
    *,
    semantics: str,
    rewrite_policy: str | None = None,
) -> Decision:
    policy: RewritePolicy = resolve_rewrite_policy(rewrite_policy)
    choice: native.ProductChoice = native.chain(
        shapes, original_steps, native_policy(policy, semantics)
    )
    return _product(choice)


def _product(choice: native.ProductChoice, **profile: float) -> Decision:
    return Decision(
        choice.verdict.apply,
        choice.verdict.reason,
        {
            "flops_before": choice.original_work,
            "flops_after": choice.candidate.work,
            "written_elements_before": choice.original_elements,
            "written_elements_after": choice.candidate.written_elements,
            "score_before": choice.original_score,
            "score_after": choice.candidate_score,
            **profile,
        },
        tuple(choice.candidate.steps),
    )


def matrix_chains(
    operands: Sequence[tuple[int, ...] | None],
    original_steps: Sequence[tuple[int, int]],
    samples: Sequence[tuple[tuple[int, ...], float]],
    *,
    max_variants: int,
    semantics: str,
    rewrite_policy: str | None = None,
) -> list[tuple[tuple[int, ...], Decision]]:
    """Translate a profile once. Each None operand refers to the same input."""
    portfolio: list[native.ChainVariant] = native.chains(
        operands,
        original_steps,
        [native.ChainSample(shape, weight) for shape, weight in samples],
        max_variants,
        native_policy(resolve_rewrite_policy(rewrite_policy), semantics),
    )
    return [
        (
            tuple(variant.shape),
            _product(
                variant.choice,
                profile_weight=variant.weight,
                weighted_score_gain=variant.weighted_gain,
            ),
        )
        for variant in portfolio
    ]


def _training(mode: str) -> bool:
    if mode not in {"training", "inference"}:
        raise ValueError(
            f"Unknown rewrite mode {mode!r}; expected training or inference"
        )
    return mode == "training"


def projections(
    widths: Sequence[int],
    input_width: int,
    rows: int,
    element_bytes: int,
    *,
    semantics: str,
    mode: str,
    target: str | GPU,
    dtype: str | None = None,
    has_bias: bool = False,
    copy_outputs: bool = True,
    pack_each_call: bool = True,
    rewrite_policy: str | None = None,
) -> Decision:
    device: GPU = parse_device_spec(target)[0]
    machine: graph.Machine = graph.Machine(
        device.peak_flops(dtype), device.BW, device.tau_graph, device.eager_tau
    )
    projection: native.Projection = native.Projection(
        widths,
        input_width,
        rows,
        element_bytes,
        has_bias,
        copy_outputs,
        pack_each_call,
        _training(mode),
    )
    choice: native.ProjectionChoice = native.projections(
        projection,
        machine,
        native_policy(resolve_rewrite_policy(rewrite_policy), semantics),
    )
    return Decision(
        choice.verdict.apply,
        choice.verdict.reason,
        {
            "bytes_before": choice.original_bytes,
            "bytes_after": choice.packed_bytes,
            "packing_bytes": choice.packing_bytes,
            "copy_bytes": choice.copy_bytes,
            "latency_before_us": choice.original_seconds * 1e6,
            "latency_after_us": choice.packed_seconds * 1e6,
        },
    )


def batch_norm(
    *, semantics: str, mode: str, rewrite_policy: str | None = None
) -> Decision:
    verdict: native.Verdict = native.batch_norm(
        _training(mode),
        native_policy(resolve_rewrite_policy(rewrite_policy), semantics),
    )
    return Decision(verdict.apply, verdict.reason)


def cse(
    *,
    pure: bool,
    observable: bool,
    crosses_effect: bool,
    rewrite_policy: str | None = None,
) -> Decision:
    verdict: native.Verdict = native.cse(
        pure,
        observable,
        crosses_effect,
        native_policy(resolve_rewrite_policy(rewrite_policy), "exact"),
    )
    return Decision(verdict.apply, verdict.reason)


def sdpa(*, semantics: str, rewrite_policy: str | None = None) -> Decision:
    verdict: native.Verdict = native.sdpa(
        native_policy(resolve_rewrite_policy(rewrite_policy), semantics)
    )
    return Decision(verdict.apply, verdict.reason)


def select_edits(
    spans: Sequence[tuple[int, int]], gains: Sequence[float] | None = None
) -> tuple[int, ...]:
    """Indices in source order; spans are half-open offsets in the original revision."""
    if gains is not None and len(gains) != len(spans):
        raise ValueError("one gain is required per source span")
    return tuple(
        native.select_edits(
            [
                (start, end, gains[i] if gains is not None else 1.0)
                for i, (start, end) in enumerate(spans)
            ]
        )
    )
