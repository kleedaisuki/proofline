"""Fusion planning: backward."""

from __future__ import annotations

from typing import Any

from proofline.compiler.fusion.fan_in import analyze_fan_in
from proofline.compiler.fusion.gradient_kernels import emit_gradients
from proofline.compiler.fusion.joins import join_parameter_gradients, route_cotangents
from proofline.compiler.fusion.liveness import analyze_liveness, resource_limits
from proofline.compiler.fusion.passes import (
    BackwardProblem,
    FanIn,
    ForwardTotals,
    Gradients,
    Liveness,
    Primals,
    Replay,
    Resources,
    Retention,
)
from proofline.compiler.fusion.primals import plan_activations
from proofline.compiler.fusion.timing import summarize_training


def synthesize_backward(
    problem: BackwardProblem,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Synthesize Checkmate saved-activation plan with transitive anchor closure, reverse-topo backward kernels,
    exact shared-HW + DAG precedence timing, shared-weight joins, and strict joint acyclicity check."""
    resources: Resources = resource_limits(problem)
    live: Liveness = analyze_liveness(problem)
    primals: Primals
    retention: Retention
    replay: Replay
    totals: ForwardTotals
    primals, retention, replay, totals = plan_activations(problem, resources, live)
    fan_in: FanIn = analyze_fan_in(problem, live, primals)
    gradients: Gradients = emit_gradients(problem, resources, live, primals, replay, fan_in)
    join_parameter_gradients(problem, resources, gradients)
    route_cotangents(problem, resources, live, fan_in, gradients)
    return summarize_training(problem, resources, retention, totals, gradients)
