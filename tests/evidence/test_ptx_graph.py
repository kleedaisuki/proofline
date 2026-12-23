"""Public PTX results and native CFG invariants, independent of GPU support."""

from __future__ import annotations

import random
from typing import Any

import pytest
from proofline.ptx_verify import parse_ptx_kernels, verify_ptx_kernel

from proofline._native import ptx
from proofline.config import use_config

_SOURCE: str = """
.version 8.0
.target sm_90
.address_size 64
.visible .entry sample() {
    .reg .pred %p;
    @%p bra A;
    bra B;
A:  @%p bra B;
    ret;
B:  @%p bra A;
    ret;
}
"""


def test_llvm_debug_sections_and_live_kernels_keep_their_own_bodies() -> None:
    source: str = """
.version 9.4
.target sm_90a
.visible .entry a() { ret; }
.file 1 "generated.py"
.section .debug_abbrev
{
.b8 1, 17, 0
}
.section .debug_info // enter a DWARF section

{
.b32 .debug_abbrev
.b8 8
}
.section .debug_macinfo { }
.visible .entry b() { ret; }
"""
    report: dict[str, Any] = verify_ptx_kernel(source)
    assert report["status"] == "pass"
    assert [kernel["name"] for kernel in report["kernels"]] == ["a", "b"]
    assert report["kernels"][1]["line"] == 17
    for suffix, code in (
        ("\n{ ret; }", "PTX-PARSE-ORPHAN-BODY"),
        ("\n.section .debug_str\n{\n.b8 0", "PTX-PARSE-UNTERMINATED"),
    ):
        errors: list[dict[str, Any]] = parse_ptx_kernels(source + suffix)["parse_errors"]
        assert [error["code"] for error in errors] == [code]


def _reachable(
    graph: list[list[int]],
    *,
    skip_block: int | None = None,
    skip_edge: tuple[int, int] | None = None,
) -> set[int]:
    stack: list[int] = [0]
    visited: set[int] = set()
    while stack:
        u: int = stack.pop()
        if u == skip_block or u in visited:
            continue
        visited.add(u)
        stack.extend(v for v in graph[u] if (u, v) != skip_edge)
    return visited


def test_native_dominance_agrees_with_deleting_vertices_and_edges() -> None:
    rng: random.Random = random.Random(44)
    n: int
    for n in range(2, 20):
        for _ in range(6):
            graph: list[list[int]] = [
                rng.sample(range(n), rng.randrange(min(n, 5))) for _ in range(n - 1)
            ] + [[]]
            flow: ptx.ControlFlow = ptx.analyze_cfg(graph)
            live: set[int] = _reachable(graph)
            assert set(flow.preorder) == live
            u: int
            for u in live:
                assert {v for v in live if flow.dominates(u, v)} == live - _reachable(
                    graph, skip_block=u
                )
                for v in graph[u]:
                    assert set(flow.guarded_by(u, v)) == live - _reachable(
                        graph, skip_edge=(u, v)
                    )


def test_irreducible_loop_and_parser_materialization() -> None:
    kernel: dict[str, Any] = parse_ptx_kernels(_SOURCE)["kernels"][0]
    cfg: dict[str, Any] = kernel["cfg"]
    assert cfg["loops"] == [
        dict(
            header=2,
            headers=[2, 4],
            latches=[2, 4],
            blocks=[2, 4],
            is_irreducible=True,
            is_wait_spin=False,
        )
    ]
    assert cfg["dom"][4] == {0, 4}
    assert cfg["pdom"][4] == {4, cfg["exit_id"]}
    assert "_flow" not in cfg
    assert cfg["reachable"] == cfg["can_exit"]


def test_budget_overrides_have_request_lifetime() -> None:
    options: dict[str, Any] = {
        "catalogs": {
            "ptx_budgets": {
                "analysis": {"sync_min_steps": 1, "sync_steps_per_block": 1}
            }
        }
    }
    source: str = _SOURCE.replace(
        "A:  @%p bra B;", "A:  barrier.cluster.arrive; @%p bra B;"
    )
    with use_config(options):
        limited: dict[str, Any] = verify_ptx_kernel(source, use_z3=False)
        assert limited["budget_exhausted"]
        assert any(f["code"] == "PTX-ANALYSIS-INCOMPLETE" for f in limited["findings"])
    assert not verify_ptx_kernel(source, use_z3=False)["budget_exhausted"]


def test_cfg_rejects_malformed_edges_before_traversal() -> None:
    with pytest.raises(ValueError, match="successor"):
        ptx.analyze_cfg([[4], []])
    with pytest.raises(ValueError, match="EXIT"):
        ptx.analyze_cfg([[1], [1]])
    with pytest.raises(ValueError, match="event"):
        ptx.event_ranks(2, [(0, 2)])
