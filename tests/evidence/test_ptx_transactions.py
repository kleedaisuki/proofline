"""Preserve protocol evidence across the host/native instruction boundary."""

from __future__ import annotations

from typing import Any

from proofline._native import ptx_transactions as tx
from proofline._native.ptx_program import SiteProgram
from proofline.evidence.ptx.guards import (
    _classify_cta_unique_guard,
    _guard_issuer_multiplicity,
    _guard_participant_bound,
)


def test_descriptor_unknown_and_wide_byte_witness_are_distinct() -> None:
    program: SiteProgram = SiteProgram([[1], [1, 2], []], [0, 3, 4])
    amount: int = 2**93 + 63
    sites: list[tx.Site] = [
        tx.Site(0, tx.Kind.INIT, [0], 1, [], 1, 1),
        tx.Site(1, tx.Kind.EXPECT, [0], amount, [], 1, 1),
        tx.Site(2, tx.Kind.DELIVER, [0], None, [], 1, 1),
        tx.Site(3, tx.Kind.WAIT, [0], 0, [], 1, 1),
    ]
    audit: tx.Audit = tx.check(program, sites, [0])
    assert [finding.issue for finding in audit.findings] == [
        tx.Issue.RUNTIME_WAIT,
        tx.Issue.RUNTIME_DELIVERY,
    ]
    assert all(
        finding.unproved and finding.mismatch is None for finding in audit.findings
    )
    sites[2] = tx.Site(2, tx.Kind.DELIVER, [0], amount - 1, [], 1, 1)
    (finding,) = tx.check(program, sites, [0]).findings
    assert finding.issue == tx.Issue.SHORTFALL
    assert not finding.unproved and finding.mismatch == (amount, amount - 1)
    assert finding.instruction == 3


def test_election_is_per_warp_and_lane_identity_depends_on_dimensions() -> None:
    guards: list[dict[str, Any]] = [
        {"pred_info": ("warp_elect",), "truth": True},
        {"pred_info": ("warp_subset", 32, True), "truth": True},
    ]
    assert _guard_issuer_multiplicity(guards, 128, 128, (128, 1, 1)) == (1, 1)
    assert _guard_issuer_multiplicity(guards, 128, 128, (32, 2, 2)) == (0, 4)
    assert _guard_participant_bound(guards, (32, 2, 2)) == 128
    assert _classify_cta_unique_guard(guards, 128, (128, 1, 1)) == ("proven", None)
    guards = [{"pred_info": ("cta_leader", True), "truth": True}]
    assert _classify_cta_unique_guard(guards, 128, (128, 1, 1)) == (
        "proven",
        ("tid_zero", frozenset({"x"})),
    )
    assert _classify_cta_unique_guard(guards, 128, (32, 2, 2)) == ("violated", None)
