"""Identity, address and wait-loop evidence from the PTX text reader."""

from __future__ import annotations

from typing import Any

import pytest

from proofline.evidence.ptx.dataflow import RegisterTrace, reaching_definitions
from proofline.evidence.ptx.parser import parse_program, parse_ptx_kernels


def _source(body: str) -> str:
    return f"""
.version 8.0
.target sm_90
.address_size 64
.visible .entry sample() {{
    {body}
    ret;
}}
"""


def _trace(body: str) -> RegisterTrace:
    cfg: dict[str, Any] = parse_program(_source(body))["kernels"][0]["cfg"]
    return reaching_definitions(cfg, set())


def test_select_creates_a_fresh_definition_even_when_both_operands_agree() -> None:
    facts: RegisterTrace = _trace(
        """
        mov.u64 %unrelated, 7;
        mov.u64 %x, 0xffffffffffffffff;
        selp.u64 %y, %x, %x, %p;
        add.u64 %z, %x, %y;
        """
    )
    assert facts.converged
    assert facts.inputs[2]["%x"]["def_id"] == 1
    reads: dict[str, dict[str, Any]] = facts.inputs[3]
    assert {name: v["def_id"] for name, v in reads.items()} == {"%x": 1, "%y": 2}
    assert reads["%y"]["const_int"] == 2**64 - 1


def test_parameter_offsets_preserve_exact_displacements() -> None:
    offset: int = 2**172 + 32
    facts: RegisterTrace = _trace(
        f"""
        ld.param.u64 %base, [args + {offset:#x}];
        add.s64 %ptr, %base, -16;
        ld.global.u32 %data, [%ptr];
        """
    )
    assert facts.inputs[2]["%ptr"]["ptr_targets"] == {
        ("<param:args>", offset - 16, False, None)
    }


def test_suppressed_first_predicate_keeps_complement_polarity() -> None:
    facts: RegisterTrace = _trace(
        """
        setp.eq.u32 _|%q, %tid.x, 0;
        @%q bra OTHER;
        mov.u64 %r, 1;
    OTHER:
        bar.sync 0;
        """
    )
    assert facts.inputs[1]["%q"]["pred_info"] == ("cta_leader", False, {"x"})


@pytest.mark.parametrize(
    ("body", "spin"),
    [
        ("@!%ready bra AGAIN;", True),
        ("not.pred %again, %ready; @%again bra AGAIN;", True),
        ("mov.pred %done, %ready; @%done bra DONE; bra AGAIN;", True),
        ("not.pred %ready, %ready; @!%ready bra AGAIN;", False),
        ("mov.u32 %i, 1; @!%ready bra AGAIN;", False),
        ("@%ready bra AGAIN;", False),
    ],
)
def test_wait_loop_requires_unambiguous_poll_and_compatible_body(
    body: str, spin: bool
) -> None:
    source: str = _source(
        f"""
        .shared .b64 barrier;
    AGAIN:
        mbarrier.test_wait.shared.b64 %ready, [barrier], %token;
        {body}
    DONE:
        bar.sync 0;
        """
    )
    cfg: dict[str, Any] = parse_ptx_kernels(source)["kernels"][0]["cfg"]
    assert [loop["is_wait_spin"] for loop in cfg["loops"]] == [spin]
    assert "_program" not in cfg
