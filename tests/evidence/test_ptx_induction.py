"""Loop bounds belong to the branch that controls iteration."""

from __future__ import annotations

from typing import Any

import pytest

from proofline.evidence.ptx_verify import verify_ptx_kernel


def _verify(body: str) -> dict[str, Any]:
    module: str = f"""
.version 8.0
.target sm_90
.visible .entry tiles() {{
    mov.s32 %i, 0;
    mov.s64 %k, 0;
loop:
    {body}
    ret;
}}
"""
    report: dict[str, Any] = verify_ptx_kernel(module, use_z3=False)
    assert report["status"] != "parse_error"
    loop: dict[str, Any] = report["kernels"][0]["loop_invariants"][0]
    return loop


def test_tile_masks_and_offsets_do_not_control_a_64_bit_latch() -> None:
    # Reduced from the SM90 Triton GEMM pipeline. The comparison's right
    # operand advances by a tile; the address stride is unrelated.
    loop: dict[str, Any] = _verify("""
        setp.lt.s32 %mask, %i, %n;
        add.s64 %k, %k, 16;
        add.s32 %i, %i, %stride;
        setp.ne.b64 %more, %end, %k;
        @%more bra loop;
    """)
    assert (loop["induction_var"], loop["step"]) == ("%k", 16)
    assert not loop["int32_wrap_risk"]


def test_header_test_and_redefined_predicate_keep_their_own_bounds() -> None:
    loop: dict[str, Any] = _verify("""
        setp.lt.s32 %p, %i, %n;
        setp.ge.s32 %p, %i, 1024;
        @%p bra done;
        add.s32 %i, %i, 128;
        bra loop;
    done:
    """)
    assert (loop["induction_var"], loop["step"], loop["bound"]) == ("%i", 128, 1024)
    assert not loop["int32_wrap_risk"]


@pytest.mark.parametrize(
    ("comparison", "branch"),
    [
        ("setp.lt.s32 %p, %i, %n", "@%p"),
        ("setp.gt.s32 %p, %n, %i", "@%p"),
        ("setp.ge.s32 %p, %i, %n", "@!%p"),
        ("setp.ge.s32 _|%p, %i, %n", "@%p"),
    ],
)
def test_signed_counter_survives_later_mask_and_stride(
    comparison: str, branch: str
) -> None:
    loop: dict[str, Any] = _verify(f"""
        add.s32 %i, %i, 128;
        {comparison};
        setp.le.s32 %mask, %i, 1024;
        add.s64 %k, %k, 16;
        {branch} bra loop;
    """)
    assert (loop["induction_var"], loop["step"], loop["bound"]) == ("%i", 128, None)
    assert loop["int32_wrap_risk"] and not loop["inclusive"]
