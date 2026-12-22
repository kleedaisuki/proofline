"""Numerical provenance must survive a PTX epilogue and an unrelated output."""

from __future__ import annotations

from typing import Any

import pytest

from proofline import verify_ptx_kernel


def _program(epilogue: str) -> str:
    return f"""
.version 8.5
.target sm_90
.address_size 64
.visible .entry sample() {{
    mov.b32 %r1, 0f00000000;
    @%p0 bra DONE;
LOOP:
    fma.rn.f32 %r1, %r2, %r3, %r1;
    @%p1 bra LOOP;
DONE:
    {epilogue}
    st.global.b32 [%rd0], %r5;
    add.rn.f32 %r9, 0f3f800000, 0f3f800000;
    st.global.b32 [%rd1], %r9;
    ret;
}}
"""


@pytest.mark.parametrize(
    "epilogue",
    [
        "mov.b32 %r5, %r1;",
        "mul.rn.f32 %r5, %r1, 0f3F3504F3;",
        "mov.b32 %r4, %r1;\n    selp.b32 %r5, %r4, 0, %p2;",
    ],
)
def test_loop_carried_accumulator_remains_unproved_through_epilogue(
    epilogue: str,
) -> None:
    report: dict[str, Any] = verify_ptx_kernel(_program(epilogue), use_z3=False)
    assert report["status"] == "inconclusive"
    assert report["analysis_complete"] is False
    assert [finding["code"] for finding in report["findings"]] == [
        "PTX-FP-JOIN-UNPROVED"
    ]
    bound: dict[str, Any] = report["kernels"][0]["fp_error_bound"]
    assert bound["unmodeled_ops"] == ["cfg_join:%r1"]
    assert bound["n_outputs_checked"] == 2
    assert bound["domain_valid"] is False
    assert bound["max_total_error"] is None
    strict: dict[str, Any] = verify_ptx_kernel(
        _program(epilogue), spec_tol={"mode": "equal"}, use_z3=False
    )
    assert [finding["code"] for finding in strict["findings"]] == ["PTX-FP-TOL"]
    assert strict["kernels"][0]["fp_error_bound"]["tol_status"] == "unproved"


def test_overwritten_loop_result_is_outside_the_output_slice() -> None:
    program: str = _program(
        "mov.b32 %r1, 0f3F800000;\n    mul.rn.f32 %r5, %r1, 0f3F800000;"
    )
    report: dict[str, Any] = verify_ptx_kernel(program, use_z3=False)
    assert report["status"] == "pass"
    bound: dict[str, Any] = report["kernels"][0]["fp_error_bound"]
    assert bound["n_outputs_checked"] == 2 and bound["max_total_error"] == 0.0
