"""End-to-end PTX operand decoding and synchronization evidence."""

from typing import Any

import pytest
from proofline.ptx_verify import verify_ptx_kernel


@pytest.mark.parametrize("offset", [0, 2**65])
@pytest.mark.parametrize("gap", [127, 128])
def test_bulk_alias_endpoints(offset: int, gap: int) -> None:
    source: str = f"""
.version 8.7
.target sm_100a
.address_size 64
.visible .entry sample() {{
.shared .align 16 .b8 smem[512];
.reg .b32 %r;
st.bulk.weak.shared::cta [smem+{offset}], 128, 0;
ld.shared.b32 %r, [smem+{offset + gap}];
ret;
}}
"""
    report: dict[str, Any] = verify_ptx_kernel(source, use_z3=False)
    hazards: list[dict[str, Any]] = [
        f for f in report["findings"] if f["code"] == "PTX-STBULK-SYNC"
    ]
    if gap == 128:
        assert not hazards
    else:
        assert len(hazards) == 1
        assert hazards[0]["line"] == 9
        assert "line 8" in hazards[0]["message"]
