"""Translation from unbounded PTX addresses and CFG guards to native memory sites."""

from typing import Any

import pytest
from proofline.ptx_verify import verify_ptx_kernel


def _races(body: str, launch: str) -> list[dict[str, Any]]:
    source: str = f"""
.version 8.5
.target sm_90
.address_size 64
.visible .entry race()
{launch}
{{
    .shared .align 16 .b8 smem[8192];
    .reg .b32 %r<16>;
    .reg .pred %p;
    {body}
    ret;
}}
"""
    report: dict[str, Any] = verify_ptx_kernel(source, use_z3=False)
    assert report["kernels"][0]["analysis_complete"]
    return [
        finding for finding in report["findings"] if finding["code"] == "PTX-SMEM-RACE"
    ]


def _check(body: str, launch: str = ".reqntid 64,1,1") -> list[str]:
    return [f["message"] for f in _races(body, launch)]


@pytest.mark.parametrize("base", [0, (1 << 80) + 32])
def test_half_open_ranges_survive_import(base: int) -> None:
    store: str = f"st.shared.u32 [smem + {base}], 1;"
    assert not _check(store + f"\nld.shared.u32 %r0, [smem + {base + 4}];")
    overlap: list[str] = _check(store + f"\nld.shared.u32 %r0, [smem + {base + 2}];")
    assert len(overlap) == 1 and "Unordered RAW" in overlap[0]


def test_divergent_branch_witness_preserves_phase() -> None:
    conflicts: list[str] = _check("""
    bar.sync 0;
    setp.lt.u32 %p, %tid.x, 32;
    @%p bra reader;
    st.shared.u32 [smem], 1;
    bra done;
reader:
    ld.shared.u32 %r1, [smem];
done:
    bar.sync 0;
    """)
    assert len(conflicts) == 1
    assert "Cross-warp concurrent RAW" in conflicts[0]
    assert "in CTA phase 1." in conflicts[0]


# Reduced from a Triton SM90 matmul epilogue. The zero-trip path and the
# nonempty reduction use distinct temporaries for the same layout.
_SWIZZLE: str = """
    mov.u32 %r0, %tid.x;
    mov.b32 %r1, smem;
    @%p bra empty;
    shl.b32 %r2, %r0, 4;
    and.b32 %r4, %r2, 1792;
    shl.b32 %r3, %r0, 3;
    and.b32 %r5, %r3, 120;
    bra join;
empty:
    shl.b32 %r6, %r0, 4;
    and.b32 %r4, %r6, 1792;
    shl.b32 %r7, %r0, 3;
    and.b32 %r5, %r7, 120;
join:
    or.b32 %r8, %r4, %r5;
    add.s32 %r9, %r1, %r8;
    st.shared.v2.b32 [%r9], {%r0,%r2};
    st.shared.v2.b32 [%r9+128], {%r0,%r3};
    xor.b32 %r10, %r8, 64;
    add.s32 %r11, %r1, %r10;
    st.shared.v2.b32 [%r11+2048], {%r0,%r4};
    st.shared.v2.b32 [%r11+2176], {%r0,%r5};
"""


def test_swizzled_vector_stores_cover_four_kibibytes_once() -> None:
    starts: set[int] = set()
    for tid in range(128):
        offset: int = ((tid << 4) & 1792) | ((tid << 3) & 120)
        starts.update(
            (offset, offset + 128, (offset ^ 64) + 2048, (offset ^ 64) + 2176)
        )
    assert starts == set(range(0, 4096, 8))
    assert not _check(_SWIZZLE, ".reqntid 128")


@pytest.mark.parametrize(
    "launch",
    [".reqntid 256", ".reqntid 64, 2", ".maxntid 128", ""],
)
def test_swizzle_needs_a_compatible_launch(launch: str) -> None:
    assert _check(_SWIZZLE, launch)


def test_swizzle_checks_vector_width_cross_thread_alias_and_join() -> None:
    launch: str = ".reqntid 128"
    # Each store on its own is injective, but a 64-byte shift exchanges lanes.
    shifted: str = _SWIZZLE.replace("%r9+128", "%r9+64")
    assert any("Unordered WAW" in msg for msg in _check(shifted, launch))
    wide: str = _SWIZZLE.replace("v2.b32", "v4.b32").replace("{%r0,", "{%r0,%r0,%r0,")
    assert any("Multi-thread WAW" in msg for msg in _check(wide, launch))
    # The second path drops a thread bit: retaining just the first path would
    # turn a real collision into an apparent disjoint permutation.
    assert _check(_SWIZZLE.replace("%r7, 120", "%r7, 112"), launch)
    assert _check(_SWIZZLE.replace("%r7, 120", "%r7, %external"), launch)


def test_variable_or_mask_does_not_inherit_the_stride_of_its_input() -> None:
    assert _check("""
        mov.u32 %r0, %tid.x;
        shl.b32 %r1, %r0, 3;
        or.b32 %r2, %r1, %external;
        add.s32 %r3, smem, %r2;
        st.shared.v2.b32 [%r3], {%r0,%r1};
    """)


# The 16-bit layout broadcasts thread bit 6 via *signed* extraction. Its
# alternate store exchanges bit 5 and moves to the other half of the tile.
_HALF_INPUT: str = """
    mov.u32 %r0, %tid.x;
    shl.b32 %r1, %r0, 1;
    and.b32 %r2, %r1, 126;
    bfe.s32 %r3, %r0, 6, 1;
    and.b32 %r4, %r3, 144;
    xor.b32 %r5, %r4, %r2;
    add.s32 %r6, smem, %r5;
    xor.b32 %r7, %r5, 32;
    add.s32 %r8, smem, %r7;
    st.shared.b16 [%r6], %rs1;
    st.shared.b16 [%r8+256], %rs2;
"""


def test_half_pack_sign_extension_and_disjoint_cross_warp_tile() -> None:
    launch: str = ".reqntid 128"
    assert not _check(_HALF_INPUT, launch)
    # Zero extension leaves only bit 0, which the mask removes. Threads
    # 0 and 64 then have identical destinations.
    assert _check(_HALF_INPUT.replace("bfe.s32", "bfe.u32"), launch)
    assert _check(_HALF_INPUT.replace("%r8+256", "%r8"), launch)


_HALF_OUTPUT: str = """
    mov.u32 %r0, %tid.x;
    and.b32 %r1, %r0, 96;
    and.b32 %r2, %r0, 16;
    shl.b32 %r3, %r0, 4;
    and.b32 %r4, %r3, 48;
    shl.b32 %r5, %r1, 1;
    bfe.s32 %r6, %r0, 2, 1;
    and.b32 %r6, %r6, 260;
    bfe.s32 %r7, %r0, 3, 1;
    and.b32 %r7, %r7, 576;
    setp.eq.b32 %p, %r2, 0;
    selp.b32 %r8, 0, 1032, %p;
    or.b32 %r9, %r6, %r8;
    or.b32 %r10, %r4, %r5;
    xor.b32 %r11, %r10, %r7;
    or.b32 %r12, %r9, %r11;
    add.s32 %r13, smem, %r12;
    st.shared.v2.b16 [%r13], {%rs1,%rs2};
    xor.b32 %r14, %r12, 8;
    add.s32 %r15, smem, %r14;
    st.shared.v2.b16 [%r15], {%rs3,%rs4};
"""


def test_half_epilogue_predicate_select_preserves_a_single_thread_bit() -> None:
    launch: str = ".reqntid 128"
    assert not _check(_HALF_OUTPUT, launch)
    # Losing the high bit makes the second store alias a different thread.
    assert _check(_HALF_OUTPUT.replace("1032", "8"), launch)
    # Equality on a multi-bit field is not a linear predicate. The whole
    # expression now aliases threads 1 and 17.
    assert _check(_HALF_OUTPUT.replace("%r0, 16", "%r0, 17"), launch)


def test_redundant_warps_collide_within_each_store_but_not_across_stores() -> None:
    # SM90 Triton 3.9, a 16x16 half-precision output mapped over four warps.
    # Bit 6 of tid.x disappears, and the two 4-byte stores exchange bit 2.
    body: str = """
        mov.u32 %r0, %tid.x;
        and.b32 %r1, %r0, 16;
        shl.b32 %r2, %r0, 1;
        shl.b32 %r3, %r0, 4;
        and.b32 %r4, %r3, 48;
        and.b32 %r5, %r2, 72;
        bfe.s32 %r6, %r0, 3, 1;
        and.b32 %r7, %r6, 132;
        setp.eq.b32 %p, %r1, 0;
        selp.b32 %r8, 0, 320, %p;
        or.b32 %r9, %r4, %r5;
        xor.b32 %r10, %r9, %r8;
        or.b32 %r11, %r10, %r7;
        add.s32 %r12, smem, %r11;
        st.shared.b32 [%r12], %r0;
        xor.b32 %r13, %r11, 4;
        add.s32 %r14, smem, %r13;
        st.shared.b32 [%r14], %r0;
    """
    assert not _races(body, ".reqntid 64")
    races: list[dict[str, Any]] = _races(body, ".reqntid 128")
    assert len(races) == 2
    for i, race in enumerate(races):
        assert race["counterexample"] == {
            "solver": "lane_layout",
            "kind": "shared_byte_overlap",
            "symbol": "smem",
            "threads_x": 128,
            "tid_x": [0, 64],
            "byte_begin": 4 * i,
            "byte_end_exclusive": 4 * i + 4,
        }


def test_aligned_tile_reassociates_carry_free_fields_around_a_symbolic_base() -> None:
    # SM80 aligned 16x16 matmul: bit 5 is added to smem separately. The
    # remaining offset occupies bits 2, 3, 4, 6 and 8.
    body: str = """
        mov.u32 %r0, %tid.x;
        and.b32 %r1, %r0, 28;
        and.b32 %r2, %r0, 1;
        neg.s32 %r3, %r2;
        and.b32 %r4, %r3, 320;
        shl.b32 %r5, %r0, 4;
        and.b32 %r6, %r5, 32;
        and.b32 %r7, %r0, 32;
        shl.b32 %r8, %r7, 1;
        or.b32 %r9, %r4, %r1;
        xor.b32 %r10, %r9, %r8;
        add.s32 %r11, smem, %r6;
        add.s32 %r12, %r11, %r10;
        st.shared.v2.b16 [%r12], {%rs1,%rs2};
        st.shared.v2.b16 [%r12+128], {%rs3,%rs4};
    """
    assert not _check(body)
    assert _check(body.replace("%r5, 32", "%r5, 16"))
    assert _check(body.replace("%r0, 1;", "%r0, 3;"))
    assert _check(body.replace("%r3, 320", "%r3, 64"))
