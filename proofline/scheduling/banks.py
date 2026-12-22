"""Ordinary shared-memory phase models and synthesis of padding and XOR repairs."""

from __future__ import annotations

import copy
import math
from functools import lru_cache
from typing import Any

from proofline._native import layout as _layout
from proofline._utils import require_pos_int as _require_pos_int
from proofline._utils import resolve_gpu
from proofline.config import settings
from proofline.hardware.arch_specs import get_arch_capability
from proofline.hardware.devices import GPU
from proofline.scheduling.layout_policy import LAYOUT, LayoutPolicy


def _apply_cute_swizzle(addr: int, swizzle: tuple[int, int, int] | None) -> int:
    if swizzle is None:
        return addr
    b_bits, m_base, s_shift = swizzle
    if b_bits == 0:
        return addr
    mask = ((1 << b_bits) - 1) << m_base
    return addr ^ ((addr >> s_shift) & mask)


def _compact_tile(
    rows: int,
    cols: int,
    eb: int,
    stride: int,
    width: int,
    swizzle: tuple[int, int, int],
    *,
    bank_cycle: int = 1,
    warp: int = 1,
) -> tuple[int, int, int, int, int]:
    """Reduce symbolic giant tiles by full signature periods, preserving both end residues."""
    if (rows * stride * eb).bit_length() <= 64:
        return rows, cols, eb, stride, width
    bits, base, shift = swizzle
    period: int = math.lcm(bank_cycle, width, 1 << (base + bits + shift) if bits else 1)
    # A full period of warp origins covers every signature. Keep the
    # trailing residue so that mapped_extent also sees the same final block.
    window: int = period * warp * width
    compact_cols: int = min(cols, window + cols % period)
    padding: int = stride - cols
    compact_stride: int = compact_cols + min(padding, period + padding % period)
    return min(rows, window + rows % period), compact_cols, eb, compact_stride, width


@lru_cache(maxsize=2048)
def _validate_cute_swizzle_for_tile(
    *,
    rows: int,
    cols: int,
    elem_bytes: int,
    row_stride_elems: int,
    vec_bytes: int,
    swizzle: tuple[int, int, int],
) -> tuple[bool, str | None, int]:
    """Verify vector contiguity, involution and allocation closure for every row."""
    b_bits, m_base, s_shift = swizzle
    if b_bits < 0 or m_base < 0 or s_shift < b_bits:
        return (
            False,
            f"invalid_cute_swizzle_overlap(B={b_bits}, M={m_base}, S={s_shift})",
            0,
        )
    if m_base < (vec_bytes - 1).bit_length():
        return (
            False,
            f"swizzle_breaks_vector_contiguity(2**M={1 << m_base} < vec_bytes={vec_bytes})",
            0,
        )

    alloc_bytes: int = rows * row_stride_elems * elem_bytes
    if rows <= 0 or cols <= 0:
        return True, None, 0
    row_bytes: int = row_stride_elems * elem_bytes
    if (
        vec_bytes > elem_bytes
        and cols >= vec_bytes // elem_bytes
        and rows > 1
        and row_bytes % vec_bytes
    ):
        return (
            False,
            f"unaligned_vector_access(raw={row_bytes}, vec_bytes={vec_bytes})",
            alloc_bytes,
        )
    if not b_bits or m_base + s_shift >= alloc_bytes.bit_length():
        return True, None, (rows - 1) * row_bytes + cols * elem_bytes
    tile: tuple[int, int, int, int, int] = _compact_tile(
        rows, cols, elem_bytes, row_stride_elems, vec_bytes, swizzle
    )
    fits, high, raw, mapped = _layout.mapped_extent(tile, swizzle)
    translation: int = (
        (rows - 1) * row_stride_elems + cols - (tile[0] - 1) * tile[3] - tile[1]
    ) * elem_bytes
    if not fits:
        return (
            False,
            (
                f"swizzle_out_of_bounds(raw={raw + translation}, mapped={mapped + translation}, alloc={alloc_bytes})"
            ),
            high + translation,
        )
    return True, None, high + translation


def _check_access_alignment(
    *,
    rows: int,
    cols: int,
    elem_bytes: int,
    row_stride_elems: int,
    access_mode: str,
    vec_bytes: int,
) -> bool:
    """Return True iff EVERY vector start in the tile for `access_mode` is naturally aligned to `vec_bytes`."""
    if vec_bytes <= elem_bytes:
        return True
    v_elems = vec_bytes // elem_bytes
    if access_mode in ("col", "row"):
        if cols < v_elems or rows <= 1:
            return True
        return ((row_stride_elems * elem_bytes) % vec_bytes) == 0
    # diag
    n_diag = min(rows, cols - v_elems + 1)
    if n_diag <= 1:
        return True
    return (((row_stride_elems + 1) * elem_bytes) % vec_bytes) == 0


@lru_cache(maxsize=4096)
def _simulate_smem_bank_conflict_way_cached(
    rows: int,
    cols: int,
    eb: int,
    row_stride_elems: int,
    access_mode: str,
    vb: int,
    nb: int,
    bw: int,
    ws: int,
    swizzle: tuple[int, int, int] | None,
    phase_lane_bytes: int,
) -> tuple[int, tuple[int, ...]]:
    phase_lanes: int = max(1, ws // max(1, vb // phase_lane_bytes))
    params: tuple[int, int, int] = swizzle or (0, 0, 0)
    tile: tuple[int, int, int, int, int] = _compact_tile(
        rows, cols, eb, row_stride_elems, vb, params, bank_cycle=nb * bw, warp=ws
    )
    degree, preview = _layout.bank_conflicts(
        tile, access_mode, (nb, bw, ws, phase_lanes), params
    )
    return degree, tuple(preview)


def _validate_vector_size(
    width: int, element: int, cols: int, policy: LayoutPolicy
) -> None:
    if width & (width - 1) or width % element or width > policy.max_vector_bytes:
        raise ValueError(
            f"vec_bytes must be a power of two <= {policy.max_vector_bytes} "
            f"and a multiple of elem_bytes={element}, got {width}"
        )
    if width // element > cols:
        raise ValueError(
            f"vec_bytes ({width} B = {width // element} elems) exceeds tile cols ({cols})"
        )


def _simulate_smem_bank_conflict_way(
    *,
    rows: int,
    cols: int,
    elem_bytes: int,
    row_stride_elems: int,
    access_mode: str,
    vec_bytes: int,
    banks: int,
    bank_width_bytes: int,
    warp_size: int,
    swizzle: tuple[int, int, int] | None = None,
) -> tuple[int, list[int]]:
    """Exact modular bank-conflict degree simulator across ALL warps & ALL valid columns/rows (cached)."""
    bw = _require_pos_int(bank_width_bytes, "bank_width_bytes")
    nb = _require_pos_int(banks, "banks")
    eb = _require_pos_int(elem_bytes, "elem_bytes")
    vb = _require_pos_int(vec_bytes, "vec_bytes")
    ws = _require_pos_int(warp_size, "warp_size")
    policy: LayoutPolicy = LAYOUT["shared_memory"]
    _validate_vector_size(vb, eb, cols, policy)
    if row_stride_elems < cols:
        raise ValueError(
            f"row_stride_elems ({row_stride_elems}) must be >= cols ({cols}) to avoid overlapping rows"
        )
    if access_mode not in ("col", "row", "diag"):
        raise ValueError(
            f"access_mode must be 'col', 'row', or 'diag', got {access_mode!r}"
        )
    way, prev = _simulate_smem_bank_conflict_way_cached(
        int(rows),
        int(cols),
        eb,
        int(row_stride_elems),
        access_mode,
        vb,
        nb,
        bw,
        ws,
        swizzle,
        policy.phase_lane_bytes,
    )
    return way, list(prev)


def analyze_smem_bank_conflicts(
    rows: int,
    cols: int,
    elem_bytes: int = 4,
    *,
    row_stride_elems: int | None = None,
    access_mode: str = "col",
    vec_bytes: int | None = None,
    device: GPU | None = None,
) -> dict[str, Any]:
    """Statically analyze ordinary shared-memory bank conflicts across the full tile and synthesize verified repairs.

    Every synthesized repair (`padding_fix`, `xor_swizzle_fix`) is verified across ALL legal columns/rows
    (and for `xor_swizzle_fix`, verified for `S >= B` involution, `2**M >= vec_bytes` vector contiguity,
    and whole-tile allocation closure with zero out-of-bounds accesses).
    """
    r_n = _require_pos_int(rows, "rows")
    c_n = _require_pos_int(cols, "cols")
    eb = _require_pos_int(elem_bytes, "elem_bytes")
    stride_el = (
        _require_pos_int(row_stride_elems, "row_stride_elems")
        if row_stride_elems is not None
        else c_n
    )
    if stride_el < c_n:
        raise ValueError(f"row_stride_elems ({stride_el}) must be >= cols ({c_n})")
    vb = _require_pos_int(vec_bytes, "vec_bytes") if vec_bytes is not None else eb
    policy: LayoutPolicy = LAYOUT["shared_memory"]
    _validate_vector_size(vb, eb, c_n, policy)
    if access_mode not in ("col", "row", "diag"):
        raise ValueError(
            f"access_mode must be 'col', 'row', or 'diag', got {access_mode!r}"
        )

    dev: GPU = resolve_gpu(
        device or settings("analysis")["gpu"], single_only=True, caller="layout"
    )
    cap = get_arch_capability(dev)
    return copy.deepcopy(
        _analyze_smem_bank_conflicts_cached(
            r_n,
            c_n,
            eb,
            stride_el,
            access_mode,
            vb,
            cap.smem_banks,
            cap.smem_bank_width_bytes,
            cap.warp_size,
            policy,
        )
    )


@lru_cache(maxsize=2048)
def _analyze_smem_bank_conflicts_cached(
    r_n: int,
    c_n: int,
    eb: int,
    stride_el: int,
    access_mode: str,
    vb: int,
    smem_banks: int,
    smem_bank_width_bytes: int,
    warp_size: int,
    policy: LayoutPolicy,
) -> dict[str, Any]:
    aligned_ok = _check_access_alignment(
        rows=r_n,
        cols=c_n,
        elem_bytes=eb,
        row_stride_elems=stride_el,
        access_mode=access_mode,
        vec_bytes=vb,
    )
    if aligned_ok:
        way: int | None
        way, lane_banks = _simulate_smem_bank_conflict_way(
            rows=r_n,
            cols=c_n,
            elem_bytes=eb,
            row_stride_elems=stride_el,
            access_mode=access_mode,
            vec_bytes=vb,
            banks=smem_banks,
            bank_width_bytes=smem_bank_width_bytes,
            warp_size=warp_size,
            swizzle=None,
        )
    else:
        way = None
        lane_banks = []

    # 1. Complete-period optimal row-padding search (early-breaks at after_w==1 since delta_b strictly increases with pad)
    padding_fix: dict[str, Any] | None = None
    if (not aligned_ok) or (way is not None and way > 1):
        bank_cycle_bytes = smem_banks * smem_bank_width_bytes
        period_elems = bank_cycle_bytes // math.gcd(eb, bank_cycle_bytes)
        best_pad_tuple: tuple[int, int, int] | None = None
        for pad in range(1, period_elems + 1):
            new_stride = stride_el + pad
            if not _check_access_alignment(
                rows=r_n,
                cols=c_n,
                elem_bytes=eb,
                row_stride_elems=new_stride,
                access_mode=access_mode,
                vec_bytes=vb,
            ):
                continue
            after_w, _ = _simulate_smem_bank_conflict_way(
                rows=r_n,
                cols=c_n,
                elem_bytes=eb,
                row_stride_elems=new_stride,
                access_mode=access_mode,
                vec_bytes=vb,
                banks=smem_banks,
                bank_width_bytes=smem_bank_width_bytes,
                warp_size=warp_size,
                swizzle=None,
            )
            if (not aligned_ok) or (way is not None and after_w < way):
                delta_b = r_n * pad * eb
                score = (after_w, delta_b, pad)
                if best_pad_tuple is None or score < best_pad_tuple:
                    best_pad_tuple = score
                if after_w == 1:
                    break
        if best_pad_tuple is not None:
            after_w, delta_b, pad = best_pad_tuple
            padding_fix = {
                "strategy": "row_padding",
                "pad_elems": pad,
                "new_row_stride_elems": stride_el + pad,
                "smem_delta_bytes": delta_b,
                "after_conflict_way": after_w,
                "conflict_free": bool(after_w == 1),
                "verified_all_warps_and_columns": True,
                "verified_all_columns": True,
                "search_complete_over_bank_period": True,
                "declaration_hint": f"tile[{r_n}][{stride_el + pad}] (+{delta_b} B)",
            }

    # 2. Zero-SMEM-overhead CuTe Swizzle<B, M, S> synthesis (only on naturally aligned input layouts!)
    xor_swizzle_fix: dict[str, Any] | None = None
    if aligned_ok and way is not None and way > 1:
        best_sw: tuple[int, str, tuple[int, int, int]] | None = None
        for label, sw_params in policy.swizzles:
            ok_sw, _reason, _max_end = _validate_cute_swizzle_for_tile(
                rows=r_n,
                cols=c_n,
                elem_bytes=eb,
                row_stride_elems=stride_el,
                vec_bytes=vb,
                swizzle=sw_params,
            )
            if not ok_sw:
                continue
            after_w, _ = _simulate_smem_bank_conflict_way(
                rows=r_n,
                cols=c_n,
                elem_bytes=eb,
                row_stride_elems=stride_el,
                access_mode=access_mode,
                vec_bytes=vb,
                banks=smem_banks,
                bank_width_bytes=smem_bank_width_bytes,
                warp_size=warp_size,
                swizzle=sw_params,
            )
            if access_mode == "col" and after_w < way:
                row_w, _ = _simulate_smem_bank_conflict_way(
                    rows=r_n,
                    cols=c_n,
                    elem_bytes=eb,
                    row_stride_elems=stride_el,
                    access_mode="row",
                    vec_bytes=vb,
                    banks=smem_banks,
                    bank_width_bytes=smem_bank_width_bytes,
                    warp_size=warp_size,
                    swizzle=sw_params,
                )
                joint_w = max(after_w, row_w)
            else:
                joint_w = after_w
            if joint_w < way and (best_sw is None or joint_w < best_sw[0]):
                best_sw = (joint_w, label, sw_params)
                if joint_w == 1:
                    break
        if best_sw is not None:
            after_w, label, (b_bits, m_base, s_shift) = best_sw
            xor_swizzle_fix = {
                "strategy": "xor_swizzle",
                "mode": label,
                "cute_params": {"B": b_bits, "M": m_base, "S": s_shift},
                "formula": f"addr ^ ((addr >> {s_shift}) & {((1 << b_bits) - 1) << m_base:#x})",
                "smem_delta_bytes": 0,
                "after_conflict_way": after_w,
                "conflict_free": bool(after_w == 1),
                "verified_involution_and_bounds": True,
                "verified_all_warps_and_columns": True,
                "verified_all_columns": True,
            }

    return {
        "rows": r_n,
        "cols": c_n,
        "elem_bytes": eb,
        "row_stride_elems": stride_el,
        "access_mode": access_mode,
        "vec_bytes": vb,
        "smem_banks": smem_banks,
        "bank_width_bytes": smem_bank_width_bytes,
        "vector_alignment_valid": bool(aligned_ok),
        "conflict_way": way,
        "conflict_free": bool(aligned_ok and way == 1),
        "severity": "high"
        if ((not aligned_ok) or (way is not None and way >= policy.high_conflict_way))
        else ("medium" if (way is not None and way >= 2) else "none"),
        "lane_banks_preview": lane_banks[:16],
        "padding_fix": padding_fix,
        "xor_swizzle_fix": xor_swizzle_fix,
        "evidence": "DERIVED",
        "assumption": (
            f"ordinary shared load/store phase model ({warp_size}-lane warp, active-lane mask, "
            f"{access_mode} access {vb}B/lane across ALL warps & tile columns/rows, {smem_banks} banks x {smem_bank_width_bytes}B; "
            "does not model ldmatrix/stmatrix custom lane mappings)"
        ),
    }
