"""Normalize logical tensor views into contiguous vector and sector requests."""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence
from typing import Any

from proofline._native import layout as _layout
from proofline._utils import require_pos_int as _require_pos_int

_U64_MAX: int = (1 << 64) - 1


def _int_or_none(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(operator.index(val))
    except (TypeError, ValueError, OverflowError):
        return None


def _int_tuple_or_none(xs: Any) -> tuple[int, ...] | None:
    if xs is None or isinstance(xs, (str, bytes)):
        return None
    try:
        out: list[int] = []
        for x in xs:
            v = _int_or_none(x)
            if v is None:
                return None
            out.append(v)
        return tuple(out)
    except TypeError:
        return None


def _dense_in_order(
    sh: tuple[int, ...], st: tuple[int, ...], order: Sequence[int]
) -> bool:
    """Verify exact dense contiguity along physical dimension order `fastest -> slowest`, ignoring size<=1 dims."""
    expected: int = 1
    for d in order:
        if sh[d] <= 1:
            continue
        if st[d] != expected:
            return False
        expected *= sh[d]
    return True


def classify_tensor_layout(
    shape: Sequence[int] | None,
    strides: Sequence[int] | None,
    *,
    is_contiguous: bool | None = None,
    is_channels_last: bool | None = None,
) -> str:
    """Classify a tensor's physical memory layout from its shape and strides (None-safe)."""
    sh: tuple[int, ...] | None = _int_tuple_or_none(shape)
    if sh is None:
        return "unknown"
    st: tuple[int, ...] | None = _int_tuple_or_none(strides)
    try:
        order: str = _layout.classify(
            sh, st, is_contiguous is True, is_channels_last is True
        )
        return order
    except TypeError:
        # Metadata is normalized to plain integers above. Only symbolic
        # extents or strides outside the native signed range take this path.
        return _symbolic_layout(sh, st, is_contiguous, is_channels_last)


def _symbolic_layout(
    sh: tuple[int, ...],
    st: tuple[int, ...] | None,
    is_contiguous: bool | None,
    is_channels_last: bool | None,
) -> str:
    if any(s < 0 for s in sh):
        return "invalid_shape"
    if any(s == 0 for s in sh):
        return "empty"
    if len(sh) == 0:
        return "scalar_contiguous"

    if st is None or len(st) != len(sh):
        if is_channels_last is True:
            return "channels_last_nhwc"
        if is_contiguous is True:
            return "contiguous_rowmajor"
        return "unknown"

    if any(st[i] < 0 and sh[i] > 1 for i in range(len(sh))):
        return "negative_stride_reversed"
    if any(st[i] == 0 and sh[i] > 1 for i in range(len(sh))):
        return "broadcast_stride0"

    ndim: int = len(sh)
    is_rm: bool = _dense_in_order(sh, st, tuple(range(ndim - 1, -1, -1)))
    is_nhwc: bool = ndim == 4 and _dense_in_order(sh, st, (1, 3, 2, 0))

    # When both row-major and NHWC hold (e.g., C==1 or H==W==1), prefer explicit hint or row-major
    if is_nhwc and is_rm:
        return (
            "channels_last_nhwc" if is_channels_last is True else "contiguous_rowmajor"
        )
    if is_nhwc:
        return "channels_last_nhwc"
    if is_rm:
        return "contiguous_rowmajor"

    # Check 2D+ column-major / last-two-dim transposed (positive non-overlapping strides)
    if ndim >= 2 and sh[-2] > 1 and st[-2] == 1 and st[-1] >= sh[-2]:
        return "transposed_colmajor"
    if st[-1] == 1:
        return "strided_unit_inner"
    return "strided_noncontiguous"


def _axis(shape: tuple[int, ...], axis: int, name: str) -> int:
    index: int | None = _int_or_none(axis)
    if index is None:
        raise TypeError(f"{name} must be an int, got {axis!r}")
    rank: int = len(shape)
    if not -rank <= index < rank:
        raise ValueError(f"{name} {axis} out of range for rank-{rank} shape {shape}")
    return index if index >= 0 else rank + index


def _unavailable_width(
    ideal: int, offset_known: bool, assumption: str, blocker: str
) -> dict[str, Any]:
    return {
        "max_vec_bytes": None,
        "max_vec_elems": None,
        "ideal_vec_bytes": ideal,
        "full_vectors_per_row": None,
        "tail_elems": None,
        "exact_inner_multiple": None,
        "requires_tail_mask": None,
        "tail_strategy": "unknown",
        "tma_16b_aligned": False,
        "storage_offset_known": offset_known,
        "alignment_assumption": assumption,
        "blocker": blocker,
        "recommended_inner_pad_to": None,
        "evidence": "UNAVAILABLE",
    }


def _symbolic_alignment(
    sh: tuple[int, ...],
    st: tuple[int, ...],
    eb: int,
    off_i: int,
    ax: int,
    ideal_w: int,
    base_align_cap: int | None,
) -> tuple[int, int, bool]:
    """Preserve arbitrary-precision lengths and addresses on the host."""
    ndim: int = len(sh)
    base_off_b: int = off_i * eb
    outer_row_bytes: list[int] = [
        st[d] * eb for d in range(ndim) if d != ax and sh[d] > 1
    ]
    inner_bytes: int = sh[ax] * eb

    # gcd is the complete set of alignment constraints; only its low bits
    # affect power-of-two accesses, even for symbolic offsets beyond 64 bits.
    alignment: int = math.gcd(base_align_cap or 0, base_off_b, *outer_row_bytes)
    limit: int = min(ideal_w, inner_bytes)
    if limit.bit_length() > 64:
        # Express a synthetic giant vector in larger units without truncating
        # any alignment requirement. Scalar accesses remain the fallback.
        aligned_limit: int = min(limit, alignment & -alignment) if alignment else limit
        scale: int = max(0, aligned_limit.bit_length() - 64)
        chosen: int = (
            eb
            if eb & (eb - 1) or aligned_limit < eb
            else (
                _layout.vector_width(max(1, eb >> scale), aligned_limit >> scale, 0)
                << scale
            )
        )
    else:
        chosen = _layout.vector_width(eb, limit, alignment & _U64_MAX)

    # Only recommend inner-dim padding when padding can actually unblock alignment (not fixed offset/base misalign!)
    pad_to: int | None = None
    align_elems: int = ideal_w // math.gcd(ideal_w, eb)
    base_can_align: bool = (base_off_b % ideal_w) == 0 and (
        base_align_cap is None or (base_align_cap % ideal_w) == 0
    )
    if base_can_align and sh[ax] % align_elems:
        pad_to = ((sh[ax] + align_elems - 1) // align_elems) * align_elems

    # TMA descriptors also require positive outer strides.
    tma_16b_ok: bool = (
        alignment % 16 == 0
        and inner_bytes % 16 == 0
        and all(rb > 0 for rb in outer_row_bytes)
    )

    return chosen, pad_to - sh[ax] if pad_to is not None else 0, tma_16b_ok


def _vector_blocker(
    shape: tuple[int, ...],
    strides: tuple[int, ...],
    axis: int,
    element: int,
    offset: int | None,
    width: int,
    ideal: int,
    base: int | None = None,
) -> str | None:
    if strides[axis] != 1:
        return f"non_unit_stride(axis={axis}, stride={strides[axis]})"
    if offset is None:
        return "alignment_unknown_missing_storage_offset"
    if width >= ideal:
        return None
    inner: int = shape[axis] * element
    if inner < ideal:
        return f"inner_extent_shorter_than_vector({inner}B < {ideal}B)"
    if base is not None and base % ideal:
        return f"storage_base_misaligned({base}B < {ideal}B)"
    origin: int = offset * element
    if origin % ideal:
        return f"storage_offset_misaligned({origin}B % {ideal}B != 0)"
    for d, stride in enumerate(strides):
        if d != axis and shape[d] > 1 and (stride * element) % ideal:
            return f"outer_stride_misaligned({abs(stride) * element}B % {ideal}B != 0)"
    return "sub_vector_width"


def _warp_assumption(
    lanes: int, axis: int, elements: int, sector: int, offset: int | None
) -> str:
    location: str = "unknown(assumed 0 mod sector)" if offset is None else f"{offset}B"
    return (
        f"modeled sector footprint: {lanes}-lane warp mapped consecutively along axis {axis} "
        f"({elements} elem/lane), {sector}B sectors, base_offset={location}"
    )


def max_legal_vector_width(
    shape: Sequence[int] | None,
    strides: Sequence[int] | None,
    elem_bytes: int,
    *,
    storage_offset_elems: int | None = 0,
    storage_base_align_bytes: int | None = None,
    axis: int = -1,
    max_vec_bytes: int = 16,
) -> dict[str, Any]:
    """Derive maximum legal contiguous vector load/store width (bytes) along `axis`.

    Strictly enforces:
      - `cand <= inner_bytes` (never approving an OOB 16B load on a 12B tensor)
      - non-empty tensor, valid `axis`, positive `elem_bytes` and `max_vec_bytes`
      - explicit storage-base alignment assumption (`conditional_on_aligned_storage` when unknown)
      - unknown `storage_offset_elems=None` never treated as aligned `0`
      - strict positive outer strides required for `tma_16b_aligned`
    """
    eb: int = _require_pos_int(elem_bytes, "elem_bytes")
    ideal_w: int = max(eb, _require_pos_int(max_vec_bytes, "max_vec_bytes"))
    if storage_base_align_bytes is not None:
        base_align_cap = _require_pos_int(
            storage_base_align_bytes, "storage_base_align_bytes"
        )
    else:
        base_align_cap = None

    sh: tuple[int, ...] | None = _int_tuple_or_none(shape)
    st: tuple[int, ...] | None = _int_tuple_or_none(strides)
    offset_known: bool = storage_offset_elems is not None
    if sh is None:
        return _unavailable_width(
            ideal_w,
            offset_known,
            "unavailable_shape_metadata",
            "missing_shape_metadata",
        )
    if any(s < 0 for s in sh):
        raise ValueError(f"shape entries must be >= 0, got {sh!r}")
    if not sh or 0 in sh:
        # The scalar tensor has exactly one element; a zero extent suppresses all traffic.
        count: int = 0 if sh else 1
        reason: str = "empty_tensor" if sh else "scalar_tensor"
        return {
            "max_vec_bytes": count * eb,
            "max_vec_elems": count,
            "ideal_vec_bytes": ideal_w,
            "full_vectors_per_row": count,
            "tail_elems": 0,
            "exact_inner_multiple": True,
            "requires_tail_mask": False,
            "tail_strategy": "no_access_empty_tensor" if sh else "none",
            "tma_16b_aligned": False,
            "storage_offset_known": offset_known,
            "alignment_assumption": reason,
            "blocker": reason,
            "recommended_inner_pad_to": None,
            "evidence": "DERIVED",
        }
    ndim: int = len(sh)
    ax: int = _axis(sh, axis, "axis")
    if st is None or len(st) != ndim:
        return _unavailable_width(
            ideal_w,
            offset_known,
            "unavailable_stride_metadata",
            "missing_stride_metadata",
        )

    align_note: str = (
        f"known_storage_base_align_{base_align_cap}B"
        if base_align_cap is not None
        else f"conditional_on_{ideal_w}B_aligned_storage_base"
    )

    if st[ax] != 1:
        return {
            "max_vec_bytes": eb,
            "max_vec_elems": 1,
            "ideal_vec_bytes": ideal_w,
            "full_vectors_per_row": sh[ax],
            "tail_elems": 0,
            "exact_inner_multiple": False,
            "requires_tail_mask": False,
            "tail_strategy": "scalar_strided",
            "tma_16b_aligned": False,
            "storage_offset_known": storage_offset_elems is not None,
            "alignment_assumption": align_note,
            "blocker": _vector_blocker(sh, st, ax, eb, None, eb, ideal_w),
            "recommended_inner_pad_to": None,
            "evidence": "DERIVED",
        }

    off_i: int | None = _int_or_none(storage_offset_elems)
    if off_i is None:
        return _unavailable_width(
            ideal_w,
            False,
            "storage_offset_unknown",
            "alignment_unknown_missing_storage_offset",
        )
    if off_i < 0:
        raise ValueError(f"storage_offset_elems must be >= 0, got {off_i}")

    chosen: int
    padding: int
    tma_16b_ok: bool
    try:
        chosen, padding, tma_16b_ok = _layout.alignment(
            sh, st, eb, off_i, ax, ideal_w, base_align_cap
        )
    except TypeError:
        chosen, padding, tma_16b_ok = _symbolic_alignment(
            sh, st, eb, off_i, ax, ideal_w, base_align_cap
        )
    pad_to: int | None = sh[ax] + padding if padding else None
    vec_elems: int = chosen // eb
    full_vecs: int
    tail_elems: int
    full_vecs, tail_elems = divmod(sh[ax], vec_elems)
    exact_mult: bool = tail_elems == 0

    blocker: str | None = (
        _vector_blocker(sh, st, ax, eb, off_i, chosen, ideal_w, base_align_cap)
        if chosen < ideal_w
        else None
    )

    return {
        "max_vec_bytes": chosen,
        "max_vec_elems": vec_elems,
        "ideal_vec_bytes": ideal_w,
        "full_vectors_per_row": full_vecs,
        "tail_elems": tail_elems,
        "exact_inner_multiple": bool(exact_mult),
        "requires_tail_mask": bool(not exact_mult),
        "tail_strategy": "none" if exact_mult else "narrower_vector_or_scalar_tail",
        "tma_16b_aligned": tma_16b_ok,
        "storage_offset_known": True,
        "alignment_assumption": align_note,
        "blocker": blocker,
        "recommended_inner_pad_to": pad_to,
        "evidence": "DERIVED",
    }


def analyze_warp_coalescing(
    shape: Sequence[int] | None,
    strides: Sequence[int] | None,
    elem_bytes: int,
    *,
    warp_axis: int = -1,
    vector_elems: int = 1,
    base_offset_bytes: int | None = 0,
    warp_size: int = 32,
    sector_bytes: int = 32,
) -> dict[str, Any]:
    """Compute modeled 32-byte L2/DRAM sector footprint & utilization for one warp load/store instruction.

    Uses exact merged byte intervals so broadcast (`stride == 0`) yields exact `unique_bytes`,
    `0 <= sector_utilization_pct <= 100`, `sector_amplification_x >= 1.0`, and explicit `broadcast_reuse_x`.
    Separates full-vector lanes from scalar tail lanes instead of fabricating mixed-width warp instructions.
    """
    eb: int = _require_pos_int(elem_bytes, "elem_bytes")
    ws: int = _require_pos_int(warp_size, "warp_size")
    sb: int = _require_pos_int(sector_bytes, "sector_bytes")
    ve: int = _require_pos_int(vector_elems, "vector_elems")

    sh: tuple[int, ...] | None = _int_tuple_or_none(shape)
    st: tuple[int, ...] | None = _int_tuple_or_none(strides)
    if sh is None or st is None or len(sh) != len(st) or len(sh) == 0:
        return {
            "warp_axis": warp_axis,
            "active_lanes": 0,
            "logical_bytes": 0,
            "unique_bytes": 0,
            "useful_bytes": 0,
            "sectors_touched": 0,
            "ideal_sectors": 0,
            "requested_bytes": 0,
            "sector_utilization_pct": None,
            "sector_amplification_x": None,
            "broadcast_reuse_x": None,
            "evidence": "UNAVAILABLE",
            "assumption": "unavailable_shape_or_stride",
        }
    if any(s < 0 for s in sh):
        raise ValueError(f"shape entries must be >= 0, got {sh!r}")

    ax: int = _axis(sh, warp_axis, "warp_axis")

    if any(s == 0 for s in sh):
        return {
            "warp_axis": ax,
            "lane_stride_elems": st[ax],
            "active_lanes": 0,
            "vector_elems": ve,
            "logical_bytes": 0,
            "unique_bytes": 0,
            "useful_bytes": 0,
            "sectors_touched": 0,
            "ideal_sectors": 0,
            "requested_bytes": 0,
            "sector_utilization_pct": None,
            "sector_amplification_x": None,
            "broadcast_reuse_x": None,
            "evidence": "DERIVED",
            "assumption": "empty_tensor_no_active_lanes",
        }

    off_b: int | None = _int_or_none(base_offset_bytes)
    offset_known: bool = off_b is not None
    eff_base_b: int = off_b if off_b is not None else 0

    dim_len: int = sh[ax]
    lane_stride_elems: int = st[ax]
    if ve > 1 and lane_stride_elems != 1:
        raise ValueError(
            f"vector_elems={ve} > 1 requires unit stride along warp_axis={ax}, got stride={lane_stride_elems}"
        )

    # Full vectors are one uniform instruction; scalar tails issue separately.
    full_vec_lanes: int = min(ws, dim_len // ve)
    tail_elems: int = dim_len - full_vec_lanes * ve if full_vec_lanes < ws else 0
    if ve > 1 and full_vec_lanes > 0:
        # Model the full-width vectorized warp instruction strictly; report tail separately
        active_lanes = full_vec_lanes
        eff_ve = ve
        tail_separate = tail_elems > 0
    else:
        # Scalar warp instruction (or tensor shorter than one vector)
        eff_ve = 1
        active_lanes = min(ws, dim_len)
        tail_separate = False
        tail_elems = 0

    # Unit or nonzero integral strides yield disjoint lane intervals. A
    # broadcast touches one interval. Reverse negative strides so the
    # native scanner always starts at the lowest address.
    span_b: int = eff_ve * eb
    logical_bytes: int = active_lanes * span_b
    unique_bytes: int = logical_bytes if lane_stride_elems else span_b
    step: int = span_b * abs(lane_stride_elems)
    origin: int = (
        eff_base_b - (active_lanes - 1) * step if lane_stride_elems < 0 else eff_base_b
    )
    if step > _U64_MAX:
        # Gaps of a sector or more cannot overlap. Preserve the residue
        # sequence while reducing arbitrarily large tensor strides.
        step = span_b + sb + (step - span_b) % sb
    sectors_touched: int = _layout.sector_count(
        active_lanes, origin % sb, step, span_b, sb
    )
    ideal_sectors: int = (unique_bytes + sb - 1) // sb
    requested_bytes: int = sectors_touched * sb
    util_pct: float = 100.0 * float(unique_bytes) / float(max(1, requested_bytes))
    amp_x: float = float(sectors_touched) / float(ideal_sectors)
    reuse_x: float = float(logical_bytes) / float(max(1, unique_bytes))

    return {
        "warp_axis": ax,
        "lane_stride_elems": lane_stride_elems,
        "active_lanes": active_lanes,
        "vector_elems": eff_ve,
        "tail_elems_requiring_separate_op": tail_elems if tail_separate else 0,
        "logical_bytes": logical_bytes,
        "unique_bytes": unique_bytes,
        "useful_bytes": unique_bytes,
        "sectors_touched": sectors_touched,
        "ideal_sectors": ideal_sectors,
        "requested_bytes": requested_bytes,
        "sector_utilization_pct": round(util_pct, 2),
        "sector_amplification_x": round(amp_x, 2),
        "broadcast_reuse_x": round(reuse_x, 2),
        "has_overlapping_lane_writes_risk": bool(reuse_x > 1.0),
        "base_offset_known": offset_known,
        "evidence": "DERIVED",
        "assumption": _warp_assumption(active_lanes, ax, eff_ve, sb, off_b),
    }
