from __future__ import annotations

import math
from typing import Any

from proofline.evidence._fp_bounds import _validate_positive_int
from proofline.evidence.ptx.budgets import BUDGETS

_INT32_MAX = (1 << 31) - 1
_INT32_MIN = -(1 << 31)

# ---------------------------------------------------------------------------
# Pillar 2: Z3 Symbolic Witnesses (int32 offset, reachable loop wrap, TMA overlap)
# ---------------------------------------------------------------------------


def _try_import_z3() -> Any | None:
    try:
        import z3
        return z3
    except Exception:
        return None


def _signed32(val: int) -> int:
    v = val & 0xFFFFFFFF
    return v - 0x100000000 if v >= 0x80000000 else v


def _z3_check_int32_offset(
    max_dim: int,
    *,
    const_idx: int | None = None,
    const_stride: int | None = None,
    const_add: int = 0,
    shift_bits: int = 0,
    use_z3: bool = True,
    max_idx: int | None = None,
    max_stride: int | None = None,
    min_idx: int | None = None,
    add_range: tuple[int, int] | None = None,
    enforce_dim_bounds: bool = True,
) -> tuple[dict[str, Any] | None, str]:
    """Query whether signed 32-bit `((idx * stride) + add) << shift_bits` disagrees with exact unbounded integer math.

    Fixes MATH-10, MATH-13 & #73 #6:
    - Exact reference uses unbounded Python/Z3 `Int` (never wraps at 64 bits!).
    - Preserves explicit signed literal `const_idx` / `const_stride` (e.g. `-65536 * 65536` or `p * (-1)`) without
      overwriting them with positive dimension assumptions!
    - Supports symbolic `add_range=(lo, hi)` and full `shift_bits`.
    - Evaluates BOTH signed extrema (positive & negative overflow) identically in Z3 and `static_fallback`.
    """
    idx_lo = 0 if min_idx is None else int(min_idx)
    idx_lim = int(max_idx) if max_idx is not None else int(max_dim)
    stride_lim = int(max_stride) if max_stride is not None else int(max_dim)
    if const_idx is None and idx_lim <= idx_lo:
        return None, ("z3" if (use_z3 and _try_import_z3() is not None) else "static_fallback")
    if const_stride is None and stride_lim <= 0:
        return None, ("z3" if (use_z3 and _try_import_z3() is not None) else "static_fallback")
    if const_stride == 0:
        # Multiplying by constant 0 cannot overflow unless const_add / add_range itself overflows
        if add_range is None and _INT32_MIN <= int(const_add) <= _INT32_MAX:
            exact_0 = int(const_add) * (1 << max(0, int(shift_bits)))
            if _INT32_MIN <= exact_0 <= _INT32_MAX:
                return None, ("z3" if (use_z3 and _try_import_z3() is not None) else "static_fallback")
    sh = max(0, int(shift_bits))
    add_c = int(const_add)

    # Validate explicit `const_idx` against dimension bounds unless caller asserts hardcoded literal operands
    if enforce_dim_bounds and const_idx is not None:
        lo_chk = idx_lo if min_idx is not None else -idx_lim
        if not (lo_chk <= const_idx < idx_lim):
            return None, ("z3" if (use_z3 and _try_import_z3() is not None) else "static_fallback")

    z3 = _try_import_z3() if use_z3 else None
    if z3 is not None:
        s = z3.Solver()
        s.set("timeout", BUDGETS["analysis"].z3_timeout_ms)
        idx_i = z3.Int("idx")
        stride_i = z3.Int("stride")
        add_i = z3.Int("add_val")
        if const_idx is not None:
            s.add(idx_i == int(const_idx))
        else:
            s.add(idx_i >= idx_lo, idx_i < idx_lim)
        if const_stride is not None:
            s.add(stride_i == int(const_stride))
        else:
            s.add(stride_i >= 1, stride_i <= stride_lim)
        if add_range is not None:
            s.add(add_i >= int(add_range[0]), add_i <= int(add_range[1]))
        else:
            s.add(add_i == add_c)

        pre_i = idx_i * stride_i + add_i
        exact_i = pre_i * (1 << sh)
        s.add(z3.Or(pre_i > _INT32_MAX, pre_i < _INT32_MIN, exact_i > _INT32_MAX, exact_i < _INT32_MIN))

        res = s.check()
        if res == z3.sat:
            m = s.model()
            iv = int(m[idx_i].as_long())
            sv = int(m[stride_i].as_long())
            av = int(m[add_i].as_long())
            exact_val = (iv * sv + av) * (1 << sh)
            pre_bv = _signed32(iv * sv + av)
            bv_val = 0 if sh >= 32 else _signed32(pre_bv << sh)
            return (
                {
                    "idx": iv,
                    "stride": sv,
                    "const_add": av,
                    "shift_bits": sh,
                    "wrapped_i32": bv_val,
                    "wrapped_offset_i32": bv_val,
                    "exact_offset_int": exact_val,
                    "exact_offset_i64": exact_val,
                    "solver": "z3",
                },
                "z3",
            )
        if res == z3.unknown:
            return None, "z3_unknown"
        return None, "z3"

    # Deterministic pure-Python fallback checking ALL signed extrema (positive & negative overflow parity with Z3!)
    cand_idxs = [int(const_idx)] if const_idx is not None else sorted(set([idx_lo, idx_lim - 1]))
    cand_strides = [int(const_stride)] if const_stride is not None else sorted(set([1, stride_lim]))
    cand_adds = [int(add_range[0]), int(add_range[1])] if add_range is not None else [add_c]
    for iv in reversed(cand_idxs):
        for sv in reversed(cand_strides):
            for av in reversed(cand_adds):
                pre_val = iv * sv + av
                exact_val = pre_val * (1 << sh)
                pre_bv = _signed32(pre_val)
                bv_val = 0 if sh >= 32 else _signed32(pre_bv << sh)
                if pre_val > _INT32_MAX or pre_val < _INT32_MIN or exact_val > _INT32_MAX or exact_val < _INT32_MIN:
                    return (
                        {
                            "idx": iv,
                            "stride": sv,
                            "const_add": av,
                            "shift_bits": sh,
                            "wrapped_i32": bv_val,
                            "wrapped_offset_i32": bv_val,
                            "exact_offset_int": exact_val,
                            "exact_offset_i64": exact_val,
                            "solver": "static_fallback",
                        },
                        "static_fallback",
                    )
    return None, "static_fallback"


def _z3_check_int32_affine_offset(
    pid_lin: dict[int, int],
    pid_const: int,
    axis_limits: dict[int, int],
    *,
    const_stride: int | None = None,
    max_stride: int = 131072,
    use_z3: bool = True,
) -> tuple[dict[str, Any] | None, str]:
    """Exact Z3 + pure-Python check for 32-bit overflow of `(sum_a c_a * pid_a + const) * stride` over real grid axes (#83 #8).

    Every published witness contains concrete reachable `pids = {axis: value}` replayed against the exact formula.
    """
    if not pid_lin:
        return None, ("z3" if (use_z3 and _try_import_z3() is not None) else "static_fallback")
    if const_stride == 0:
        return None, ("z3" if (use_z3 and _try_import_z3() is not None) else "static_fallback")
    for ax in pid_lin:
        if int(axis_limits.get(ax, 0)) <= 0:
            return None, ("z3" if (use_z3 and _try_import_z3() is not None) else "static_fallback")
    if const_stride is None and int(max_stride) <= 0:
        return None, ("z3" if (use_z3 and _try_import_z3() is not None) else "static_fallback")

    def _build_witness(pids: dict[int, int], sv: int, solver_tag: str) -> dict[str, Any] | None:
        if not all(0 <= pids[ax] < int(axis_limits[ax]) for ax in pid_lin):
            return None
        iv = sum(int(pid_lin[ax]) * int(pids[ax]) for ax in pid_lin) + int(pid_const)
        exact_val = iv * sv
        if not (iv > _INT32_MAX or iv < _INT32_MIN or exact_val > _INT32_MAX or exact_val < _INT32_MIN):
            return None
        bv_val = _signed32(_signed32(iv) * _signed32(sv))
        return {
            "idx": iv,
            "pids": {int(k): int(v) for k, v in sorted(pids.items())},
            "stride": sv,
            "const_add": 0,
            "shift_bits": 0,
            "wrapped_i32": bv_val,
            "wrapped_offset_i32": bv_val,
            "exact_offset_int": exact_val,
            "exact_offset_i64": exact_val,
            "solver": solver_tag,
        }

    z3 = _try_import_z3() if use_z3 else None
    if z3 is not None:
        s = z3.Solver()
        s.set("timeout", BUDGETS["analysis"].z3_timeout_ms)
        p_vars: dict[int, Any] = {}
        idx_i: Any = z3.IntVal(int(pid_const))
        for ax in sorted(pid_lin):
            pv = z3.Int(f"pid_{ax}")
            s.add(pv >= 0, pv < int(axis_limits[ax]))
            p_vars[ax] = pv
            idx_i = idx_i + int(pid_lin[ax]) * pv
        stride_i = z3.Int("stride")
        if const_stride is not None:
            s.add(stride_i == int(const_stride))
        else:
            s.add(stride_i >= 1, stride_i <= int(max_stride))
        prod_i = idx_i * stride_i
        s.add(z3.Or(idx_i > _INT32_MAX, idx_i < _INT32_MIN, prod_i > _INT32_MAX, prod_i < _INT32_MIN))
        res = s.check()
        if res == z3.sat:
            m = s.model()
            pids = {ax: int(m[pv].as_long()) for ax, pv in p_vars.items()}
            sv = int(m[stride_i].as_long())
            return _build_witness(pids, sv, "z3"), "z3"
        if res == z3.unknown:
            return None, "z3_unknown"
        return None, "z3"

    # Pure-Python exact extremum check: an affine function on a Cartesian PID box achieves global max/min at its two corners.
    hi_corner = {ax: (int(axis_limits[ax]) - 1 if int(c) > 0 else 0) for ax, c in pid_lin.items()}
    lo_corner = {ax: (0 if int(c) > 0 else int(axis_limits[ax]) - 1) for ax, c in pid_lin.items()}
    cand_strides = [int(const_stride)] if const_stride is not None else [int(max_stride), 1]
    for corner in (hi_corner, lo_corner):
        for sv in cand_strides:
            w = _build_witness(corner, sv, "static_fallback")
            if w is not None:
                return w, "static_fallback"
    return None, "static_fallback"


def _loop_orbit_never_exits_s32(init_v: int, step: int, bound: int, inclusive: bool) -> bool:
    """Exact number-theoretic non-termination check for signed 32-bit `for (i = init; i <(=) bound; i += step)`.

    The loop wraps indefinitely without EVER exiting iff:
    1. It enters (`init <= limit` where `limit = bound` if inclusive else `bound - 1`), and
    2. No integer `x` in the exit window `[limit + 1, INT32_MAX]` satisfies `x ≡ init (mod gcd(step, 2^32))`.
    """
    if step <= 0:
        return False
    limit = bound if inclusive else (bound - 1)
    if limit < init_v or limit > _INT32_MAX:
        return False
    exit_lo = limit + 1
    if exit_lo > _INT32_MAX:
        # Exit interval is empty (e.g. `i <= INT32_MAX`) -> can NEVER exit!
        return True
    g = math.gcd(step, 1 << 32)
    rem = (init_v - exit_lo) % g
    first_exit_hit = exit_lo + rem
    return first_exit_hit > _INT32_MAX


def _validate_loop_wrap_witness(
    i_val: int,
    step: int,
    bound: int,
    init_const: int,
    inclusive: bool,
) -> bool:
    """Shared reachability + signed-32-bit true non-termination validator for Z3 and fallback (MATH-11)."""
    if step <= 0:
        return False
    if i_val < init_const or (i_val - init_const) % step != 0:
        return False
    if inclusive:
        if not (i_val <= bound):
            return False
    else:
        if not (i_val < bound):
            return False
    if not (_INT32_MIN <= i_val <= _INT32_MAX and _INT32_MIN <= bound <= _INT32_MAX):
        return False
    nxt = _signed32(i_val + step)
    if nxt > i_val:
        return False
    return _loop_orbit_never_exits_s32(init_const, step, bound, inclusive)


def _z3_check_loop_nonterm_s32(
    step_const: int | None,
    bound_const: int | None,
    *,
    init_const: int = 0,
    inclusive: bool = False,
    use_z3: bool = True,
) -> tuple[dict[str, Any] | None, str]:
    """Query whether signed 32-bit `for (i = init; i <(=) N; i += step)` genuinely fails to terminate.

    Fixes MATH-11 & MATH-13:
    - Enforces reachability `i = init + k*step`, signed wrap, AND modular orbit non-exit (`gcd(step, 2^32)`):
      e.g. `step=2^30+1, N=2^30+2` wraps once and exits in 5 steps -> returns `None`;
      `step=128, N=2^31-1` wraps and NEVER hits `[2^31-1, 2^31-1]` -> returns witness!
    - Covers identical step domain `[2..4096]` in both Z3 and `static_fallback`.
    """
    init_v = int(init_const)
    if step_const is not None and step_const <= 0:
        return None, ("z3" if (use_z3 and _try_import_z3() is not None) else "static_fallback")
    if step_const == 1 and not inclusive:
        return None, ("z3" if (use_z3 and _try_import_z3() is not None) else "static_fallback")
    if bound_const is not None and bound_const < init_v:
        return None, ("z3" if (use_z3 and _try_import_z3() is not None) else "static_fallback")

    # Fast exact check when BOTH step and bound are known constants:
    if step_const is not None and bound_const is not None:
        if not _loop_orbit_never_exits_s32(init_v, int(step_const), int(bound_const), inclusive):
            return None, ("z3" if (use_z3 and _try_import_z3() is not None) else "static_fallback")

    z3 = _try_import_z3() if use_z3 else None
    if z3 is not None:
        s = z3.Solver()
        s.set("timeout", BUDGETS["analysis"].z3_timeout_ms)
        k_iter = z3.Int("k_iter")
        st_i = z3.Int("step")
        n_i = z3.Int("N")
        s.add(k_iter >= 0)
        if step_const is not None:
            s.add(st_i == int(step_const))
        else:
            # Restrict unknown step search to powers of 2 / divisors in [2..4096] so modular non-exit is exact in linear int!
            pow2_steps = [1 << e for e in range(0 if inclusive else 1, 13)]
            s.add(z3.Or(*[st_i == p2 for p2 in pow2_steps]))
        if bound_const is not None:
            s.add(n_i == int(bound_const))
        else:
            s.add(n_i >= max(init_v + 1, 1), n_i <= _INT32_MAX)

        i_exact = init_v + k_iter * st_i
        s.add(i_exact >= init_v, i_exact <= _INT32_MAX)
        if inclusive:
            s.add(i_exact <= n_i)
        else:
            s.add(i_exact < n_i)
        s.add(i_exact + st_i > _INT32_MAX)

        # Enforce true non-termination: for constant `step_const` with `g = gcd(step, 2^32)`,
        # require NO multiple `init + m*g` lies in `[limit+1, INT32_MAX]`.
        if step_const is not None:
            g = math.gcd(int(step_const), 1 << 32)
            # First hit >= exit_lo = (n_i + 1 if inclusive else n_i) must exceed INT32_MAX:
            # Equivalently, `((_INT32_MAX - init_v) // g) * g + init_v <= limit`!
            last_hit_before_max = init_v + ((_INT32_MAX - init_v) // g) * g
            if inclusive:
                s.add(last_hit_before_max <= n_i)
            else:
                s.add(last_hit_before_max < n_i)
        else:
            # For power-of-2 steps `st_i`, `gcd(st_i, 2^32) == st_i`: no `init + m*st_i` in `[limit+1, INT32_MAX]`
            # iff `i_exact` (the largest `init + k*st_i <= INT32_MAX`) already satisfies `i_exact + st_i > INT32_MAX` AND `i_exact <= limit`!
            # (Already enforced above since `i_exact + st_i > INT32_MAX` guarantees `i_exact` is the LAST residue hit <= INT32_MAX!)
            pass

        res = s.check()
        if res == z3.sat:
            m = s.model()
            sv = int(m[st_i].as_long())
            nv = int(m[n_i].as_long())
            kv = int(m[k_iter].as_long())
            iv = init_v + kv * sv
            nxt = _signed32(iv + sv)
            if _validate_loop_wrap_witness(iv, sv, nv, init_v, inclusive):
                return (
                    {
                        "init": init_v,
                        "i": iv,
                        "step": sv,
                        "N": nv,
                        "inclusive": bool(inclusive),
                        "next_i32": nxt,
                        "next_i_s32": nxt,
                        "solver": "z3",
                    },
                    "z3",
                )
        if res == z3.unknown:
            return None, "z3_unknown"
        return None, "z3"

    # Deterministic pure-Python fallback covering the EXACT same step domain `[4096, 2048, ..., 2, 1]` as Z3!
    nv = int(bound_const) if bound_const is not None else _INT32_MAX
    limit = nv if inclusive else (nv - 1)
    if limit < init_v or limit > _INT32_MAX:
        return None, "static_fallback"

    cand_steps = [int(step_const)] if step_const is not None else [1 << e for e in range(12, -1, -1)]
    for sv in cand_steps:
        if sv <= 0 or (sv == 1 and not inclusive):
            continue
        if not _loop_orbit_never_exits_s32(init_v, sv, nv, inclusive):
            continue
        k_last = (limit - init_v) // sv
        last_i = init_v + k_last * sv
        if _validate_loop_wrap_witness(last_i, sv, nv, init_v, inclusive):
            return (
                {
                    "init": init_v,
                    "i": last_i,
                    "step": sv,
                    "N": nv,
                    "inclusive": bool(inclusive),
                    "next_i32": _signed32(last_i + sv),
                    "next_i_s32": _signed32(last_i + sv),
                    "solver": "static_fallback",
                },
                "static_fallback",
            )
    return None, "static_fallback"


def _z3_check_unaligned_tile_overwrite(
    block_m: int,
    max_dim: int,
    *,
    use_z3: bool = True,
) -> tuple[dict[str, Any] | None, str]:
    """Query whether an unmasked full-width `block_m` row store overflows group boundary `M` when `M % block_m != 0`.

    Fixes MATH-12 & MATH-13:
    - Rejects non-positive `block_m` or `max_dim` with `ValueError`.
    - Preserves `block_m == 1` cleanly (returns `None` because every integer `M` is divisible by 1).
    """
    bm = _validate_positive_int(block_m, "block_m")
    md = _validate_positive_int(max_dim, "max_dim")
    if bm == 1:
        return None, ("z3" if (use_z3 and _try_import_z3() is not None) else "static_fallback")

    z3 = _try_import_z3() if use_z3 else None
    if z3 is not None:
        s = z3.Solver()
        s.set("timeout", BUDGETS["analysis"].z3_timeout_ms)
        m_var = z3.Int("M")
        g_var = z3.Int("group_id")
        tile_var = z3.Int("tile_idx")
        s.add(m_var >= 1, m_var <= md)
        s.add(m_var % bm != 0)
        s.add(g_var == 0)
        s.add(tile_var == m_var / bm)
        # Last tile writes rows [tile_var * bm, (tile_var + 1) * bm); overflows into next group starting at row M
        s.add((tile_var + 1) * bm > m_var)
        res = s.check()
        if res == z3.sat:
            m = s.model()
            mv = int(m[m_var].as_long())
            tv = mv // bm
            return (
                {
                    "M": mv,
                    "BLOCK_M": bm,
                    "group0_last_tile_end_row": (tv + 1) * bm,
                    "group1_start_row": mv,
                    "overwritten_rows": (tv + 1) * bm - mv,
                    "n_overlap_rows": (tv + 1) * bm - mv,
                    "solver": "z3",
                    "assumes_packed_groups": True,
                },
                "z3",
            )
        if res == z3.unknown:
            return None, "z3_unknown"
        return None, "z3"

    # Deterministic pure-Python fallback: pick M = 1 (or bm + 1 <= md)
    mv = (bm + 1) if (bm + 1 <= md) else 1
    if mv % bm != 0:
        tv = mv // bm
        return (
            {
                "M": mv,
                "BLOCK_M": bm,
                "group0_last_tile_end_row": (tv + 1) * bm,
                "group1_start_row": mv,
                "overwritten_rows": (tv + 1) * bm - mv,
                "n_overlap_rows": (tv + 1) * bm - mv,
                "solver": "static_fallback",
                "assumes_packed_groups": True,
            },
            "static_fallback",
        )
    return None, "static_fallback"
