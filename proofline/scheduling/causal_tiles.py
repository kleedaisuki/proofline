"""Exact counting algebra for masked, packed and split attention tiles."""

from __future__ import annotations

import math
from typing import Any

from proofline._native import nongemm
from proofline._utils import ceil_div as _ceil_div
from proofline.scheduling.non_gemm_common import (
    _safe_float,
)


def _floor_sum(n: int, m: int, a: int, b: int) -> int:
    """Exact O(log(max(m, a))) integer sum_{i=0}^{n-1} floor((a * i + b) / m) for n >= 0, m > 0, a >= 0, b >= 0."""
    ans: int = 0
    while n > 0:
        if a >= m:
            ans += (n - 1) * n * (a // m) // 2
            a %= m
        if b >= m:
            ans += n * (b // m)
            b %= m
        y_max: int = a * n + b
        if y_max < m:
            break
        n = y_max // m
        b = y_max % m
        m, a = a, m
    return ans


def _exact_causal_active_pairs(q_len: int, kv_len: int, causal: bool) -> tuple[int, float]:
    """O(1) exact suffix-aligned causal active pair count and row-level max/mean imbalance.

    Query row `i in [0, q_len-1]` attends to `clip(kv_len - q_len + i + 1, 0, kv_len)` keys.
    """
    if not causal:
        return q_len * kv_len, 1.0
    m: int = min(q_len, kv_len)
    total: int = m * (2 * kv_len - m + 1) // 2
    mean_row: float = _safe_float(total, "causal_total_pairs") / _safe_float(q_len, "q_len")
    imbalance: float = _safe_float(kv_len, "kv_len") / mean_row if mean_row > 0.0 else 1.0
    return total, imbalance


def _causal_qblock_kv_tile_exact(j: int, q_len: int, kv_len: int, br: int, bc: int, causal: bool) -> int:
    """Exact KV-tile count for query block `j`."""
    if not causal:
        return _ceil_div(kv_len, bc)
    row_end: int = min((j + 1) * br, q_len)
    max_keys: int = max(0, min(kv_len, kv_len - q_len + row_end))
    return _ceil_div(max_keys, bc) if max_keys > 0 else 0


def _causal_qblock_kv_counts(
    q_len: int,
    kv_len: int,
    br: int,
    bc: int,
    causal: bool,
    split_kv: int = 1,
) -> dict[str, Any]:
    """Exact O(log(max(Br, Bc)) + min(n_int_pairs, Bc / gcd(Br, Bc))) per-Q-block causal KV-tile and split-KV shard statistics."""
    q_blocks: int = _ceil_div(q_len, br)
    n_kv_max: int = _ceil_div(kv_len, bc)

    if not causal:
        total_tiles: int = q_blocks * n_kv_max
        active_q_blocks: int = q_blocks
        shards_per_qblk: int = min(n_kv_max, split_kv)
        total_active_shards: int = q_blocks * shards_per_qblk
        max_shard_tiles: int = _ceil_div(n_kv_max, split_kv)
        # Internal online-softmax rescales across all shards of each query row: max(0, n_kv_max - split_kv)
        internal_rescale_rows: int = q_len * max(0, n_kv_max - split_kv)
        valid_kv_positions_per_group: int = q_blocks * kv_len
        last_rows_nc: int = q_len - (q_blocks - 1) * br
        max_blk_rows: int = br if q_blocks >= 2 else last_rows_nc
        mean_shard_nc: float = float(total_tiles) / float(max(1, total_active_shards))
        shard_imb_nc: float = max(1.0, float(max_shard_tiles) / max(mean_shard_nc, 1e-12))
        return {
            "q_blocks": q_blocks,
            "active_q_blocks": active_q_blocks,
            "active_q_rows_covered": q_len,
            "total_tiles": total_tiles,
            "valid_kv_positions_per_group": valid_kv_positions_per_group,
            "max_tiles_qblk": n_kv_max,
            "total_active_shards": total_active_shards,
            "max_shard_tiles": max_shard_tiles,
            "internal_rescale_rows": internal_rescale_rows,
            "static_imbalance_active": 1.0,
            "shard_imbalance_active": shard_imb_nc,
            "zigzag_imbalance_active": 1.0,
            "zigzag_num_tasks": q_blocks,
            "zigzag_max_task_tiles": n_kv_max,
            "zigzag_task_hist": {(n_kv_max, 1): q_blocks},
            "merge_active_rows_shards": q_len * shards_per_qblk if split_kv > 1 else 0,
            "max_merge_row_shards": max_blk_rows * shards_per_qblk if split_kv > 1 else 0,
        }

    # Exact decomposition:
    # Interior full blocks: j in [0, q_blocks - 2] each have `br` rows and `k_lin(j) = kv_len - q_len + (j + 1) * br < kv_len`.
    # Last block: j = q_blocks - 1 has `last_rows = q_len - (q_blocks - 1) * br` rows and `max_keys = kv_len` (`n_last = n_kv_max`).
    n_int: int = q_blocks - 1
    diff: int = q_len - kv_len
    # First interior block with k_lin(j) >= 1 is j_pos where (j + 1) * br > diff  =>  j >= diff // br
    j_pos: int = max(0, diff // br) if diff >= 0 else 0
    j_pos = min(j_pos, n_int)
    cnt_int_active: int = n_int - j_pos

    if cnt_int_active > 0:
        # For i in [0, cnt_int_active - 1], j = j_pos + i, k_lin(j) = (j_pos + 1) * br - diff + br * i >= 1
        b0: int = (j_pos + 1) * br - diff + (bc - 1)
        sum_int_tiles: int = _floor_sum(cnt_int_active, bc, br, b0)
    else:
        sum_int_tiles = 0

    last_rows: int = q_len - n_int * br
    n_last: int = n_kv_max
    total_tiles = sum_int_tiles + n_last
    active_q_blocks = cnt_int_active + 1  # Last block always has max_keys = kv_len >= 1

    # Exact in-bounds KV positions read across active Q-blocks (clamping final tail tile to kv_len; never counting OOB keys!)
    tail_oob: int = n_kv_max * bc - kv_len
    if tail_oob > 0:
        thresh_full: int = (n_kv_max - 1) * bc
        raw_j_full: int = (diff + thresh_full) // br if (diff + thresh_full) >= 0 else 0
        j_full: int = max(j_pos, min(n_int, raw_j_full))
        cnt_full_qblks: int = (n_int - j_full) + 1
        valid_kv_positions_per_group = total_tiles * bc - cnt_full_qblks * tail_oob
    else:
        valid_kv_positions_per_group = total_tiles * bc

    # Exact split-KV shard counts and per-shard internal rescales over active interior blocks:
    # A block j has n_j >= split_kv iff k_lin(j) > (split_kv - 1) * bc.
    # For j in [j_pos, j_ge - 1]: n_j < split_kv  =>  active_shards = n_j, internal_rescales = 0
    # For j in [j_ge, n_int - 1]: n_j >= split_kv =>  active_shards = split_kv, internal_rescales = n_j - split_kv
    if split_kv <= 1:
        total_active_shards = active_q_blocks
        int_rescales_tiles: int = sum_int_tiles - cnt_int_active
        last_rescales_tiles: int = max(0, n_last - 1)
        internal_rescale_rows = br * int_rescales_tiles + last_rows * last_rescales_tiles
        merge_active_rows_shards: int = 0
        max_merge_row_shards: int = 0
    else:
        thresh_keys: int = (split_kv - 1) * bc
        # k_lin(j) > thresh_keys  <=>  (j + 1) * br > diff + thresh_keys  <=>  j >= (diff + thresh_keys) // br
        raw_j_ge: int = (diff + thresh_keys) // br if (diff + thresh_keys) >= 0 else 0
        j_ge: int = max(j_pos, min(n_int, raw_j_ge))
        cnt_lt: int = j_ge - j_pos
        cnt_ge: int = n_int - j_ge

        if cnt_lt > 0:
            b_lt: int = (j_pos + 1) * br - diff + (bc - 1)
            sum_lt_tiles: int = _floor_sum(cnt_lt, bc, br, b_lt)
        else:
            sum_lt_tiles = 0
        sum_ge_tiles: int = sum_int_tiles - sum_lt_tiles

        int_active_shards: int = sum_lt_tiles + cnt_ge * split_kv
        last_active_shards: int = min(n_last, split_kv)
        total_active_shards = int_active_shards + last_active_shards

        int_rescales_tiles = sum_ge_tiles - cnt_ge * split_kv
        last_rescales_tiles = max(0, n_last - split_kv)
        internal_rescale_rows = br * int_rescales_tiles + last_rows * last_rescales_tiles
        merge_active_rows_shards = br * int_active_shards + last_rows * last_active_shards
        # O(1) exact longest single merge CTA workload: monotonic across interior full blocks, compare last interior vs final tail block!
        last_merge_work: int = last_rows * last_active_shards
        prev_merge_work: int = 0
        if q_blocks >= 2 and cnt_int_active >= 1:
            prev_tiles: int = _causal_qblock_kv_tile_exact(q_blocks - 2, q_len, kv_len, br, bc, True)
            prev_merge_work = br * min(prev_tiles, split_kv)
        max_merge_row_shards = max(last_merge_work, prev_merge_work)

    active_q_rows_covered: int = cnt_int_active * br + last_rows

    max_tiles: int = n_last
    max_shard_tiles = _ceil_div(max_tiles, split_kv)

    # Active-block imbalance (never inflating imbalance with completely masked empty Q-blocks!)
    mean_active: float = float(total_tiles) / float(max(1, active_q_blocks))
    static_imb: float = max(1.0, float(max_tiles) / max(mean_active, 1e-12))
    mean_shard: float = float(total_tiles) / float(max(1, total_active_shards))
    shard_imb: float = max(1.0, float(max_shard_tiles) / max(mean_shard, 1e-12))

    # Reverse / zig-zag pairing across the `active_q_blocks` non-empty blocks (j_pos .. q_blocks - 1):
    # Pair offset k with (active_q_blocks - 1 - k). If odd, middle block is a real singleton task (NOT doubled!).
    # Also build the exact O(bc / gcd(br, bc)) paired-task histogram `(tiles, n_qblks) -> count` so
    # parallelism, wave efficiency, and pigeonhole lower bounds ALL use the exact same paired task unit!
    zigzag_task_hist: dict[tuple[int, int], int] = {}
    if active_q_blocks >= 2:
        n_pairs: int = active_q_blocks // 2
        has_mid: bool = (active_q_blocks % 2) == 1
        num_tasks: int = n_pairs + (1 if has_mid else 0)
        mean_task: float = float(total_tiles) / float(num_tasks)
        t_first: int = _causal_qblock_kv_tile_exact(j_pos, q_len, kv_len, br, bc, True)
        t_pair0: int = t_first + n_last
        max_task: int = t_pair0
        zigzag_task_hist[(t_pair0, 2)] = zigzag_task_hist.get((t_pair0, 2), 0) + 1
        m_int_pairs: int = n_pairs - 1
        if m_int_pairs > 0:
            period: int = bc // math.gcd(br, bc)
            q_rep, r_rep = divmod(m_int_pairs, period)
            for r in range(min(m_int_pairs, period)):
                k: int = 1 + r
                cnt: int = q_rep + (1 if r < r_rep else 0)
                t_lo: int = _causal_qblock_kv_tile_exact(j_pos + k, q_len, kv_len, br, bc, True)
                t_hi: int = _causal_qblock_kv_tile_exact(q_blocks - 1 - k, q_len, kv_len, br, bc, True)
                t_sum: int = t_lo + t_hi
                zigzag_task_hist[(t_sum, 2)] = zigzag_task_hist.get((t_sum, 2), 0) + cnt
                if t_sum > max_task:
                    max_task = t_sum
        if has_mid:
            t_mid: int = _causal_qblock_kv_tile_exact(j_pos + n_pairs, q_len, kv_len, br, bc, True)
            zigzag_task_hist[(t_mid, 1)] = zigzag_task_hist.get((t_mid, 1), 0) + 1
            if t_mid > max_task:
                max_task = t_mid
        zigzag_imb: float = max(1.0, float(max_task) / max(mean_task, 1e-12))
    else:
        num_tasks = 1
        max_task = n_last
        zigzag_task_hist[(n_last, 1)] = 1
        zigzag_imb = 1.0

    return {
        "q_blocks": q_blocks,
        "active_q_blocks": active_q_blocks,
        "active_q_rows_covered": active_q_rows_covered,
        "total_tiles": total_tiles,
        "valid_kv_positions_per_group": valid_kv_positions_per_group,
        "max_tiles_qblk": max_tiles,
        "total_active_shards": total_active_shards,
        "max_shard_tiles": max_shard_tiles,
        "internal_rescale_rows": internal_rescale_rows,
        "static_imbalance_active": static_imb,
        "shard_imbalance_active": shard_imb,
        "zigzag_imbalance_active": zigzag_imb,
        "zigzag_num_tasks": num_tasks,
        "zigzag_max_task_tiles": max_task,
        "zigzag_task_hist": zigzag_task_hist,
        "merge_active_rows_shards": merge_active_rows_shards,
        "max_merge_row_shards": max_merge_row_shards,
    }


def _stage1_paired_pigeonhole_work_floor(
    task_hist: dict[tuple[int, int], int],
    br: int,
    bc: int,
    group_mult: int,
    n_sm: int,
) -> tuple[int, int]:
    """Exact multi-wave indivisible-task pigeonhole lower bound for paired zig-zag persistent CTAs."""
    if not task_hist or group_mult <= 0 or n_sm <= 0:
        return 0, 0
    mma_buckets: dict[int, int] = {}
    sfu_buckets: dict[int, int] = {}
    for (t_tiles, n_blks), cnt in task_hist.items():
        if cnt <= 0 or t_tiles <= 0:
            continue
        mma_buckets[t_tiles] = mma_buckets.get(t_tiles, 0) + cnt
        sfu_ops: int = t_tiles * br * bc + max(0, t_tiles - n_blks) * br
        sfu_buckets[sfu_ops] = sfu_buckets.get(sfu_ops, 0) + cnt

    best_mma: int = 0
    cum: int = 0
    for t_val in sorted(mma_buckets, reverse=True):
        cum += group_mult * mma_buckets[t_val]
        cand: int = _ceil_div(cum, n_sm) * t_val
        if cand > best_mma:
            best_mma = cand

    best_sfu: int = 0
    cum = 0
    for s_val in sorted(sfu_buckets, reverse=True):
        cum += group_mult * sfu_buckets[s_val]
        cand = _ceil_div(cum, n_sm) * s_val
        if cand > best_sfu:
            best_sfu = cand
    return best_mma, best_sfu


def _stage1_pigeonhole_work_floor(
    q_len: int,
    kv_len: int,
    br: int,
    bc: int,
    causal: bool,
    split_kv: int,
    group_mult: int,
    n_sm: int,
) -> tuple[int, int]:
    """Exact multi-wave indivisible-CTA pigeonhole lower bound for Attention Stage 1.

    Evaluates `max_{t in [1..max_t]} ceil(#{CTAs with tiles >= t} / n_sm) * work(t)` with ZERO skipped
    thresholds: O(1) for non-causal (at most 2 shard sizes), and exact monotonic branch-and-bound over
    `[1, max_t]` for causal using exact O(log(max(Br, Bc))) `_floor_sum` counts (`waves_ge(t)` is non-increasing while
    `work(t)` is strictly increasing, so `waves_ge(lo) * work(hi)` is an exact sound upper bound on `[lo, hi]`).
    Returns `(min_mma_tiles_per_sm, min_sfu_ops_per_sm)` across all SM waves.
    """
    q_blocks: int = _ceil_div(q_len, br)
    n_kv_max: int = _ceil_div(kv_len, bc)
    max_t: int = _ceil_div(n_kv_max, split_kv)
    if max_t <= 0 or group_mult <= 0 or n_sm <= 0:
        return 0, 0

    n_int: int = q_blocks - 1
    diff: int = q_len - kv_len
    j_pos: int = min(n_int, max(0, diff // br) if diff >= 0 else 0)

    def _sfu_for(t: int) -> int:
        return t * br * bc + max(0, t - 1) * br

    def _waves_ge(t: int) -> int:
        lo_tiles: int = (t - 1) * split_kv
        if not causal:
            per_blk: int = 0 if n_kv_max <= lo_tiles else min(split_kv, n_kv_max - lo_tiles)
            shards_ge: int = q_blocks * per_blk
        else:
            hi_tiles: int = t * split_kv
            lo_thresh: int = lo_tiles * bc
            raw_j1: int = (diff + lo_thresh) // br if (diff + lo_thresh) >= 0 else 0
            j1: int = max(j_pos, min(n_int, raw_j1))
            hi_thresh: int = (hi_tiles - 1) * bc
            raw_j2: int = (diff + hi_thresh) // br if (diff + hi_thresh) >= 0 else 0
            j2: int = max(j1, min(n_int, raw_j2))

            cnt_mid: int = j2 - j1
            if cnt_mid > 0:
                b_mid: int = (j1 + 1) * br - diff + (bc - 1)
                mid_tiles: int = _floor_sum(cnt_mid, bc, br, b_mid)
                mid_shards: int = mid_tiles - cnt_mid * lo_tiles
            else:
                mid_shards = 0
            full_shards: int = (n_int - j2) * split_kv
            last_shards: int = min(split_kv, max(0, n_kv_max - lo_tiles))
            shards_ge = mid_shards + full_shards + last_shards
        if shards_ge <= 0:
            return 0
        return _ceil_div(group_mult * shards_ge, n_sm)

    best_mma_tiles: int = max_t
    best_sfu_ops: int = _sfu_for(max_t)

    def _eval_point(t: int, w: int | None = None) -> int:
        nonlocal best_mma_tiles, best_sfu_ops
        wt: int = _waves_ge(t) if w is None else w
        if wt > 0:
            cand_mma: int = wt * t
            cand_sfu: int = wt * _sfu_for(t)
            if cand_mma > best_mma_tiles:
                best_mma_tiles = cand_mma
            if cand_sfu > best_sfu_ops:
                best_sfu_ops = cand_sfu
        return wt

    if not causal:
        for t in [max_t] if max_t == 1 else [max_t, max_t - 1]:
            _eval_point(t)
        return best_mma_tiles, best_sfu_ops

    # Threshold inversion in native code costs O(number of K tiles), independent
    # of the query length. Wider products use the exact arbitrary-integer solver.
    if n_kv_max <= 4096 and max(q_len, kv_len, br, bc, split_kv, group_mult, n_sm).bit_length() <= 64:
        bound: tuple[int, int] | None = nongemm.causal_floor(
            q_len, kv_len, br, bc, split_kv, group_mult, n_sm
        )
        if bound is not None:
            return bound

    if max_t <= 2048:
        for t in range(1, max_t + 1):
            _eval_point(t)
        return best_mma_tiles, best_sfu_ops

    # Exact O(step_p * step_n) periodic-quadratic closed-form solver over the unclamped interior [t_L, t_R]
    # (zero skipped thresholds AND zero O(sqrt(N)) branch-and-bound blowup even at q_len=2**105; kills R11 P1-01!).
    _eval_point(1)
    _eval_point(max_t)
    t_L: int = 1 if diff >= 0 else max(1, 1 + _ceil_div(-diff, split_kv * bc))
    t_R: int = min(max_t - 1, ((n_int + 1) * br - 1 - diff + bc) // (split_kv * bc))

    # Region A: constant full-shards prefix (diff < 0 and j1 == j2 == 0) + narrow transition into [t_L, t_R]
    if t_L > 1:
        t_const_end: int = min(t_L - 1, max_t - 1, (-diff - 1 + bc) // (split_kv * bc))
        if t_const_end >= 1:
            _eval_point(t_const_end)
        for t_tr in range(max(1, t_const_end + 1), min(t_L, max_t + 1)):
            _eval_point(t_tr)

    # Region C: tail beyond t_R up to max_t (at most 1-2 transition points + constant last_shards)
    t_tail_start: int = max(1, t_R + 1)
    if t_tail_start <= max_t:
        if max_t - t_tail_start <= 8:
            for t_tr in range(t_tail_start, max_t + 1):
                _eval_point(t_tr)
        else:
            t_j1_end: int = min(max_t - 1, 1 + _ceil_div(max(0, n_int * br - diff), split_kv * bc))
            for t_tr in range(t_tail_start, min(max_t + 1, t_j1_end + 2)):
                _eval_point(t_tr)
            _eval_point(max_t - 1)
            _eval_point(max_t)

    # Region B: exact periodic-linear interior [t_L, t_R] where j_pos <= raw_j1 <= raw_j2 <= n_int and last_shards == split_kv
    if t_L <= t_R:
        step_p: int = br // math.gcd(br, split_kv * bc)
        delta_j: int = (step_p * split_kv * bc) // br
        d_shards: int = delta_j * split_kv
        step_n: int = n_sm // math.gcd(n_sm, group_mult * d_shards)
        step_full: int = step_p * step_n
        w_slope: int = (group_mult * d_shards * step_n) // n_sm

        if step_full <= 65536 and w_slope > 0:
            s_a: int = br * bc + br
            n_residues: int = min(step_full, t_R - t_L + 1)
            for off in range(n_residues):
                t0: int = t_L + off
                k_max: int = (t_R - t0) // step_full
                w0: int = _eval_point(t0)
                if k_max <= 0:
                    continue
                _eval_point(t0 + k_max * step_full)
                # Exact concave quadratic optimum for MMA: (w0 - w_slope * k) * (t0 + step_full * k)
                k_mma: int = (w0 * step_full - w_slope * t0) // (2 * w_slope * step_full)
                for kc in (k_mma, k_mma + 1):
                    if 0 < kc < k_max:
                        _eval_point(t0 + kc * step_full)
                # Exact concave quadratic optimum for SFU: (w0 - w_slope * k) * (s_a * (t0 + step_full * k) - br)
                c0: int = s_a * t0 - br
                c1: int = s_a * step_full
                k_sfu: int = (w0 * c1 - w_slope * c0) // (2 * w_slope * c1)
                for kc in (k_sfu, k_sfu + 1):
                    if 0 < kc < k_max:
                        _eval_point(t0 + kc * step_full)
        else:
            w_int_lo: int = _eval_point(t_L)
            w_int_hi: int = _eval_point(t_R)
            if w_int_lo - w_int_hi <= 65536:
                cur_lo: int = t_L
                cur_w: int = w_int_lo
                while cur_lo <= t_R and cur_w >= w_int_hi:
                    lo_b, hi_b = cur_lo, t_R
                    while lo_b < hi_b:
                        mid_b: int = (lo_b + hi_b + 1) // 2
                        if _waves_ge(mid_b) >= cur_w:
                            lo_b: int = mid_b
                        else:
                            hi_b: int = mid_b - 1
                    _eval_point(lo_b, cur_w)
                    cur_lo = lo_b + 1
                    if cur_lo <= t_R:
                        cur_w = _waves_ge(cur_lo)
            else:
                raise ValueError(
                    f"Exact causal pigeonhole search requires bounded periodic stride (got step_full={step_full}, "
                    f"n_sm={n_sm}, max_t={max_t})"
                )

    return best_mma_tiles, best_sfu_ops


def _stage2_pigeonhole_merge_floor(
    q_len: int,
    kv_len: int,
    br: int,
    bc: int,
    causal: bool,
    split_kv: int,
    head_mult: int,
    n_sm: int,
) -> int:
    """Exact multi-wave indivisible-CTA pigeonhole lower bound for Split-KV Stage 2 merge CTAs.

    Evaluates `max_w ceil(#{merge CTAs with row_shards >= w} / n_sm) * w` over all <= split_kv + 1
    distinct Q-block merge workload levels in O(split_kv) (<= 33 levels, independent of seq_len).
    """
    if split_kv <= 1 or head_mult <= 0 or n_sm <= 0:
        return 0
    q_blocks: int = _ceil_div(q_len, br)
    n_kv_max: int = _ceil_div(kv_len, bc)
    n_int: int = q_blocks - 1
    last_rows: int = q_len - n_int * br
    last_shards: int = min(n_kv_max, split_kv)
    w_last: int = last_rows * last_shards

    diff: int = q_len - kv_len
    j_pos: int = min(n_int, max(0, diff // br) if diff >= 0 else 0)

    levels: set[int] = {br * s for s in range(1, min(n_kv_max, split_kv) + 1)}
    if w_last > 0:
        levels.add(w_last)

    best_work: int = w_last
    for w in levels:
        s_req: int = _ceil_div(w, br)
        if s_req > split_kv or n_int <= 0:
            cnt_int_ge: int = 0
        elif not causal:
            cnt_int_ge = n_int if n_kv_max >= s_req else 0
        else:
            thresh_k: int = (s_req - 1) * bc
            raw_j: int = (diff + thresh_k) // br if (diff + thresh_k) >= 0 else 0
            j_ge: int = max(j_pos, min(n_int, raw_j))
            cnt_int_ge = n_int - j_ge
        blks_ge: int = cnt_int_ge + (1 if w_last >= w else 0)
        if blks_ge <= 0:
            continue
        ctas_ge: int = head_mult * blks_ge
        cand: int = _ceil_div(ctas_ge, n_sm) * w
        if cand > best_work:
            best_work = cand
    return best_work
