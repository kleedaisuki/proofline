"""Persistent register, persistent shared and streaming reduction schedules."""

from __future__ import annotations

import math
from typing import Any

from proofline._native import nongemm, occupancy
from proofline._utils import ceil_div as _ceil_div
from proofline.hardware.arch_specs import (
    ArchCapability,
    _occupancy_limits,
    get_arch_capability,
)
from proofline.hardware.devices import (
    GPU,
    _dtype_key,
    dtype_bytes,
)
from proofline.scheduling.defaults import INHERIT, Default, ScheduleDefaults
from proofline.scheduling.layout_analyzer import (
    max_legal_vector_width,
)
from proofline.scheduling.non_gemm_common import (
    _admit,
    _assert_finite_json,
    _cached_plan,
    _require_str,
    _safe_float,
    _sm_load_balance_eff,
    _strip_private,
    _validate_device_numbers,
)
from proofline.scheduling.nongemm_policy import (
    Reduction,
    RowOperation,
    resolve_policy,
    resolve_row_operation,
)
from proofline.scheduling.nongemm_policy import row_operations as row_operations


def _persistent_reg_elems_per_thread(h_chunk: int, threads: int, vec_elems: int) -> tuple[int, int]:
    """Compute exact vectorized resident elements/thread and effective vector width for `persistent_register`."""
    raw_per_thr: int = _ceil_div(h_chunk, threads)
    # Only promote contiguous vector load width `v` when `raw_per_thr` is a multiple of `v` and `h_chunk % v == 0`,
    # guaranteeing exact register residency without inflating registers above capacity_limits!
    eff_vec: int = 1
    v: int = vec_elems
    while v > 1:
        if (raw_per_thr % v == 0) and (h_chunk % v == 0):
            eff_vec = v
            break
        v //= 2
    elems_per_thr: int = _ceil_div(h_chunk, threads * eff_vec) * eff_vec
    return elems_per_thr, eff_vec


def _vec_width_candidates(max_vec_elems: int) -> list[int]:
    """Return legal descending vector-element widths from `max_vec_elems` down to scalar 1."""
    out: list[int] = []
    if max_vec_elems > 1:
        out.append(max_vec_elems)
    v: int = 1 << (max(1, max_vec_elems).bit_length() - 1)
    while v >= 1:
        if v <= max_vec_elems and v not in out:
            out.append(v)
        v //= 2
    if 1 not in out:
        out.append(1)
    return out


def _compute_occupancy_verified_capacity_limits(
    limits: occupancy.Limits,
    warp_size: int,
    thread_opts: list[int],
    max_regs_eff: int,
    b_elem: float,
    policy: Reduction,
) -> tuple[int, int]:
    """Invert the same hardware admission function used in the tile loop."""
    max_registers: int = 0
    max_shared: int = 0
    threads: int
    for threads in thread_opts:
        scratch: int = (threads // warp_size) * 8
        regs, shared = nongemm.capacity(
            limits,
            threads,
            max_regs_eff,
            policy.register_reserve,
            policy.shared_reserve + 1,
            scratch,
            b_elem,
        )
        max_registers = max(max_registers, regs)
        max_shared = max(max_shared, shared)
    return max_registers, max_shared


def solve_fused_reduction_schedule(
    *,
    num_rows: int | Default = INHERIT,
    hidden_dim: int | Default = INHERIT,
    op_kind: str | Default = INHERIT,
    policy: str | Default = INHERIT,
    dtype: Any = None,
    device: GPU | str | None = None,
    top_k: int | Default = INHERIT,
    max_regs_per_thread: int | Default = INHERIT,
    target_name: str | None = None,
) -> dict[str, Any]:
    """Solve persistent-register vs persistent-SMEM vs looped vs split-row schedules with sound data dependencies."""
    defaults: ScheduleDefaults = ScheduleDefaults()
    if op_kind is INHERIT:
        op_kind = defaults.values["op"]
    n_rows: int = defaults.count("rows", num_rows, "num_rows")
    h_dim: int = defaults.count("hidden", hidden_dim, "hidden_dim")
    kind: str
    operation: RowOperation
    kind, operation = resolve_row_operation(op_kind)
    if operation.pattern == "paired_residual" and h_dim % 2:
        raise ValueError(
            f"{kind} requires an even hidden_dim for adjacent RoPE rotation pairs (2i, 2i+1), got {h_dim}"
        )
    top_k_i: int = defaults.count("top_k", top_k)
    max_regs_i: int = defaults.count("max_regs", max_regs_per_thread, "max_regs_per_thread")
    tgt_str: str = (
        _require_str(target_name, "target_name")
        if target_name is not None
        else f"{kind}({n_rows}x{h_dim})"
    )

    dev: GPU = defaults.device(device)
    dk: str = _dtype_key(defaults.dtype(dtype))
    b_elem: float = _safe_float(dtype_bytes(dk), "b_elem")
    if b_elem < 1.0:
        raise ValueError(f"Sub-byte packed reduction dtype ({dk}) is not supported directly.")
    _validate_device_numbers(dev, dk)
    return _solve_fused_reduction_schedule_impl(
        resolve_policy(defaults.policy("reduction", policy), Reduction),
        operation,
        n_rows,
        h_dim,
        kind,
        dk,
        dev,
        top_k_i,
        max_regs_i,
        tgt_str,
    )


@_cached_plan
def _solve_fused_reduction_schedule_impl(
    policy: Reduction,
    operation: RowOperation,
    n_rows: int,
    h_dim: int,
    kind: str,
    dk: str,
    dev: GPU,
    top_k_i: int,
    max_regs_i: int,
    tgt_str: str,
) -> dict[str, Any]:
    cap: ArchCapability = get_arch_capability(dev)
    limits: occupancy.Limits = _occupancy_limits(dev)
    b_elem: float = _safe_float(dtype_bytes(dk), "b_elem")
    b_elem_i: int = int(round(b_elem))
    n_sm, _f_tc, f_fp32, f_sfu, bw, tau_g_s, l2_b = _validate_device_numbers(dev, dk)

    vec_info: dict[str, Any] = max_legal_vector_width(
        shape=(n_rows, h_dim),
        strides=(h_dim, 1),
        elem_bytes=b_elem_i,
    )
    base_vec_bytes: int = int(vec_info.get("max_vec_bytes") or b_elem_i)
    base_vec_elems: int = max(1, base_vec_bytes // b_elem_i)

    # Row execution contracts determine which intermediates cross a launch
    # boundary. Pricing and parameter-vector counts belong to the catalog.
    is_scalar_out: bool = operation.pattern == "scalar_loss"
    paired: bool = operation.pattern == "paired_residual"
    exponential: bool = operation.pattern == "exponential"
    re_read_bytes: float = _safe_float(h_dim, "h_dim") * b_elem
    row_read_1pass: float = re_read_bytes * (2 if paired else 1)
    row_write: float = row_read_1pass
    if is_scalar_out:
        row_read_1pass += 8.0  # one int64 target
        row_write = 4.0  # one FP32 loss
    shared_param_bytes: float = operation.parameter_vectors * re_read_bytes
    alu_per_elem: float = operation.alu_per_element
    sfu_1pass_per_row: float = (
        float(h_dim) if exponential else (float(h_dim) + 1.0 if is_scalar_out else 1.0)
    )
    sfu_2pass_per_row: float = (2 if exponential else 1) * sfu_1pass_per_row
    unfused_saved_bytes: float = (
        operation.saved_vectors * _safe_float(n_rows * h_dim, "row_elements") * b_elem
    )

    q_1pass_total: float = (
        _safe_float(n_rows, "n_rows") * (row_read_1pass + row_write) + shared_param_bytes
    )
    w_alu_total: float = _safe_float(n_rows * h_dim, "tot_elems") * alu_per_elem
    w_sfu_1pass_total: float = _safe_float(n_rows, "n_rows") * sfu_1pass_per_row
    w_sfu_2pass_total: float = _safe_float(n_rows, "n_rows") * sfu_2pass_per_row

    max_regs_eff: int = min(max_regs_i, cap.max_regs_per_thread_hw)
    machine: nongemm.Machine = nongemm.Machine(_f_tc, f_fp32, f_sfu, bw, tau_g_s, n_sm)
    thread_opts: list[int] = [
        t for t in policy.threads if t <= cap.max_threads_per_cta and t % cap.warp_size == 0
    ]
    max_h_persistent_regs, max_h_persistent_smem = _compute_occupancy_verified_capacity_limits(
        limits, cap.warp_size, thread_opts, max_regs_eff, b_elem, policy
    )

    split_row_opts: tuple[int, ...] = tuple(
        split
        for split in policy.splits
        if split == 1 or (n_rows < n_sm and h_dim >= policy.split_min_width)
    )
    merge_resources: tuple[str, ...] = (
        "split_row_merge_hbm",
        "split_row_merge_alu",
        "split_row_merge_sfu",
        "split_row_merge_launch",
    )
    common_resources: tuple[str, ...] = ("sfu_transcendental", "fp32_alu", "launch_latency")

    feasible: list[dict[str, Any]] = []
    rej_hist: dict[str, int] = {}
    attempted: int = 0

    for split_r in split_row_opts:
        if split_r == 1:
            h_chunk: int = h_dim
            vec_bytes: int = base_vec_bytes
            vec_elems: int = base_vec_elems
            regimes: tuple[str, ...] = (
                ("persistent_register", "persistent_smem", "looped_online_one_pass")
                if is_scalar_out
                else ("persistent_register", "persistent_smem", "looped_two_pass")
            )
        else:
            raw_chunk: int = _ceil_div(h_dim, split_r)
            # Adjacent RoPE rotation pairs (2i, 2i+1) MUST stay within a single shard -> align to lcm(vec, 2)!
            chunk_align: int = math.lcm(base_vec_elems, 2) if paired else base_vec_elems
            if chunk_align > 1 and (raw_chunk % chunk_align != 0):
                aligned_chunk: int = _ceil_div(raw_chunk, chunk_align) * chunk_align
                if aligned_chunk < h_dim:
                    h_chunk = aligned_chunk
                elif paired:
                    even_chunk: int = _ceil_div(raw_chunk, 2) * 2
                    if even_chunk >= h_dim:
                        continue
                    h_chunk = even_chunk
                else:
                    h_chunk = raw_chunk
            else:
                h_chunk = raw_chunk
            c_vec: dict[str, Any] = max_legal_vector_width(
                shape=(split_r, h_chunk), strides=(h_chunk, 1), elem_bytes=b_elem_i
            )
            vec_bytes = min(base_vec_bytes, int(c_vec.get("max_vec_bytes") or b_elem_i))
            vec_elems = max(1, vec_bytes // b_elem_i)
            regimes = ("split_row_online_merge",) if is_scalar_out else ("split_row_two_kernel",)

        cta_count: int = n_rows * split_r
        waves, sm_wave_eff = _sm_load_balance_eff(cta_count, n_sm)
        sm_fill: float = min(1.0, float(cta_count) / float(n_sm))
        eff_par: float = max(1e-6, min(sm_wave_eff, sm_fill))
        n_full_pr: int = min(split_r, h_dim // h_chunk)
        h_tail: int = h_dim - n_full_pr * h_chunk
        active: int = n_full_pr + int(h_tail > 0 and n_full_pr < split_r)
        geometry: nongemm.WaveShape = nongemm.WaveShape(
            _ceil_div(n_rows * n_full_pr, n_sm),
            h_chunk,
            _ceil_div(n_rows * active, n_sm),
            h_tail,
            waves,
        )
        memory_label: str = (
            "hbm_bandwidth_two_pass_split" if split_r > 1 and not is_scalar_out else "hbm_bandwidth"
        )
        resources: tuple[str, ...] = (memory_label,) + common_resources + merge_resources
        for threads in thread_opts:
            num_warps: int = threads // cap.warp_size
            shfl_steps: int = int(math.ceil(math.log2(max(2, cap.warp_size))))
            warp_red_smem: int = num_warps * 8

            for regime in regimes:
                # Search legal descending vector widths so tight register caps can fall back from e.g. vec=8 to vec=4/2/1!
                if regime == "persistent_register":
                    vec_search: list[int] = [vec_elems]
                else:
                    vec_search = _vec_width_candidates(vec_elems)

                for v_cand in vec_search:
                    attempted += 1
                    smem_bytes: int = warp_red_smem
                    hbm_passes_read: float = 1.0
                    if regime == "persistent_register":
                        res_elems_per_thr, eff_vec_elems = _persistent_reg_elems_per_thread(
                            h_chunk, threads, v_cand
                        )
                        elems_per_thread: int = res_elems_per_thr
                        est_regs: int = res_elems_per_thr + policy.register_reserve
                    else:
                        eff_vec_elems: int = v_cand
                        res_elems_per_thr: int = v_cand
                        elems_per_thread = _ceil_div(h_chunk, threads * v_cand) * v_cand
                        if regime == "persistent_smem":
                            est_regs = policy.shared_reserve + min(8, v_cand)
                            smem_bytes += math.ceil(h_chunk * b_elem)
                        elif is_scalar_out:
                            est_regs = policy.online_reserve + v_cand * 2
                        else:
                            reserve: int = (
                                policy.looped_reserve if split_r == 1 else policy.split_reserve
                            )
                            est_regs = reserve + v_cand * 2
                            hbm_passes_read = 2.0
                    eff_vec_bytes: int = eff_vec_elems * b_elem_i

                    if est_regs > max_regs_eff:
                        rej_hist["register_cap_exceeded"] = (
                            rej_hist.get("register_cap_exceeded", 0) + 1
                        )
                        continue
                    if (smem_bytes / 1024.0) > cap.max_smem_per_cta_kb:
                        rej_hist["smem_cap_exceeded"] = rej_hist.get("smem_cap_exceeded", 0) + 1
                        continue

                    admitted, active_ctas_sm, occ_pct_val, occ_lim, cliff = _admit(
                        limits, cap.occupancy_model_supported, est_regs, threads, smem_bytes
                    )
                    if not admitted:
                        rej_hist["occupancy_infeasible"] = (
                            rej_hist.get("occupancy_infeasible", 0) + 1
                        )
                        continue

                    vector_factor: float = (
                        1.0
                        if eff_vec_bytes >= policy.fast_vector_bytes
                        else policy.narrow_bandwidth_fraction
                    )
                    bw_eff: float = max(policy.bandwidth_floor_fraction, eff_par * vector_factor)
                    merge: nongemm.Work | None = None

                    if split_r == 1:
                        # Intra-kernel reuse (same CTA immediately performs pass 2 over its own row)
                        res_ctas: int = active_ctas_sm if active_ctas_sm is not None else 1
                        intra_ws_bytes: float = (
                            float(min(cta_count, n_sm * max(1, res_ctas))) * float(h_chunk) * b_elem
                        )
                        second_pass_l2_hit: bool = bool(
                            hbm_passes_read > 1.0 and intra_ws_bytes <= policy.cache_fraction * l2_b
                        )
                        extra_dram: float = (
                            (
                                float(n_rows)
                                * re_read_bytes
                                * (policy.cache_traffic_fraction if second_pass_l2_hit else 1.0)
                            )
                            if hbm_passes_read > 1.0
                            else 0.0
                        )
                        eff_hbm_bytes: float = q_1pass_total + extra_dram
                        sfu_ops: float = (
                            w_sfu_2pass_total if regime == "looped_two_pass" else w_sfu_1pass_total
                        )
                        local: nongemm.Work = nongemm.Work(
                            eff_hbm_bytes, w_alu_total, sfu_ops, bw_eff, eff_par, 0, 0, 0, 0
                        )
                    elif regime == "split_row_online_merge":
                        # Stage 1: read logits + targets in 1 pass, write partial (max, sum_exp, target_logit) [R, S, 16B]
                        second_pass_l2_hit = False
                        ws_bytes = float(n_rows * split_r * 16)
                        s1_hbm = float(n_rows) * row_read_1pass + ws_bytes
                        # The merge grid has one CTA per row, independent of the shard grid.
                        local = nongemm.Work(
                            s1_hbm,
                            w_alu_total,
                            float(n_rows * h_dim),
                            bw_eff,
                            eff_par,
                            w_alu_total / float(n_rows * h_dim),
                            0,
                            1,
                            0,
                        )
                        _, merge_eff = _sm_load_balance_eff(n_rows, n_sm)
                        s2_par: float = max(
                            1e-6, min(merge_eff, min(1.0, float(n_rows) / float(n_sm)))
                        )
                        merge = nongemm.Work(
                            ws_bytes + float(n_rows) * row_write,
                            float(n_rows * (4 * split_r + 2)),
                            float(n_rows * (split_r + 1)),
                            max(policy.bandwidth_floor_fraction, s2_par),
                            s2_par,
                            0,
                            0,
                            0,
                            0,
                        )
                    else:
                        # A full row lives across two kernels. Paired residuals
                        # write the updated vector in stage 1; stage 2 always
                        # re-reads one vector and writes exactly one vector.
                        live: float = float(n_rows) * re_read_bytes
                        second_pass_l2_hit = live <= policy.cache_fraction * l2_b
                        ws_bytes: float = float(n_rows * split_r * 16)
                        s1_hbm: float = (
                            float(n_rows) * row_read_1pass + (live if paired else 0.0) + ws_bytes
                        )
                        reload: float = policy.cache_traffic_fraction if second_pass_l2_hit else 1.0
                        s2_hbm: float = (
                            float(split_r) * ws_bytes + live * reload + shared_param_bytes + live
                        )
                        s1_sfu_ops: float = float(n_rows * h_dim) if exponential else 0.0
                        s2_sfu_ops: float = (
                            s1_sfu_ops + float(n_rows * split_r * split_r)
                            if exponential
                            else float(n_rows * split_r)
                        )

                        # Row-preserving merges repeat every partial read and merge
                        # in each output CTA. Long, tail and empty shards differ.
                        half_alu: float = 0.5 * (w_alu_total / float(n_rows * h_dim))
                        exp_per_element: float = float(exponential)
                        local = nongemm.Work(
                            s1_hbm,
                            0.5 * w_alu_total,
                            s1_sfu_ops,
                            bw_eff,
                            eff_par,
                            half_alu,
                            0,
                            exp_per_element,
                            0,
                        )
                        merge = nongemm.Work(
                            s2_hbm,
                            0.5 * w_alu_total + float(n_rows * split_r * split_r) * 4.0,
                            s2_sfu_ops,
                            bw_eff,
                            eff_par,
                            half_alu,
                            float(split_r * 4),
                            exp_per_element,
                            float(split_r) if exponential else 1.0,
                        )
                    t_eff_s, limiter = machine.reduction(geometry, local, merge, is_scalar_out)
                    binding: str = resources[limiter]
                    feasible.append(
                        {
                            "schedule_kind": f"{regime}_split{split_r}" if split_r > 1 else regime,
                            "regime": regime,
                            "block_threads": threads,
                            "num_warps": num_warps,
                            "split_row": split_r,
                            "chunk_hidden_dim": h_chunk,
                            "vector_load_bytes": eff_vec_bytes,
                            "vector_elems": eff_vec_elems,
                            "elems_per_thread": elems_per_thread,
                            "resident_elems_per_thread": res_elems_per_thr,
                            "scalar_avg_elems_per_thread": round(
                                float(h_dim) / float(split_r * threads), 6
                            ),
                            "longest_shard_avg_elems_per_thread": round(
                                float(h_chunk) / float(threads), 6
                            ),
                            "scalar_max_elems_per_thread": _ceil_div(h_chunk, threads),
                            "warp_shuffle_steps": shfl_steps,
                            "hbm_read_passes": hbm_passes_read,
                            "second_pass_l2_resident_est": second_pass_l2_hit,
                            "cta_count": cta_count,
                            "waves": waves,
                            "wave_efficiency": round(sm_wave_eff, 4),
                            "sm_fill_ratio": round(sm_fill, 4),
                            "staged_smem_kb": round(smem_bytes / 1024.0, 2),
                            "est_regs_per_thread": est_regs,
                            "occupancy_pct": round(occ_pct_val, 2)
                            if occ_pct_val is not None
                            else None,
                            "active_ctas_per_sm": active_ctas_sm,
                            "occupancy_limiter": occ_lim,
                            "next_reg_cliff_down": cliff,
                            "est_effective_us": round(t_eff_s * 1e6, 3),
                            "binding": binding,
                            "_raw_est_s": t_eff_s,
                            "_raw_occ": occ_pct_val if occ_pct_val is not None else -1.0,
                        }
                    )

    feasible.sort(key=lambda c: (c["_raw_est_s"], c["hbm_read_passes"], -c["_raw_occ"]))
    top_candidates: list[dict[str, Any]] = []
    seen_r: set[tuple[Any, ...]] = set()
    for c in feasible:
        sig: tuple[Any, ...] = (c["regime"], c["block_threads"], c["split_row"])
        if sig in seen_r:
            continue
        seen_r.add(sig)
        top_candidates.append(c)
        if len(top_candidates) >= top_k_i:
            break

    regime_keys: tuple[str, ...] = (
        (
            "persistent_register",
            "persistent_smem",
            "looped_online_one_pass",
            "split_row_online_merge",
        )
        if is_scalar_out
        else ("persistent_register", "persistent_smem", "looped_two_pass", "split_row_two_kernel")
    )
    regime_best: dict[str, dict[str, Any] | None] = {}
    for reg_nm in regime_keys:
        hit: dict[str, Any] | None = next((c for c in feasible if c["regime"] == reg_nm), None)
        regime_best[reg_nm] = _strip_private(hit) if hit else None

    best: dict[str, Any] | None = top_candidates[0] if top_candidates else None
    t_lb_us: float = (
        max(q_1pass_total / bw, w_alu_total / f_fp32, w_sfu_1pass_total / f_sfu, tau_g_s) * 1e6
    )

    report: dict[str, Any] = {
        "target": tgt_str,
        "op_family": "fused_reduction",
        "op_kind": kind,
        "device": dev.name,
        "arch": cap.arch,
        "problem": {
            "num_rows": n_rows,
            "hidden_dim": h_dim,
            "dtype": dk,
            "max_legal_vector_bytes": base_vec_bytes,
            "max_legal_vector_elems": base_vec_elems,
            "rope_pairing_layout": "adjacent_pairs_2i_2i_plus_1" if paired else None,
            "split_row_contract": (
                "stage1_writes_updated_residual_U_stage2_per_shard_cta_independent_stat_merge_reads_U_writes_Y"
                if paired
                else (
                    "online_sufficient_stats_merge_1cta_per_row"
                    if is_scalar_out
                    else "stage1_stats_stage2_per_shard_cta_independent_stat_merge_reread_X"
                )
            ),
            "sfu_accounting_note": (
                "Counts primary elementwise exp2 passes and split-row merge rescales; "
                "excludes kernel-implementation-specific intermediate per-chunk online rescale exps."
                if exponential or is_scalar_out
                else "Counts per-CTA rsqrt operations under the declared stage execution contract."
            ),
        },
        "capacity_limits": {
            "max_hidden_dim_persistent_regs": max_h_persistent_regs,
            "max_hidden_dim_persistent_smem": max_h_persistent_smem,
            "fits_persistent_regs": bool(h_dim <= max_h_persistent_regs),
            "fits_persistent_smem": bool(h_dim <= max_h_persistent_smem),
            "small_batch_underfills_sms": bool(n_rows < n_sm),
        },
        "crossover_thresholds": {
            "max_hidden_dim_persistent_regs": max_h_persistent_regs,
            "max_hidden_dim_persistent_smem": max_h_persistent_smem,
            "fits_persistent_regs": bool(h_dim <= max_h_persistent_regs),
            "fits_persistent_smem": bool(h_dim <= max_h_persistent_smem),
            "small_batch_underfills_sms": bool(n_rows < n_sm),
        },
        "work_summary": {
            "Q_1pass_MB": round(q_1pass_total / 1e6, 4),
            "unfused_hbm_saved_MB": round(unfused_saved_bytes / 1e6, 4),
            "W_alu_GFLOP": round(w_alu_total / 1e9, 5),
            "W_sfu_1pass_MOPS": round(w_sfu_1pass_total / 1e6, 6),
            "W_sfu_2pass_MOPS": round(w_sfu_2pass_total / 1e6, 6),
            "W_sfu_MOPS": round(w_sfu_1pass_total / 1e6, 6),
            "T_abs_floor_us": round(t_lb_us, 3),
            "model_lower_bound_us": round(t_lb_us, 3),
        },
        "n_candidates_evaluated": attempted,
        "n_feasible": len(feasible),
        "rejection_histogram": rej_hist,
        "best_schedule": _strip_private(best) if best else None,
        "top_candidates": [_strip_private(c) for c in top_candidates],
        "regime_comparison": regime_best,
        "evidence": {
            "vector_width_1pass_hbm": "DERIVED",
            "cta_counts_smem": "DERIVED",
            "capacity_limits_register_pressure_occupancy_l2_hit_latency": "ESTIMATED",
            "wall_clock_speedup": "UNMEASURED",
        },
    }
    return _assert_finite_json(report)
