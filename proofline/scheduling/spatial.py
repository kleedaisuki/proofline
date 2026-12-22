"""Plan spatial halos with Python graph callbacks and one native Pareto search."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from proofline._native import schedule
from proofline.hardware.arch_specs import (
    ArchCapability,
    compute_sm_occupancy,
    get_arch_capability,
)
from proofline.hardware.devices import GPU
from proofline.scheduling.defaults import INHERIT, Default
from proofline.scheduling.gemm_domain import machine
from proofline.scheduling.policies import SpatialPolicy, resolve_policy

Extent = tuple[
    int,
    int,
    int,
    float,
    dict[int, int],
    dict[int, int],
    dict[int, int],
    dict[int, int],
    float,
]


def solve_2d_tile_pareto(
    *,
    h_max: int,
    w_max: int,
    c_max: int,
    batch_size: int,
    n_bufs: int,
    b_elem: float,
    est_regs_fn: Callable[[int], int],
    extent_fn: Callable[[int, int], Extent],
    device: GPU,
    max_regs_per_thread: int | Default = INHERIT,
    policy: str = "spatial",
) -> dict[str, Any]:
    """Evaluate every feasible spatial candidate before deduplicating the Pareto frontier.

    Callbacks describe the operator graph for each distinct clipped extent.
    Map-valued provenance remains in Python and only numeric costs enter C++.
    """
    rules: SpatialPolicy = resolve_policy(policy, SpatialPolicy)
    if max_regs_per_thread is INHERIT:
        max_regs_per_thread = rules.max_regs_per_thread
    h: int = max(1, int(h_max))
    w: int = max(1, int(w_max))
    c: int = max(1, int(c_max))
    batch: int = max(1, int(batch_size))
    cap: ArchCapability = get_arch_capability(device)
    extents: list[Extent] = []
    shapes: list[tuple[int, int, int, int, int, float, float]] = []
    cache: dict[tuple[int, int], tuple[Extent, int]] = {}
    for th, tw in rules.tiles:
        size: tuple[int, int] = min(h, th), min(w, tw)
        if size not in cache:
            extent: Extent = extent_fn(*size)
            cache[size] = extent, int(est_regs_fn(extent[2]))
        extent, regs = cache[size]
        extents.append(extent)
        shapes.append((*size, extent[0], extent[1], regs, extent[3], extent[8]))

    points, failures = schedule.spatial(
        (h, w, c, batch, n_bufs),
        b_elem,
        max_regs_per_thread,
        machine(device),
        rules,
        shapes,
    )
    alternatives, rejected = describe_tiles(
        points, failures, shapes, device, max_regs_per_thread, rules
    )

    if not points:
        return {
            "feasible": False,
            "status": "NO_FEASIBLE_TILE_IN_ENUMERATED_DOMAIN",
            "best": None,
            "alternatives": [],
            "rejected": rejected,
        }

    i, ct, nw, smem_b, regs, resident, ctas, pct, wave, hiding, score = points[0]
    th, tw = shapes[i][:2]
    req_h, req_w, halo_r, h_ratio, nh_m, nw_m, csh_m, csw_m, work = extents[i]
    best: dict[str, Any] = {
        "_raw_score_us": score,
        "tile_h": th,
        "tile_w": tw,
        "tile_c": ct,
        "num_warps": nw,
        "threads": nw * cap.warp_size,
        "req_in_h": req_h,
        "req_in_w": req_w,
        "halo_r": halo_r,
        "halo_ratio": h_ratio,
        "nh_m": nh_m,
        "nw_m": nw_m,
        "csh_m": csh_m,
        "csw_m": csw_m,
        "w_eff": work,
        "smem_b": smem_b,
        "est_regs": regs,
        "occ_pct": pct,
        "resident_ctas": resident if cap.occupancy_model_supported else None,
        "ctas": ctas,
        "wave_eff": round(wave, 4),
        "hiding_ratio": hiding,
        "score_us": round(score, 3),
    }
    return {
        "feasible": True,
        "status": "ok",
        "best": best,
        "alternatives": alternatives,
        "rejected": rejected,
    }


def describe_tiles(
    points: list[schedule.Point],
    failures: list[schedule.Rejected],
    shapes: list[schedule.Extent],
    device: GPU,
    max_regs_per_thread: int,
    rules: SpatialPolicy,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """One user-facing format for native DAGs and external extent callbacks."""
    cap: ArchCapability = get_arch_capability(device)
    rejected: list[dict[str, Any]] = []
    for i, ct, nw, smem_b in failures:
        tile: tuple[int, int, int] = shapes[i][0], shapes[i][1], ct
        if nw == 0:
            rejected.append(
                {
                    "tile": tile,
                    "smem_kb": round(smem_b / 1024, 2),
                    "reason": f"SMEM {smem_b / 1024:.1f} KiB > {cap.arch} per-CTA cap ({cap.max_smem_per_cta_kb:.0f} KiB)",
                }
            )
        else:
            occ: dict[str, Any] = compute_sm_occupancy(
                shapes[i][4], nw * cap.warp_size, smem_b, device
            )
            reason: str = (
                occ["infeasible_reason"]
                or f"regs ({occ['quantized_regs_per_thread']}) > max_regs_per_thread ({max_regs_per_thread})"
            )
            rejected.append({"tile": tile, "num_warps": nw, "reason": reason})

    if not points:
        return [], rejected

    i, ct = points[0][:2]
    th, tw = shapes[i][:2]
    alternatives: list[dict[str, Any]] = []
    seen: set[tuple[int, int, int]] = {(th, tw, ct)}
    for i, ct, nw, smem_b, _, _, _, pct, wave, _, score in points[1:]:
        if len(alternatives) >= rules.alternatives:
            break
        tile = shapes[i][0], shapes[i][1], ct
        if tile in seen:
            continue
        seen.add(tile)
        alternatives.append(
            {
                "tile": list(tile),
                "num_warps": nw,
                "smem_kb": round(smem_b / 1024, 2),
                "halo_overhead_pct": round(max(0.0, (shapes[i][5] - 1.0) * 100.0), 1),
                "occupancy_pct": pct,
                "wave_efficiency": round(wave, 4),
                "score_us": round(score, 3),
            }
        )
    return alternatives, rejected
