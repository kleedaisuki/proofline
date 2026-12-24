"""Fit overhead models, persist complete hardware profiles and dispatch live measurements."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, TypeAlias, TypeVar

from proofline._native import hardware
from proofline.config import current_config
from proofline.hardware.devices import GPU
from proofline.hardware.memory_tier import MemoryTier
from proofline.hardware.profiles import (
    CALIBRATION_RULES,
    decode_l2_calibration,
    decode_memory_tiers,
    decode_profile,
    decode_profile_extended,
    encode_memory_tiers,
)
from proofline.hardware.profiles import (
    _infer_apple_topology_defaults as _infer_apple_topology_defaults,
)

_Analysis: TypeAlias = Mapping[str, Any]
_Pairs: TypeAlias = Sequence[tuple[_Analysis, float]]
_Path = TypeVar("_Path", str, Path)


def _categories() -> tuple[str, ...]:
    return (*CALIBRATION_RULES, "elem")


def __getattr__(name: str) -> Any:
    # Preserve the old module constant while exposing context-local rule additions.
    if name == "CATEGORIES":
        return current_config().memoize(_categories)
    raise AttributeError(name)


def _patterns() -> tuple[tuple[str, tuple[str, ...]], ...]:
    return tuple(CALIBRATION_RULES.items())


def categorize(rec: Mapping[str, _Analysis]) -> dict[str, int]:
    """Group ATen event counts by first matching calibration rule."""
    categories: tuple[str, ...] = current_config().memoize(_categories)
    rules: tuple[tuple[str, tuple[str, ...]], ...] = current_config().memoize(_patterns)
    out: dict[str, int] = dict.fromkeys(categories, 0)
    for name, event in rec.items():
        # Include the overload separator so "mm." can distinguish aten.mm.default.
        short: str = name.removeprefix("aten.")
        hit: str = next(
            (category for category, tokens in rules if any(token in short for token in tokens)),
            "elem",
        )
        out[hit] += event["count"]
    return out


def _base(a: _Analysis, gpu: GPU) -> float:
    return hardware.score(a["W_GFLOP"] * 1e9, a["Q_MB"] * 1e6, 0, gpu.F, gpu.BW, 0)


def fit_simple(pairs: _Pairs, gpu: GPU) -> tuple[GPU, float]:
    """Fit a single per-op dispatch slope and a fixed overhead, both in seconds."""
    if not pairs:
        return gpu, 0.0
    counts: list[float] = [float(a["n_ops"]) for a, _ in pairs]
    residuals: list[float] = [float(tm - _base(a, gpu)) for a, tm in pairs]
    tau: float
    a0: float
    tau, a0 = hardware.fit_dispatch(counts, residuals, gpu.t)
    return replace(gpu, t=tau), a0


def fit_category(pairs: _Pairs, gpu: GPU) -> tuple[dict[str, float], float]:
    """Fit nonnegative category costs from model timings (Lawson–Hanson active set).

    Use multiple distinct model families: correlated operator counts can admit
    multiple equally good fits, even when their predicted timings are stable.
    """
    categories: tuple[str, ...] = current_config().memoize(_categories)
    rows: list[list[float]] = []
    residuals: list[float] = []
    for analysis, seconds in pairs:
        counts: dict[str, int] = categorize(analysis["rec"])
        rows.append([1.0, *(float(counts[c]) for c in categories)])
        residuals.append(float(seconds - _base(analysis, gpu)))
    values: list[float] = hardware.fit_nonnegative(rows, residuals)
    return dict(zip(categories, values[1:])), values[0]


def predict_s(analysis: _Analysis, gpu: GPU, a0: float = 0.0) -> float:
    return _base(analysis, gpu) + a0 + analysis["n_ops"] * gpu.t


def predict_us(analysis: _Analysis, gpu: GPU, a0: float = 0.0) -> float:
    return predict_s(analysis, gpu, a0) * 1e6


def predict_category(analysis: _Analysis, costs: Mapping[str, float], a0: float, gpu: GPU) -> float:
    counts: dict[str, int] = categorize(analysis["rec"])
    return _base(analysis, gpu) + a0 + sum(costs[c] * n for c, n in counts.items() if n)


def fit_hockney_saturation(
    sizes_bytes: Sequence[float], times_s: Sequence[float]
) -> tuple[float, float]:
    """Fit Hockney cold-transfer saturation `t(Q) = (Q + Q_half) / B_inf` in log-time space.

    Returns `(B_inf_bps, q_half_bytes)` without requiring NumPy.
    """
    if len(sizes_bytes) != len(times_s) or len(sizes_bytes) < 2:
        raise ValueError("sizes_bytes and times_s must have equal length >= 2")
    pairs = sorted(
        (float(q), float(t)) for q, t in zip(sizes_bytes, times_s)
    )
    if any((not math.isfinite(q) or q <= 0.0 or not math.isfinite(t) or t <= 0.0) for q, t in pairs):
        raise ValueError("sizes_bytes and times_s must be finite and positive")

    q_max, t_max = pairs[-1]
    q_min, t_min = pairs[0]
    b_init = max(q_max / t_max, 1.0)
    q_half_init = max(1e3, min(q_max, b_init * t_min - q_min))
    u = math.log(b_init)
    v = math.log(q_half_init)

    def _loss(lu: float, lv: float) -> float:
        b = math.exp(lu)
        qh = math.exp(lv)
        return sum((math.log((q + qh) / b) - math.log(t)) ** 2 for q, t in pairs)

    cur = _loss(u, v)
    damping = 1e-3
    for _ in range(80):
        b = math.exp(u)
        qh = math.exp(v)
        g0 = g1 = h00 = h01 = h11 = 0.0
        for q, t in pairs:
            r = math.log((q + qh) / b) - math.log(t)
            j0 = -1.0
            j1 = qh / (q + qh)
            g0 += r * j0
            g1 += r * j1
            h00 += j0 * j0
            h01 += j0 * j1
            h11 += j1 * j1
        d00 = h00 + damping
        d11 = h11 + damping
        det = d00 * d11 - h01 * h01
        if det <= 1e-18:
            damping *= 10.0
            continue
        du = -(d11 * g0 - h01 * g1) / det
        dv = -(-h01 * g0 + d00 * g1) / det
        accepted = False
        alpha = 1.0
        while alpha >= 1e-4:
            nu = max(0.0, min(40.0, u + alpha * du))
            nv = max(0.0, min(35.0, v + alpha * dv))
            nxt = _loss(nu, nv)
            if nxt <= cur + 1e-12:
                delta = max(abs(nu - u), abs(nv - v))
                u, v, cur = nu, nv, nxt
                damping = max(1e-6, damping * 0.3)
                accepted = True
                if delta < 1e-8:
                    return math.exp(u), math.exp(v)
                break
            alpha *= 0.5
        if not accepted:
            damping *= 10.0
            if damping > 1e6:
                break
    return math.exp(u), math.exp(v)


def fit_ktier_bandwidth_curve(
    sizes_bytes: Sequence[float],
    times_s: Sequence[float],
    cache_capacity_bytes: float,
    *,
    working_sets_bytes: Sequence[float] | None = None,
    kappa: float = 4.0,
    p_mem: float = 8.0,
) -> tuple[float, float, float]:
    """Fit warm 2-tier pipelined cache-to-outer bandwidth transition `(B_cache_bps, B_outer_bps, tau0_s)`.

    Consistent with the unified K-tier pipelined memory model (`p_mem=8`):
        h(W)      = 1 / (1 + (W / C_cache)^kappa)
        t_cache   = Q / B_cache
        t_outer   = Q * (1 - h(W)) / B_outer
        t_hat(Q)  = tau0 + (t_cache^p_mem + t_outer^p_mem)^(1 / p_mem)

    Fits in log-time space without NumPy. Defaults to `W = Q / 2` (2-stream copy).
    """
    if len(sizes_bytes) != len(times_s) or len(sizes_bytes) < 3:
        raise ValueError("sizes_bytes and times_s must have equal length >= 3")
    if not math.isfinite(cache_capacity_bytes) or cache_capacity_bytes <= 0.0:
        raise ValueError("cache_capacity_bytes must be finite and positive")
    if not math.isfinite(p_mem) or p_mem < 1.0:
        raise ValueError("p_mem must be finite and >= 1.0")
    ws_list = (
        [0.5 * float(q) for q in sizes_bytes]
        if working_sets_bytes is None
        else [float(w) for w in working_sets_bytes]
    )
    if len(ws_list) != len(sizes_bytes):
        raise ValueError("working_sets_bytes must match sizes_bytes length")

    triples = sorted(
        (float(q), float(w), float(t))
        for q, w, t in zip(sizes_bytes, ws_list, times_s)
    )
    if any(
        (not math.isfinite(q) or q <= 0.0 or not math.isfinite(w) or w <= 0.0 or not math.isfinite(t) or t <= 0.0)
        for q, w, t in triples
    ):
        raise ValueError("sizes_bytes, working_sets_bytes, and times_s must be finite and positive")

    k_exp = float(kappa) if (math.isfinite(kappa) and kappa > 0.0) else 4.0
    hs = [1.0 / (1.0 + (w / cache_capacity_bytes) ** k_exp) for _, w, _ in triples]

    b_outer_init = max(triples[-1][0] / triples[-1][2], 1.0)
    b_cache_init = max(
        b_outer_init,
        max(q / t for (q, _, t), h in zip(triples, hs) if h >= 0.5)
        if any(h >= 0.5 for h in hs)
        else b_outer_init * 2.0,
    )
    tau_init = max(1e-8, min(triples[0][2] * 0.9, triples[0][2]))
    # Parameterize: p0 = log(B_outer), p1 = log(max(B_cache/B_outer, 1.0)), p2 = log(tau0)
    p = [math.log(b_outer_init), math.log(max(1.0, b_cache_init / b_outer_init)), math.log(tau_init)]

    def _eval(pv: Sequence[float]) -> tuple[float, list[float], list[list[float]]]:
        b_out = math.exp(pv[0])
        ratio = math.exp(max(0.0, pv[1]))
        b_c = b_out * ratio
        tau = math.exp(pv[2])
        loss = 0.0
        g = [0.0, 0.0, 0.0]
        hmat = [[0.0] * 3 for _ in range(3)]
        for (q, _, t), h in zip(triples, hs):
            t_c = q / b_c
            t_o = q * (1.0 - h) / b_out
            mx = max(t_c, t_o)
            if mx > 0.0:
                tm = mx * (((t_c / mx) ** p_mem) + ((t_o / mx) ** p_mem)) ** (1.0 / p_mem)
                wc = (t_c / tm) ** p_mem if t_c > 0.0 else 0.0
                wo = (t_o / tm) ** p_mem if t_o > 0.0 else 0.0
            else:
                tm = wc = wo = 0.0
            pred = tau + tm
            r = math.log(pred) - math.log(t)
            loss += r * r
            inv_p = 1.0 / pred
            # d(tm)/dp0 = -tm (since both t_c and t_o scale as exp(-p0))
            # d(tm)/dp1 = -tm * wc (since only t_c scales as exp(-p1))
            j0 = -tm * inv_p
            j1 = -(tm * wc) * inv_p
            j2 = tau * inv_p
            jv = (j0, j1, j2)
            for a in range(3):
                g[a] += r * jv[a]
                for b_idx in range(3):
                    hmat[a][b_idx] += jv[a] * jv[b_idx]
        return loss, g, hmat

    def _solve_3x3(m: list[list[float]], rhs: list[float]) -> list[float] | None:
        a = [row[:] for row in m]
        b = rhs[:]
        for col in range(3):
            piv = max(range(col, 3), key=lambda r: abs(a[r][col]))
            if abs(a[piv][col]) <= 1e-18:
                return None
            a[col], a[piv] = a[piv], a[col]
            b[col], b[piv] = b[piv], b[col]
            for row in range(col + 1, 3):
                fac = a[row][col] / a[col][col]
                for k in range(col, 3):
                    a[row][k] -= fac * a[col][k]
                b[row] -= fac * b[col]
        x = [0.0, 0.0, 0.0]
        for i in range(2, -1, -1):
            x[i] = (b[i] - sum(a[i][k] * x[k] for k in range(i + 1, 3))) / a[i][i]
        return x

    cur, g, hmat = _eval(p)
    damping = 1e-3
    for _ in range(80):
        hd = [[hmat[i][j] + (damping if i == j else 0.0) for j in range(3)] for i in range(3)]
        step = _solve_3x3(hd, [-gi for gi in g])
        if step is None:
            damping *= 10.0
            continue
        accepted = False
        alpha = 1.0
        while alpha >= 1e-4:
            cand = [
                max(0.0, min(40.0, p[0] + alpha * step[0])),
                max(0.0, min(6.0, p[1] + alpha * step[1])),
                max(-25.0, min(-2.0, p[2] + alpha * step[2])),
            ]
            nxt, ng, nh = _eval(cand)
            if nxt <= cur + 1e-12:
                delta = max(abs(cand[i] - p[i]) for i in range(3))
                p, cur, g, hmat = cand, nxt, ng, nh
                damping = max(1e-6, damping * 0.3)
                accepted = True
                if delta < 1e-8:
                    b_out = math.exp(p[0])
                    return b_out * math.exp(p[1]), b_out, math.exp(p[2])
                break
            alpha *= 0.5
        if not accepted:
            damping *= 10.0
            if damping > 1e6:
                break
    b_out = math.exp(p[0])
    return b_out * math.exp(p[1]), b_out, math.exp(p[2])


def save_profile(
    gpu: GPU,
    a0: float,
    path: _Path,
    costs: Mapping[str, float] | None = None,
    *,
    l2_calibration: Any | None = None,
    memory_tiers: Sequence[MemoryTier] | None = None,
) -> _Path:
    """Save every machine field using the same schema validated by the reader."""
    data: dict[str, Any] = asdict(gpu)
    data.update(
        a0=a0, tau_eager=gpu.eager_tau, vram_unit="GiB", format_rates=dict(gpu.format_rates)
    )
    if "memory_tiers" in data and data["memory_tiers"]:
        data["memory_tiers"] = encode_memory_tiers(data["memory_tiers"])
    if memory_tiers is not None:
        data["memory_tiers"] = encode_memory_tiers(memory_tiers)
    if l2_calibration is not None:
        payload = l2_calibration.to_dict() if hasattr(l2_calibration, "to_dict") else l2_calibration
        data["l2_calibration"] = decode_l2_calibration(payload)
    if costs is not None:
        data["costs"] = dict(costs)
    decode_profile(data, source=str(path))
    text: str = json.dumps(data, indent=2, allow_nan=False)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text + "\n")
    return path


def load_profile(path: str | Path) -> tuple[GPU, float, dict[str, Any] | None]:
    return decode_profile_bytes(Path(path).read_bytes(), path)


def load_profile_calibration(
    path: str | Path,
) -> tuple[
    GPU,
    float,
    dict[str, Any] | None,
    dict[str, Any] | None,
    tuple[MemoryTier, ...] | None,
]:
    """Load a hardware profile along with optional L2 calibration and K-tier memory hierarchy."""
    contents = Path(path).read_bytes()
    try:
        data: Any = json.loads(contents.decode("utf-8"))
    except ValueError as exc:
        raise ValueError(f"profile {path!r}: {exc}") from exc
    return decode_profile_extended(data, source=str(path))


def decode_profile_bytes(
    contents: bytes, path: str | Path
) -> tuple[GPU, float, dict[str, Any] | None]:
    """Decode the exact byte snapshot used for the request's provenance."""
    try:
        data: Any = json.loads(contents.decode("utf-8"))
    except ValueError as exc:
        raise ValueError(f"profile {path!r}: {exc}") from exc
    return decode_profile(data, source=str(path))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description="Inspect/validate calibrated Proofline hardware JSON profiles or run live hardware calibration."
    )
    p.add_argument(
        "--inspect",
        metavar="PROFILE_JSON",
        default=None,
        help="load and validate a profile JSON and print reconstructed GPU spec",
    )
    p.add_argument(
        "--measure",
        action="store_true",
        help="run live hardware calibration (`measure_machine`) and optionally save via --out",
    )
    p.add_argument(
        "--device", default=None, help="device override for --measure (cuda | mps | cpu)"
    )
    p.add_argument(
        "--n", type=int, default=None, help="GEMM matrix dimension override for --measure"
    )
    p.add_argument(
        "--out",
        "-o",
        default=None,
        help="output JSON path when running --measure or re-saving --inspect",
    )
    p.add_argument(
        "--hierarchy",
        action="store_true",
        help="with --measure, also sweep K-tier bandwidth hierarchy, Hockney Q_half, TF32, and Triton wrapper overhead",
    )
    args = p.parse_args(argv)

    if args.inspect:
        gpu, a0, costs, l2_cal, tiers = load_profile_calibration(args.inspect)
        usable_str = f" (usable {gpu.usable_vram_gb:.2f} GiB)" if gpu.usable_vram_gb else ""
        print(
            f"{gpu} | vendor={gpu.vendor} arch={gpu.arch} cores/SMs={gpu.sm_count} "
            f"VRAM={gpu.vram_gb:.2f} GiB{usable_str} unified={gpu.unified_memory} a0={a0 * 1e3:.3f} ms"
        )
        if args.out:
            save_profile(
                gpu,
                a0,
                args.out,
                costs=costs,
                l2_calibration=l2_cal,
                memory_tiers=tiers,
            )
        return

    if args.measure:
        from proofline.hardware.measure_machine import main as mm_main

        fwd: list[str] = []
        if args.device is not None:
            fwd += ["--device", args.device]
        if args.n is not None:
            fwd += ["--n", str(args.n)]
        if args.out is not None:
            fwd += ["--out", args.out]
        if args.hierarchy:
            fwd += ["--hierarchy"]
        mm_main(fwd)
        return

    p.print_help(sys.stdout)


if __name__ == "__main__":
    main()
