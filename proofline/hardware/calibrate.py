"""Fit overhead models, persist complete hardware profiles and dispatch live measurements."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, TypeAlias, TypeVar

from proofline._native import hardware
from proofline.config import current_config
from proofline.hardware.devices import GPU
from proofline.hardware.profiles import (
    CALIBRATION_RULES,
    decode_profile,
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


def save_profile(
    gpu: GPU, a0: float, path: _Path, costs: Mapping[str, float] | None = None
) -> _Path:
    """Save every machine field using the same schema validated by the reader."""
    data: dict[str, Any] = asdict(gpu)
    data.update(
        a0=a0, tau_eager=gpu.eager_tau, vram_unit="GiB", format_rates=dict(gpu.format_rates)
    )
    if costs is not None:
        data["costs"] = dict(costs)
    decode_profile(data, source=str(path))
    text: str = json.dumps(data, indent=2, allow_nan=False)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text + "\n")
    return path


def load_profile(path: str | Path) -> tuple[GPU, float, dict[str, Any] | None]:
    return decode_profile_bytes(Path(path).read_bytes(), path)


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
        "--extended",
        action="store_true",
        help="probe additional NVIDIA CUDA GEMM formats with --measure",
    )
    p.add_argument(
        "--out",
        "-o",
        default=None,
        help="output JSON path when running --measure or re-saving --inspect",
    )
    args = p.parse_args(argv)

    if args.inspect:
        gpu, a0, costs = load_profile(args.inspect)
        usable_str = f" (usable {gpu.usable_vram_gb:.2f} GiB)" if gpu.usable_vram_gb else ""
        print(
            f"{gpu} | vendor={gpu.vendor} arch={gpu.arch} cores/SMs={gpu.sm_count} "
            f"VRAM={gpu.vram_gb:.2f} GiB{usable_str} unified={gpu.unified_memory} a0={a0 * 1e3:.3f} ms"
        )
        if args.out:
            save_profile(gpu, a0, args.out, costs=costs)
        return

    if args.measure:
        from proofline.hardware.measure_machine import main as mm_main

        fwd: list[str] = []
        if args.device is not None:
            fwd += ["--device", args.device]
        if args.n is not None:
            fwd += ["--n", str(args.n)]
        if args.extended:
            fwd.append("--extended")
        if args.out is not None:
            fwd += ["--out", args.out]
        mm_main(fwd)
        return

    p.print_help(sys.stdout)


if __name__ == "__main__":
    main()
