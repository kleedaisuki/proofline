"""Summarize the two run orders and the separate CUDA kernel inventory offline."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median
from typing import Any

ROOT: Path = Path("build/community")
Report = dict[str, Any]


def _read(name: str) -> Report:
    return json.loads((ROOT / f"{name}.json").read_text(encoding="utf-8"))


def _summary(first: Report, second: Report, clock: str) -> str:
    samples: list[list[float]] = first[clock]["pairs_us"] + second[clock]["pairs_us"]
    before: float = median(row[0] for row in samples)
    after: float = median(row[1] for row in samples)
    speed: float = median(a / b for a, b in samples)
    wins: int = sum(a > b for a, b in samples)
    return (
        f"{before:,.2f} → {after:,.2f} | **{speed:.3f}×** | "
        f"{first[clock]['paired_speedup']:.3f} / {second[clock]['paired_speedup']:.3f} | "
        f"{wins}/{len(samples)}"
    )


def main() -> None:
    runs: dict[str, tuple[Report, Report]] = {
        "direct": (_read("cuda"), _read("reverse")),
        "inductor": (_read("inductor"), _read("inductor-reverse")),
    }
    launches: Report = _read("launches")
    env: Report = runs["direct"][0]["environment"]
    order: list[str] = list(runs["direct"][0]["cases"])
    lines: list[str] = [
        "# Community forward latency",
        "",
        (
            f"{env['started_utc'][:10]} · {env['gpu']} · PyTorch {env['torch']} · "
            f"Triton {env['triton']} · FP32 · TF32 off."
        ),
        "",
        (
            "Each row pairs the original model and its candidate. Both use resident inputs. "
            "Times are medians in µs per complete forward. Speed is the median of the "
            "paired ratios pooled across two model orders. Wins count faster candidate samples. "
            "Values above 1× favor the candidate. Kernel counts come from a separate capture."
        ),
        "",
        (
            "[Method and upstream sources](../../benchmarks/community/README.md) · "
            "[Direct](cuda.json) · [Reverse](reverse.json) · [Inductor](inductor.json) · "
            "[Inductor reverse](inductor-reverse.json) · [CUDA inventory](launches.json)"
        ),
        "",
    ]
    for mode, (a, b) in runs.items():
        host: str = "eager" if mode == "direct" else "compiled"
        title: str = "Direct" if mode == "direct" else "Both sides compiled by Inductor"
        for clock in ("graph", host):
            scope: str = (
                "CUDA graph replay" if clock == "graph" else "synchronized host call"
            )
            lines += [
                f"## {title} — {scope}",
                "",
                "| Case | Reference → candidate (µs) | Speed | Run 1 / 2 | Wins | GPU kernels |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for name in order:
                if name not in a["cases"]:
                    continue
                pair: Report = launches[mode][name]
                counts: str = (
                    f"{pair['reference']['kernels']} → {pair['candidate']['kernels']}"
                )
                stats: str = _summary(a["cases"][name], b["cases"][name], clock)
                lines.append(f"| {name} | {stats} | {counts} |")
            lines.append("")
    lines += [
        "## Output agreement with the original eager forward",
        "",
        (
            "Worst errors across both orders, direct and compiled execution, host and replay. "
            "Top-1 reports the minimum agreement count on the same examples, not task accuracy."
        ),
        "",
        "| Case | Shape | Top-1 | Max absolute error | Max relative L2 |",
        "|---|---|---:|---:|---:|",
    ]
    for name in order:
        rows: list[Report] = [
            report["cases"][name][field]
            for group in runs.values()
            for report in group
            if name in report["cases"]
            for field in ("accuracy", "replay_accuracy")
        ]
        shape: str = "×".join(map(str, runs["direct"][0]["cases"][name]["input"]))
        top1: str = "—"
        if "predictions" in rows[0]:
            top1 = f"{min(r['top1_matches'] for r in rows)}/{rows[0]['predictions']}"
        lines.append(
            f"| {name} | {shape} | {top1} | {max(r['max_abs'] for r in rows):.3g} | "
            f"{max(r['relative_l2'] for r in rows):.3g} |"
        )
    (ROOT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
