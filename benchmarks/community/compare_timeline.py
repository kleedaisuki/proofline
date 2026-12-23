"""Plot measured CUDA kernel intervals from optional, isolated Kineto replays."""

from __future__ import annotations

import gzip
import json
import math
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any

Record = dict[str, Any]
NAMES: dict[str, str] = {
    "proofline": "Proofline auto",
    "compile": "torch.compile",
    "reduce": "reduce-overhead",
    "combined": "Proofline + compile",
}
ATTENTION: str = "#C95A25"
OTHER: str = "#166E83"
INK: str = "#162E40"
LABEL: str = "#4B6574"


@dataclass(frozen=True)
class Replay:
    label: str
    kernels: list[Record]
    graphs: int
    start: float
    span_ms: float

    @classmethod
    def load(cls, folder: Path, label: str, case: Record) -> Replay:
        metadata: Record = json.loads(
            (folder / f"{label}.trace.metadata.json").read_bytes()
        )
        arm: Record = case["arms"][label]
        if (
            metadata["checkpoint_sha256"] != case["weights"]
            or metadata["input_sha256"] != case["prompts"][1]
            or metadata["greedy_sha256"]
            != arm["agreement"]["greedy"]["generated_sha256"]
            or metadata["project"] != arm["export"].get("tree", metadata["project"])
        ):
            raise ValueError(
                f"{folder}/{label}: timeline belongs to a different publication"
            )
        with gzip.open(
            folder / f"{label}.trace.json.gz", "rt", encoding="utf-8"
        ) as file:
            events: list[Record] = json.load(file)["traceEvents"]
        kernels: list[Record] = [e for e in events if e.get("cat") == "kernel"]
        start: float = min(e["ts"] for e in kernels)
        end: float = max(e["ts"] + e["dur"] for e in kernels)
        graphs: int = sum(e.get("name") == "cudaGraphLaunch" for e in events)
        return cls(label, kernels, graphs, start, (end - start) / 1000)


def _plot(case: Record, rows: list[Replay], gpu: str) -> str:
    end: float = max(row.span_ms for row in rows)
    unit: float = 10 ** math.floor(math.log10(end / 5))
    tick: float = math.ceil(end / (6 * unit)) * unit
    scale: float = 774 / (6 * tick)
    bottom: int = 121 + 60 * len(rows)
    height: int = bottom + 64
    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1360" height="{height}" viewBox="0 0 1360 {height}">',
        "<title>CUDA kernel timeline for matched generation calls</title>",
        f'<rect width="1360" height="{height}" rx="15" fill="#F5F9FA"/>',
        '<g font-family="Inter,DejaVu Sans,sans-serif" style="font-variant-numeric:tabular-nums">',
    ]

    def text(
        x: int,
        y: int,
        s: str,
        size: int = 14,
        color: str = LABEL,
        weight: int = 400,
        anchor: str = "start",
    ) -> None:
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(s)}</text>'
        )

    text(28, 38, "CUDA kernels  /  Stories260K", 26, INK, 700)
    text(
        28,
        69,
        f"{gpu.removeprefix('NVIDIA GeForce ')}   ·   B{case['batch']}   ·   {case['prompt']} prompt + {case['steps']} generated tokens",
        16,
    )
    text(850, 38, "■  CUTLASS fMHA", 16, ATTENTION, 600)
    text(1060, 38, "■  Other GPU kernels", 16, OTHER, 600)
    text(850, 69, "One warm request per trace  ·  first kernel aligned at 0", 15)
    for x, name in ((1090, "Kernels"), (1195, "fMHA calls"), (1330, "Kernel sum")):
        text(x, 105, name, 14, LABEL, 600, "end")
    for i in range(7):
        pos: int = 220 + 129 * i
        text(pos, 105, f"{i * tick:g} ms", 13, LABEL, 500, "middle")
        svg.append(f'<path d="M{pos} 117 V{bottom}" stroke="#C9DDE1"/>')
    for i, row in enumerate(rows):
        y: int = 148 + 60 * i
        text(28, y - 2, NAMES.get(row.label, row.label), 17, INK, 650)
        text(28, y + 18, f"{row.graphs} graph launches", 13)
        svg.append(f'<path d="M220 {y}h774" stroke="#E2EDEF" stroke-width="26"/>')
        # Preserve event positions and durations. Collapse streams onto a
        # single lane; only the right-hand sum counts overlaps twice.
        paths: dict[str, list[str]] = {OTHER: [], ATTENTION: []}
        for e in row.kernels:
            color: str = ATTENTION if e["name"].startswith("fmha_cutlass") else OTHER
            left: float = 220 + (e["ts"] - row.start) * scale / 1000
            width: float = e["dur"] * scale / 1000
            paths[color].append(f"M{left:.4f} {y}h{width:.4f}")
        for color, segments in paths.items():
            svg.append(
                f'<path d="{"".join(segments)}" stroke="{color}" stroke-width="26"/>'
            )
        total: float = sum(e["dur"] for e in row.kernels) / 1000
        text(1090, y + 6, f"{len(row.kernels):,}", 16, INK, 600, "end")
        text(1195, y + 6, f"{len(paths[ATTENTION]):,}", 16, ATTENTION, 650, "end")
        text(1330, y + 6, f"{total:.2f} ms", 17, INK, 650, "end")
    text(
        28,
        bottom + 23,
        "Device events from separate replays. Kernel sum excludes copies and host work; overlapping kernels contribute individually.",
        14,
    )
    text(
        28,
        bottom + 46,
        "Orange marks the named CUTLASS attention kernel only. Other kernels include one-token attention on the cached path.",
        14,
    )
    return "\n".join([*svg, "</g>", "</svg>", ""])


def render(root: Path, report: Record) -> list[str]:
    """Add drill-downs to the offline report only for cases with captured timelines."""
    lines: list[str] = []
    for key, case in report["cases"].items():
        folder: Path = root / "decode" / key
        rows: list[Replay] = [
            Replay.load(folder, name, case)
            for name in case["arms"]
            if (folder / f"{name}.trace.metadata.json").is_file()
        ]
        if not rows:
            continue
        svg: Path = folder / "timeline.svg"
        svg.write_text(
            _plot(case, rows, report["environment"]["gpu"]), encoding="utf-8"
        )
        links: str = " · ".join(
            f"[{NAMES.get(r.label, r.label)}](decode/{key}/{r.label}.trace.json.gz)"
            for r in rows
        )
        lines += [
            f"### CUDA timeline · {key}",
            "",
            f"![CUDA timeline for {key}](decode/{key}/timeline.svg)",
            "",
            f"Open the compressed Chrome traces in a timeline viewer: {links}.",
            "",
        ]
    return lines
