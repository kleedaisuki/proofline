"""Render the local compiler comparison offline, including paired uncertainty.

python -S -m benchmarks.community.compare_results
"""

from __future__ import annotations

import argparse
import json
import math
from html import escape
from pathlib import Path
from statistics import geometric_mean
from typing import Any

from . import compare_timeline

Record = dict[str, Any]
MEASURE: str = "#087967"
ALT: str = "#6352AD"
INK: str = "#162E40"
MUTED: str = "#536B78"
LINES: str = "#D9E5E8"


def _read(directory: Path, filename: str = "report.json") -> Record:
    return json.loads((directory / filename).read_text(encoding="utf-8"))


def _name(key: str) -> str:
    family, kind = key.split("-", 1)
    names: dict[str, str] = {
        "cora": "Cora · dense",
        "mnist": "MNIST LoRA",
        "stories": "Stories260K",
        "espcn": "ESPCN",
        "resnet": "ResNet20",
        "v2": "MobileNetV2",
        "v3": "MobileNetV3",
    }
    if family == "cora":
        return names[family]
    return f"{names[family]} · {kind.upper()}"


def _request(case: Record) -> str:
    return f"B{case['batch']} · {case['prompt']} + {case['steps']}"


def _cases(decode: Record) -> list[tuple[str, Record]]:
    return sorted(
        decode["cases"].items(),
        key=lambda item: (item[1]["steps"], item[1]["prompt"], item[1]["batch"]),
    )


def _mean(cases: Record, clock: str, key: str) -> float:
    return geometric_mean(
        row[clock]["arms"][key]["vs_compile"]["median"] for row in cases.values()
    )


def _figure(
    forward: Record, decode: Record, training: Record, reduced: Record | None
) -> str:
    # Each dot and whisker represents an actual paired execution interval,
    # not a ratio of independent medians. Keep log distance symmetric about 1.
    svg: list[str] = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1360" height="850" viewBox="0 0 1360 850">',
        "<title>Proofline and PyTorch Inductor: paired measurements</title>",
        '<rect width="1360" height="850" rx="18" fill="#F5F9FA"/>',
        '<g font-family="Inter,DejaVu Sans,sans-serif" style="font-variant-numeric:tabular-nums">',
    ]

    def text(
        x: float,
        y: float,
        s: str,
        size: int = 15,
        color: str = INK,
        weight: int = 400,
        anchor: str = "start",
    ) -> None:
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(s)}</text>'
        )

    def line(
        x1: float, y1: float, x2: float, y2: float, color: str = LINES, width: float = 1
    ) -> None:
        svg.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>'
        )

    def panel(x: int, y: int, width: int, height: int) -> None:
        svg.append(
            f'<rect x="{x}" y="{y}" rx="14" width="{width}" height="{height}" fill="white" stroke="{LINES}"/>'
        )

    def pair(x: int, y: int, unit: float, r: Record, color: str) -> None:
        value: float = r.get("ratio", r.get("median"))
        low, high = r.get("bootstrap_95", r.get("ci95"))
        line(x + unit * math.log2(low), y, x + unit * math.log2(high), y, color, 3)
        dot: float = x + unit * math.log2(value)
        svg.append(
            f'<circle cx="{dot}" cy="{y}" r="4.3" fill="{color}"><title>{value:.3f}× [{low:.3f}, {high:.3f}]</title></circle>'
        )

    env: Record = forward["environment"]
    text(32, 44, "Proofline  /  torch.compile", 30, INK, 700)
    text(
        33,
        77,
        f"{env['gpu'].replace('NVIDIA GeForce ', '')}   ·   PyTorch {env['torch']}   ·   FP32   ·   Synchronized wall time",
        16,
        MUTED,
    )
    text(1325, 43, "Paired speedup  ·  95% intervals", 17, INK, 650, "end")
    text(
        1325,
        75,
        "1× = tie     |     right = faster with Proofline",
        15,
        MUTED,
        400,
        "end",
    )
    panel(24, 105, 684, 720)
    panel(726, 105, 610, 394)
    panel(726, 515, 610, 310)
    text(48, 143, "Single forward", 23, INK, 700)
    text(
        48,
        172,
        "Relative to default Inductor  ·  one point per route and shape",
        14,
        MUTED,
    )
    text(48, 210, "Model / workload", 14, MUTED, 600)
    text(593, 210, "P", 14, MEASURE, 700, "end")
    text(684, 210, "P + C", 14, ALT, 700, "end")
    for tick in (0.5, 1, 2, 4, 8):
        tx: float = 318 + math.log2(tick) * 66
        text(tx, 210, f"{tick:g}×", 13, MUTED, 500, "middle")
        line(
            tx, 222, tx, 724, "#8EA7B0" if tick == 1 else LINES, 1.6 if tick == 1 else 1
        )
    for i, (name, case) in enumerate(forward["cases"].items()):
        y: int = 242 + i * 38
        svg.append(f'<a href="forward/{name}/proofline/plan.json">')
        text(48, y + 5, _name(name), 14, INK, 500)
        for key, row_y, right, color in (
            ("proofline", y - 5, 593, MEASURE),
            ("combined", y + 5, 684, ALT),
        ):
            obs: Record = case["wall"]["arms"][key]["vs_compile"]
            pair(318, row_y, 66, obs, color)
            text(right, y + 5, f"{obs['median']:.2f}×", 15, color, 600, "end")
        svg.append("</a>")
        line(47, y + 19, 684, y + 19, "#E7EFF1")
    aggregates: list[tuple[str, Record]] = [("Default", forward)]
    if reduced:
        aggregates.append(("Reduced¹", reduced))
    for j, (mode, report) in enumerate(aggregates):
        y = 748 + 24 * j
        text(48, y, f"{mode} · geometric mean across shapes", 15, INK, 600)
        for label, right, color in (
            ("proofline", 593, MEASURE),
            ("combined", 684, ALT),
        ):
            text(
                right,
                y,
                f"{_mean(report['cases'], 'wall', label):.3f}×",
                16,
                color,
                700,
                "end",
            )
    text(
        48,
        794,
        "P = Proofline auto.  P + C = Inductor-targeted export, then torch.compile.",
        13,
        MUTED,
    )
    text(
        48,
        813,
        "Both ESPCN exports keep the original model. Cora changes product order.",
        13,
        MUTED,
    )
    text(750, 143, "Complete generation", 23, INK, 700)
    text(
        750,
        172,
        "Proofline auto vs two modes of the original compiled model",
        14,
        MUTED,
    )
    text(750, 210, "Batch · prompt + new", 13, MUTED, 600)
    text(1211, 210, "Default", 13, MEASURE, 700, "end")
    text(1312, 210, "Reduced¹", 13, ALT, 700, "end")
    for tick in (0.125, 0.5, 1, 2, 8):
        tx = 1018 + math.log2(tick) * 34
        text(tx, 210, f"{tick:g}×", 12, MUTED, 500, "middle")
        line(
            tx, 222, tx, 446, "#8EA7B0" if tick == 1 else LINES, 1.6 if tick == 1 else 1
        )
    for i, (key, case) in enumerate(_cases(decode)):
        y = 242 + i * 37
        text(750, y + 5, _request(case), 14, INK, 500)
        for label, row_y, right, color in (
            ("compile", y - 5, 1211, MEASURE),
            ("reduce", y + 5, 1312, ALT),
        ):
            obs = case["arms"]["proofline"][label]
            pair(1018, row_y, 34, obs, color)
            text(right, y + 5, f"{obs['ratio']:.2f}×", 15, color, 600, "end")
        line(750, y + 18, 1312, y + 18, "#E7EFF1")
    text(
        750,
        475,
        "¹ reduce-overhead. Both modes compile the model inside its sampler.",
        13,
        MUTED,
    )
    text(750, 552, "Training · latency and peak allocation", 21, INK, 700)
    text(
        750,
        581,
        "Forward, loss and backward  ·  P uses the memory objective",
        14,
        MUTED,
    )
    for right, head in (
        (750, "Workload"),
        (939, "Route"),
        (1117, "Step ms"),
        (1312, "Peak MiB"),
    ):
        text(right, 614, head, 13, MUTED, 600, "start" if right < 1000 else "end")
    for i, (model, title) in enumerate(
        (("stories", "Stories · 16 × 256"), ("mlp", "MLP · 8,192 rows"))
    ):
        if model not in training["cases"]:
            continue
        detail: Record = training["cases"][model]["arms"]
        for j, (label, abbr, color) in enumerate(
            (
                ("compile", "C", INK),
                ("proofline-memory", "P", MEASURE),
                ("combined-memory", "P + C", ALT),
            )
        ):
            y = 642 + i * 95 + j * 26
            arm: Record = detail[label]
            if j == 0:
                text(750, y, title, 14, INK, 600)
            text(939, y, abbr, 14, color, 600)
            text(1117, y, f"{arm['us'] / 1000:.2f}", 14, color, 600, "end")
            width: float = 100 * arm["peak_bytes"] / detail["compile"]["peak_bytes"]
            line(1139, y - 5, 1239, y - 5, "#EAF1F4", 7)
            line(1139, y - 5, 1139 + width, y - 5, color, 7)
            text(1312, y, f"{arm['peak_bytes'] / 2**20:.1f}", 14, color, 600, "end")
        if i == 0:
            line(750, y + 17, 1312, y + 17)
    svg.extend(["</g>", "</svg>"])
    return "\n".join(svg) + "\n"


def _render(root: Path) -> None:
    forward: Record = _read(root / "forward")
    decode: Record = _read(root / "decode")
    training: Record = _read(root / "training")
    env: Record = forward["environment"]
    for doc in (decode, training):
        for key in ("torch", "gpu", "proofline_native_sha256"):
            if env[key] != doc["environment"][key]:
                raise ValueError(f"{key} differs between reports")
    lines: list[str] = [
        "# Proofline and PyTorch Inductor · matched workloads",
        "",
        f"{env['gpu']} · {env['torch']} · FP32 · TF32 disabled · native build `{env['proofline_native_sha256'][:12]}`",
        "",
        "[![Paired forward, generation and training results](comparison.svg)](comparison.svg)",
        "",
        "## Single forward",
        "",
        (
            "Every shape has equal weight. P = the auto source export. C = default "
            "torch.compile on the upstream model. P+C = the Inductor-targeted export "
            "passed to torch.compile. Each value compares paired calls in the same round. "
            "A speedup above one favors the named route."
        ),
        "",
        "| Clock | Shapes | P vs C | P+C vs C |",
        "|---|---:|---:|---:|",
    ]
    data: Record = forward["cases"]
    others: Record = {n: r for n, r in data.items() if n != "cora-dense"}
    edited: Record = {
        n: r
        for n, r in others.items()
        if any(r["arms"][k]["export"]["files"] for k in ("combined", "proofline"))
    }
    groups: list[tuple[Record, str]] = [(data, "all")]
    if others and len(others) != len(data):
        groups.append((others, "except Cora"))
    if edited and len(edited) != len(others):
        groups.append((edited, "except Cora and unchanged programs"))
    for clock, name in (
        ("wall", "Full synchronized call"),
        ("graph", "Common CUDA graph replay"),
    ):
        for subset, description in groups:
            lines.append(
                f"| {name} · {description} | {len(subset)} | {_mean(subset, clock, 'proofline'):.3f}× | {_mean(subset, clock, 'combined'):.3f}× |"
            )
    reduced: Record | None = None
    references: list[str] = [
        "[All shapes, startup and correctness](forward/summary.md) · [Raw samples](forward/report.json)"
    ]
    for folder in ("forward-matched", "forward-reduce"):
        if not (root / folder / "report.json").is_file():
            continue
        extra: Record = _read(root / folder)
        # A partial parallel sweep can have a different completion order.
        # Compare completed sweeps using the same actual data per shape.
        if extra["cases"].keys() != data.keys():
            continue
        for field in ("torch", "gpu", "proofline_native_sha256"):
            if env[field] != extra["environment"][field]:
                raise ValueError(f"{field} differs in {folder}")
        for key, row in extra["cases"].items():
            for identity in ("checkpoint_sha256", "input_sha256"):
                if row[identity] != data[key][identity]:
                    raise ValueError(f"{identity} differs on {key}")
        affinity: list[int] | None = extra["environment"].get("cpu_affinity")
        match: bool = affinity == env.get("cpu_affinity")
        if reduced is None and match:
            reduced = extra
        cpus: str = "same host CPUs" if match else "alternate host CPUs"
        references.append(f"[reduce-overhead · {cpus}]({folder}/summary.md)")
        for group, description in groups:
            reduced_cases: Record = {k: extra["cases"][k] for k in group}
            lines.append(
                f"| Full call, C and P+C in reduce-overhead · {cpus} · {description} | {len(group)} "
                f"| {_mean(reduced_cases, 'wall', 'proofline'):.3f}× "
                f"| {_mean(reduced_cases, 'wall', 'combined'):.3f}× |"
            )
    (root / "comparison.svg").write_text(
        _figure(forward, decode, training, reduced), encoding="utf-8"
    )
    lines.extend(["", " · ".join(references), ""])
    lines.extend(
        [
            "## Stories260K · complete generation calls",
            "",
            (
                "The model call is compiled in place. The author's loop consumes each "
                "output and samples the next token. The times below include per-request "
                "capture. P+C here is an Inductor-targeted full-prefix program; the "
                "static choice for P uses the independent pilot, rather than a timing "
                "winner selected on these inputs."
            ),
            "",
            "| Request | Eager ms | P ms | C ms | C reduced ms | P+C ms | P vs C | P vs C reduced |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for key, case in _cases(decode):
        arms: Record = case["arms"]
        ms: str = " | ".join(
            f"{arms[k]['us'] / 1e3:.2f}"
            for k in ("eager", "proofline", "compile", "reduce", "combined")
        )
        lines.append(
            f"| [{_request(case)}](decode/{key}/report.json) | {ms} | {arms['proofline']['compile']['ratio']:.3f}× | {arms['proofline']['reduce']['ratio']:.3f}× |"
        )
    lines.extend(
        [
            "",
            "[Paired intervals, startup, trace and tokens](decode/summary.md) · [Raw samples](decode/report.json)",
            "",
        ]
    )
    lines.extend(compare_timeline.render(root, decode))
    links: list[tuple[str, str]] = [
        (
            "decode/allocator.md",
            "Isolated allocator replay: private graph segments, persistent workspaces and requests",
        ),
        (
            "whole/summary.md",
            "Whole-method torch.compile: include the sampler and unroll the entire generation loop",
        ),
        (
            "hybrid/summary.md",
            "Mechanism controls: feed a request-cached program to the compiler",
        ),
        (
            "compact-fix/summary.md",
            "Recompile the archived and current compact exports together",
        ),
        (
            "compact-fix/device.csv",
            "NVIDIA driver samples throughout the paired recompile, including preparation",
        ),
    ]
    for path, description in links:
        if (root / path).is_file():
            lines.extend([f"- [{description}]({path})"])
    if (root / "whole/report.json").is_file():
        lines += [
            "",
            "### Compile the caller as well",
            "",
            (
                "Separate matched runs in ms. The two compiler modes trace the entire greedy "
                "loop. First-call times include compilation in a shared preparation phase."
            ),
            "",
            "| Shape | P | Whole loop | Whole loop reduced | First calls in the same order (s) |",
            "|---|---:|---:|---:|---:|",
        ]
        for _, case in _cases(_read(root / "whole")):
            order: tuple[str, ...] = ("proofline", "generate", "generate_reduce")
            arms = case["arms"]
            values: str = " | ".join(f"{arms[k]['us'] / 1e3:.2f}" for k in order)
            cold: str = " / ".join(f"{arms[k]['first_ms'] / 1e3:.2f}" for k in order)
            lines.append(f"| {_request(case)} | {values} | {cold} |")
    if (root / "hybrid/report.json").is_file():
        lines += [
            "",
            "### Compile a cached program instead of a recomputed prefix · original build",
            "",
            (
                "The graph route compiles the auto export's model call, retaining its "
                "one-token graph and sampling loop. The forced compact-cache control "
                "specializes on changing Python state; inspect setup breaks and the number "
                "of execution regions. Compare times within each row."
            ),
            "",
            "| Shape | P ms | Graph + C ms | Compact + C ms | Graph + C vs P [95%] |",
            "|---|---:|---:|---:|---:|",
        ]
        for _, case in _cases(_read(root / "hybrid")):
            arms = case["arms"]
            values = " | ".join(
                f"{arms[k]['us'] / 1e3:.2f}" for k in ("proofline", "graph", "compact")
            )
            obs: Record = arms["graph"]["proofline"]
            low, high = obs["bootstrap_95"]
            lines.append(
                f"| {_request(case)} | {values} | {obs['ratio']:.3f}× [{low:.3f}, {high:.3f}] |"
            )
    if (root / "compact-fix/report.json").is_file():
        fixed: Record = _read(root / "compact-fix")
        lines += [
            "",
            "### Compact KV · paired recompile after the causal-phase change",
            "",
            (
                "Recompile the exact archived project and the new export with default "
                "Inductor. Neither timing is copied from an earlier run. The new native "
                f"build is `{fixed['environment']['proofline_native_sha256'][:12]}`. "
                "Counts are compiled regions entered in one separate CUDA profile."
            ),
            "",
            "| Shape | Old ms | New ms | New vs old [95%] | Regions, old → new |",
            "|---|---:|---:|---:|---:|",
        ]
        for key, case in _cases(fixed):
            old: Record = case["arms"]["previous"]
            new: Record = case["arms"]["compact"]
            speed: Record = new["previous"]
            low, high = speed["bootstrap_95"]
            lines.append(
                f"| [{_request(case)}](compact-fix/{key}/report.json) "
                f"| {old['us'] / 1e3:.2f} | {new['us'] / 1e3:.2f} "
                f"| {speed['ratio']:.3f}× [{low:.3f}, {high:.3f}] "
                f"| {old['trace']['compiled_regions']} → {new['trace']['compiled_regions']} |"
            )
    lines.extend(
        [
            "",
            "## Training · forward, loss and backward",
            "",
            "| Workload | Route | Step ms | Peak MiB | vs C | Peak reduction vs C |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for key, name in (("stories", "Stories260K"), ("mlp", "MLP")):
        if key not in training["cases"]:
            continue
        arms = training["cases"][key]["arms"]
        for label in (
            "original",
            "compile",
            "proofline-budget",
            "proofline-memory",
            "combined-budget",
            "combined-memory",
        ):
            arm: Record = arms[label]
            reduced: float = 1 - arm["peak_bytes"] / arms["compile"]["peak_bytes"]
            lines.append(
                f"| {name} | {label} | {arm['us'] / 1000:.3f} | {arm['peak_bytes'] / 2**20:.2f} | {arm['vs_compile']['median']:.3f}× | {reduced:+.1%} |"
            )
    lines.extend(
        [
            "",
            (
                "The latency-only source policies retained upstream code on these training cases. "
                "The table uses the standard Inductor partition budget. Non-default "
                "activation budget experiments and per-run gradient checks are in the detailed report."
            ),
            "",
            "[Training report and numerical checks](training/summary.md) · [Raw samples](training/report.json)",
            "",
        ]
    )
    (root / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    cli: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("build/community/compare"))
    args: argparse.Namespace = cli.parse_args()
    _render(args.root)
    print(args.root / "summary.md")


if __name__ == "__main__":
    main()
